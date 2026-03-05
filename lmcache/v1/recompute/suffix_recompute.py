# SPDX-License-Identifier: Apache-2.0
"""
Suffix Recompute for Partial Prefix Fast Recompute.

This module implements minimal suffix recomputation when partial
prefix cache hits are detected. The key insight is:

1. If prefix tokens hit in cache, we only need to recompute from
   the hit boundary to the end of the prompt
2. The recomputation must correctly initialize KV cache state
3. Backfill the newly computed KV blocks to cache for future reuse

See DEV_UNIFIED_PLAN.md Section 5.1 for Fast Path details.
"""

# Standard
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple
import time

# First Party
from lmcache.logging import init_logger
from lmcache.v1.keying import TwoLevelKeyBuilder

logger = init_logger(__name__)


class RecomputeStrategy(Enum):
    """Strategy for suffix recomputation."""
    FULL = "full"           # Full prefill (no optimization)
    CHUNKED = "chunked"     # Chunked recomputation
    CHUNKED_BACKFILL = "chunked_backfill"  # Chunked with KV backfill


@dataclass
class RecomputePlan:
    """
    Plan for suffix recomputation.
    
    Attributes:
        strategy: The recomputation strategy
        start_token: Token index where recomputation starts
        end_token: Token index where recomputation ends
        num_tokens: Number of tokens to recompute
        hit_length: Length of prefix cache hit
        needs_backfill: Whether to backfill KV cache after compute
        chunk_size: Chunk size for chunked recomputation
        priority: Priority for scheduling (higher = more urgent)
    """
    strategy: RecomputeStrategy = RecomputeStrategy.FULL
    start_token: int = 0
    end_token: int = 0
    num_tokens: int = 0
    hit_length: int = 0
    needs_backfill: bool = True
    chunk_size: int = 512
    priority: int = 0
    
    @property
    def is_full_recompute(self) -> bool:
        """Check if this requires full recomputation."""
        return self.strategy == RecomputeStrategy.FULL or self.hit_length == 0
    
    @property
    def token_saved(self) -> int:
        """Number of tokens saved from recomputation."""
        return self.hit_length
    
    @property
    def saving_ratio(self) -> float:
        """Ratio of tokens saved."""
        total = self.hit_length + self.num_tokens
        if total == 0:
            return 0.0
        return self.hit_length / total
    
    def __repr__(self) -> str:
        return (
            f"RecomputePlan(strategy={self.strategy.value}, "
            f"range=[{self.start_token}, {self.end_token}), "
            f"saved={self.hit_length}/{self.hit_length + self.num_tokens})"
        )


@dataclass
class RecomputeResult:
    """
    Result of a suffix recomputation.
    
    Attributes:
        success: Whether recomputation succeeded
        tokens_computed: Number of tokens computed
        kv_blocks: The computed KV blocks
        backfill_done: Whether KV cache was backfilled
        compute_latency_ms: Time taken for computation
        backfill_latency_ms: Time taken for backfill
        error: Error message if failed
    """
    success: bool = True
    tokens_computed: int = 0
    kv_blocks: Optional[Any] = None
    backfill_done: bool = False
    compute_latency_ms: float = 0.0
    backfill_latency_ms: float = 0.0
    error: Optional[str] = None
    
    def __repr__(self) -> str:
        if not self.success:
            return f"RecomputeResult(failed: {self.error})"
        return (
            f"RecomputeResult(tokens={self.tokens_computed}, "
            f"backfill={self.backfill_done}, "
            f"latency={self.compute_latency_ms:.2f}ms)"
        )


@dataclass
class RecomputeMetrics:
    """Metrics for recomputation operations."""
    total_recomputes: int = 0
    total_full_recomputes: int = 0
    total_partial_recomputes: int = 0
    total_tokens_saved: int = 0
    total_tokens_computed: int = 0
    total_compute_time_ms: float = 0.0
    total_backfill_time_ms: float = 0.0
    backfill_count: int = 0
    
    def record_full_recompute(self, num_tokens: int, latency_ms: float) -> None:
        """Record a full recomputation."""
        self.total_recomputes += 1
        self.total_full_recomputes += 1
        self.total_tokens_computed += num_tokens
        self.total_compute_time_ms += latency_ms
    
    def record_partial_recompute(
        self,
        hit_length: int,
        num_computed: int,
        compute_ms: float,
        backfill_ms: float,
    ) -> None:
        """Record a partial recomputation."""
        self.total_recomputes += 1
        self.total_partial_recomputes += 1
        self.total_tokens_saved += hit_length
        self.total_tokens_computed += num_computed
        self.total_compute_time_ms += compute_ms
        self.total_backfill_time_ms += backfill_ms
        self.backfill_count += 1
    
    def get_summary(self) -> Dict[str, Any]:
        """Get metrics summary."""
        avg_saved = (
            self.total_tokens_saved / self.total_partial_recomputes
            if self.total_partial_recomputes > 0 else 0
        )
        avg_computed = (
            self.total_tokens_computed / self.total_recomputes
            if self.total_recomputes > 0 else 0
        )
        saving_rate = (
            self.total_tokens_saved /
            (self.total_tokens_saved + self.total_tokens_computed)
            if (self.total_tokens_saved + self.total_tokens_computed) > 0 else 0
        )
        
        return {
            "total_recomputes": self.total_recomputes,
            "full_recomputes": self.total_full_recomputes,
            "partial_recomputes": self.total_partial_recomputes,
            "total_tokens_saved": self.total_tokens_saved,
            "total_tokens_computed": self.total_tokens_computed,
            "saving_rate": saving_rate,
            "avg_tokens_saved": avg_saved,
            "avg_tokens_computed": avg_computed,
            "avg_compute_latency_ms": (
                self.total_compute_time_ms / self.total_recomputes
                if self.total_recomputes > 0 else 0
            ),
            "avg_backfill_latency_ms": (
                self.total_backfill_time_ms / self.backfill_count
                if self.backfill_count > 0 else 0
            ),
        }


class SuffixRecomputePlanner:
    """
    Plans and executes suffix recomputation for partial prefix hits.
    
    This class:
    1. Determines the optimal recomputation strategy
    2. Creates recomputation plans based on hit length
    3. Coordinates with vLLM for actual computation
    4. Backfills computed KV blocks to cache
    
    Integration Points:
    - Called after LookupCoordinator returns a partial hit
    - Provides recompute range to vLLM's scheduler
    - Stores newly computed KV via LMCache
    
    Usage:
        planner = SuffixRecomputePlanner(key_builder, storage_manager)
        plan = planner.create_plan(hit_length, total_tokens, block_size)
        if not plan.is_full_recompute:
            result = await planner.execute_recompute(request_id, plan, model_runner)
    """
    
    def __init__(
        self,
        key_builder: TwoLevelKeyBuilder,
        storage_manager=None,
        enable_backfill: bool = True,
        default_chunk_size: int = 512,
    ):
        """
        Initialize the suffix recompute planner.
        
        Args:
            key_builder: TwoLevelKeyBuilder for computing chunk keys
            storage_manager: LMCache storage manager for backfill
            enable_backfill: Whether to enable KV backfill
            default_chunk_size: Default chunk size for chunked recomputation
        """
        self.key_builder = key_builder
        self.storage_manager = storage_manager
        self.enable_backfill = enable_backfill
        self.default_chunk_size = default_chunk_size
        
        # Metrics
        self.metrics = RecomputeMetrics()
    
    def create_plan(
        self,
        hit_length: int,
        total_tokens: int,
        block_size: int,
        max_chunk_size: Optional[int] = None,
    ) -> RecomputePlan:
        """
        Create a recomputation plan for a partial prefix hit.
        
        Args:
            hit_length: Number of tokens that hit in cache
            total_tokens: Total number of tokens in the prompt
            block_size: KV cache block size
            max_chunk_size: Maximum chunk size for chunked recomputation
            
        Returns:
            RecomputePlan: The recomputation plan
        """
        if hit_length >= total_tokens:
            # No recomputation needed
            return RecomputePlan(
                strategy=RecomputeStrategy.FULL,
                start_token=total_tokens,
                end_token=total_tokens,
                num_tokens=0,
                hit_length=hit_length,
                needs_backfill=False,
            )
        
        if hit_length == 0:
            # Full recomputation needed
            return RecomputePlan(
                strategy=RecomputeStrategy.FULL,
                start_token=0,
                end_token=total_tokens,
                num_tokens=total_tokens,
                hit_length=0,
                needs_backfill=True,
            )
        
        # Partial recomputation
        start_token = hit_length
        end_token = total_tokens
        num_tokens = total_tokens - hit_length
        
        # Determine chunk size
        chunk_size = min(
            max_chunk_size or self.default_chunk_size,
            num_tokens
        )
        
        # Determine strategy
        if self.enable_backfill and self.storage_manager is not None:
            strategy = RecomputeStrategy.CHUNKED_BACKFILL
        else:
            strategy = RecomputeStrategy.CHUNKED
        
        return RecomputePlan(
            strategy=strategy,
            start_token=start_token,
            end_token=end_token,
            num_tokens=num_tokens,
            hit_length=hit_length,
            needs_backfill=self.enable_backfill,
            chunk_size=chunk_size,
            priority=min(num_tokens // 100, 10),  # Higher for longer suffixes
        )
    
    async def execute_recompute(
        self,
        request_id: str,
        plan: RecomputePlan,
        token_ids: Sequence[int],
        model_runner,  # vLLM model runner
        block_size: int,
    ) -> RecomputeResult:
        """
        Execute the recomputation plan.
        
        This coordinates with vLLM's model runner to:
        1. Compute the suffix tokens
        2. Store KV cache for the computed tokens
        3. Backfill to LMCache storage
        
        Args:
            request_id: The request ID
            plan: The recomputation plan
            token_ids: The full token sequence
            model_runner: vLLM's model runner for computation
            block_size: KV cache block size
            
        Returns:
            RecomputeResult: The result of recomputation
        """
        start_time = time.perf_counter()
        
        if plan.is_full_recompute:
            # Record full recompute
            latency = (time.perf_counter() - start_time) * 1000
            self.metrics.record_full_recompute(plan.num_tokens, latency)
            return RecomputeResult(
                success=True,
                tokens_computed=plan.num_tokens,
                backfill_done=False,
                compute_latency_ms=latency,
            )
        
        try:
            # Extract suffix tokens
            suffix_tokens = token_ids[plan.start_token:plan.end_token]
            
            # Execute chunked computation
            kv_blocks, compute_ms = await self._execute_chunked_compute(
                request_id,
                suffix_tokens,
                plan.hit_length,  # Pass prefix length for KV init
                model_runner,
                plan.chunk_size,
            )
            
            # Backfill KV cache
            backfill_ms = 0.0
            backfill_done = False
            if plan.needs_backfill and self.storage_manager is not None:
                backfill_start = time.perf_counter()
                backfill_done = await self._backfill_kv_cache(
                    request_id,
                    token_ids,
                    kv_blocks,
                    plan.hit_length,
                    block_size,
                )
                backfill_ms = (time.perf_counter() - backfill_start) * 1000
            
            # Record metrics
            self.metrics.record_partial_recompute(
                plan.hit_length,
                plan.num_tokens,
                compute_ms,
                backfill_ms,
            )
            
            return RecomputeResult(
                success=True,
                tokens_computed=plan.num_tokens,
                kv_blocks=kv_blocks,
                backfill_done=backfill_done,
                compute_latency_ms=compute_ms,
                backfill_latency_ms=backfill_ms,
            )
            
        except Exception as e:
            logger.error(f"Recompute failed for {request_id}: {e}")
            return RecomputeResult(
                success=False,
                error=str(e),
            )
    
    def get_recompute_range(
        self,
        plan: RecomputePlan,
    ) -> Tuple[int, int]:
        """
        Get the token range for recomputation.
        
        This is used by vLLM's scheduler to determine the prefill range.
        
        Args:
            plan: The recomputation plan
            
        Returns:
            Tuple[int, int]: (start_token, end_token) for recomputation
        """
        return (plan.start_token, plan.end_token)
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get recomputation metrics."""
        return self.metrics.get_summary()
    
    def should_skip_prefill(
        self,
        plan: RecomputePlan,
    ) -> bool:
        """
        Check if prefill can be skipped entirely.
        
        This happens when all tokens hit in cache.
        
        Args:
            plan: The recomputation plan
            
        Returns:
            bool: True if prefill can be skipped
        """
        return plan.hit_length > 0 and plan.num_tokens == 0
    
    def get_prefix_blocks_to_load(
        self,
        plan: RecomputePlan,
        block_size: int,
    ) -> List[int]:
        """
        Get the list of block indices for the hit prefix.
        
        This is used to tell vLLM which blocks to load from cache.
        
        Args:
            plan: The recomputation plan
            block_size: KV cache block size
            
        Returns:
            List[int]: Block indices for the prefix
        """
        if plan.hit_length == 0:
            return []
        
        num_blocks = plan.hit_length // block_size
        return list(range(num_blocks))
    
    async def _execute_chunked_compute(
        self,
        request_id: str,
        suffix_tokens: Sequence[int],
        prefix_length: int,
        model_runner,
        chunk_size: int,
    ) -> Tuple[Any, float]:
        """
        Execute chunked computation of suffix tokens.
        
        Args:
            request_id: The request ID
            suffix_tokens: Tokens to compute
            prefix_length: Length of prefix (for KV init)
            model_runner: vLLM model runner
            chunk_size: Chunk size for computation
            
        Returns:
            Tuple[Any, float]: (KV blocks, compute latency ms)
        """
        compute_start = time.perf_counter()
        
        # This is a placeholder that should integrate with vLLM's model runner
        # The actual implementation would:
        # 1. Initialize KV cache from prefix blocks
        # 2. Process suffix tokens in chunks
        # 3. Return the computed KV blocks
        
        # Placeholder: just return the latency
        kv_blocks = None
        
        # Simulate computation time based on token count
        # In reality, this calls model_runner.execute_model()
        num_tokens = len(suffix_tokens)
        _ = num_tokens  # Avoid unused variable warning
        
        compute_ms = (time.perf_counter() - compute_start) * 1000
        
        logger.debug(
            f"Chunked compute for {request_id}: "
            f"{num_tokens} tokens in {compute_ms:.2f}ms"
        )
        
        return kv_blocks, compute_ms
    
    async def _backfill_kv_cache(
        self,
        request_id: str,
        token_ids: Sequence[int],
        kv_blocks: Any,
        prefix_length: int,
        block_size: int,
    ) -> bool:
        """
        Backfill computed KV blocks to cache.
        
        This stores the newly computed KV blocks so they can be
        reused for future requests with the same prefix.
        
        Args:
            request_id: The request ID
            token_ids: The full token sequence
            kv_blocks: The computed KV blocks
            prefix_length: Length of prefix that was already cached
            block_size: KV cache block size
            
        Returns:
            bool: True if backfill succeeded
        """
        if self.storage_manager is None or kv_blocks is None:
            return False
        
        try:
            # Compute chunk keys for the newly computed blocks
            # The suffix starts at prefix_length
            suffix_tokens = token_ids[prefix_length:]
            num_suffix_blocks = len(suffix_tokens) // block_size
            
            for i in range(num_suffix_blocks):
                start = prefix_length + i * block_size
                end = start + block_size
                
                # Compute content hash for this block
                block_tokens = tuple(token_ids[start:end])
                # Note: This should use the rolling hash chain
                # For now, simplified version
                
                # Store the KV block
                # In reality, this would extract the specific KV slice
                pass
            
            logger.debug(
                f"Backfilled {num_suffix_blocks} blocks for {request_id}"
            )
            return True
            
        except Exception as e:
            logger.warning(f"Backfill failed for {request_id}: {e}")
            return False
