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
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import inspect
import time

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.utils import CacheEngineKey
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
        hash_func: Optional[Callable[[Any], int]] = None,
        none_hash: int = 0,
        key_maker: Optional[Callable[[int], Any]] = None,
        request_configs: Optional[dict] = None,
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
        self._hash_func = hash_func or hash
        self._none_hash = none_hash
        self._key_maker = key_maker or self._build_default_key_maker(
            request_configs
        )
        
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
            needs_backfill=self.enable_backfill and self.storage_manager is not None,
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
        tokens = list(suffix_tokens)
        if len(tokens) == 0:
            return [], (time.perf_counter() - compute_start) * 1000

        candidates: List[Tuple[str, Callable[..., Any]]] = []
        if hasattr(model_runner, "execute_chunked_prefill"):
            candidates.append(
                ("execute_chunked_prefill", model_runner.execute_chunked_prefill)
            )
        if hasattr(model_runner, "execute_model"):
            candidates.append(("execute_model", model_runner.execute_model))
        if callable(model_runner):
            candidates.append(("__call__", model_runner))

        if not candidates:
            raise RuntimeError(
                "model_runner does not expose execute_chunked_prefill, "
                "execute_model, or callable entrypoint"
            )

        last_err: Optional[Exception] = None
        for adapter_name, fn in candidates:
            try:
                result = await self._invoke_model_runner(
                    fn=fn,
                    request_id=request_id,
                    suffix_tokens=tokens,
                    prefix_length=prefix_length,
                    chunk_size=chunk_size,
                )
                kv_blocks = self._extract_kv_blocks(result)
                compute_ms = (time.perf_counter() - compute_start) * 1000
                logger.debug(
                    "Chunked compute for %s via %s: %d tokens in %.2fms",
                    request_id,
                    adapter_name,
                    len(tokens),
                    compute_ms,
                )
                return kv_blocks, compute_ms
            except Exception as exc:  # pragma: no cover - defensive fallback
                last_err = exc
                logger.debug(
                    "Model runner adapter %s failed for %s: %s",
                    adapter_name,
                    request_id,
                    exc,
                )

        assert last_err is not None
        raise RuntimeError(
            f"All model runner adapters failed for {request_id}: {last_err}"
        )
    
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
            if block_size <= 0:
                return False

            all_tokens = list(token_ids)
            aligned_prefix = (prefix_length // block_size) * block_size
            if aligned_prefix != prefix_length:
                logger.warning(
                    "prefix_length=%d is not aligned to block_size=%d, "
                    "using aligned_prefix=%d for backfill",
                    prefix_length,
                    block_size,
                    aligned_prefix,
                )

            block_ranges: List[Tuple[int, int]] = []
            for start in range(aligned_prefix, len(all_tokens), block_size):
                end = start + block_size
                if end > len(all_tokens):
                    break
                block_ranges.append((start, end))

            if not block_ranges:
                return False

            payloads = self._normalize_kv_blocks(kv_blocks)
            if not payloads:
                return False

            # If the runner returns fewer blocks than expected, backfill the prefix
            # that is available and skip the rest.
            if len(payloads) < len(block_ranges):
                logger.warning(
                    "Backfill for %s got fewer payloads than expected: %d < %d",
                    request_id,
                    len(payloads),
                    len(block_ranges),
                )
            num_blocks = min(len(payloads), len(block_ranges))
            payloads = payloads[:num_blocks]
            block_ranges = block_ranges[:num_blocks]

            prev_hash = self._none_hash
            for start in range(0, aligned_prefix, block_size):
                end = start + block_size
                if end > len(all_tokens):
                    break
                prev_hash = self._compute_content_hash(prev_hash, all_tokens[start:end])

            keys: List[Any] = []
            memory_objs: List[Any] = []
            for payload, (start, end) in zip(payloads, block_ranges, strict=False):
                content_hash = self._compute_content_hash(
                    prev_hash,
                    all_tokens[start:end],
                )
                prev_hash = content_hash

                final_hash = self.key_builder.build_final_key(content_hash)
                key = self._key_maker(final_hash)

                if self._contains_key(key):
                    continue

                memory_obj = self._materialize_memory_obj(payload)
                if memory_obj is None:
                    continue

                keys.append(key)
                memory_objs.append(memory_obj)

            if not keys:
                return False

            batched_put = getattr(self.storage_manager, "batched_put", None)
            single_put = getattr(self.storage_manager, "put", None)
            if callable(batched_put):
                batched_put(keys, memory_objs)
            elif callable(single_put):
                for key, memory_obj in zip(keys, memory_objs, strict=False):
                    single_put(key, memory_obj)
            else:
                raise RuntimeError("storage_manager does not support put operations")

            logger.debug("Backfilled %d blocks for %s", len(keys), request_id)
            return True

        except Exception as e:
            logger.warning(f"Backfill failed for {request_id}: {e}")
            return False

    def _build_default_key_maker(
        self,
        request_configs: Optional[dict],
    ) -> Callable[[int], Any]:
        if self.storage_manager is None:
            return lambda chunk_hash: chunk_hash

        metadata = getattr(self.storage_manager, "metadata", None)
        required = ("model_name", "world_size", "worker_id", "kv_dtype")
        if metadata is None or not all(hasattr(metadata, attr) for attr in required):
            return lambda chunk_hash: chunk_hash

        def _make_key(chunk_hash: int) -> CacheEngineKey:
            return CacheEngineKey(
                model_name=metadata.model_name,
                world_size=metadata.world_size,
                worker_id=metadata.worker_id,
                chunk_hash=chunk_hash,
                dtype=metadata.kv_dtype,
                request_configs=request_configs,
            )

        return _make_key

    async def _invoke_model_runner(
        self,
        fn: Callable[..., Any],
        request_id: str,
        suffix_tokens: List[int],
        prefix_length: int,
        chunk_size: int,
    ) -> Any:
        kwargs = {
            "request_id": request_id,
            "suffix_tokens": suffix_tokens,
            "token_ids": suffix_tokens,
            "input_tokens": suffix_tokens,
            "input_ids": suffix_tokens,
            "prefix_length": prefix_length,
            "start_pos": prefix_length,
            "chunk_size": chunk_size,
        }
        result = self._call_with_adapted_signature(fn, kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result

    def _call_with_adapted_signature(
        self,
        fn: Callable[..., Any],
        kwargs: Dict[str, Any],
    ) -> Any:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return fn(**kwargs)

        params = sig.parameters
        accepts_var_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in params.values()
        )
        if accepts_var_kwargs:
            return fn(**kwargs)

        if "scheduler_output" in params:
            scheduler_output = self._build_scheduler_output(kwargs)
            call_kwargs: Dict[str, Any] = {"scheduler_output": scheduler_output}
            if "request_id" in params:
                call_kwargs["request_id"] = kwargs["request_id"]
            if "chunk_size" in params:
                call_kwargs["chunk_size"] = kwargs["chunk_size"]
            if "prefix_length" in params:
                call_kwargs["prefix_length"] = kwargs["prefix_length"]
            return fn(**call_kwargs)

        filtered_kwargs = {k: v for k, v in kwargs.items() if k in params}
        if filtered_kwargs:
            return fn(**filtered_kwargs)

        # Fallback for minimal adapters using positional args.
        positional = [
            kwargs["request_id"],
            kwargs["suffix_tokens"],
            kwargs["prefix_length"],
            kwargs["chunk_size"],
        ]
        return fn(*positional)

    def _extract_kv_blocks(self, result: Any) -> Any:
        for field in ("kv_blocks", "memory_objs", "blocks", "kv"):
            if hasattr(result, field):
                return getattr(result, field)

        if isinstance(result, dict):
            for field in ("kv_blocks", "memory_objs", "blocks", "kv"):
                if field in result:
                    return result[field]
            return result

        if isinstance(result, tuple):
            return result[0] if result else None

        return result

    def _normalize_kv_blocks(self, kv_blocks: Any) -> List[Any]:
        if isinstance(kv_blocks, dict):
            for field in ("kv_blocks", "memory_objs", "blocks", "kv"):
                if field in kv_blocks:
                    kv_blocks = kv_blocks[field]
                    break

        if isinstance(kv_blocks, torch.Tensor):
            return [kv_blocks]
        if isinstance(kv_blocks, list):
            return kv_blocks
        if isinstance(kv_blocks, tuple):
            if len(kv_blocks) == 1:
                return self._normalize_kv_blocks(kv_blocks[0])
            return list(kv_blocks)
        return [kv_blocks]

    def _compute_content_hash(
        self,
        prefix_hash: int,
        block_tokens: Sequence[int],
    ) -> int:
        token_tuple = tuple(int(t) for t in block_tokens)
        return self._hash_func((prefix_hash, token_tuple, ()))

    def _contains_key(self, key: Any) -> bool:
        if self.storage_manager is None or not hasattr(self.storage_manager, "contains"):
            return False
        result = self.storage_manager.contains(key)
        if isinstance(result, bool):
            return result
        return result is not None

    def _materialize_memory_obj(self, payload: Any) -> Optional[Any]:
        if self.storage_manager is None:
            return None

        source_tensor: Optional[torch.Tensor] = None
        if isinstance(payload, torch.Tensor):
            source_tensor = payload
        elif hasattr(payload, "tensor"):
            source_tensor = payload.tensor

        if source_tensor is None:
            return payload if hasattr(payload, "get_shape") else None

        if not hasattr(self.storage_manager, "allocate"):
            return None

        memory_obj = self.storage_manager.allocate(
            source_tensor.shape,
            source_tensor.dtype,
            busy_loop=False,
        )
        if memory_obj is None or getattr(memory_obj, "tensor", None) is None:
            return None

        memory_obj.tensor.copy_(source_tensor, non_blocking=False)
        return memory_obj

    def _build_scheduler_output(self, kwargs: Dict[str, Any]) -> Any:
        token_ids = list(kwargs["suffix_tokens"])
        return SimpleNamespace(
            request_id=kwargs["request_id"],
            token_ids=token_ids,
            input_ids=token_ids,
            suffix_tokens=token_ids,
            prefix_length=kwargs["prefix_length"],
            start_pos=kwargs["start_pos"],
            chunk_size=kwargs["chunk_size"],
            total_num_scheduled_tokens=len(token_ids),
            num_scheduled_tokens={kwargs["request_id"]: len(token_ids)},
        )
