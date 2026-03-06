# SPDX-License-Identifier: Apache-2.0
"""
Lookup Coordinator for Chunk-Keyed KV Reuse.

This module coordinates the lookup process between vLLM and LMCache:
1. Integrates with vLLM's KV cache manager
2. Coordinates tiered lookup with async loading
3. Handles fallback when lookup fails

See DEV_UNIFIED_PLAN.md Section 5.1 for the Fast Path details.
"""

# Standard
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import asyncio
import time

# First Party
from lmcache.logging import init_logger
from lmcache.v1.lookup.prefix_matcher import (
    CacheTier,
    ChunkKeyChain,
    MatchResult,
    PrefixMatcher,
    TieredLookupStrategy,
)

logger = init_logger(__name__)


@dataclass
class LookupResult:
    """
    Result of a coordinated lookup operation.
    
    Attributes:
        hit_length: Number of tokens that hit in cache
        kv_blocks: The KV cache blocks (if loaded)
        loaded_tier: The tier from which KV was loaded
        partial_hit: Whether this is a partial prefix hit
        needs_recompute: Whether suffix needs recomputation
        recompute_start: Token index where recomputation should start
        lookup_latency_ms: Total lookup latency
        load_latency_ms: Time taken to load KV blocks
        fallback_reason: Reason for fallback (if any)
    """
    hit_length: int = 0
    kv_blocks: Optional[Any] = None  # Actual KV tensor blocks
    loaded_tier: Optional[CacheTier] = None
    partial_hit: bool = False
    needs_recompute: bool = True
    recompute_start: int = 0
    lookup_latency_ms: float = 0.0
    load_latency_ms: float = 0.0
    fallback_reason: Optional[str] = None
    
    @property
    def has_hit(self) -> bool:
        """Check if there was any cache hit."""
        return self.hit_length > 0
    
    @property
    def success(self) -> bool:
        """Check if the lookup was successful."""
        return self.fallback_reason is None
    
    def __repr__(self) -> str:
        if self.fallback_reason:
            return f"LookupResult(fallback={self.fallback_reason})"
        return (
            f"LookupResult(hit={self.hit_length}, tier={self.loaded_tier}, "
            f"recompute_from={self.recompute_start})"
        )


@dataclass
class LookupMetrics:
    """Metrics for lookup operations."""
    total_lookups: int = 0
    total_hits: int = 0
    total_misses: int = 0
    total_fallbacks: int = 0
    total_hit_length: int = 0
    total_lookup_time_ms: float = 0.0
    total_load_time_ms: float = 0.0
    tier_hits: Dict[CacheTier, int] = field(default_factory=dict)
    tier_loads: Dict[CacheTier, int] = field(default_factory=dict)
    fallback_reasons: Dict[str, int] = field(default_factory=dict)
    
    def record_hit(self, hit_length: int, tier: CacheTier) -> None:
        """Record a cache hit."""
        self.total_hits += 1
        self.total_hit_length += hit_length
        if tier not in self.tier_hits:
            self.tier_hits[tier] = 0
        self.tier_hits[tier] += 1
    
    def record_miss(self) -> None:
        """Record a cache miss."""
        self.total_misses += 1
    
    def record_fallback(self, reason: str) -> None:
        """Record a fallback."""
        self.total_fallbacks += 1
        if reason not in self.fallback_reasons:
            self.fallback_reasons[reason] = 0
        self.fallback_reasons[reason] += 1
    
    def get_summary(self) -> Dict[str, Any]:
        """Get metrics summary."""
        hit_rate = (
            self.total_hits / self.total_lookups
            if self.total_lookups > 0 else 0
        )
        avg_hit_length = (
            self.total_hit_length / self.total_hits
            if self.total_hits > 0 else 0
        )
        avg_lookup_time = (
            self.total_lookup_time_ms / self.total_lookups
            if self.total_lookups > 0 else 0
        )
        avg_load_time = (
            self.total_load_time_ms / self.total_hits
            if self.total_hits > 0 else 0
        )
        
        return {
            "total_lookups": self.total_lookups,
            "total_hits": self.total_hits,
            "total_misses": self.total_misses,
            "total_fallbacks": self.total_fallbacks,
            "hit_rate": hit_rate,
            "avg_hit_length": avg_hit_length,
            "avg_lookup_latency_ms": avg_lookup_time,
            "avg_load_latency_ms": avg_load_time,
            "tier_hits": {t.value: c for t, c in self.tier_hits.items()},
            "tier_loads": {t.value: c for t, c in self.tier_loads.items()},
            "fallback_reasons": self.fallback_reasons,
        }


class LookupCoordinator:
    """
    Coordinates lookup operations between vLLM and LMCache.
    
    This class:
    1. Receives token sequences from vLLM
    2. Coordinates tiered prefix lookup via PrefixMatcher
    3. Asynchronously loads KV blocks from storage
    4. Integrates loaded KV into vLLM's KV cache manager
    5. Handles failures with proper fallback
    
    Integration with vLLM:
    - Called during request scheduling (before prefill)
    - Returns hit information for vLLM's find_longest_cache_hit
    - Manages async KV loading for external tiers
    
    Usage:
        coordinator = LookupCoordinator(storage_manager, key_builder)
        result = await coordinator.lookup_and_load(token_ids, block_size)
        if result.has_hit:
            # Use hit_length to skip prefill prefix
            # Use kv_blocks to populate vLLM's KV cache
    """
    
    def __init__(
        self,
        storage_manager,
        key_builder,
        strategy: Optional[TieredLookupStrategy] = None,
        enable_async_load: bool = True,
        max_load_timeout_ms: float = 500.0,
        hash_func: Optional[Callable[[Any], int]] = None,
        none_hash: int = 0,
        key_maker: Optional[Callable[[int], Any]] = None,
        request_configs: Optional[dict] = None,
    ):
        """
        Initialize the lookup coordinator.
        
        Args:
            storage_manager: LMCache storage manager
            key_builder: TwoLevelKeyBuilder for computing keys
            strategy: Tiered lookup strategy
            enable_async_load: Whether to enable async loading
            max_load_timeout_ms: Maximum time to wait for KV load
        """
        self.storage_manager = storage_manager
        self.key_builder = key_builder
        self.strategy = strategy or TieredLookupStrategy()
        self.enable_async_load = enable_async_load
        self.max_load_timeout_ms = max_load_timeout_ms
        
        # Create prefix matcher
        self.prefix_matcher = PrefixMatcher(
            storage_manager=storage_manager,
            key_builder=key_builder,
            strategy=self.strategy,
            hash_func=hash_func,
            none_hash=none_hash,
            key_maker=key_maker,
            request_configs=request_configs,
        )
        
        # Metrics
        self.metrics = LookupMetrics()
        
        # Async loading state
        self._pending_loads: Dict[str, asyncio.Future] = {}
    
    async def lookup_and_load(
        self,
        request_id: str,
        token_ids: Sequence[int],
        block_size: int,
        max_hit_length: Optional[int] = None,
        extra_keys: Optional[Sequence[Any]] = None,
    ) -> LookupResult:
        """
        Perform lookup and load for a request.
        
        This is the main entry point for coordinated lookup:
        1. Find longest prefix hit
        2. Load KV blocks from storage
        3. Return result for vLLM integration
        
        Args:
            request_id: The request ID
            token_ids: The token sequence
            block_size: The block size for chunking
            max_hit_length: Maximum hit length (defaults to len - 1)
            extra_keys: Optional extra keys per block
            
        Returns:
            LookupResult: The lookup result with KV blocks
        """
        start_time = time.perf_counter()
        self.metrics.total_lookups += 1
        
        # Step 1: Find longest prefix hit
        try:
            match_result = await self._async_find_prefix_hit(
                token_ids, block_size, max_hit_length, extra_keys
            )
        except Exception as e:
            logger.warning(f"Lookup failed for {request_id}: {e}")
            return self._create_fallback_result(
                f"lookup_error: {str(e)}",
                start_time,
            )
        
        if not match_result.has_hit:
            # No hit - need full prefill
            self.metrics.record_miss()
            return LookupResult(
                hit_length=0,
                needs_recompute=True,
                recompute_start=0,
                lookup_latency_ms=match_result.lookup_latency_ms,
            )
        
        # Step 2: Load KV blocks from storage
        load_start = time.perf_counter()
        try:
            kv_blocks = await self._async_load_kv_blocks(
                request_id,
                match_result.hit_blocks,
                match_result.tier,
            )
            load_latency_ms = (time.perf_counter() - load_start) * 1000
        except Exception as e:
            logger.warning(f"KV load failed for {request_id}: {e}")
            return self._create_fallback_result(
                f"load_error: {str(e)}",
                start_time,
            )
        
        # Step 3: Create successful result
        total_latency_ms = (time.perf_counter() - start_time) * 1000
        hit_length = match_result.hit_length
        
        if match_result.tier is not None:
            self.metrics.record_hit(hit_length, match_result.tier)
        
        return LookupResult(
            hit_length=hit_length,
            kv_blocks=kv_blocks,
            loaded_tier=match_result.tier,
            partial_hit=hit_length < len(token_ids),
            needs_recompute=hit_length < len(token_ids),
            recompute_start=hit_length,
            lookup_latency_ms=total_latency_ms,
            load_latency_ms=load_latency_ms,
        )
    
    def lookup_sync(
        self,
        request_id: str,
        token_ids: Sequence[int],
        block_size: int,
        max_hit_length: Optional[int] = None,
        extra_keys: Optional[Sequence[Any]] = None,
    ) -> LookupResult:
        """
        Synchronous version of lookup_and_load.
        
        For use in contexts where async is not available.
        """
        # Create event loop if needed
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        return loop.run_until_complete(
            self.lookup_and_load(
                request_id, token_ids, block_size, max_hit_length, extra_keys
            )
        )
    
    def get_prefix_match_info(
        self,
        token_ids: Sequence[int],
        block_size: int,
        max_hit_length: Optional[int] = None,
    ) -> Tuple[int, int]:
        """
        Get prefix match info for vLLM's find_longest_cache_hit integration.
        
        This is a lightweight call that only checks for hits,
        without actually loading KV blocks.
        
        Args:
            token_ids: The token sequence
            block_size: The block size
            max_hit_length: Maximum hit length
            
        Returns:
            Tuple[int, int]: (hit_length, num_hit_blocks)
        """
        match_result = self.prefix_matcher.find_longest_prefix_hit(
            token_ids, block_size, max_hit_length
        )
        return match_result.hit_length, len(match_result.hit_blocks)
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get lookup metrics."""
        return self.metrics.get_summary()
    
    async def _async_find_prefix_hit(
        self,
        token_ids: Sequence[int],
        block_size: int,
        max_hit_length: Optional[int],
        extra_keys: Optional[Sequence[Any]],
    ) -> MatchResult:
        """
        Async wrapper for prefix matching.
        
        This allows for async storage lookup in the future.
        """
        # Currently synchronous, but structured for async extension
        return self.prefix_matcher.find_longest_prefix_hit(
            token_ids, block_size, max_hit_length, extra_keys
        )
    
    async def _async_load_kv_blocks(
        self,
        request_id: str,
        hit_blocks: List[Tuple[Any, CacheTier]],
        tier: CacheTier,
    ) -> Any:
        """
        Asynchronously load KV blocks from storage.
        
        Args:
            request_id: The request ID
            hit_blocks: List of (chunk_key, tier) for hit blocks
            tier: The primary tier where blocks were found
            
        Returns:
            The loaded KV tensor blocks
        """
        if not hit_blocks:
            return None
        
        # Check for pending loads (deduplication)
        if request_id in self._pending_loads:
            return await self._pending_loads[request_id]
        
        # Create load task
        load_task = asyncio.create_task(
            self._do_load_kv_blocks(hit_blocks, tier)
        )
        self._pending_loads[request_id] = load_task
        
        try:
            result = await asyncio.wait_for(
                load_task,
                timeout=self.max_load_timeout_ms / 1000.0,
            )
            return result
        except asyncio.TimeoutError:
            logger.warning(
                f"KV load timeout for {request_id} "
                f"after {self.max_load_timeout_ms}ms"
            )
            raise
        finally:
            self._pending_loads.pop(request_id, None)
    
    async def _do_load_kv_blocks(
        self,
        hit_blocks: List[Tuple[Any, CacheTier]],
        tier: CacheTier,
    ) -> Any:
        """
        Actually perform the KV block loading.
        
        This integrates with LMCache's storage manager.
        """
        # Extract chunk keys
        chunk_keys = [key for key, _ in hit_blocks]
        
        location = self._get_location_for_tier(tier)

        # Preferred async path
        if hasattr(self.storage_manager, "get_batch_async"):
            return await self.storage_manager.get_batch_async(chunk_keys, location)

        # LMCache StorageManager path
        if hasattr(self.storage_manager, "batched_get"):
            return self.storage_manager.batched_get(chunk_keys, location=location)

        # Fall back to individual loads
        blocks = []
        for key, _ in hit_blocks:
            if hasattr(self.storage_manager, "get"):
                blocks.append(self.storage_manager.get(key, location=location))
        return blocks
    
    def _create_fallback_result(
        self,
        reason: str,
        start_time: float,
    ) -> LookupResult:
        """Create a fallback result."""
        self.metrics.record_fallback(reason)
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        logger.warning(f"Lookup fallback: {reason}")
        
        return LookupResult(
            hit_length=0,
            needs_recompute=True,
            recompute_start=0,
            lookup_latency_ms=latency_ms,
            fallback_reason=reason,
        )

    def _get_location_for_tier(self, tier: CacheTier) -> Optional[str]:
        if tier == CacheTier.HOT:
            return "LocalCPUBackend"
        if tier == CacheTier.LOCAL:
            return "LocalDiskBackend"
        return "RemoteBackend"
    
    def cancel_pending_load(self, request_id: str) -> None:
        """Cancel a pending load operation."""
        if request_id in self._pending_loads:
            future = self._pending_loads.pop(request_id)
            future.cancel()
            logger.debug(f"Cancelled pending load for {request_id}")
