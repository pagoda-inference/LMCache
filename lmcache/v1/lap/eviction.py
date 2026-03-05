# SPDX-License-Identifier: Apache-2.0
"""
Eviction Policy for LAP (Locality-Aware Placement).

This module implements cost-based eviction for KV cache blocks:
1. Compute eviction cost based on miss penalty, reload latency, recency
2. Prioritize eviction by region (Cold -> Local -> Sink)
3. Prevent thrashing of high-reuse blocks

See DEV_UNIFIED_PLAN.md Section 6.3 for Eviction details.
"""

# Standard
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import time

# First Party
from lmcache.logging import init_logger
from lmcache.v1.lap.region_model import (
    BlockMetadata,
    CacheRegion,
    RegionManager,
)

logger = init_logger(__name__)


@dataclass
class EvictionCost:
    """
    Cost model for eviction decision.
    
    Cost = a * miss_penalty + b * reload_latency + c * recency_penalty
    
    Higher cost = worse to evict
    
    Attributes:
        miss_penalty: Estimated cost of cache miss (future accesses)
        reload_latency: Time to reload from storage
        recency_penalty: Penalty based on time since last access
        total_cost: Combined weighted cost
    """
    miss_penalty: float = 0.0
    reload_latency: float = 0.0
    recency_penalty: float = 0.0
    total_cost: float = 0.0
    
    def compute_total(
        self,
        miss_weight: float = 0.5,
        reload_weight: float = 0.3,
        recency_weight: float = 0.2,
    ) -> float:
        """Compute the total weighted cost."""
        self.total_cost = (
            miss_weight * self.miss_penalty +
            reload_weight * self.reload_latency +
            recency_weight * self.recency_penalty
        )
        return self.total_cost


@dataclass
class EvictionCandidate:
    """
    Candidate block for eviction.
    
    Attributes:
        block_id: The block identifier
        region: Current region
        cost: Eviction cost
        block_bytes: Size of the block
        chunk_key: Content key for the block
        reason: Reason for eviction consideration
    """
    block_id: int
    region: CacheRegion
    cost: EvictionCost
    block_bytes: int = 0
    chunk_key: int = 0
    reason: str = ""
    
    def __lt__(self, other: "EvictionCandidate") -> bool:
        """Compare by eviction cost (lower cost = better candidate)."""
        return self.cost.total_cost < other.cost.total_cost


@dataclass
class EvictionResult:
    """
    Result of an eviction operation.
    
    Attributes:
        evicted_blocks: List of evicted block IDs
        evicted_bytes: Total bytes evicted
        region_breakdown: Evictions per region
        latency_ms: Time taken for eviction
        errors: Any errors encountered
    """
    evicted_blocks: List[int] = field(default_factory=list)
    evicted_bytes: int = 0
    region_breakdown: Dict[CacheRegion, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    errors: List[str] = field(default_factory=list)
    
    @property
    def num_evicted(self) -> int:
        """Number of blocks evicted."""
        return len(self.evicted_blocks)


class EvictionPolicy:
    """
    Policy for selecting and evicting KV cache blocks.
    
    Eviction follows these principles:
    1. Region priority: Evict from Cold first, then Local, then Sink
    2. Within region: Evict lowest-cost blocks first
    3. Protect high-reuse blocks from thrashing
    
    Cost Model:
    cost = a * miss_penalty + b * reload_latency + c * recency_penalty
    
    Where:
    - miss_penalty: Based on predicted future access probability
    - reload_latency: Based on storage tier (Hot=0, Local=low, Remote=high)
    - recency_penalty: Higher for recently accessed blocks
    """
    
    def __init__(
        self,
        region_manager: RegionManager,
        miss_weight: float = 0.5,
        reload_weight: float = 0.3,
        recency_weight: float = 0.2,
        min_access_count_for_protection: int = 3,
        protection_time_window_seconds: float = 60.0,
    ):
        """
        Initialize the eviction policy.
        
        Args:
            region_manager: The region manager
            miss_weight: Weight for miss penalty in cost calculation
            reload_weight: Weight for reload latency
            recency_weight: Weight for recency penalty
            min_access_count_for_protection: Access count to qualify for protection
            protection_time_window_seconds: Time window for protection
        """
        self.region_manager = region_manager
        self.miss_weight = miss_weight
        self.reload_weight = reload_weight
        self.recency_weight = recency_weight
        self.min_access_count_for_protection = min_access_count_for_protection
        self.protection_time_window_seconds = protection_time_window_seconds
        
        # Metrics
        self._total_evictions = 0
        self._total_evicted_bytes = 0
        self._evictions_by_region: Dict[CacheRegion, int] = {
            region: 0 for region in CacheRegion
        }
    
    def compute_eviction_cost(
        self,
        metadata: BlockMetadata,
        storage_tier: str = "local",
    ) -> EvictionCost:
        """
        Compute eviction cost for a block.
        
        Args:
            metadata: Block metadata
            storage_tier: Storage tier (hot, local, remote)
            
        Returns:
            EvictionCost: The computed cost
        """
        cost = EvictionCost()
        
        # Miss penalty: based on access frequency and recency
        # Higher access count = higher miss penalty
        access_factor = min(1.0, metadata.access_count / 10.0)
        recency_factor = 1.0 / (1.0 + metadata.time_since_last_access() / 60.0)
        cost.miss_penalty = access_factor * recency_factor
        
        # Reload latency: based on storage tier
        tier_latencies = {
            "hot": 0.1,     # Very fast
            "local": 1.0,   # SSD
            "remote": 10.0, # Network
        }
        cost.reload_latency = tier_latencies.get(storage_tier, 1.0)
        
        # Recency penalty: recently accessed = harder to evict
        # This is inverse: more recent = lower penalty = harder to evict
        time_since_access = metadata.time_since_last_access()
        cost.recency_penalty = time_since_access / 3600.0  # Normalize to hours
        
        # Compute total
        cost.compute_total(
            self.miss_weight,
            self.reload_weight,
            self.recency_weight,
        )
        
        return cost
    
    def find_eviction_candidates(
        self,
        num_blocks_needed: int = 1,
        bytes_needed: int = 0,
        exclude_blocks: Optional[List[int]] = None,
    ) -> List[EvictionCandidate]:
        """
        Find candidates for eviction.
        
        Args:
            num_blocks_needed: Number of blocks to evict
            bytes_needed: Bytes to free (alternative to num_blocks)
            exclude_blocks: Blocks to exclude from eviction
            
        Returns:
            List[EvictionCandidate]: Sorted list of eviction candidates
        """
        exclude_set = set(exclude_blocks or [])
        candidates = []
        
        # Region order: Cold -> Local -> Sink
        region_order = [CacheRegion.COLD, CacheRegion.LOCAL, CacheRegion.SINK]
        
        for region in region_order:
            blocks = self.region_manager.get_blocks_in_region(region)
            
            for metadata in blocks:
                # Skip excluded blocks
                if metadata.block_id in exclude_set:
                    continue
                
                # Skip pinned blocks
                if metadata.is_pinned:
                    continue
                
                # Skip protected blocks
                if self._is_protected(metadata):
                    continue
                
                # Compute cost
                cost = self.compute_eviction_cost(metadata)
                
                candidates.append(EvictionCandidate(
                    block_id=metadata.block_id,
                    region=region,
                    cost=cost,
                    block_bytes=metadata.block_bytes,
                    chunk_key=metadata.chunk_key,
                    reason=f"region:{region.value}",
                ))
        
        # Sort by cost (lowest cost = best candidate)
        candidates.sort()
        
        # Return needed number
        if num_blocks_needed > 0:
            return candidates[:num_blocks_needed]
        elif bytes_needed > 0:
            # Select candidates until we have enough bytes
            selected = []
            total_bytes = 0
            for candidate in candidates:
                selected.append(candidate)
                total_bytes += candidate.block_bytes
                if total_bytes >= bytes_needed:
                    break
            return selected
        else:
            return candidates
    
    def evict_blocks(
        self,
        candidates: List[EvictionCandidate],
    ) -> EvictionResult:
        """
        Evict the specified blocks.
        
        Args:
            candidates: Blocks to evict
            
        Returns:
            EvictionResult: Result of eviction
        """
        start_time = time.perf_counter()
        result = EvictionResult()
        
        for candidate in candidates:
            # Remove from region manager
            removed = self.region_manager.remove_block(candidate.block_id)
            if removed is None:
                result.errors.append(
                    f"Block {candidate.block_id} not found"
                )
                continue
            
            # Update tracking
            result.evicted_blocks.append(candidate.block_id)
            result.evicted_bytes += candidate.block_bytes
            
            # Update region breakdown
            if candidate.region not in result.region_breakdown:
                result.region_breakdown[candidate.region] = 0
            result.region_breakdown[candidate.region] += 1
            
            # Update metrics
            self._total_evictions += 1
            self._total_evicted_bytes += candidate.block_bytes
            self._evictions_by_region[candidate.region] += 1
        
        result.latency_ms = (time.perf_counter() - start_time) * 1000
        
        logger.debug(
            f"Evicted {len(result.evicted_blocks)} blocks "
            f"({result.evicted_bytes} bytes) in {result.latency_ms:.2f}ms"
        )
        
        return result
    
    def evict_for_space(
        self,
        num_blocks: int = 0,
        num_bytes: int = 0,
    ) -> EvictionResult:
        """
        Evict blocks to make space.
        
        Args:
            num_blocks: Number of blocks to free
            num_bytes: Number of bytes to free
            
        Returns:
            EvictionResult: Result of eviction
        """
        if num_blocks <= 0 and num_bytes <= 0:
            return EvictionResult()
        
        candidates = self.find_eviction_candidates(
            num_blocks_needed=num_blocks if num_blocks > 0 else 0,
            bytes_needed=num_bytes if num_bytes > 0 else 0,
        )
        
        return self.evict_blocks(candidates)
    
    def get_eviction_stats(self) -> Dict[str, Any]:
        """Get eviction statistics."""
        return {
            "total_evictions": self._total_evictions,
            "total_evicted_bytes": self._total_evicted_bytes,
            "evictions_by_region": {
                region.value: count
                for region, count in self._evictions_by_region.items()
            },
        }
    
    def _is_protected(self, metadata: BlockMetadata) -> bool:
        """
        Check if a block is protected from eviction.
        
        Blocks are protected if:
        1. Access count >= threshold AND
        2. Recently accessed within protection window
        
        Args:
            metadata: Block metadata
            
        Returns:
            bool: True if protected
        """
        if metadata.access_count < self.min_access_count_for_protection:
            return False
        
        time_since_access = metadata.time_since_last_access()
        return time_since_access < self.protection_time_window_seconds


class AdaptiveEvictionPolicy(EvictionPolicy):
    """
    Adaptive eviction policy that adjusts based on workload.
    
    This extends the base eviction policy with:
    1. Adaptive thresholds based on hit rate
    2. Workload pattern detection
    3. Dynamic protection windows
    """
    
    def __init__(
        self,
        region_manager: RegionManager,
        target_hit_rate: float = 0.8,
        adaptation_interval: float = 60.0,
        **kwargs,
    ):
        """
        Initialize adaptive eviction policy.
        
        Args:
            region_manager: The region manager
            target_hit_rate: Target cache hit rate
            adaptation_interval: Interval for adapting parameters (seconds)
            **kwargs: Additional arguments for base class
        """
        super().__init__(region_manager, **kwargs)
        self.target_hit_rate = target_hit_rate
        self.adaptation_interval = adaptation_interval
        
        # Tracking
        self._last_adaptation_time = time.time()
        self._recent_hits = 0
        self._recent_misses = 0
    
    def record_hit(self) -> None:
        """Record a cache hit."""
        self._recent_hits += 1
        self._check_adaptation()
    
    def record_miss(self) -> None:
        """Record a cache miss."""
        self._recent_misses += 1
        self._check_adaptation()
    
    def _check_adaptation(self) -> None:
        """Check if adaptation is needed."""
        current_time = time.time()
        if current_time - self._last_adaptation_time < self.adaptation_interval:
            return
        
        # Compute current hit rate
        total = self._recent_hits + self._recent_misses
        if total == 0:
            return
        
        current_hit_rate = self._recent_hits / total
        
        # Adjust parameters based on hit rate
        if current_hit_rate < self.target_hit_rate:
            # Hit rate too low - increase protection
            self.min_access_count_for_protection = max(
                1, self.min_access_count_for_protection - 1
            )
            self.protection_time_window_seconds *= 1.2
        elif current_hit_rate > self.target_hit_rate + 0.1:
            # Hit rate high enough - can be more aggressive
            self.min_access_count_for_protection += 1
            self.protection_time_window_seconds *= 0.9
        
        # Reset tracking
        self._recent_hits = 0
        self._recent_misses = 0
        self._last_adaptation_time = current_time
        
        logger.debug(
            f"Adaptive eviction: hit_rate={current_hit_rate:.2f}, "
            f"protection_threshold={self.min_access_count_for_protection}, "
            f"protection_window={self.protection_time_window_seconds:.1f}s"
        )
