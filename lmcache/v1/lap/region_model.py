# SPDX-License-Identifier: Apache-2.0
"""
Region Model for LAP (Locality-Aware Placement).

This module defines the region model for KV cache organization:
- Sink: High-frequency, stable blocks (system prompts, template stable segments)
- Local: Recent window, high-relevance blocks
- Cold: Low-frequency, historical blocks

See DEV_UNIFIED_PLAN.md Section 6.1 for Region Model details.
"""

# Standard
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set
import time


class CacheRegion(Enum):
    """
    Cache region enumeration.
    
    Regions are ordered by eviction priority (Cold -> Local -> Sink):
    - Cold blocks are evicted first
    - Local blocks are evicted second
    - Sink blocks are preserved longest
    """
    SINK = "sink"      # High-frequency, stable blocks
    LOCAL = "local"    # Recent window, high-relevance blocks
    COLD = "cold"      # Low-frequency, historical blocks
    
    def eviction_priority(self) -> int:
        """Get eviction priority (higher = evict first)."""
        priorities = {
            CacheRegion.COLD: 3,
            CacheRegion.LOCAL: 2,
            CacheRegion.SINK: 1,
        }
        return priorities[self]
    
    def __lt__(self, other: "CacheRegion") -> bool:
        """Compare by eviction priority."""
        return self.eviction_priority() < other.eviction_priority()


@dataclass
class RegionConfig:
    """
    Configuration for a cache region.
    
    Attributes:
        region: The region type
        max_blocks: Maximum number of blocks in this region
        max_bytes: Maximum bytes in this region
        min_access_count: Minimum access count to enter this region
        access_decay: Decay factor for access count per time window
        promotion_threshold: Access count needed to promote to higher region
        demotion_threshold: Time since last access to demote to lower region
    """
    region: CacheRegion
    max_blocks: int = 0  # 0 means unlimited
    max_bytes: int = 0   # 0 means unlimited
    min_access_count: int = 1
    access_decay: float = 0.9
    promotion_threshold: int = 5
    demotion_threshold_seconds: float = 3600.0  # 1 hour
    
    def is_within_limits(self, current_blocks: int, current_bytes: int) -> bool:
        """Check if current usage is within limits."""
        if self.max_blocks > 0 and current_blocks >= self.max_blocks:
            return False
        if self.max_bytes > 0 and current_bytes >= self.max_bytes:
            return False
        return True


@dataclass
class RegionStats:
    """
    Statistics for a cache region.
    
    Attributes:
        region: The region type
        num_blocks: Current number of blocks
        num_bytes: Current bytes used
        total_accesses: Total access count
        total_hits: Total cache hits
        total_misses: Total cache misses
        total_evictions: Total evictions from this region
        total_promotions: Total promotions to higher region
        total_demotions: Total demotions to lower region
        last_access_time: Last access timestamp
    """
    region: CacheRegion
    num_blocks: int = 0
    num_bytes: int = 0
    total_accesses: int = 0
    total_hits: int = 0
    total_misses: int = 0
    total_evictions: int = 0
    total_promotions: int = 0
    total_demotions: int = 0
    last_access_time: float = field(default_factory=time.time)
    
    def record_access(self, is_hit: bool) -> None:
        """Record an access."""
        self.total_accesses += 1
        if is_hit:
            self.total_hits += 1
        else:
            self.total_misses += 1
        self.last_access_time = time.time()
    
    def record_eviction(self) -> None:
        """Record an eviction."""
        self.total_evictions += 1
        self.num_blocks -= 1
    
    def record_promotion(self) -> None:
        """Record a promotion."""
        self.total_promotions += 1
        self.num_blocks -= 1
    
    def record_demotion(self) -> None:
        """Record a demotion."""
        self.total_demotions += 1
        self.num_blocks -= 1
    
    def add_block(self, block_bytes: int) -> None:
        """Add a block to this region."""
        self.num_blocks += 1
        self.num_bytes += block_bytes
    
    def remove_block(self, block_bytes: int) -> None:
        """Remove a block from this region."""
        self.num_blocks = max(0, self.num_blocks - 1)
        self.num_bytes = max(0, self.num_bytes - block_bytes)
    
    @property
    def hit_rate(self) -> float:
        """Calculate hit rate."""
        if self.total_accesses == 0:
            return 0.0
        return self.total_hits / self.total_accesses
    
    def get_summary(self) -> Dict[str, Any]:
        """Get statistics summary."""
        return {
            "region": self.region.value,
            "num_blocks": self.num_blocks,
            "num_bytes": self.num_bytes,
            "hit_rate": self.hit_rate,
            "total_accesses": self.total_accesses,
            "total_hits": self.total_hits,
            "total_misses": self.total_misses,
            "total_evictions": self.total_evictions,
            "total_promotions": self.total_promotions,
            "total_demotions": self.total_demotions,
        }


@dataclass
class BlockMetadata:
    """
    Metadata for a KV cache block.
    
    This tracks the block's region assignment and access history.
    
    Attributes:
        block_id: The block identifier
        chunk_key: The chunk key for the block content
        region: Current region assignment
        access_count: Number of times accessed
        last_access_time: Timestamp of last access
        creation_time: Timestamp when block was created
        block_bytes: Size of the block in bytes
        token_range: (start, end) token indices
        is_pinned: Whether the block is pinned (cannot be evicted)
        reuse_score: Computed reuse score
    """
    block_id: int
    chunk_key: int
    region: CacheRegion = CacheRegion.LOCAL
    access_count: int = 0
    last_access_time: float = field(default_factory=time.time)
    creation_time: float = field(default_factory=time.time)
    block_bytes: int = 0
    token_range: tuple = (0, 0)
    is_pinned: bool = False
    reuse_score: float = 0.0
    
    def record_access(self) -> None:
        """Record an access to this block."""
        self.access_count += 1
        self.last_access_time = time.time()
    
    def time_since_last_access(self) -> float:
        """Get time since last access in seconds."""
        return time.time() - self.last_access_time
    
    def time_since_creation(self) -> float:
        """Get time since creation in seconds."""
        return time.time() - self.creation_time
    
    def compute_reuse_score(
        self,
        recency_weight: float = 0.5,
        frequency_weight: float = 0.3,
        position_weight: float = 0.2,
    ) -> float:
        """
        Compute reuse score for this block.
        
        The score combines:
        - Recency: How recently the block was accessed
        - Frequency: How often the block is accessed
        - Position: Token position (earlier = more reusable for prefix)
        
        Args:
            recency_weight: Weight for recency factor
            frequency_weight: Weight for frequency factor
            position_weight: Weight for position factor
            
        Returns:
            float: Computed reuse score (0-1)
        """
        # Recency factor: decay exponentially with time
        time_decay = 0.1  # Decay constant
        recency = np.exp(-time_decay * self.time_since_last_access() / 60.0)
        
        # Frequency factor: log-scaled access count
        frequency = min(1.0, np.log1p(self.access_count) / 5.0)
        
        # Position factor: earlier tokens are more reusable
        # Use the start position of the token range
        max_position = 100000  # Normalize to ~100K tokens
        position = 1.0 - min(1.0, self.token_range[0] / max_position)
        
        # Combined score
        self.reuse_score = (
            recency_weight * recency +
            frequency_weight * frequency +
            position_weight * position
        )
        
        return self.reuse_score


class RegionManager:
    """
    Manages the region model for KV cache blocks.
    
    This class:
    1. Tracks block-to-region assignments
    2. Maintains region statistics
    3. Handles block promotion/demotion
    4. Provides region-based queries
    
    Usage:
        manager = RegionManager(configs)
        manager.add_block(block_id, chunk_key, block_bytes, token_range)
        region = manager.get_region(block_id)
        manager.record_access(block_id)
        manager.check_promotion_demotion()
    """
    
    def __init__(
        self,
        configs: Optional[Dict[CacheRegion, RegionConfig]] = None,
    ):
        """
        Initialize the region manager.
        
        Args:
            configs: Region configurations (uses defaults if None)
        """
        # Default configurations
        self.configs = configs or {
            CacheRegion.SINK: RegionConfig(
                region=CacheRegion.SINK,
                max_blocks=1000,
                promotion_threshold=10,
                demotion_threshold_seconds=7200.0,
            ),
            CacheRegion.LOCAL: RegionConfig(
                region=CacheRegion.LOCAL,
                max_blocks=5000,
                promotion_threshold=5,
                demotion_threshold_seconds=3600.0,
            ),
            CacheRegion.COLD: RegionConfig(
                region=CacheRegion.COLD,
                max_blocks=10000,
                promotion_threshold=3,
                demotion_threshold_seconds=1800.0,
            ),
        }
        
        # Block metadata
        self._block_metadata: Dict[int, BlockMetadata] = {}
        
        # Region statistics
        self._region_stats: Dict[CacheRegion, RegionStats] = {
            region: RegionStats(region=region) for region in CacheRegion
        }
        
        # Block ID to region mapping
        self._block_to_region: Dict[int, CacheRegion] = {}
        
        # Region to block IDs mapping
        self._region_to_blocks: Dict[CacheRegion, Set[int]] = {
            region: set() for region in CacheRegion
        }
    
    def add_block(
        self,
        block_id: int,
        chunk_key: int,
        block_bytes: int = 0,
        token_range: tuple = (0, 0),
        initial_region: CacheRegion = CacheRegion.LOCAL,
    ) -> BlockMetadata:
        """
        Add a new block to tracking.
        
        Args:
            block_id: The block identifier
            chunk_key: The chunk key for content
            block_bytes: Size of the block
            token_range: Token range for this block
            initial_region: Initial region assignment
            
        Returns:
            BlockMetadata: The created block metadata
        """
        metadata = BlockMetadata(
            block_id=block_id,
            chunk_key=chunk_key,
            region=initial_region,
            block_bytes=block_bytes,
            token_range=token_range,
        )
        
        self._block_metadata[block_id] = metadata
        self._block_to_region[block_id] = initial_region
        self._region_to_blocks[initial_region].add(block_id)
        self._region_stats[initial_region].add_block(block_bytes)
        
        return metadata
    
    def remove_block(self, block_id: int) -> Optional[BlockMetadata]:
        """
        Remove a block from tracking.
        
        Args:
            block_id: The block identifier
            
        Returns:
            Optional[BlockMetadata]: The removed metadata, or None if not found
        """
        if block_id not in self._block_metadata:
            return None
        
        metadata = self._block_metadata.pop(block_id)
        region = self._block_to_region.pop(block_id)
        self._region_to_blocks[region].discard(block_id)
        self._region_stats[region].remove_block(metadata.block_bytes)
        
        return metadata
    
    def get_region(self, block_id: int) -> Optional[CacheRegion]:
        """Get the region for a block."""
        return self._block_to_region.get(block_id)
    
    def get_metadata(self, block_id: int) -> Optional[BlockMetadata]:
        """Get metadata for a block."""
        return self._block_metadata.get(block_id)
    
    def record_access(self, block_id: int) -> None:
        """Record an access to a block."""
        if block_id in self._block_metadata:
            metadata = self._block_metadata[block_id]
            metadata.record_access()
            self._region_stats[metadata.region].record_access(is_hit=True)
    
    def move_block(
        self,
        block_id: int,
        new_region: CacheRegion,
    ) -> bool:
        """
        Move a block to a new region.
        
        Args:
            block_id: The block identifier
            new_region: The target region
            
        Returns:
            bool: True if successful
        """
        if block_id not in self._block_metadata:
            return False
        
        metadata = self._block_metadata[block_id]
        old_region = metadata.region
        
        if old_region == new_region:
            return True
        
        # Update tracking
        self._region_to_blocks[old_region].discard(block_id)
        self._region_to_blocks[new_region].add(block_id)
        
        # Update stats
        self._region_stats[old_region].remove_block(metadata.block_bytes)
        self._region_stats[new_region].add_block(metadata.block_bytes)
        
        # Update metadata
        metadata.region = new_region
        self._block_to_region[block_id] = new_region
        
        # Record promotion/demotion
        if new_region.eviction_priority() < old_region.eviction_priority():
            self._region_stats[new_region].record_promotion()
        else:
            self._region_stats[old_region].record_demotion()
        
        return True
    
    def get_blocks_in_region(
        self,
        region: CacheRegion,
    ) -> List[BlockMetadata]:
        """Get all blocks in a region."""
        return [
            self._block_metadata[block_id]
            for block_id in self._region_to_blocks[region]
            if block_id in self._block_metadata
        ]
    
    def get_region_stats(self, region: CacheRegion) -> RegionStats:
        """Get statistics for a region."""
        return self._region_stats[region]
    
    def get_all_stats(self) -> Dict[CacheRegion, Dict[str, Any]]:
        """Get statistics for all regions."""
        return {
            region: stats.get_summary()
            for region, stats in self._region_stats.items()
        }
    
    def check_promotion_demotion(self) -> Dict[str, List[int]]:
        """
        Check and apply promotion/demotion for all blocks.
        
        Returns:
            Dict with 'promoted' and 'demoted' lists of block IDs
        """
        result = {"promoted": [], "demoted": []}
        
        for block_id, metadata in list(self._block_metadata.items()):
            if metadata.is_pinned:
                continue
            
            current_region = metadata.region
            config = self.configs[current_region]
            
            # Check for promotion
            if current_region != CacheRegion.SINK:
                if metadata.access_count >= config.promotion_threshold:
                    new_region = self._get_higher_region(current_region)
                    if new_region and self.move_block(block_id, new_region):
                        result["promoted"].append(block_id)
                        continue
            
            # Check for demotion
            if current_region != CacheRegion.COLD:
                if metadata.time_since_last_access() > config.demotion_threshold_seconds:
                    new_region = self._get_lower_region(current_region)
                    if new_region and self.move_block(block_id, new_region):
                        result["demoted"].append(block_id)
        
        return result
    
    def _get_higher_region(
        self,
        region: CacheRegion,
    ) -> Optional[CacheRegion]:
        """Get the region with lower eviction priority (more valuable)."""
        if region == CacheRegion.COLD:
            return CacheRegion.LOCAL
        elif region == CacheRegion.LOCAL:
            return CacheRegion.SINK
        return None
    
    def _get_lower_region(
        self,
        region: CacheRegion,
    ) -> Optional[CacheRegion]:
        """Get the region with higher eviction priority (less valuable)."""
        if region == CacheRegion.SINK:
            return CacheRegion.LOCAL
        elif region == CacheRegion.LOCAL:
            return CacheRegion.COLD
        return None


# Import numpy conditionally for reuse score computation
try:
    import numpy as np
except ImportError:
    # Fallback for environments without numpy
    class NumpyFallback:
        @staticmethod
        def exp(x):
            import math
            return math.exp(x)
        
        @staticmethod
        def log1p(x):
            import math
            return math.log1p(x)
    
    np = NumpyFallback()
