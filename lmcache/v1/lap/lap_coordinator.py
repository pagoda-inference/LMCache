# SPDX-License-Identifier: Apache-2.0
"""
LAP Coordinator for Locality-Aware Placement.

This module coordinates all LAP components:
1. Region management (Sink, Local, Cold)
2. Placement decisions
3. Eviction policy
4. Budgeted remap

It serves as the main entry point for LAP operations.

See DEV_UNIFIED_PLAN.md Section 6 for LAP Policy details.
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
    RegionConfig,
    RegionManager,
    RegionStats,
)
from lmcache.v1.lap.placement import (
    PlacementDecision,
    PlacementPolicy,
    PlacementScorer,
)
from lmcache.v1.lap.eviction import (
    EvictionCandidate,
    EvictionPolicy,
    EvictionResult,
    AdaptiveEvictionPolicy,
)
from lmcache.v1.lap.remap import (
    RemapBudget,
    RemapPlanner,
    RemapResult,
    BackgroundRemapScheduler,
)

logger = init_logger(__name__)


@dataclass
class LAPConfig:
    """
    Configuration for LAP Coordinator.
    
    Attributes:
        sink_max_blocks: Maximum blocks in Sink region
        local_max_blocks: Maximum blocks in Local region
        cold_max_blocks: Maximum blocks in Cold region
        enable_adaptive_eviction: Use adaptive eviction policy
        enable_background_remap: Enable background remap scheduler
        remap_check_interval: Interval for remap checks (seconds)
    """
    sink_max_blocks: int = 1000
    local_max_blocks: int = 5000
    cold_max_blocks: int = 10000
    enable_adaptive_eviction: bool = True
    enable_background_remap: bool = True
    remap_check_interval: float = 5.0
    
    def get_region_configs(self) -> Dict[CacheRegion, RegionConfig]:
        """Get region configurations."""
        return {
            CacheRegion.SINK: RegionConfig(
                region=CacheRegion.SINK,
                max_blocks=self.sink_max_blocks,
                promotion_threshold=10,
                demotion_threshold_seconds=7200.0,
            ),
            CacheRegion.LOCAL: RegionConfig(
                region=CacheRegion.LOCAL,
                max_blocks=self.local_max_blocks,
                promotion_threshold=5,
                demotion_threshold_seconds=3600.0,
            ),
            CacheRegion.COLD: RegionConfig(
                region=CacheRegion.COLD,
                max_blocks=self.cold_max_blocks,
                promotion_threshold=3,
                demotion_threshold_seconds=1800.0,
            ),
        }


@dataclass
class LAPMetrics:
    """Aggregated metrics for LAP."""
    total_blocks: int = 0
    total_bytes: int = 0
    region_stats: Dict[CacheRegion, Dict[str, Any]] = field(default_factory=dict)
    eviction_stats: Dict[str, Any] = field(default_factory=dict)
    remap_stats: Dict[str, Any] = field(default_factory=dict)
    placement_stats: Dict[str, Any] = field(default_factory=dict)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get metrics summary."""
        return {
            "total_blocks": self.total_blocks,
            "total_bytes": self.total_bytes,
            "regions": self.region_stats,
            "eviction": self.eviction_stats,
            "remap": self.remap_stats,
            "placement": self.placement_stats,
        }


class LAPCoordinator:
    """
    Main coordinator for Locality-Aware Placement.
    
    This class provides a unified interface for all LAP operations:
    - Block registration and tracking
    - Access tracking for scoring
    - Placement decisions for new blocks
    - Eviction when space is needed
    - Background reorganization via remap
    
    Integration Points:
    - Called from vLLM's KV cache manager
    - Works with LMCache storage manager
    - Integrates with lookup results for RPU hits
    
    Usage:
        lap = LAPCoordinator(config)
        
        # Register new block
        lap.register_block(block_id, chunk_key, token_range, block_bytes)
        
        # Record access
        lap.record_access(block_id)
        
        # Handle RPU hit
        lap.on_rpu_hit(block_ids)
        
        # Get eviction candidates when space needed
        candidates = lap.get_eviction_candidates(num_blocks=10)
        
        # Background maintenance
        lap.tick()
    """
    
    def __init__(
        self,
        config: Optional[LAPConfig] = None,
    ):
        """
        Initialize the LAP coordinator.
        
        Args:
            config: LAP configuration (uses defaults if None)
        """
        self.config = config or LAPConfig()
        
        # Initialize region manager
        self.region_manager = RegionManager(
            configs=self.config.get_region_configs()
        )
        
        # Initialize placement components
        self.placement_scorer = PlacementScorer()
        self.placement_policy = PlacementPolicy(
            region_manager=self.region_manager,
            scorer=self.placement_scorer,
        )
        
        # Initialize eviction policy
        if self.config.enable_adaptive_eviction:
            self.eviction_policy = AdaptiveEvictionPolicy(
                region_manager=self.region_manager,
            )
        else:
            self.eviction_policy = EvictionPolicy(
                region_manager=self.region_manager,
            )
        
        # Initialize remap components
        self.remap_planner = RemapPlanner(
            region_manager=self.region_manager,
            placement_policy=self.placement_policy,
        )
        
        if self.config.enable_background_remap:
            self.remap_scheduler = BackgroundRemapScheduler(
                remap_planner=self.remap_planner,
                check_interval_seconds=self.config.remap_check_interval,
            )
        else:
            self.remap_scheduler = None
        
        # Metrics
        self._metrics = LAPMetrics()
    
    def register_block(
        self,
        block_id: int,
        chunk_key: int,
        token_range: Tuple[int, int],
        block_bytes: int = 0,
        is_system_prompt: bool = False,
        is_template_segment: bool = False,
    ) -> BlockMetadata:
        """
        Register a new block with LAP.
        
        Args:
            block_id: The block identifier
            chunk_key: The chunk key for content
            token_range: (start, end) token indices
            block_bytes: Size of the block
            is_system_prompt: Whether this is a system prompt segment
            is_template_segment: Whether this is a template segment
            
        Returns:
            BlockMetadata: The created metadata
        """
        # Decide initial region
        initial_region = self.placement_policy.decide_initial_region(
            token_position=token_range[0],
            is_system_prompt=is_system_prompt,
            is_template_segment=is_template_segment,
        )
        
        # Add to region manager
        metadata = self.region_manager.add_block(
            block_id=block_id,
            chunk_key=chunk_key,
            block_bytes=block_bytes,
            token_range=token_range,
            initial_region=initial_region,
        )
        
        logger.debug(
            f"Registered block {block_id} in {initial_region.value} "
            f"(tokens {token_range[0]}-{token_range[1]})"
        )
        
        return metadata
    
    def unregister_block(
        self,
        block_id: int,
    ) -> Optional[BlockMetadata]:
        """
        Unregister a block from LAP.
        
        Args:
            block_id: The block identifier
            
        Returns:
            Optional[BlockMetadata]: The removed metadata
        """
        return self.region_manager.remove_block(block_id)
    
    def record_access(
        self,
        block_id: int,
    ) -> None:
        """
        Record an access to a block.
        
        This updates access counts and timestamps for scoring.
        
        Args:
            block_id: The block identifier
        """
        self.region_manager.record_access(block_id)
        
        # Also record in adaptive eviction policy
        if isinstance(self.eviction_policy, AdaptiveEvictionPolicy):
            self.eviction_policy.record_hit()
    
    def on_rpu_hit(
        self,
        block_ids: List[int],
    ) -> List[Tuple[int, CacheRegion]]:
        """
        Handle RPU (Reusable Prompt Unit) hit.
        
        Blocks that hit in RPU should be promoted to Sink for
        better future reuse.
        
        Args:
            block_ids: List of block IDs that hit
            
        Returns:
            List of (block_id, new_region) for promoted blocks
        """
        # Record accesses
        for block_id in block_ids:
            self.record_access(block_id)
        
        # Apply promotion policy
        promoted = self.placement_policy.on_rpu_hit(block_ids)
        
        if promoted:
            logger.info(
                f"RPU hit: promoted {len(promoted)} blocks to Sink"
            )
        
        return promoted
    
    def get_eviction_candidates(
        self,
        num_blocks: int = 1,
        num_bytes: int = 0,
        exclude_blocks: Optional[List[int]] = None,
    ) -> List[EvictionCandidate]:
        """
        Get candidates for eviction.
        
        Args:
            num_blocks: Number of blocks to evict
            num_bytes: Bytes to free (alternative to num_blocks)
            exclude_blocks: Blocks to exclude from eviction
            
        Returns:
            List[EvictionCandidate]: Sorted eviction candidates
        """
        return self.eviction_policy.find_eviction_candidates(
            num_blocks_needed=num_blocks,
            bytes_needed=num_bytes,
            exclude_blocks=exclude_blocks,
        )
    
    def evict_blocks(
        self,
        candidates: List[EvictionCandidate],
    ) -> EvictionResult:
        """
        Evict specified blocks.
        
        Args:
            candidates: Blocks to evict
            
        Returns:
            EvictionResult: Result of eviction
        """
        return self.eviction_policy.evict_blocks(candidates)
    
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
        return self.eviction_policy.evict_for_space(
            num_blocks=num_blocks,
            num_bytes=num_bytes,
        )
    
    def get_region_for_block(
        self,
        block_id: int,
    ) -> Optional[CacheRegion]:
        """
        Get the region for a block.
        
        Args:
            block_id: The block identifier
            
        Returns:
            Optional[CacheRegion]: The region, or None if not found
        """
        return self.region_manager.get_region(block_id)
    
    def get_block_metadata(
        self,
        block_id: int,
    ) -> Optional[BlockMetadata]:
        """
        Get metadata for a block.
        
        Args:
            block_id: The block identifier
            
        Returns:
            Optional[BlockMetadata]: The metadata
        """
        return self.region_manager.get_metadata(block_id)
    
    def tick(
        self,
        current_load: float = 0.0,
    ) -> Optional[RemapResult]:
        """
        Periodic tick for background operations.
        
        Should be called periodically to trigger:
        - Promotion/demotion checks
        - Background remap
        - Metrics aggregation
        
        Args:
            current_load: Current system load (0-1)
            
        Returns:
            Optional[RemapResult]: Remap result if remap ran
        """
        # Check promotion/demotion
        promo_demo = self.region_manager.check_promotion_demotion()
        if promo_demo["promoted"] or promo_demo["demoted"]:
            logger.debug(
                f"Promotion/demotion: {len(promo_demo['promoted'])} up, "
                f"{len(promo_demo['demoted'])} down"
            )
        
        # Run background remap if enabled
        remap_result = None
        if self.remap_scheduler is not None:
            remap_result = self.remap_scheduler.tick()
        
        return remap_result
    
    def get_metrics(self) -> LAPMetrics:
        """
        Get aggregated LAP metrics.
        
        Returns:
            LAPMetrics: Current metrics
        """
        # Aggregate from components
        region_stats = self.region_manager.get_all_stats()
        eviction_stats = self.eviction_policy.get_eviction_stats()
        remap_stats = self.remap_planner.get_remap_stats()
        
        total_blocks = sum(
            stats.get("num_blocks", 0)
            for stats in region_stats.values()
        )
        total_bytes = sum(
            stats.get("num_bytes", 0)
            for stats in region_stats.values()
        )
        
        self._metrics.total_blocks = total_blocks
        self._metrics.total_bytes = total_bytes
        self._metrics.region_stats = region_stats
        self._metrics.eviction_stats = eviction_stats
        self._metrics.remap_stats = remap_stats
        
        return self._metrics
    
    def get_region_occupancy(self) -> Dict[CacheRegion, float]:
        """
        Get region occupancy ratios.
        
        Returns:
            Dict mapping region to occupancy ratio (0-1)
        """
        region_configs = self.config.get_region_configs()
        occupancy = {}
        
        for region in CacheRegion:
            stats = self.region_manager.get_region_stats(region)
            config = region_configs[region]
            
            if config.max_blocks > 0:
                occupancy[region] = stats.num_blocks / config.max_blocks
            else:
                occupancy[region] = 0.0
        
        return occupancy
    
    def get_eviction_rate_by_region(self) -> Dict[CacheRegion, float]:
        """
        Get eviction rate per region.
        
        Returns:
            Dict mapping region to eviction rate
        """
        rates = {}
        for region in CacheRegion:
            stats = self.region_manager.get_region_stats(region)
            if stats.total_accesses > 0:
                rates[region] = stats.total_evictions / stats.total_accesses
            else:
                rates[region] = 0.0
        return rates
    
    def start_background_tasks(self) -> None:
        """Start background tasks (remap scheduler)."""
        if self.remap_scheduler is not None:
            self.remap_scheduler.start()
    
    def stop_background_tasks(self) -> None:
        """Stop background tasks."""
        if self.remap_scheduler is not None:
            self.remap_scheduler.stop()
    
    def pin_block(
        self,
        block_id: int,
    ) -> bool:
        """
        Pin a block to prevent eviction.
        
        Args:
            block_id: The block identifier
            
        Returns:
            bool: True if successful
        """
        metadata = self.region_manager.get_metadata(block_id)
        if metadata is None:
            return False
        metadata.is_pinned = True
        return True
    
    def unpin_block(
        self,
        block_id: int,
    ) -> bool:
        """
        Unpin a block to allow eviction.
        
        Args:
            block_id: The block identifier
            
        Returns:
            bool: True if successful
        """
        metadata = self.region_manager.get_metadata(block_id)
        if metadata is None:
            return False
        metadata.is_pinned = False
        return True
