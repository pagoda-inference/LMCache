# SPDX-License-Identifier: Apache-2.0
"""
Placement Policy for LAP (Locality-Aware Placement).

This module implements placement decisions for KV cache blocks:
1. Compute placement score based on reuse potential
2. Decide target region for new blocks
3. Consider RPU (Reusable Prompt Unit) hits for promotion

See DEV_UNIFIED_PLAN.md Section 6.2 for Placement details.
"""

# Standard
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
import math

# First Party
from lmcache.logging import init_logger
from lmcache.v1.lap.region_model import (
    BlockMetadata,
    CacheRegion,
    RegionConfig,
    RegionManager,
)

logger = init_logger(__name__)


class PlacementDecision(Enum):
    """Decision for block placement."""
    PLACE_SINK = "place_sink"
    PLACE_LOCAL = "place_local"
    PLACE_COLD = "place_cold"
    PROMOTE = "promote"  # Move to higher priority region
    DEMOTE = "demote"    # Move to lower priority region
    KEEP = "keep"        # Keep in current region
    EVICT = "evict"      # Evict from cache


@dataclass
class PlacementScore:
    """
    Score for placement decision.
    
    Combines multiple factors:
    - reuse_score: Predicted reuse probability
    - recency: Time since last access
    - token_position: Position in sequence (earlier = more reusable)
    - access_frequency: How often the block is accessed
    """
    reuse_score: float = 0.0
    recency_score: float = 0.0
    position_score: float = 0.0
    frequency_score: float = 0.0
    total_score: float = 0.0
    
    def compute_total(
        self,
        reuse_weight: float = 0.4,
        recency_weight: float = 0.2,
        position_weight: float = 0.2,
        frequency_weight: float = 0.2,
    ) -> float:
        """Compute the total weighted score."""
        self.total_score = (
            reuse_weight * self.reuse_score +
            recency_weight * self.recency_score +
            position_weight * self.position_score +
            frequency_weight * self.frequency_score
        )
        return self.total_score


class PlacementScorer:
    """
    Computes placement scores for KV cache blocks.
    
    The scorer uses multiple signals:
    1. Token position: Earlier tokens are more likely to be reused
    2. Access history: Frequently accessed blocks are more valuable
    3. Time since last access: Recent accesses indicate higher value
    4. RPU match: Blocks matching reusable patterns get higher scores
    """
    
    def __init__(
        self,
        reuse_weight: float = 0.4,
        recency_weight: float = 0.2,
        position_weight: float = 0.2,
        frequency_weight: float = 0.2,
        position_normalizer: int = 100000,  # Normalize positions to ~100K tokens
        recency_half_life: float = 300.0,   # 5 minutes half-life
    ):
        """
        Initialize the placement scorer.
        
        Args:
            reuse_weight: Weight for reuse score
            recency_weight: Weight for recency score
            position_weight: Weight for position score
            frequency_weight: Weight for frequency score
            position_normalizer: Token count for position normalization
            recency_half_life: Half-life for recency decay (seconds)
        """
        self.reuse_weight = reuse_weight
        self.recency_weight = recency_weight
        self.position_weight = position_weight
        self.frequency_weight = frequency_weight
        self.position_normalizer = position_normalizer
        self.recency_half_life = recency_half_life
    
    def compute_score(
        self,
        metadata: BlockMetadata,
        is_rpu_hit: bool = False,
    ) -> PlacementScore:
        """
        Compute placement score for a block.
        
        Args:
            metadata: Block metadata
            is_rpu_hit: Whether this block is from an RPU hit
            
        Returns:
            PlacementScore: The computed score
        """
        score = PlacementScore()
        
        # Position score: earlier = higher score
        if metadata.token_range[0] < self.position_normalizer:
            score.position_score = 1.0 - (
                metadata.token_range[0] / self.position_normalizer
            )
        else:
            score.position_score = 0.0
        
        # Recency score: exponential decay
        time_since_access = metadata.time_since_last_access()
        decay_factor = 0.693 / self.recency_half_life  # ln(2) / half_life
        score.recency_score = max(
            0.0, min(1.0, math.exp(-decay_factor * time_since_access))
        )
        
        # Frequency score: log-scaled
        score.frequency_score = min(1.0, math.log1p(metadata.access_count) / 5.0)
        
        # Reuse score: combine factors
        # RPU hits get a boost
        base_reuse = 0.5  # Base reuse probability
        if is_rpu_hit:
            base_reuse = 0.8  # Boost for RPU hits
        
        # Adjust based on block characteristics
        score.reuse_score = base_reuse * (
            0.5 + 0.3 * score.position_score + 0.2 * score.frequency_score
        )
        
        # Compute total
        score.compute_total(
            self.reuse_weight,
            self.recency_weight,
            self.position_weight,
            self.frequency_weight,
        )
        
        return score
    
    def compute_score_for_new_block(
        self,
        token_position: int,
        is_system_prompt: bool = False,
        is_template_segment: bool = False,
    ) -> PlacementScore:
        """
        Compute placement score for a new block (no history yet).
        
        Args:
            token_position: Starting token position
            is_system_prompt: Whether this is part of a system prompt
            is_template_segment: Whether this is a template segment
            
        Returns:
            PlacementScore: The computed score
        """
        score = PlacementScore()
        
        # Position score
        if token_position < self.position_normalizer:
            score.position_score = 1.0 - (
                token_position / self.position_normalizer
            )
        else:
            score.position_score = 0.0
        
        # New blocks have high recency
        score.recency_score = 1.0
        
        # New blocks have zero frequency
        score.frequency_score = 0.0
        
        # Reuse score
        if is_system_prompt:
            # System prompts are highly reusable
            score.reuse_score = 0.95
        elif is_template_segment:
            # Template segments are reusable
            score.reuse_score = 0.8
        elif token_position < 1000:
            # Early tokens are more reusable
            score.reuse_score = 0.6
        else:
            score.reuse_score = 0.3
        
        # Compute total
        score.compute_total(
            self.reuse_weight,
            self.recency_weight,
            self.position_weight,
            self.frequency_weight,
        )
        
        return score


class PlacementPolicy:
    """
    Policy for placing KV cache blocks into regions.
    
    The policy determines:
    1. Initial region for new blocks
    2. When to promote blocks to higher regions
    3. When to demote blocks to lower regions
    
    RPU Integration:
    - Blocks from RPU hits are prioritized for Sink region
    - Template/system prompt blocks default to Sink
    """
    
    def __init__(
        self,
        region_manager: RegionManager,
        scorer: Optional[PlacementScorer] = None,
        sink_threshold: float = 0.7,
        local_threshold: float = 0.4,
        enable_auto_promotion: bool = True,
    ):
        """
        Initialize the placement policy.
        
        Args:
            region_manager: The region manager
            scorer: Placement scorer (uses default if None)
            sink_threshold: Score threshold for Sink region
            local_threshold: Score threshold for Local region
            enable_auto_promotion: Whether to auto-promote on RPU hits
        """
        self.region_manager = region_manager
        self.scorer = scorer or PlacementScorer()
        self.sink_threshold = sink_threshold
        self.local_threshold = local_threshold
        self.enable_auto_promotion = enable_auto_promotion
    
    def decide_placement(
        self,
        metadata: BlockMetadata,
        is_rpu_hit: bool = False,
    ) -> Tuple[PlacementDecision, CacheRegion]:
        """
        Decide placement for an existing block.
        
        Args:
            metadata: Block metadata
            is_rpu_hit: Whether this is from an RPU hit
            
        Returns:
            Tuple[PlacementDecision, CacheRegion]: Decision and target region
        """
        score = self.scorer.compute_score(metadata, is_rpu_hit)
        current_region = metadata.region
        
        # Determine target region based on score
        if score.total_score >= self.sink_threshold:
            target_region = CacheRegion.SINK
        elif score.total_score >= self.local_threshold:
            target_region = CacheRegion.LOCAL
        else:
            target_region = CacheRegion.COLD
        
        # Determine decision
        if target_region == current_region:
            decision = PlacementDecision.KEEP
        elif target_region.eviction_priority() < current_region.eviction_priority():
            decision = PlacementDecision.PROMOTE
        else:
            decision = PlacementDecision.DEMOTE
        
        return decision, target_region
    
    def decide_initial_region(
        self,
        token_position: int,
        is_system_prompt: bool = False,
        is_template_segment: bool = False,
    ) -> CacheRegion:
        """
        Decide initial region for a new block.
        
        Args:
            token_position: Starting token position
            is_system_prompt: Whether this is a system prompt segment
            is_template_segment: Whether this is a template segment
            
        Returns:
            CacheRegion: The initial region assignment
        """
        # System prompts and template segments go directly to Sink
        if is_system_prompt or is_template_segment:
            return CacheRegion.SINK
        
        # Compute score for new block
        score = self.scorer.compute_score_for_new_block(
            token_position, is_system_prompt, is_template_segment
        )
        
        # Decide based on score
        if score.total_score >= self.sink_threshold:
            return CacheRegion.SINK
        elif score.total_score >= self.local_threshold:
            return CacheRegion.LOCAL
        else:
            return CacheRegion.COLD
    
    def on_rpu_hit(
        self,
        block_ids: List[int],
    ) -> List[Tuple[int, CacheRegion]]:
        """
        Handle RPU hit - potentially promote blocks.
        
        When a request hits an RPU, the associated blocks should
        be promoted to Sink for future reuse.
        
        Args:
            block_ids: List of block IDs that hit
            
        Returns:
            List of (block_id, new_region) for promoted blocks
        """
        if not self.enable_auto_promotion:
            return []
        
        promoted = []
        for block_id in block_ids:
            metadata = self.region_manager.get_metadata(block_id)
            if metadata is None:
                continue
            
            decision, target_region = self.decide_placement(
                metadata, is_rpu_hit=True
            )
            
            if decision == PlacementDecision.PROMOTE:
                if self.region_manager.move_block(block_id, target_region):
                    promoted.append((block_id, target_region))
                    logger.debug(
                        f"Promoted block {block_id} to {target_region.value} "
                        f"due to RPU hit"
                    )
        
        return promoted
    
    def get_placement_recommendations(
        self,
        block_ids: Optional[List[int]] = None,
    ) -> Dict[int, Tuple[PlacementDecision, CacheRegion, float]]:
        """
        Get placement recommendations for blocks.
        
        Args:
            block_ids: Specific blocks to check (all if None)
            
        Returns:
            Dict mapping block_id to (decision, target_region, score)
        """
        if block_ids is None:
            # Get all blocks
            all_metadata = []
            for region in CacheRegion:
                all_metadata.extend(
                    self.region_manager.get_blocks_in_region(region)
                )
            block_ids = [m.block_id for m in all_metadata]
        
        recommendations = {}
        for block_id in block_ids:
            metadata = self.region_manager.get_metadata(block_id)
            if metadata is None:
                continue
            
            decision, target_region = self.decide_placement(metadata)
            score = self.scorer.compute_score(metadata)
            
            recommendations[block_id] = (
                decision, target_region, score.total_score
            )
        
        return recommendations


# Import numpy conditionally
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
