# SPDX-License-Identifier: Apache-2.0
"""
LAP (Locality-Aware Placement) Module for KV Cache Optimization.

This module implements locality-aware placement for KV cache:
1. Region Model: Sink, Local, Cold regions
2. Placement: Decide region for each KV block
3. Eviction: Cost-based eviction with region priority
4. Budgeted Remap: Periodic reorganization under budget constraints

See DEV_UNIFIED_PLAN.md Section 6 for LAP Policy details.
"""

from lmcache.v1.lap.region_model import (
    CacheRegion,
    RegionConfig,
    RegionStats,
)
from lmcache.v1.lap.placement import (
    PlacementPolicy,
    PlacementDecision,
    PlacementScorer,
)
from lmcache.v1.lap.eviction import (
    EvictionPolicy,
    EvictionCandidate,
    EvictionCost,
)
from lmcache.v1.lap.remap import (
    RemapPlanner,
    RemapBudget,
    RemapResult,
)
from lmcache.v1.lap.lap_coordinator import LAPCoordinator

__all__ = [
    # Region Model
    "CacheRegion",
    "RegionConfig",
    "RegionStats",
    # Placement
    "PlacementPolicy",
    "PlacementDecision",
    "PlacementScorer",
    # Eviction
    "EvictionPolicy",
    "EvictionCandidate",
    "EvictionCost",
    # Remap
    "RemapPlanner",
    "RemapBudget",
    "RemapResult",
    # Coordinator
    "LAPCoordinator",
]
