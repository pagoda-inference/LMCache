# SPDX-License-Identifier: Apache-2.0
"""
LMCache V1 - Unified KV Cache Management.

This module provides a unified approach to KV cache management
for LLM inference, integrating:

1. **Keying** (keying/): Two-level chunk keys with rolling hash chains
   - TwoLevelKeyBuilder: Combines content hash with execution hash
   - ExecutionKey: Immutable execution-environment signature

2. **Lookup** (lookup/): Tiered prefix matching and KV loading
   - PrefixMatcher: Find longest prefix cache hits
   - LookupCoordinator: Coordinate lookup with vLLM

3. **Recompute** (recompute/): Minimal suffix recomputation
   - SuffixRecomputePlanner: Plan partial prefix recomputation

4. **LAP** (lap/): Locality-Aware Placement
   - LAPCoordinator: Region-based cache management
   - Region model: Sink, Local, Cold regions
   - Placement, eviction, and remap policies

Integration with vLLM:
- Use LookupCoordinator for find_longest_cache_hit
- Use SuffixRecomputePlanner for partial prefill
- Use LAPCoordinator for cache management

See DEV_UNIFIED_PLAN.md for full architecture.
"""

# Version
__version__ = "1.0.0"

# Keying components
from lmcache.v1.keying import (
    ExecutionKey,
    ExecutionKeyBuilder,
    ExecutionSignatures,
    TwoLevelKeyBuilder,
    compute_final_key,
)

# Lookup components
from lmcache.v1.lookup import (
    CacheTier,
    ChunkKeyChain,
    LookupCoordinator,
    LookupResult,
    MatchResult,
    PrefixMatcher,
    TieredLookupStrategy,
)

# Recompute components
from lmcache.v1.recompute import (
    RecomputePlan,
    RecomputeResult,
    RecomputeStrategy,
    SuffixRecomputePlanner,
)

# LAP components
from lmcache.v1.lap import (
    EvictionCandidate,
    EvictionCost,
    EvictionPolicy,
    LAPCoordinator,
    PlacementDecision,
    PlacementPolicy,
    PlacementScorer,
    RegionConfig,
    RegionStats,
    CacheRegion,
    RemapBudget,
    RemapPlanner,
    RemapResult,
)

__all__ = [
    # Version
    "__version__",
    # Keying
    "ExecutionKey",
    "ExecutionKeyBuilder",
    "ExecutionSignatures",
    "TwoLevelKeyBuilder",
    "compute_final_key",
    # Lookup
    "ChunkKeyChain",
    "PrefixMatcher",
    "MatchResult",
    "TieredLookupStrategy",
    "CacheTier",
    "LookupCoordinator",
    "LookupResult",
    # Recompute
    "SuffixRecomputePlanner",
    "RecomputePlan",
    "RecomputeResult",
    "RecomputeStrategy",
    # LAP
    "CacheRegion",
    "RegionConfig",
    "RegionStats",
    "PlacementPolicy",
    "PlacementDecision",
    "PlacementScorer",
    "EvictionPolicy",
    "EvictionCandidate",
    "EvictionCost",
    "RemapPlanner",
    "RemapBudget",
    "RemapResult",
    "LAPCoordinator",
]
