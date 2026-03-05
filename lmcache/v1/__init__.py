# SPDX-License-Identifier: Apache-2.0
"""
LMCache V1 - Unified KV Cache Management.

This module provides a unified approach to KV cache management
for LLM inference, integrating:

1. **Keying** (keying/): Two-level chunk keys with rolling hash chains
   - TwoLevelKeyBuilder: Computes (FmtKey, ChunkKey) pairs
   - ExecutionKey: Request-local key context with hash chains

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
    TwoLevelKeyBuilder,
    FmtKey,
    ChunkKey,
    KeyBuilderConfig,
    ExecutionKey,
    ExecutionKeyContext,
    HashChainState,
)

# Lookup components
from lmcache.v1.lookup import (
    PrefixMatcher,
    MatchResult,
    TieredLookupStrategy,
    CacheTier,
    LookupCoordinator,
    LookupResult,
)

# Recompute components
from lmcache.v1.recompute import (
    SuffixRecomputePlanner,
    RecomputePlan,
    RecomputeResult,
)

# LAP components
from lmcache.v1.lap import (
    CacheRegion,
    RegionConfig,
    RegionStats,
    PlacementPolicy,
    PlacementDecision,
    PlacementScorer,
    EvictionPolicy,
    EvictionCandidate,
    EvictionCost,
    RemapPlanner,
    RemapBudget,
    RemapResult,
    LAPCoordinator,
)

__all__ = [
    # Version
    "__version__",
    # Keying
    "TwoLevelKeyBuilder",
    "FmtKey",
    "ChunkKey",
    "KeyBuilderConfig",
    "ExecutionKey",
    "ExecutionKeyContext",
    "HashChainState",
    # Lookup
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
