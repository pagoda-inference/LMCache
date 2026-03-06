# SPDX-License-Identifier: Apache-2.0
"""
Lookup Module for Chunk-Keyed KV Reuse.

This module implements the tiered lookup strategy for KV cache prefix hits:
- Hot tier: In-memory hot cache (fastest)
- Local tier: Local storage (SSD/NVMe)
- Remote tier: Remote storage (distributed cache)

See DEV_UNIFIED_PLAN.md Section 5.1 for the Fast Path details.
"""

from lmcache.v1.lookup.prefix_matcher import (
    CacheTier,
    ChunkKeyChain,
    PrefixMatcher,
    MatchResult,
    TieredLookupStrategy,
)
from lmcache.v1.lookup.lookup_coordinator import (
    LookupCoordinator,
    LookupResult,
)

__all__ = [
    "PrefixMatcher",
    "MatchResult",
    "TieredLookupStrategy",
    "CacheTier",
    "ChunkKeyChain",
    "LookupCoordinator",
    "LookupResult",
]
