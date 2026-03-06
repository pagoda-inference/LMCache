# SPDX-License-Identifier: Apache-2.0
"""
Recompute Module for Partial Prefix Fast Recompute.

This module implements suffix minimal recomputation when partial
prefix cache hits are detected:
1. Identifies the recomputation range from hit_length
2. Optimizes the recomputation schedule
3. Coordinates backfill of KV cache

See DEV_UNIFIED_PLAN.md Section 5.1 for the Fast Path details.
"""

from lmcache.v1.recompute.suffix_recompute import (
    RecomputePlan,
    RecomputeResult,
    RecomputeStrategy,
    SuffixRecomputePlanner,
)

__all__ = [
    "SuffixRecomputePlanner",
    "RecomputePlan",
    "RecomputeResult",
    "RecomputeStrategy",
]
