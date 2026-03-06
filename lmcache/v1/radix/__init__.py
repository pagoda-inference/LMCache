# SPDX-License-Identifier: Apache-2.0
"""
Radix Attention Integration for LMCache v1.

This module provides radix tree-based prefix indexing for efficient
batch-internal KV sharing, similar to SGLang's Radix Attention.

Key features:
1. Radix tree index for O(k) prefix lookup (k = token length)
2. Automatic prefix merging for storage efficiency
3. Reference counting for precise KV block lifecycle management

See DEV_UNIFIED_PLAN.md Section 6 for integration details.
"""

from lmcache.v1.radix.radix_tree import (
    RadixTree,
    RadixNode,
    PrefixMatch,
)
from lmcache.v1.radix.prefix_index import (
    RadixPrefixIndex,
    IndexConfig,
    IndexStats,
)
from lmcache.v1.radix.ref_count import (
    RefCountManager,
    BlockRef,
    RefCountPolicy,
)
from lmcache.v1.radix.prefix_merger import (
    PrefixMerger,
    MergeConfig,
    MergeResult,
)

__all__ = [
    # Radix Tree
    "RadixTree",
    "RadixNode",
    "PrefixMatch",
    # Prefix Index
    "RadixPrefixIndex",
    "IndexConfig",
    "IndexStats",
    # Reference Counting
    "RefCountManager",
    "BlockRef",
    "RefCountPolicy",
    # Prefix Merging
    "PrefixMerger",
    "MergeConfig",
    "MergeResult",
]
