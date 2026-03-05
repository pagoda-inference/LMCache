# SPDX-License-Identifier: Apache-2.0
"""
Two-Level Keying Module for Chunk-Keyed KV Reuse.

This module implements the two-level keying strategy:
- Content Key: K_content(i) = Hash(H(i-1), tokens_i, extra_i)
- Execution Key: K_exec = Hash(model_sig, tokenizer_sig, template_sig, rope_sig, kv_dtype, kv_layout, tp, pp)
- Final Key: K_final(i) = Hash(K_content(i), K_exec)

See DEV_UNIFIED_PLAN.md Section 4 for details.
"""

from lmcache.v1.keying.execution_key import (
    ExecutionKey,
    ExecutionKeyBuilder,
    ExecutionSignatures,
)
from lmcache.v1.keying.two_level_key import (
    TwoLevelKeyBuilder,
    compute_final_key,
)

__all__ = [
    "ExecutionKey",
    "ExecutionKeyBuilder",
    "ExecutionSignatures",
    "TwoLevelKeyBuilder",
    "compute_final_key",
]
