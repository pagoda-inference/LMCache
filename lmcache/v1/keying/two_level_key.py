# SPDX-License-Identifier: Apache-2.0
"""
Two-Level Key Implementation for Chunk-Keyed KV Reuse.

This module implements the combination of Content Key and Execution Key:

    K_content(i) = Hash(H(i-1), tokens_i, extra_i)  -- Already in token_database
    K_exec = Hash(model_sig, tokenizer_sig, ...)    -- In execution_key.py
    K_final(i) = Hash(K_content(i), K_exec)         -- This module

The final key ensures that KV blocks are only reused when both:
1. The token content matches (prefix hash chain)
2. The execution environment is compatible (model, tokenizer, RoPE, etc.)

See DEV_UNIFIED_PLAN.md Section 4 for the full specification.
"""

# Standard
from typing import Optional, Tuple, Union
import hashlib

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.v1.keying.execution_key import ExecutionKey, ExecutionKeyBuilder

logger = init_logger(__name__)


def compute_final_key(
    content_hash: int,
    execution_key: Optional[ExecutionKey],
) -> int:
    """
    Compute the final cache key from content hash and execution key.
    
    This implements: K_final = Hash(K_content, K_exec)
    
    Args:
        content_hash: The content hash from prefix token hashing (K_content)
        execution_key: The execution environment key (K_exec), can be None for backward compat
        
    Returns:
        int: The final combined hash for cache key
    """
    if execution_key is None:
        # Backward compatibility: if no execution key, return content hash as-is
        return content_hash
    
    # Combine content hash and execution hash
    # Use SHA256 for combining, then take first 64 bits as int
    combined = f"{content_hash:016x}:{execution_key.to_hex()}"
    hash_bytes = hashlib.sha256(combined.encode()).digest()
    final_hash = int.from_bytes(hash_bytes[:8], byteorder='big')
    
    logger.debug(
        f"compute_final_key: content={content_hash:016x}, "
        f"exec={execution_key.to_hex()}, final={final_hash:016x}"
    )
    
    return final_hash


class TwoLevelKeyBuilder:
    """
    Builder for two-level keys that manages both content and execution keys.
    
    This class coordinates:
    1. Building the execution key (once per engine initialization)
    2. Combining content hashes with execution key (per chunk)
    
    Usage:
        # At engine initialization:
        key_builder = TwoLevelKeyBuilder()
        key_builder.set_execution_from_metadata(metadata, model_config)
        
        # During token processing (for each chunk):
        final_hash = key_builder.build_final_key(content_hash)
    """
    
    def __init__(self):
        self._execution_key: Optional[ExecutionKey] = None
        self._enabled: bool = True
    
    def set_execution_key(
        self,
        execution_key: ExecutionKey,
    ) -> "TwoLevelKeyBuilder":
        """
        Set the execution key directly.
        
        Args:
            execution_key: The pre-built execution key
        """
        self._execution_key = execution_key
        return self
    
    def set_execution_from_metadata(
        self,
        model_name: str,
        kv_dtype: torch.dtype,
        tp_size: int = 1,
        pp_size: int = 1,
        kv_layout: str = "auto",
        model_revision: Optional[str] = None,
        tokenizer_name: Optional[str] = None,
        vocab_size: Optional[int] = None,
        rope_theta: Optional[float] = None,
        rope_scaling: Optional[dict] = None,
        max_position: Optional[int] = None,
        template_name: Optional[str] = None,
    ) -> "TwoLevelKeyBuilder":
        """
        Build and set execution key from model metadata.
        
        This is typically called once during engine initialization.
        
        Args:
            model_name: Model name/ID
            kv_dtype: KV cache data type
            tp_size: Tensor parallelism size
            pp_size: Pipeline parallelism size
            kv_layout: KV cache layout
            model_revision: Model revision/commit hash
            tokenizer_name: Tokenizer name/ID
            vocab_size: Vocabulary size
            rope_theta: RoPE theta parameter
            rope_scaling: RoPE scaling configuration
            max_position: Maximum position embeddings
            template_name: Prompt template name
        """
        builder = ExecutionKeyBuilder()
        
        builder.set_model_signature(model_name, model_revision)
        builder.set_tokenizer_signature(tokenizer_name, vocab_size=vocab_size)
        builder.set_template_signature(template_name=template_name)
        builder.set_rope_config(rope_theta, rope_scaling, max_position)
        builder.set_kv_config(kv_dtype, kv_layout)
        builder.set_topology(tp_size, pp_size)
        
        self._execution_key = builder.build()
        
        logger.info(
            f"TwoLevelKeyBuilder: Built execution key for model={model_name}, "
            f"tp={tp_size}, dtype={kv_dtype}, exec_key={self._execution_key}"
        )
        
        return self
    
    def get_execution_key(self) -> Optional[ExecutionKey]:
        """Get the current execution key."""
        return self._execution_key
    
    def build_final_key(self, content_hash: int) -> int:
        """
        Build the final cache key from a content hash.
        
        This is called for each chunk during token processing.
        
        Args:
            content_hash: The content hash from token prefix hashing
            
        Returns:
            int: The final combined hash for the cache key
        """
        if not self._enabled or self._execution_key is None:
            return content_hash
        
        return compute_final_key(content_hash, self._execution_key)
    
    def enable(self, enabled: bool = True) -> "TwoLevelKeyBuilder":
        """
        Enable or disable two-level keying.
        
        When disabled, build_final_key returns the content hash unchanged.
        This is useful for backward compatibility or testing.
        
        Args:
            enabled: Whether to enable two-level keying
        """
        self._enabled = enabled
        return self
    
    def is_enabled(self) -> bool:
        """Check if two-level keying is enabled."""
        return self._enabled and self._execution_key is not None


def integrate_with_token_database(
    token_db,
    key_builder: TwoLevelKeyBuilder,
) -> None:
    """
    Integrate two-level keying with a TokenDatabase instance.
    
    This function modifies the TokenDatabase to use two-level keys
    by wrapping its _make_key_by_hash method.
    
    Args:
        token_db: The TokenDatabase instance to modify
        key_builder: The TwoLevelKeyBuilder to use
    """
    original_make_key = token_db._make_key_by_hash
    
    def _make_key_with_exec_key(chunk_hash: int, request_configs=None):
        # Apply two-level keying to the chunk hash
        final_hash = key_builder.build_final_key(chunk_hash)
        return original_make_key(final_hash, request_configs)
    
    token_db._make_key_by_hash = _make_key_with_exec_key
    
    logger.info("Integrated TwoLevelKeyBuilder with TokenDatabase")
