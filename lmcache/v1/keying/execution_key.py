# SPDX-License-Identifier: Apache-2.0
"""
Execution Key Implementation for Two-Level Keying.

Execution Key captures the execution environment signature that affects KV cache compatibility:
- Model signature (architecture, weights)
- Tokenizer signature
- Template/schema signature
- RoPE/position encoding signature
- KV dtype and layout
- Topology (TP, PP)

When any of these change, the execution key changes, invalidating cached KV blocks.
"""

# Standard
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import hashlib
import json

# Third Party
import torch

# First Party
from lmcache.logging import init_logger

logger = init_logger(__name__)


@dataclass
class ExecutionSignatures:
    """
    Container for all execution signatures that affect KV cache compatibility.
    
    These signatures are computed once at engine initialization and remain
    constant throughout the engine's lifetime (unless model weights change).
    """
    
    # Model signature: hash of model architecture and weights
    model_signature: Optional[str] = None
    
    # Tokenizer signature: hash of tokenizer config/vocab
    tokenizer_signature: Optional[str] = None
    
    # Template/schema signature: hash of prompt template
    template_signature: Optional[str] = None
    
    # RoPE signature: hash of RoPE config (theta, scaling, etc.)
    rope_signature: Optional[str] = None
    
    # KV dtype (as string for serialization)
    kv_dtype: str = "auto"
    
    # KV layout (e.g., "HND", "NHD", "MLA")
    kv_layout: str = "auto"
    
    # Tensor parallelism size
    tp_size: int = 1
    
    # Pipeline parallelism size
    pp_size: int = 1
    
    # Additional custom signatures (for extensibility)
    extra_signatures: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "model_signature": self.model_signature,
            "tokenizer_signature": self.tokenizer_signature,
            "template_signature": self.template_signature,
            "rope_signature": self.rope_signature,
            "kv_dtype": self.kv_dtype,
            "kv_layout": self.kv_layout,
            "tp_size": self.tp_size,
            "pp_size": self.pp_size,
            "extra_signatures": self.extra_signatures,
        }
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExecutionSignatures":
        """Create from dictionary."""
        return cls(
            model_signature=d.get("model_signature"),
            tokenizer_signature=d.get("tokenizer_signature"),
            template_signature=d.get("template_signature"),
            rope_signature=d.get("rope_signature"),
            kv_dtype=d.get("kv_dtype", "auto"),
            kv_layout=d.get("kv_layout", "auto"),
            tp_size=d.get("tp_size", 1),
            pp_size=d.get("pp_size", 1),
            extra_signatures=d.get("extra_signatures", {}),
        )


@dataclass(frozen=True)
class ExecutionKey:
    """
    Immutable execution key that uniquely identifies the execution environment.
    
    This key is combined with content key to form the final cache key.
    The frozen=True ensures hash consistency.
    """
    
    # The computed hash of all execution signatures
    key_hash: int
    
    # Human-readable string representation (for debugging)
    key_str: str
    
    def __int__(self) -> int:
        return self.key_hash
    
    def __str__(self) -> str:
        return self.key_str
    
    def __repr__(self) -> str:
        return f"ExecutionKey({self.key_str})"
    
    def to_hex(self) -> str:
        """Return hex representation of the hash."""
        return f"{self.key_hash:016x}"


class ExecutionKeyBuilder:
    """
    Builder for constructing ExecutionKey from execution signatures.
    
    Usage:
        builder = ExecutionKeyBuilder()
        builder.set_model_signature(model)
        builder.set_tokenizer_signature(tokenizer)
        builder.set_rope_config(rope_theta, rope_scaling)
        builder.set_kv_config(dtype, layout)
        builder.set_topology(tp_size, pp_size)
        exec_key = builder.build()
    """
    
    def __init__(self):
        self._signatures = ExecutionSignatures()
    
    def set_model_signature(
        self,
        model_name: Optional[str] = None,
        model_revision: Optional[str] = None,
        weight_hash: Optional[str] = None,
    ) -> "ExecutionKeyBuilder":
        """
        Set model signature from model configuration.
        
        Args:
            model_name: Model name/ID
            model_revision: Model revision/commit hash
            weight_hash: Hash of model weights (optional, expensive to compute)
        """
        parts = []
        if model_name:
            parts.append(f"model:{model_name}")
        if model_revision:
            parts.append(f"rev:{model_revision}")
        if weight_hash:
            parts.append(f"weights:{weight_hash}")
        
        if parts:
            self._signatures.model_signature = self._hash_string(":".join(parts))
        return self
    
    def set_tokenizer_signature(
        self,
        tokenizer_name: Optional[str] = None,
        tokenizer_hash: Optional[str] = None,
        vocab_size: Optional[int] = None,
    ) -> "ExecutionKeyBuilder":
        """
        Set tokenizer signature.
        
        Args:
            tokenizer_name: Tokenizer name/ID
            tokenizer_hash: Hash of tokenizer vocab/config
            vocab_size: Vocabulary size (partial identifier)
        """
        parts = []
        if tokenizer_name:
            parts.append(f"tok:{tokenizer_name}")
        if tokenizer_hash:
            parts.append(f"hash:{tokenizer_hash}")
        if vocab_size is not None:
            parts.append(f"vocab:{vocab_size}")
        
        if parts:
            self._signatures.tokenizer_signature = self._hash_string(":".join(parts))
        return self
    
    def set_template_signature(
        self,
        template_name: Optional[str] = None,
        template_str: Optional[str] = None,
    ) -> "ExecutionKeyBuilder":
        """
        Set prompt template signature.
        
        Args:
            template_name: Template name (e.g., "chatml", "llama3")
            template_str: Full template string (will be hashed)
        """
        if template_str:
            self._signatures.template_signature = self._hash_string(
                f"template:{template_str}"
            )
        elif template_name:
            self._signatures.template_signature = self._hash_string(
                f"template_name:{template_name}"
            )
        return self
    
    def set_rope_config(
        self,
        rope_theta: Optional[float] = None,
        rope_scaling: Optional[Dict[str, Any]] = None,
        max_position: Optional[int] = None,
    ) -> "ExecutionKeyBuilder":
        """
        Set RoPE/position encoding signature.
        
        Args:
            rope_theta: RoPE theta parameter
            rope_scaling: RoPE scaling configuration
            max_position: Maximum position embeddings
        """
        parts = []
        if rope_theta is not None:
            parts.append(f"theta:{rope_theta}")
        if rope_scaling:
            # Sort keys for consistent hashing
            scaling_str = json.dumps(rope_scaling, sort_keys=True)
            parts.append(f"scaling:{scaling_str}")
        if max_position is not None:
            parts.append(f"max_pos:{max_position}")
        
        if parts:
            self._signatures.rope_signature = self._hash_string(":".join(parts))
        return self
    
    def set_kv_config(
        self,
        dtype: torch.dtype,
        layout: str = "auto",
    ) -> "ExecutionKeyBuilder":
        """
        Set KV cache dtype and layout.
        
        Args:
            dtype: KV cache data type
            layout: KV layout ("HND", "NHD", "MLA", etc.)
        """
        from lmcache.utils import TORCH_DTYPE_TO_STR_DTYPE
        
        self._signatures.kv_dtype = TORCH_DTYPE_TO_STR_DTYPE.get(dtype, str(dtype))
        self._signatures.kv_layout = layout
        return self
    
    def set_topology(
        self,
        tp_size: int = 1,
        pp_size: int = 1,
    ) -> "ExecutionKeyBuilder":
        """
        Set distributed topology.
        
        Args:
            tp_size: Tensor parallelism size
            pp_size: Pipeline parallelism size
        """
        self._signatures.tp_size = tp_size
        self._signatures.pp_size = pp_size
        return self
    
    def add_extra_signature(
        self,
        name: str,
        value: str,
    ) -> "ExecutionKeyBuilder":
        """
        Add a custom signature for extensibility.
        
        Args:
            name: Signature name
            value: Signature value (should be a string)
        """
        self._signatures.extra_signatures[name] = value
        return self
    
    def build(self) -> ExecutionKey:
        """
        Build the final ExecutionKey from all configured signatures.
        
        Returns:
            ExecutionKey: The immutable execution key
        """
        # Create canonical representation for hashing
        canonical = self._create_canonical_string()
        
        # Compute hash (hex -> int for stable numeric key semantics)
        key_hash_hex = self._hash_string(canonical)
        key_hash = int(key_hash_hex, 16)
        
        # Create short readable string for debugging
        key_str = self._create_key_str()
        
        logger.debug(f"Built ExecutionKey: {key_str} (hash={key_hash:016x})")
        
        return ExecutionKey(key_hash=key_hash, key_str=key_str)
    
    def get_signatures(self) -> ExecutionSignatures:
        """Get the current signatures (for inspection)."""
        return self._signatures
    
    def _hash_string(self, s: str) -> str:
        """Hash a string using SHA256, return first 16 hex chars."""
        return hashlib.sha256(s.encode()).hexdigest()[:16]
    
    def _create_canonical_string(self) -> str:
        """
        Create canonical string representation for consistent hashing.
        
        The order of fields is fixed to ensure same inputs produce same hash.
        """
        parts = [
            f"model={self._signatures.model_signature or 'none'}",
            f"tokenizer={self._signatures.tokenizer_signature or 'none'}",
            f"template={self._signatures.template_signature or 'none'}",
            f"rope={self._signatures.rope_signature or 'none'}",
            f"dtype={self._signatures.kv_dtype}",
            f"layout={self._signatures.kv_layout}",
            f"tp={self._signatures.tp_size}",
            f"pp={self._signatures.pp_size}",
        ]
        
        # Add extra signatures in sorted order for consistency
        if self._signatures.extra_signatures:
            for name in sorted(self._signatures.extra_signatures.keys()):
                parts.append(f"{name}={self._signatures.extra_signatures[name]}")
        
        return "|".join(parts)
    
    def _create_key_str(self) -> str:
        """Create short readable string for debugging."""
        # Use first 8 chars of each signature
        sigs = []
        if self._signatures.model_signature:
            sigs.append(f"m:{self._signatures.model_signature[:8]}")
        if self._signatures.tokenizer_signature:
            sigs.append(f"t:{self._signatures.tokenizer_signature[:8]}")
        if self._signatures.rope_signature:
            sigs.append(f"r:{self._signatures.rope_signature[:8]}")
        sigs.append(f"dtype={self._signatures.kv_dtype}")
        sigs.append(f"tp={self._signatures.tp_size}")
        
        return ",".join(sigs)


def compute_model_signature(
    model_name: str,
    model_revision: Optional[str] = None,
) -> str:
    """
    Compute a signature for the model.
    
    This is a utility function that can be called from vLLM integration.
    """
    builder = ExecutionKeyBuilder()
    builder.set_model_signature(model_name, model_revision)
    return builder.get_signatures().model_signature or "unknown"


def compute_tokenizer_signature(
    tokenizer_name: str,
    vocab_size: Optional[int] = None,
) -> str:
    """
    Compute a signature for the tokenizer.
    
    This is a utility function that can be called from vLLM integration.
    """
    builder = ExecutionKeyBuilder()
    builder.set_tokenizer_signature(tokenizer_name, vocab_size=vocab_size)
    return builder.get_signatures().tokenizer_signature or "unknown"


def compute_rope_signature(
    rope_theta: float,
    rope_scaling: Optional[Dict[str, Any]] = None,
    max_position: Optional[int] = None,
) -> str:
    """
    Compute a signature for RoPE configuration.
    
    This is a utility function that can be called from vLLM integration.
    """
    builder = ExecutionKeyBuilder()
    builder.set_rope_config(rope_theta, rope_scaling, max_position)
    return builder.get_signatures().rope_signature or "unknown"
