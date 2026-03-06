# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the keying module."""

# Standard
import pytest

# Third Party
import torch

# First Party
from lmcache.v1.keying import (
    TwoLevelKeyBuilder,
    compute_final_key,
    ExecutionKey,
    ExecutionKeyBuilder,
    ExecutionSignatures,
)


class TestTwoLevelKeyBuilder:
    """Tests for TwoLevelKeyBuilder."""

    def test_basic_builder_creation(self):
        """Test basic builder creation."""
        builder = TwoLevelKeyBuilder()
        assert builder is not None
        assert not builder.is_enabled()  # Not enabled until execution key is set

    def test_set_execution_key(self):
        """Test setting execution key."""
        builder = TwoLevelKeyBuilder()
        exec_builder = ExecutionKeyBuilder()
        exec_builder.set_model_signature("test-model")
        exec_key = exec_builder.build()
        
        builder.set_execution_key(exec_key)
        
        assert builder.get_execution_key() is not None
        assert builder.is_enabled()

    def test_set_execution_from_metadata(self):
        """Test building execution key from metadata."""
        builder = TwoLevelKeyBuilder()
        
        builder.set_execution_from_metadata(
            model_name="test-model",
            kv_dtype=torch.bfloat16,
            tp_size=2,
            pp_size=1,
        )
        
        assert builder.get_execution_key() is not None
        assert builder.is_enabled()

    def test_build_final_key(self):
        """Test building final key."""
        builder = TwoLevelKeyBuilder()
        builder.set_execution_from_metadata(
            model_name="test-model",
            kv_dtype=torch.bfloat16,
        )
        
        content_hash = 12345678
        final_key = builder.build_final_key(content_hash)
        
        # Final key should be different from content hash
        assert final_key != content_hash

    def test_build_final_key_disabled(self):
        """Test building final key when disabled."""
        builder = TwoLevelKeyBuilder()
        builder.set_execution_from_metadata(
            model_name="test-model",
            kv_dtype=torch.bfloat16,
        )
        
        content_hash = 12345678
        
        # When disabled, should return content hash unchanged
        builder.enable(False)
        final_key = builder.build_final_key(content_hash)
        assert final_key == content_hash
        
        # When enabled, should return different key
        builder.enable(True)
        final_key = builder.build_final_key(content_hash)
        assert final_key != content_hash

    def test_deterministic_keys(self):
        """Test that same inputs produce same keys."""
        builder1 = TwoLevelKeyBuilder()
        builder1.set_execution_from_metadata(
            model_name="test-model",
            kv_dtype=torch.bfloat16,
            tp_size=2,
        )
        
        builder2 = TwoLevelKeyBuilder()
        builder2.set_execution_from_metadata(
            model_name="test-model",
            kv_dtype=torch.bfloat16,
            tp_size=2,
        )
        
        content_hash = 12345678
        
        key1 = builder1.build_final_key(content_hash)
        key2 = builder2.build_final_key(content_hash)
        
        assert key1 == key2

    def test_different_models_different_keys(self):
        """Test that different models produce different keys."""
        builder1 = TwoLevelKeyBuilder()
        builder1.set_execution_from_metadata(
            model_name="model-a",
            kv_dtype=torch.bfloat16,
        )
        
        builder2 = TwoLevelKeyBuilder()
        builder2.set_execution_from_metadata(
            model_name="model-b",
            kv_dtype=torch.bfloat16,
        )
        
        content_hash = 12345678
        
        key1 = builder1.build_final_key(content_hash)
        key2 = builder2.build_final_key(content_hash)
        
        assert key1 != key2

    def test_different_topology_different_keys(self):
        """Test that different topology produces different keys."""
        builder1 = TwoLevelKeyBuilder()
        builder1.set_execution_from_metadata(
            model_name="test-model",
            kv_dtype=torch.bfloat16,
            tp_size=1,
        )
        
        builder2 = TwoLevelKeyBuilder()
        builder2.set_execution_from_metadata(
            model_name="test-model",
            kv_dtype=torch.bfloat16,
            tp_size=2,
        )
        
        content_hash = 12345678
        
        key1 = builder1.build_final_key(content_hash)
        key2 = builder2.build_final_key(content_hash)
        
        assert key1 != key2


class TestExecutionKey:
    """Tests for ExecutionKey."""

    def test_execution_key_creation(self):
        """Test creating an execution key."""
        builder = ExecutionKeyBuilder()
        builder.set_model_signature("test-model")
        exec_key = builder.build()
        
        assert exec_key is not None
        assert exec_key.key_hash != 0
        assert len(exec_key.key_str) > 0

    def test_execution_key_to_hex(self):
        """Test hex representation."""
        builder = ExecutionKeyBuilder()
        builder.set_model_signature("test-model")
        exec_key = builder.build()
        
        hex_str = exec_key.to_hex()
        assert len(hex_str) == 16  # 64 bits = 16 hex chars

    def test_execution_key_int_conversion(self):
        """Test int conversion."""
        builder = ExecutionKeyBuilder()
        builder.set_model_signature("test-model")
        exec_key = builder.build()
        
        as_int = int(exec_key)
        assert as_int == exec_key.key_hash

    def test_execution_key_str_representation(self):
        """Test string representation."""
        builder = ExecutionKeyBuilder()
        builder.set_model_signature("test-model")
        builder.set_topology(tp_size=4)
        exec_key = builder.build()
        
        str_repr = str(exec_key)
        assert "tp=4" in str_repr


class TestExecutionKeyBuilder:
    """Tests for ExecutionKeyBuilder."""

    def test_builder_creation(self):
        """Test creating a builder."""
        builder = ExecutionKeyBuilder()
        assert builder is not None

    def test_set_model_signature(self):
        """Test setting model signature."""
        builder = ExecutionKeyBuilder()
        builder.set_model_signature("test-model", model_revision="v1.0")
        
        sigs = builder.get_signatures()
        assert sigs.model_signature is not None

    def test_set_tokenizer_signature(self):
        """Test setting tokenizer signature."""
        builder = ExecutionKeyBuilder()
        builder.set_tokenizer_signature("test-tokenizer", vocab_size=32000)
        
        sigs = builder.get_signatures()
        assert sigs.tokenizer_signature is not None

    def test_set_template_signature(self):
        """Test setting template signature."""
        builder = ExecutionKeyBuilder()
        builder.set_template_signature(template_name="chatml")
        
        sigs = builder.get_signatures()
        assert sigs.template_signature is not None

    def test_set_rope_config(self):
        """Test setting RoPE config."""
        builder = ExecutionKeyBuilder()
        builder.set_rope_config(
            rope_theta=10000.0,
            rope_scaling={"type": "linear", "factor": 2.0},
            max_position=4096,
        )
        
        sigs = builder.get_signatures()
        assert sigs.rope_signature is not None

    def test_set_kv_config(self):
        """Test setting KV config."""
        builder = ExecutionKeyBuilder()
        builder.set_kv_config(torch.bfloat16, layout="HND")
        
        sigs = builder.get_signatures()
        assert sigs.kv_dtype == "bfloat16"
        assert sigs.kv_layout == "HND"

    def test_set_topology(self):
        """Test setting topology."""
        builder = ExecutionKeyBuilder()
        builder.set_topology(tp_size=4, pp_size=2)
        
        sigs = builder.get_signatures()
        assert sigs.tp_size == 4
        assert sigs.pp_size == 2

    def test_add_extra_signature(self):
        """Test adding custom signature."""
        builder = ExecutionKeyBuilder()
        builder.add_extra_signature("custom", "value123")
        
        sigs = builder.get_signatures()
        assert sigs.extra_signatures["custom"] == "value123"

    def test_build_complete_key(self):
        """Test building a complete execution key."""
        builder = ExecutionKeyBuilder()
        builder.set_model_signature("llama-3-70b")
        builder.set_tokenizer_signature("llama-3-tokenizer", vocab_size=128000)
        builder.set_template_signature(template_name="llama3")
        builder.set_rope_config(rope_theta=500000.0, max_position=8192)
        builder.set_kv_config(torch.bfloat16, layout="HND")
        builder.set_topology(tp_size=8, pp_size=1)
        
        exec_key = builder.build()
        
        assert exec_key is not None
        assert exec_key.key_hash != 0

    def test_deterministic_building(self):
        """Test that building is deterministic."""
        builder1 = ExecutionKeyBuilder()
        builder1.set_model_signature("test-model")
        builder1.set_topology(tp_size=2)
        
        builder2 = ExecutionKeyBuilder()
        builder2.set_model_signature("test-model")
        builder2.set_topology(tp_size=2)
        
        key1 = builder1.build()
        key2 = builder2.build()
        
        assert key1.key_hash == key2.key_hash


class TestComputeFinalKey:
    """Tests for compute_final_key function."""

    def test_compute_with_execution_key(self):
        """Test computing final key with execution key."""
        builder = ExecutionKeyBuilder()
        builder.set_model_signature("test-model")
        exec_key = builder.build()
        
        content_hash = 12345678
        final_key = compute_final_key(content_hash, exec_key)
        
        assert final_key != content_hash

    def test_compute_without_execution_key(self):
        """Test computing final key without execution key (backward compat)."""
        content_hash = 12345678
        final_key = compute_final_key(content_hash, None)
        
        # Should return content hash unchanged
        assert final_key == content_hash

    def test_deterministic_computation(self):
        """Test deterministic final key computation."""
        builder = ExecutionKeyBuilder()
        builder.set_model_signature("test-model")
        exec_key = builder.build()
        
        content_hash = 12345678
        
        final1 = compute_final_key(content_hash, exec_key)
        final2 = compute_final_key(content_hash, exec_key)
        
        assert final1 == final2


class TestExecutionSignatures:
    """Tests for ExecutionSignatures."""

    def test_signatures_creation(self):
        """Test creating signatures."""
        sigs = ExecutionSignatures(
            model_signature="abc123",
            tokenizer_signature="def456",
            kv_dtype="bfloat16",
            tp_size=4,
        )
        
        assert sigs.model_signature == "abc123"
        assert sigs.tokenizer_signature == "def456"
        assert sigs.kv_dtype == "bfloat16"
        assert sigs.tp_size == 4

    def test_signatures_to_dict(self):
        """Test converting signatures to dict."""
        sigs = ExecutionSignatures(
            model_signature="abc123",
            tokenizer_signature="def456",
            kv_dtype="bfloat16",
            tp_size=4,
        )
        
        d = sigs.to_dict()
        
        assert d["model_signature"] == "abc123"
        assert d["tokenizer_signature"] == "def456"
        assert d["kv_dtype"] == "bfloat16"
        assert d["tp_size"] == 4

    def test_signatures_from_dict(self):
        """Test creating signatures from dict."""
        d = {
            "model_signature": "abc123",
            "tokenizer_signature": "def456",
            "kv_dtype": "bfloat16",
            "tp_size": 4,
        }
        
        sigs = ExecutionSignatures.from_dict(d)
        
        assert sigs.model_signature == "abc123"
        assert sigs.tokenizer_signature == "def456"
        assert sigs.kv_dtype == "bfloat16"
        assert sigs.tp_size == 4

    def test_signatures_roundtrip(self):
        """Test roundtrip serialization."""
        sigs1 = ExecutionSignatures(
            model_signature="abc123",
            tokenizer_signature="def456",
            template_signature="ghi789",
            rope_signature="jkl012",
            kv_dtype="bfloat16",
            kv_layout="HND",
            tp_size=4,
            pp_size=2,
            extra_signatures={"custom": "value"},
        )
        
        d = sigs1.to_dict()
        sigs2 = ExecutionSignatures.from_dict(d)
        
        assert sigs1.model_signature == sigs2.model_signature
        assert sigs1.tokenizer_signature == sigs2.tokenizer_signature
        assert sigs1.template_signature == sigs2.template_signature
        assert sigs1.rope_signature == sigs2.rope_signature
        assert sigs1.kv_dtype == sigs2.kv_dtype
        assert sigs1.kv_layout == sigs2.kv_layout
        assert sigs1.tp_size == sigs2.tp_size
        assert sigs1.pp_size == sigs2.pp_size
        assert sigs1.extra_signatures == sigs2.extra_signatures
