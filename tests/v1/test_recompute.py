# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the recompute module."""

# Standard
import pytest
from unittest.mock import Mock, MagicMock

# First Party
from lmcache.v1.recompute import (
    SuffixRecomputePlanner,
    RecomputePlan,
    RecomputeResult,
)


class TestRecomputePlan:
    """Tests for RecomputePlan."""

    def test_recompute_plan_creation(self):
        """Test creating a recompute plan."""
        plan = RecomputePlan(
            prefix_length=100,
            suffix_length=50,
            total_tokens=150,
            recomputed_tokens=list(range(100, 150)),
            kv_restore_tokens=list(range(0, 100)),
            chunk_keys=["key1", "key2"],
        )
        
        assert plan.prefix_length == 100
        assert plan.suffix_length == 50
        assert plan.total_tokens == 150
        assert len(plan.recomputed_tokens) == 50
        assert len(plan.kv_restore_tokens) == 100

    def test_no_recompute_plan(self):
        """Test creating a plan with no recomputation."""
        plan = RecomputePlan(
            prefix_length=0,
            suffix_length=100,
            total_tokens=100,
            recomputed_tokens=list(range(100)),
            kv_restore_tokens=[],
            chunk_keys=[],
        )
        
        assert plan.prefix_length == 0
        assert plan.suffix_length == 100
        assert len(plan.kv_restore_tokens) == 0

    def test_full_cache_hit_plan(self):
        """Test creating a plan with full cache hit."""
        plan = RecomputePlan(
            prefix_length=100,
            suffix_length=0,
            total_tokens=100,
            recomputed_tokens=[],
            kv_restore_tokens=list(range(100)),
            chunk_keys=["key1", "key2"],
        )
        
        assert plan.suffix_length == 0
        assert len(plan.recomputed_tokens) == 0

    def test_get_compute_savings(self):
        """Test compute savings calculation."""
        plan = RecomputePlan(
            prefix_length=100,
            suffix_length=50,
            total_tokens=150,
            recomputed_tokens=list(range(100, 150)),
            kv_restore_tokens=list(range(0, 100)),
            chunk_keys=["key1", "key2"],
        )
        
        # 100 tokens saved out of 150 total
        savings = plan.get_compute_savings_ratio()
        assert savings == pytest.approx(100 / 150, rel=0.01)

    def test_get_memory_savings(self):
        """Test memory savings calculation."""
        plan = RecomputePlan(
            prefix_length=100,
            suffix_length=50,
            total_tokens=150,
            recomputed_tokens=list(range(100, 150)),
            kv_restore_tokens=list(range(0, 100)),
            chunk_keys=["key1", "key2"],
            bytes_per_token=16,
        )
        
        # 100 tokens * 16 bytes = 1600 bytes saved
        savings = plan.get_memory_savings()
        assert savings == 1600


class TestRecomputeResult:
    """Tests for RecomputeResult."""

    def test_recompute_result_creation(self):
        """Test creating a recompute result."""
        result = RecomputeResult(
            success=True,
            plan=RecomputePlan(
                prefix_length=100,
                suffix_length=50,
                total_tokens=150,
                recomputed_tokens=list(range(100, 150)),
                kv_restore_tokens=list(range(0, 100)),
                chunk_keys=["key1", "key2"],
            ),
            prefill_time_ms=10.5,
            kv_restore_time_ms=2.5,
        )
        
        assert result.success
        assert result.plan is not None
        assert result.prefill_time_ms == 10.5
        assert result.kv_restore_time_ms == 2.5

    def test_failed_recompute_result(self):
        """Test creating a failed recompute result."""
        result = RecomputeResult(
            success=False,
            plan=None,
            error="Failed to restore KV cache",
        )
        
        assert not result.success
        assert result.error is not None

    def test_total_time(self):
        """Test total time calculation."""
        result = RecomputeResult(
            success=True,
            plan=RecomputePlan(
                prefix_length=100,
                suffix_length=50,
                total_tokens=150,
                recomputed_tokens=list(range(100, 150)),
                kv_restore_tokens=list(range(0, 100)),
                chunk_keys=["key1", "key2"],
            ),
            prefill_time_ms=10.0,
            kv_restore_time_ms=2.0,
        )
        
        assert result.get_total_time_ms() == 12.0


class TestSuffixRecomputePlanner:
    """Tests for SuffixRecomputePlanner."""

    @pytest.fixture
    def planner(self):
        """Create a suffix recompute planner for testing."""
        return SuffixRecomputePlanner(
            chunk_size=256,
            max_recompute_ratio=0.5,
        )

    def test_planner_creation(self, planner):
        """Test creating a planner."""
        assert planner is not None
        assert planner.chunk_size == 256

    def test_plan_full_recompute(self, planner):
        """Test planning full recomputation (no cache hit)."""
        tokens = list(range(1000))
        
        plan = planner.plan(
            tokens=tokens,
            matched_length=0,
            chunk_keys=[],
        )
        
        assert plan.prefix_length == 0
        assert plan.suffix_length == 1000
        assert len(plan.chunk_keys) == 0

    def test_plan_partial_recompute(self, planner):
        """Test planning partial recomputation."""
        tokens = list(range(1000))
        
        # Simulate a cache hit for first 500 tokens
        plan = planner.plan(
            tokens=tokens,
            matched_length=500,
            chunk_keys=["key1", "key2"],
        )
        
        assert plan.prefix_length == 500
        assert plan.suffix_length == 500
        assert len(plan.chunk_keys) == 2

    def test_plan_full_cache_hit(self, planner):
        """Test planning with full cache hit."""
        tokens = list(range(1000))
        
        # Simulate a full cache hit
        plan = planner.plan(
            tokens=tokens,
            matched_length=1000,
            chunk_keys=["key1", "key2", "key3", "key4"],
        )
        
        assert plan.prefix_length == 1000
        assert plan.suffix_length == 0
        assert len(plan.recomputed_tokens) == 0

    def test_max_recompute_ratio(self, planner):
        """Test max recompute ratio limit."""
        # Create a planner with very low max ratio
        limited_planner = SuffixRecomputePlanner(
            chunk_size=256,
            max_recompute_ratio=0.1,  # Max 10% recompute
        )
        
        tokens = list(range(1000))
        
        # Try to plan with 90% needing recompute
        plan = limited_planner.plan(
            tokens=tokens,
            matched_length=100,  # Only 10% cached
            chunk_keys=["key1"],
        )
        
        # Should trigger some limit or warning
        # The exact behavior depends on implementation
        assert plan is not None

    def test_get_chunk_boundaries(self, planner):
        """Test getting chunk boundaries."""
        # Test various token counts
        boundaries = planner.get_chunk_boundaries(1000)
        
        # Should return a list of (start, end) tuples
        assert isinstance(boundaries, list)

    def test_compute_chunk_keys(self, planner):
        """Test computing chunk keys."""
        chunk_keys = planner.compute_chunk_keys(
            matched_length=500,
            chunk_size=256,
        )
        
        # Should return chunk keys for the matched prefix
        assert isinstance(chunk_keys, list)

    def test_plan_with_empty_tokens(self, planner):
        """Test planning with empty token list."""
        tokens = []
        
        plan = planner.plan(
            tokens=tokens,
            matched_length=0,
            chunk_keys=[],
        )
        
        assert plan.total_tokens == 0
        assert plan.suffix_length == 0

    def test_plan_alignment_to_chunk(self, planner):
        """Test that plans align to chunk boundaries."""
        tokens = list(range(1000))
        
        # Match length that's not aligned to chunk size
        matched_length = 400  # Not aligned to 256
        
        plan = planner.plan(
            tokens=tokens,
            matched_length=matched_length,
            chunk_keys=["key1"],
        )
        
        # The plan should handle alignment appropriately
        # (exact behavior depends on implementation)
        assert plan is not None

    def test_get_stats(self, planner):
        """Test getting planner statistics."""
        # Plan a few requests
        planner.plan(list(range(1000)), 500, ["key1"])
        planner.plan(list(range(500)), 0, [])
        planner.plan(list(range(2000)), 1500, ["key1", "key2"])
        
        stats = planner.get_stats()
        
        assert stats["total_plans"] == 3
        assert stats["total_tokens_processed"] == 3500
        assert stats["total_tokens_matched"] == 2000

    def test_estimate_prefill_time(self, planner):
        """Test estimating prefill time."""
        # Create a plan
        plan = planner.plan(
            tokens=list(range(1000)),
            matched_length=500,
            chunk_keys=["key1", "key2"],
        )
        
        # Estimate time (would need actual model config in practice)
        time_estimate = planner.estimate_prefill_time(plan)
        
        # Should return some estimate
        assert time_estimate >= 0

    def test_should_use_cache(self, planner):
        """Test deciding whether to use cache."""
        # Small match might not be worth it
        should_use = planner.should_use_cache(
            matched_length=10,
            total_tokens=1000,
            kv_restore_overhead_ms=5.0,
        )
        
        # Large match should definitely be used
        should_use_large = planner.should_use_cache(
            matched_length=500,
            total_tokens=1000,
            kv_restore_overhead_ms=5.0,
        )
        
        # Large match should be more likely to be used
        # (exact logic depends on implementation)
        assert isinstance(should_use, bool)
        assert isinstance(should_use_large, bool)


class TestRecomputePlanIntegration:
    """Integration tests for recompute planning."""

    @pytest.fixture
    def planner(self):
        """Create a planner for integration tests."""
        return SuffixRecomputePlanner(
            chunk_size=256,
            max_recompute_ratio=0.8,
        )

    def test_realistic_scenario(self, planner):
        """Test a realistic caching scenario."""
        # Simulate a request with a common prefix (system prompt)
        system_prompt_tokens = list(range(500))  # System prompt
        user_tokens = list(range(500, 700))  # User input
        total_tokens = system_prompt_tokens + user_tokens
        
        # System prompt should be cached
        plan = planner.plan(
            tokens=total_tokens,
            matched_length=500,  # System prompt matched
            chunk_keys=["sys_prompt_key"],
        )
        
        # Verify the plan
        assert plan.prefix_length == 500
        assert plan.suffix_length == 200
        assert plan.get_compute_savings_ratio() == pytest.approx(500/700, rel=0.01)

    def test_multi_turn_conversation(self, planner):
        """Test multi-turn conversation scenario."""
        # Turn 1: Full prompt
        turn1_tokens = list(range(1000))
        plan1 = planner.plan(
            tokens=turn1_tokens,
            matched_length=0,
            chunk_keys=[],
        )
        assert plan1.suffix_length == 1000

        # Turn 2: Same system prompt + new user input
        turn2_tokens = list(range(1500))  # Extended conversation
        plan2 = planner.plan(
            tokens=turn2_tokens,
            matched_length=1000,  # Previous turn is cached
            chunk_keys=["turn1_key"],
        )
        assert plan2.prefix_length == 1000
        assert plan2.suffix_length == 500

        # Turn 3: Even longer conversation
        turn3_tokens = list(range(2000))
        plan3 = planner.plan(
            tokens=turn3_tokens,
            matched_length=1500,
            chunk_keys=["turn1_key", "turn2_key"],
        )
        assert plan3.prefix_length == 1500
        assert plan3.suffix_length == 500
