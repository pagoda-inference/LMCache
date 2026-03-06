# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the lookup module."""

# Standard
import pytest
from unittest.mock import Mock, AsyncMock, MagicMock
import asyncio

# First Party
from lmcache.v1.lookup import (
    PrefixMatcher,
    MatchResult,
    TieredLookupStrategy,
    CacheTier,
    LookupCoordinator,
    LookupResult,
)


class TestCacheTier:
    """Tests for CacheTier enum."""

    def test_tier_order(self):
        """Test that tiers have correct order."""
        assert CacheTier.HOT.value == "hot"
        assert CacheTier.LOCAL.value == "local"
        assert CacheTier.REMOTE.value == "remote"

    def test_tier_latency_order(self):
        """Test tier latency ordering."""
        # Hot should be fastest, Remote slowest
        assert CacheTier.HOT.get_latency() < CacheTier.LOCAL.get_latency()
        assert CacheTier.LOCAL.get_latency() < CacheTier.REMOTE.get_latency()


class TestMatchResult:
    """Tests for MatchResult."""

    def test_match_result_creation(self):
        """Test creating a match result."""
        result = MatchResult(
            matched=True,
            matched_length=100,
            chunk_keys=["key1", "key2"],
            tier=CacheTier.LOCAL,
        )
        
        assert result.matched
        assert result.matched_length == 100
        assert len(result.chunk_keys) == 2
        assert result.tier == CacheTier.LOCAL

    def test_no_match_result(self):
        """Test creating a no-match result."""
        result = MatchResult(
            matched=False,
            matched_length=0,
            chunk_keys=[],
            tier=None,
        )
        
        assert not result.matched
        assert result.matched_length == 0

    def test_match_result_bytes_saved(self):
        """Test bytes_saved calculation."""
        result = MatchResult(
            matched=True,
            matched_length=100,
            chunk_keys=["key1", "key2"],
            tier=CacheTier.LOCAL,
            bytes_saved=2048,
        )
        
        assert result.bytes_saved == 2048


class TestPrefixMatcher:
    """Tests for PrefixMatcher."""

    @pytest.fixture
    def prefix_matcher(self):
        """Create a prefix matcher for testing."""
        return PrefixMatcher()

    def test_add_chunk(self, prefix_matcher):
        """Test adding a chunk to the matcher."""
        prefix_matcher.add_chunk(
            fmt_key="test-fmt-key-1",
            chunk_index=0,
            token_count=100,
            chunk_key="chunk-key-1",
        )
        
        # Should be able to match this chunk
        assert prefix_matcher.has_chunk("test-fmt-key-1", 0)

    def test_remove_chunk(self, prefix_matcher):
        """Test removing a chunk from the matcher."""
        prefix_matcher.add_chunk(
            fmt_key="test-fmt-key-1",
            chunk_index=0,
            token_count=100,
            chunk_key="chunk-key-1",
        )
        
        prefix_matcher.remove_chunk("test-fmt-key-1", 0)
        
        # Should not find the chunk anymore
        assert not prefix_matcher.has_chunk("test-fmt-key-1", 0)

    def test_find_prefix_match(self, prefix_matcher):
        """Test finding a prefix match."""
        # Add multiple chunks forming a sequence
        for i in range(5):
            prefix_matcher.add_chunk(
                fmt_key=f"test-fmt-key-{i}",
                chunk_index=i,
                token_count=100,
                chunk_key=f"chunk-key-{i}",
            )
        
        # Mock the hash computation to return known keys
        # For simplicity, we'll just test the structure
        chunks = prefix_matcher.get_all_chunks()
        assert len(chunks) == 5

    def test_get_chunk_count(self, prefix_matcher):
        """Test getting chunk count."""
        assert prefix_matcher.get_chunk_count() == 0
        
        prefix_matcher.add_chunk(
            fmt_key="test-fmt-key-1",
            chunk_index=0,
            token_count=100,
            chunk_key="chunk-key-1",
        )
        
        assert prefix_matcher.get_chunk_count() == 1


class TestTieredLookupStrategy:
    """Tests for TieredLookupStrategy."""

    @pytest.fixture
    def tiered_strategy(self):
        """Create a tiered lookup strategy for testing."""
        return TieredLookupStrategy()

    def test_register_tier(self, tiered_strategy):
        """Test registering a tier."""
        mock_matcher = Mock(spec=PrefixMatcher)
        tiered_strategy.register_tier(CacheTier.LOCAL, mock_matcher)
        
        assert tiered_strategy.has_tier(CacheTier.LOCAL)

    def test_lookup_order(self, tiered_strategy):
        """Test that lookup follows tier order."""
        # Create mock matchers for each tier
        hot_matcher = Mock(spec=PrefixMatcher)
        hot_matcher.find_prefix_match.return_value = MatchResult(
            matched=False, matched_length=0, chunk_keys=[], tier=None
        )
        
        local_matcher = Mock(spec=PrefixMatcher)
        local_matcher.find_prefix_match.return_value = MatchResult(
            matched=True, matched_length=100, chunk_keys=["key1"], tier=CacheTier.LOCAL
        )
        
        remote_matcher = Mock(spec=PrefixMatcher)
        
        tiered_strategy.register_tier(CacheTier.HOT, hot_matcher)
        tiered_strategy.register_tier(CacheTier.LOCAL, local_matcher)
        tiered_strategy.register_tier(CacheTier.REMOTE, remote_matcher)
        
        # Lookup should check HOT first, then LOCAL
        result = tiered_strategy.lookup([])
        
        # Hot matcher should have been called
        hot_matcher.find_prefix_match.assert_called_once()
        # Local matcher should have been called since HOT didn't match
        local_matcher.find_prefix_match.assert_called_once()
        # Remote should not be called since LOCAL matched
        remote_matcher.find_prefix_match.assert_not_called()

    def test_stop_on_first_match(self, tiered_strategy):
        """Test that lookup stops on first match."""
        hot_matcher = Mock(spec=PrefixMatcher)
        hot_matcher.find_prefix_match.return_value = MatchResult(
            matched=True, matched_length=50, chunk_keys=["key1"], tier=CacheTier.HOT
        )
        
        local_matcher = Mock(spec=PrefixMatcher)
        
        tiered_strategy.register_tier(CacheTier.HOT, hot_matcher)
        tiered_strategy.register_tier(CacheTier.LOCAL, local_matcher)
        
        result = tiered_strategy.lookup([])
        
        # Should have matched at HOT tier
        assert result.matched
        assert result.tier == CacheTier.HOT
        # Local should not be called
        local_matcher.find_prefix_match.assert_not_called()


class TestLookupCoordinator:
    """Tests for LookupCoordinator."""

    @pytest.fixture
    def lookup_coordinator(self):
        """Create a lookup coordinator for testing."""
        # Mock the storage manager
        storage_manager = Mock()
        storage_manager.get = Mock(return_value=b"mock_kv_data")
        
        return LookupCoordinator(storage_manager=storage_manager)

    def test_coordinator_creation(self, lookup_coordinator):
        """Test creating a lookup coordinator."""
        assert lookup_coordinator is not None

    def test_register_request_context(self, lookup_coordinator):
        """Test registering a request context."""
        lookup_coordinator.register_request_context(
            request_id="test-request-1",
            model_name="test-model",
            world_size=1,
            worker_id=0,
        )
        
        # Should be able to get the context
        ctx = lookup_coordinator.get_request_context("test-request-1")
        assert ctx is not None

    def test_unregister_request_context(self, lookup_coordinator):
        """Test unregistering a request context."""
        lookup_coordinator.register_request_context(
            request_id="test-request-1",
            model_name="test-model",
            world_size=1,
            worker_id=0,
        )
        
        lookup_coordinator.unregister_request_context("test-request-1")
        
        # Context should be gone
        ctx = lookup_coordinator.get_request_context("test-request-1")
        assert ctx is None

    @pytest.mark.asyncio
    async def test_find_longest_cache_hit(self, lookup_coordinator):
        """Test finding the longest cache hit."""
        # Register a request context
        lookup_coordinator.register_request_context(
            request_id="test-request-1",
            model_name="test-model",
            world_size=1,
            worker_id=0,
        )
        
        # Mock tokens
        tokens = list(range(100))
        
        # This will return no match since we don't have any cached data
        result = await lookup_coordinator.find_longest_cache_hit(
            request_id="test-request-1",
            tokens=tokens,
        )
        
        # Result should be a LookupResult
        assert isinstance(result, LookupResult)

    def test_record_cache_hit(self, lookup_coordinator):
        """Test recording a cache hit."""
        lookup_coordinator.record_cache_hit(
            matched_length=100,
            tier=CacheTier.LOCAL,
            latency_ms=5.0,
        )
        
        stats = lookup_coordinator.get_stats()
        assert stats["total_hits"] == 1
        assert stats["total_matched_tokens"] == 100

    def test_record_cache_miss(self, lookup_coordinator):
        """Test recording a cache miss."""
        lookup_coordinator.record_cache_miss()
        
        stats = lookup_coordinator.get_stats()
        assert stats["total_misses"] == 1

    def test_get_hit_rate(self, lookup_coordinator):
        """Test getting hit rate."""
        # Record some hits and misses
        lookup_coordinator.record_cache_hit(100, CacheTier.LOCAL, 5.0)
        lookup_coordinator.record_cache_hit(200, CacheTier.LOCAL, 3.0)
        lookup_coordinator.record_cache_miss()
        
        hit_rate = lookup_coordinator.get_hit_rate()
        
        # 2 hits out of 3 total = 0.667
        assert 0.6 <= hit_rate <= 0.7


class TestLookupResult:
    """Tests for LookupResult."""

    def test_lookup_result_creation(self):
        """Test creating a lookup result."""
        result = LookupResult(
            request_id="test-request-1",
            matched=True,
            matched_length=100,
            suffix_tokens=list(range(100, 150)),
            chunk_keys=["key1", "key2"],
            tier=CacheTier.LOCAL,
        )
        
        assert result.request_id == "test-request-1"
        assert result.matched
        assert result.matched_length == 100
        assert len(result.suffix_tokens) == 50
        assert result.tier == CacheTier.LOCAL

    def test_no_match_lookup_result(self):
        """Test creating a no-match lookup result."""
        result = LookupResult(
            request_id="test-request-1",
            matched=False,
            matched_length=0,
            suffix_tokens=list(range(100)),
            chunk_keys=[],
            tier=None,
        )
        
        assert not result.matched
        assert result.matched_length == 0
        assert len(result.suffix_tokens) == 100

    def test_get_bytes_saved(self):
        """Test getting bytes saved."""
        result = LookupResult(
            request_id="test-request-1",
            matched=True,
            matched_length=100,
            suffix_tokens=[],
            chunk_keys=["key1", "key2"],
            tier=CacheTier.LOCAL,
            bytes_per_token=16,  # 16 bytes per token
        )
        
        # 100 tokens * 16 bytes = 1600 bytes
        assert result.get_bytes_saved() == 1600
