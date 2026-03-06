# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the LAP module."""

# Standard
import pytest
import time

# First Party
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
from lmcache.v1.lap.region_model import (
    BlockMetadata,
    RegionManager,
)


class TestCacheRegion:
    """Tests for CacheRegion enum."""

    def test_region_order(self):
        """Test that regions have correct priority order."""
        # Sink has highest priority (lowest eviction priority number)
        assert CacheRegion.SINK.eviction_priority() < CacheRegion.LOCAL.eviction_priority()
        assert CacheRegion.LOCAL.eviction_priority() < CacheRegion.COLD.eviction_priority()

    def test_region_values(self):
        """Test region values."""
        assert CacheRegion.SINK.value == "sink"
        assert CacheRegion.LOCAL.value == "local"
        assert CacheRegion.COLD.value == "cold"


class TestBlockMetadata:
    """Tests for BlockMetadata."""

    def test_metadata_creation(self):
        """Test creating block metadata."""
        metadata = BlockMetadata(
            block_id=1,
            chunk_key=12345,
            region=CacheRegion.LOCAL,
            block_bytes=1024,
            token_range=(0, 100),
        )
        
        assert metadata.block_id == 1
        assert metadata.chunk_key == 12345
        assert metadata.region == CacheRegion.LOCAL
        assert metadata.block_bytes == 1024
        assert metadata.token_range == (0, 100)
        assert metadata.access_count == 0
        assert not metadata.is_pinned

    def test_time_since_last_access(self):
        """Test time_since_last_access calculation."""
        metadata = BlockMetadata(
            block_id=1,
            chunk_key=12345,
            region=CacheRegion.LOCAL,
            token_range=(0, 100),
        )
        
        # Should be very small initially
        time.sleep(0.1)
        assert metadata.time_since_last_access() >= 0.1

    def test_record_access(self):
        """Test recording access."""
        metadata = BlockMetadata(
            block_id=1,
            chunk_key=12345,
            region=CacheRegion.LOCAL,
            token_range=(0, 100),
        )
        
        initial_count = metadata.access_count
        metadata.record_access()
        
        assert metadata.access_count == initial_count + 1


class TestRegionManager:
    """Tests for RegionManager."""

    @pytest.fixture
    def region_manager(self):
        """Create a region manager for testing."""
        configs = {
            CacheRegion.SINK: RegionConfig(
                region=CacheRegion.SINK,
                max_blocks=10,
            ),
            CacheRegion.LOCAL: RegionConfig(
                region=CacheRegion.LOCAL,
                max_blocks=100,
            ),
            CacheRegion.COLD: RegionConfig(
                region=CacheRegion.COLD,
                max_blocks=1000,
            ),
        }
        return RegionManager(configs)

    def test_add_block(self, region_manager):
        """Test adding a block."""
        metadata = region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.LOCAL,
        )
        
        assert metadata is not None
        assert metadata.block_id == 1
        assert region_manager.get_region(1) == CacheRegion.LOCAL

    def test_remove_block(self, region_manager):
        """Test removing a block."""
        region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.LOCAL,
        )
        
        removed = region_manager.remove_block(1)
        
        assert removed is not None
        assert removed.block_id == 1
        assert region_manager.get_metadata(1) is None

    def test_move_block(self, region_manager):
        """Test moving a block between regions."""
        region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.LOCAL,
        )
        
        success = region_manager.move_block(1, CacheRegion.SINK)
        
        assert success
        assert region_manager.get_region(1) == CacheRegion.SINK

    def test_get_blocks_in_region(self, region_manager):
        """Test getting blocks in a region."""
        region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.LOCAL,
        )
        region_manager.add_block(
            block_id=2,
            chunk_key=12346,
            block_bytes=1024,
            token_range=(100, 200),
            initial_region=CacheRegion.LOCAL,
        )
        region_manager.add_block(
            block_id=3,
            chunk_key=12347,
            block_bytes=1024,
            token_range=(200, 300),
            initial_region=CacheRegion.SINK,
        )
        
        local_blocks = region_manager.get_blocks_in_region(CacheRegion.LOCAL)
        sink_blocks = region_manager.get_blocks_in_region(CacheRegion.SINK)
        
        assert len(local_blocks) == 2
        assert len(sink_blocks) == 1

    def test_record_access(self, region_manager):
        """Test recording access through region manager."""
        region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.LOCAL,
        )
        
        region_manager.record_access(1)
        metadata = region_manager.get_metadata(1)
        
        assert metadata.access_count == 1

    def test_region_stats(self, region_manager):
        """Test getting region stats."""
        region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.LOCAL,
        )
        
        stats = region_manager.get_region_stats(CacheRegion.LOCAL)
        
        assert stats.num_blocks == 1
        assert stats.num_bytes == 1024


class TestPlacementScorer:
    """Tests for PlacementScorer."""

    def test_score_computation(self):
        """Test placement score computation."""
        scorer = PlacementScorer()
        
        metadata = BlockMetadata(
            block_id=1,
            chunk_key=12345,
            region=CacheRegion.LOCAL,
            token_range=(0, 100),
        )
        metadata.record_access()
        metadata.record_access()
        
        score = scorer.compute_score(metadata)
        
        assert 0.0 <= score.total_score <= 1.0
        assert score.reuse_score >= 0.0
        assert score.recency_score >= 0.0

    def test_rpu_hit_boosts_score(self):
        """Test that RPU hit boosts the score."""
        scorer = PlacementScorer()
        
        metadata = BlockMetadata(
            block_id=1,
            chunk_key=12345,
            region=CacheRegion.LOCAL,
            token_range=(0, 100),
        )
        
        normal_score = scorer.compute_score(metadata, is_rpu_hit=False)
        rpu_score = scorer.compute_score(metadata, is_rpu_hit=True)
        
        assert rpu_score.reuse_score > normal_score.reuse_score

    def test_new_block_score(self):
        """Test score for new block."""
        scorer = PlacementScorer()
        
        # System prompt should have high score
        score = scorer.compute_score_for_new_block(
            token_position=0,
            is_system_prompt=True,
        )
        
        assert score.reuse_score >= 0.9


class TestPlacementPolicy:
    """Tests for PlacementPolicy."""

    @pytest.fixture
    def placement_policy(self):
        """Create a placement policy for testing."""
        configs = {
            CacheRegion.SINK: RegionConfig(region=CacheRegion.SINK, max_blocks=10),
            CacheRegion.LOCAL: RegionConfig(region=CacheRegion.LOCAL, max_blocks=100),
            CacheRegion.COLD: RegionConfig(region=CacheRegion.COLD, max_blocks=1000),
        }
        region_manager = RegionManager(configs)
        return PlacementPolicy(region_manager=region_manager)

    def test_decide_initial_region_system_prompt(self, placement_policy):
        """Test that system prompts go to Sink."""
        region = placement_policy.decide_initial_region(
            token_position=0,
            is_system_prompt=True,
        )
        
        assert region == CacheRegion.SINK

    def test_decide_initial_region_template(self, placement_policy):
        """Test that template segments go to Sink."""
        region = placement_policy.decide_initial_region(
            token_position=0,
            is_template_segment=True,
        )
        
        assert region == CacheRegion.SINK

    def test_decide_placement(self, placement_policy):
        """Test placement decision for existing block."""
        # Add a block to LOCAL region
        placement_policy.region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.LOCAL,
        )
        
        # Record many accesses to boost score
        for _ in range(10):
            placement_policy.region_manager.record_access(1)
        
        metadata = placement_policy.region_manager.get_metadata(1)
        decision, target_region = placement_policy.decide_placement(metadata)
        
        assert decision in [PlacementDecision.KEEP, PlacementDecision.PROMOTE]


class TestEvictionPolicy:
    """Tests for EvictionPolicy."""

    @pytest.fixture
    def eviction_policy(self):
        """Create an eviction policy for testing."""
        configs = {
            CacheRegion.SINK: RegionConfig(region=CacheRegion.SINK, max_blocks=10),
            CacheRegion.LOCAL: RegionConfig(region=CacheRegion.LOCAL, max_blocks=100),
            CacheRegion.COLD: RegionConfig(region=CacheRegion.COLD, max_blocks=1000),
        }
        region_manager = RegionManager(configs)
        return EvictionPolicy(region_manager=region_manager)

    def test_compute_eviction_cost(self, eviction_policy):
        """Test eviction cost computation."""
        metadata = BlockMetadata(
            block_id=1,
            chunk_key=12345,
            region=CacheRegion.LOCAL,
            token_range=(0, 100),
        )
        metadata.record_access()
        
        cost = eviction_policy.compute_eviction_cost(metadata)
        
        assert cost.total_cost >= 0.0

    def test_find_eviction_candidates(self, eviction_policy):
        """Test finding eviction candidates."""
        # Add blocks to different regions
        eviction_policy.region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.COLD,
        )
        eviction_policy.region_manager.add_block(
            block_id=2,
            chunk_key=12346,
            block_bytes=1024,
            token_range=(100, 200),
            initial_region=CacheRegion.LOCAL,
        )
        
        candidates = eviction_policy.find_eviction_candidates(num_blocks_needed=1)
        
        assert len(candidates) >= 1
        # Cold region should be evicted first
        assert candidates[0].region == CacheRegion.COLD

    def test_evict_blocks(self, eviction_policy):
        """Test evicting blocks."""
        eviction_policy.region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.COLD,
        )
        
        candidates = eviction_policy.find_eviction_candidates(num_blocks_needed=1)
        result = eviction_policy.evict_blocks(candidates)
        
        assert result.num_evicted == 1
        assert 1 in result.evicted_blocks

    def test_pinned_blocks_not_evicted(self, eviction_policy):
        """Test that pinned blocks are not evicted."""
        metadata = eviction_policy.region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.COLD,
        )
        metadata.is_pinned = True
        
        candidates = eviction_policy.find_eviction_candidates(num_blocks_needed=1)
        
        # No candidates since the only block is pinned
        assert len(candidates) == 0


class TestRemapPlanner:
    """Tests for RemapPlanner."""

    @pytest.fixture
    def remap_planner(self):
        """Create a remap planner for testing."""
        configs = {
            CacheRegion.SINK: RegionConfig(region=CacheRegion.SINK, max_blocks=10),
            CacheRegion.LOCAL: RegionConfig(region=CacheRegion.LOCAL, max_blocks=100),
            CacheRegion.COLD: RegionConfig(region=CacheRegion.COLD, max_blocks=1000),
        }
        region_manager = RegionManager(configs)
        placement_policy = PlacementPolicy(region_manager=region_manager)
        budget = RemapBudget(
            max_blocks_per_cycle=10,
            max_bytes_per_cycle=1024 * 1024,
        )
        return RemapPlanner(
            region_manager=region_manager,
            placement_policy=placement_policy,
            budget=budget,
        )

    def test_plan_remap_cycle(self, remap_planner):
        """Test planning a remap cycle."""
        # Add some blocks
        remap_planner.region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.COLD,
        )
        
        operations = remap_planner.plan_remap_cycle()
        
        # Operations should be within budget
        assert len(operations) <= remap_planner.budget.max_blocks_per_cycle

    def test_execute_remap_cycle(self, remap_planner):
        """Test executing a remap cycle."""
        remap_planner.region_manager.add_block(
            block_id=1,
            chunk_key=12345,
            block_bytes=1024,
            token_range=(0, 100),
            initial_region=CacheRegion.COLD,
        )
        
        result = remap_planner.execute_remap_cycle()
        
        assert result.latency_ms >= 0

    def test_should_run_remap(self, remap_planner):
        """Test remap scheduling conditions."""
        # Should not run with low idle time
        assert not remap_planner.should_run_remap(idle_time_ms=10)
        
        # Should run with sufficient idle time
        assert remap_planner.should_run_remap(idle_time_ms=100)


class TestLAPCoordinator:
    """Tests for LAPCoordinator."""

    @pytest.fixture
    def lap_coordinator(self):
        """Create a LAP coordinator for testing."""
        from lmcache.v1.lap.lap_coordinator import LAPConfig
        config = LAPConfig(
            sink_max_blocks=10,
            local_max_blocks=100,
            cold_max_blocks=1000,
            enable_background_remap=False,  # Disable for tests
        )
        return LAPCoordinator(config)

    def test_register_block(self, lap_coordinator):
        """Test registering a block."""
        metadata = lap_coordinator.register_block(
            block_id=1,
            chunk_key=12345,
            token_range=(0, 100),
            block_bytes=1024,
        )
        
        assert metadata is not None
        assert metadata.block_id == 1

    def test_unregister_block(self, lap_coordinator):
        """Test unregistering a block."""
        lap_coordinator.register_block(
            block_id=1,
            chunk_key=12345,
            token_range=(0, 100),
            block_bytes=1024,
        )
        
        removed = lap_coordinator.unregister_block(1)
        
        assert removed is not None
        assert lap_coordinator.get_block_metadata(1) is None

    def test_record_access(self, lap_coordinator):
        """Test recording access."""
        lap_coordinator.register_block(
            block_id=1,
            chunk_key=12345,
            token_range=(0, 100),
            block_bytes=1024,
        )
        
        lap_coordinator.record_access(1)
        metadata = lap_coordinator.get_block_metadata(1)
        
        assert metadata.access_count == 1

    def test_system_prompt_to_sink(self, lap_coordinator):
        """Test that system prompts go to Sink region."""
        metadata = lap_coordinator.register_block(
            block_id=1,
            chunk_key=12345,
            token_range=(0, 100),
            block_bytes=1024,
            is_system_prompt=True,
        )
        
        assert metadata.region == CacheRegion.SINK

    def test_evict_for_space(self, lap_coordinator):
        """Test evicting for space."""
        # Add blocks
        for i in range(5):
            lap_coordinator.register_block(
                block_id=i,
                chunk_key=12345 + i,
                token_range=(i * 100, (i + 1) * 100),
                block_bytes=1024,
            )
        
        result = lap_coordinator.evict_for_space(num_blocks=2)
        
        assert result.num_evicted == 2

    def test_pin_block(self, lap_coordinator):
        """Test pinning a block."""
        lap_coordinator.register_block(
            block_id=1,
            chunk_key=12345,
            token_range=(0, 100),
            block_bytes=1024,
        )
        
        success = lap_coordinator.pin_block(1)
        
        assert success
        metadata = lap_coordinator.get_block_metadata(1)
        assert metadata.is_pinned

    def test_get_metrics(self, lap_coordinator):
        """Test getting metrics."""
        lap_coordinator.register_block(
            block_id=1,
            chunk_key=12345,
            token_range=(0, 100),
            block_bytes=1024,
        )
        
        metrics = lap_coordinator.get_metrics()
        
        assert metrics.total_blocks >= 1
        assert metrics.total_bytes >= 1024

    def test_on_rpu_hit(self, lap_coordinator):
        """Test RPU hit handling."""
        # Register a block in COLD region
        lap_coordinator.register_block(
            block_id=1,
            chunk_key=12345,
            token_range=(0, 100),
            block_bytes=1024,
            is_system_prompt=False,
        )
        
        # Record many accesses to make it promotable
        for _ in range(10):
            lap_coordinator.record_access(1)
        
        # Trigger RPU hit
        promoted = lap_coordinator.on_rpu_hit([1])
        
        # Block should potentially be promoted
        # (depends on score thresholds)
        assert isinstance(promoted, list)
