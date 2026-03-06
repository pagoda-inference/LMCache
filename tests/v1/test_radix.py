# SPDX-License-Identifier: Apache-2.0
"""
Tests for the LMCache v1 Radix Module.

This test suite covers:
1. Radix tree operations
2. Prefix index functionality
3. Reference counting
4. Prefix merging
"""

# Standard
import pytest
from typing import Tuple

# First Party
from lmcache.v1.radix.radix_tree import (
    RadixTree,
    RadixNode,
    PrefixMatch,
)
from lmcache.v1.radix.ref_count import (
    RefCountManager,
    BlockRef,
    RefCountPolicy,
)
from lmcache.v1.radix.prefix_index import (
    RadixPrefixIndex,
    IndexConfig,
    IndexStats,
    BatchPrefixResult,
)
from lmcache.v1.radix.prefix_merger import (
    PrefixMerger,
    MergeConfig,
    MergeStrategy,
    MergeResult,
    MergeCandidate,
)


class TestRadixTree:
    """Tests for RadixTree operations."""
    
    def test_basic_insert(self):
        """Test basic insert operation."""
        tree = RadixTree()
        
        # Insert a simple sequence
        node = tree.insert([1, 2, 3, 4, 5])
        
        assert node is not None
        assert tree.node_count > 1
        assert tree.total_tokens == 5
    
    def test_insert_with_kv_blocks(self):
        """Test insert with KV blocks."""
        tree = RadixTree()
        
        node = tree.insert([1, 2, 3, 4, 5], kv_blocks=[100, 101])
        
        assert node.has_kv
        assert len(node.kv_blocks) == 2
        assert tree.total_blocks == 2
    
    def test_shared_prefix(self):
        """Test that shared prefixes are handled correctly."""
        tree = RadixTree()
        
        # Insert two sequences with shared prefix
        node1 = tree.insert([1, 2, 3, 4, 5], kv_blocks=[100])
        node2 = tree.insert([1, 2, 3, 6, 7], kv_blocks=[101])
        
        # Both should be inserted
        assert tree.total_blocks == 2
        
        # Find prefix match for second sequence
        match = tree.find_longest_prefix([1, 2, 3, 6, 7, 8, 9])
        
        assert match.has_match
        assert match.matched_length == 5
    
    def test_find_exact_match(self):
        """Test finding an exact match."""
        tree = RadixTree()
        
        tree.insert([1, 2, 3, 4, 5], kv_blocks=[100])
        
        match = tree.find_longest_prefix([1, 2, 3, 4, 5])
        
        assert match.has_match
        assert match.is_exact
        assert match.matched_length == 5
    
    def test_find_partial_match(self):
        """Test finding a partial match."""
        tree = RadixTree()
        
        tree.insert([1, 2, 3, 4, 5], kv_blocks=[100])
        
        match = tree.find_longest_prefix([1, 2, 3, 4, 5, 6, 7])
        
        assert match.has_match
        assert not match.is_exact
        assert match.matched_length == 5
        assert match.remaining_tokens == (6, 7)
    
    def test_find_no_match(self):
        """Test when there is no match."""
        tree = RadixTree()
        
        tree.insert([1, 2, 3, 4, 5], kv_blocks=[100])
        
        match = tree.find_longest_prefix([6, 7, 8, 9])
        
        assert not match.has_match
        assert match.matched_length == 0
    
    def test_remove(self):
        """Test removing a sequence."""
        tree = RadixTree()
        
        tree.insert([1, 2, 3, 4, 5], kv_blocks=[100])
        
        # Remove the sequence
        result = tree.remove([1, 2, 3, 4, 5])
        
        assert result
        
        # Should not find anymore
        match = tree.find_longest_prefix([1, 2, 3, 4, 5])
        assert not match.has_match
    
    def test_reference_counting(self):
        """Test reference counting on nodes."""
        tree = RadixTree()
        
        # Insert same sequence twice (increment ref)
        node1 = tree.insert([1, 2, 3, 4, 5], increment_ref=True)
        node2 = tree.insert([1, 2, 3, 4, 5], increment_ref=True)
        
        # Should be the same node
        assert node1 is node2
        assert node1.ref_count == 2
    
    def test_node_split(self):
        """Test that nodes are split correctly."""
        tree = RadixTree()
        
        # Insert sequence
        tree.insert([1, 2, 3, 4, 5])
        
        # Insert overlapping sequence that requires split
        tree.insert([1, 2, 3, 6, 7])
        
        # Both sequences should be findable
        match1 = tree.find_longest_prefix([1, 2, 3, 4, 5])
        match2 = tree.find_longest_prefix([1, 2, 3, 6, 7])
        
        assert match1.is_exact
        assert match2.is_exact
    
    def test_get_stats(self):
        """Test getting tree statistics."""
        tree = RadixTree()
        
        tree.insert([1, 2, 3, 4, 5], kv_blocks=[100])
        tree.insert([1, 2, 3, 6, 7], kv_blocks=[101])
        
        stats = tree.get_stats()
        
        assert stats["total_blocks"] == 2
        assert stats["total_tokens"] > 0
    
    def test_clear(self):
        """Test clearing the tree."""
        tree = RadixTree()
        
        tree.insert([1, 2, 3, 4, 5], kv_blocks=[100])
        tree.clear()
        
        assert tree.node_count == 1  # Only root
        assert tree.total_blocks == 0


class TestRefCountManager:
    """Tests for reference counting manager."""
    
    def test_register_block(self):
        """Test registering a block."""
        manager = RefCountManager()
        
        block_ref = manager.register_block(100, size_bytes=4096)
        
        assert block_ref.block_id == 100
        assert block_ref.size_bytes == 4096
        assert manager.block_count == 1
    
    def test_increment_decrement_ref(self):
        """Test incrementing and decrementing references."""
        manager = RefCountManager()
        
        manager.register_block(100)
        
        # Increment
        new_count = manager.increment_ref(100)
        assert new_count == 1
        assert manager.is_block_in_use(100)
        
        # Decrement
        new_count = manager.decrement_ref(100)
        assert new_count == 0
        assert not manager.is_block_in_use(100)
    
    def test_eviction_candidates(self):
        """Test getting eviction candidates."""
        manager = RefCountManager(policy=RefCountPolicy.BALANCED)
        
        # Register blocks
        manager.register_block(100)
        manager.register_block(101)
        manager.register_block(102)
        
        # Block 100 has a reference
        manager.increment_ref(100)
        
        # Blocks 101 and 102 are not in use
        # They should be candidates for eviction (if idle time is met)
        candidates = manager.get_eviction_candidates(
            max_count=10,
            min_idle_seconds=0,
        )
        
        # 101 and 102 should be candidates (100 is in use)
        assert 100 not in candidates
        assert len(candidates) == 2
    
    def test_batch_operations(self):
        """Test batch increment/decrement."""
        manager = RefCountManager()
        
        manager.register_block(100)
        manager.register_block(101)
        
        # Batch increment
        results = manager.batch_increment_refs([100, 101])
        assert results[100] == 1
        assert results[101] == 1
        
        # Batch decrement
        results = manager.batch_decrement_refs([100, 101])
        assert results[100] == 0
        assert results[101] == 0
    
    def test_get_stats(self):
        """Test getting statistics."""
        manager = RefCountManager()
        
        manager.register_block(100, size_bytes=4096)
        manager.register_block(101, size_bytes=4096)
        manager.increment_ref(100)
        
        stats = manager.get_stats()
        
        assert stats["block_count"] == 2
        assert stats["total_refs"] == 1
        assert stats["total_size_bytes"] == 8192


class TestRadixPrefixIndex:
    """Tests for radix prefix index."""
    
    def test_index_request(self):
        """Test indexing a request."""
        index = RadixPrefixIndex()
        
        node = index.index_request(1, [1, 2, 3, 4, 5], kv_blocks=[100])
        
        assert node is not None
        assert index.stats.total_entries == 1
    
    def test_find_prefix(self):
        """Test finding a prefix."""
        index = RadixPrefixIndex()
        
        index.index_request(1, [1, 2, 3, 4, 5], kv_blocks=[100])
        
        match = index.find_prefix([1, 2, 3, 4, 5, 6, 7])
        
        assert match.has_match
        assert match.matched_length == 5
    
    def test_find_batch_prefixes(self):
        """Test finding batch prefixes."""
        index = RadixPrefixIndex()
        
        # Index some requests
        index.index_request(1, [1, 2, 3, 4, 5], kv_blocks=[100])
        index.index_request(2, [1, 2, 3, 6, 7], kv_blocks=[101])
        
        # Find prefixes for a batch
        results = index.find_batch_prefixes([
            ([1, 2, 3, 4, 5, 10], 3),
            ([1, 2, 3, 6, 7, 11], 4),
        ])
        
        assert len(results) == 2
        assert results[0].match.has_match
        assert results[1].match.has_match
    
    def test_shared_prefix_detection(self):
        """Test detecting shared prefixes."""
        index = RadixPrefixIndex()
        
        # Index requests with shared prefix
        index.index_request(1, [1, 2, 3, 4, 5])
        index.index_request(2, [1, 2, 3, 4, 5])  # Same prefix
        
        shared = index.get_shared_prefixes()
        
        assert len(shared) == 1
    
    def test_remove_request(self):
        """Test removing a request."""
        index = RadixPrefixIndex()
        
        index.index_request(1, [1, 2, 3, 4, 5])
        
        result = index.remove_request(1)
        
        assert result
        assert index.stats.total_entries == 0
    
    def test_batch_sharing_summary(self):
        """Test getting batch sharing summary."""
        index = RadixPrefixIndex()
        
        index.index_request(1, [1, 2, 3, 4, 5])
        index.index_request(2, [1, 2, 3, 4, 5])  # Shared
        index.index_request(3, [6, 7, 8, 9, 10])  # Unique
        
        summary = index.get_batch_sharing_summary()
        
        assert summary["total_requests"] == 3
        assert summary["shared_prefixes"] >= 1


class TestPrefixMerger:
    """Tests for prefix merger."""
    
    def test_compute_similarity(self):
        """Test similarity computation."""
        merger = PrefixMerger()
        
        # Identical prefixes
        sim = merger.compute_similarity([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
        assert sim == 1.0
        
        # Completely different
        sim = merger.compute_similarity([1, 2, 3], [4, 5, 6])
        assert sim < 0.3
        
        # Common prefix
        sim = merger.compute_similarity([1, 2, 3, 4, 5], [1, 2, 3, 6, 7])
        assert sim > 0.5
    
    def test_find_common_prefix(self):
        """Test finding common prefix."""
        merger = PrefixMerger()
        
        common = merger.find_common_prefix([1, 2, 3, 4, 5], [1, 2, 3, 6, 7])
        
        assert common == (1, 2, 3)
    
    def test_find_merge_candidates(self):
        """Test finding merge candidates."""
        config = MergeConfig(
            similarity_threshold=0.5,
            min_prefix_length=3,
        )
        merger = PrefixMerger(config=config)
        
        prefixes = [
            (1, 2, 3, 4, 5, 6),
            (1, 2, 3, 7, 8, 9),
            (10, 11, 12, 13, 14),
        ]
        
        candidates = merger.find_merge_candidates(prefixes)
        
        # Should find that first two share a prefix
        assert len(candidates) >= 1
        assert candidates[0].similarity >= 0.5
    
    def test_merge_prefixes(self):
        """Test merging prefixes."""
        merger = PrefixMerger()
        
        candidate = MergeCandidate(
            prefix_a=(1, 2, 3, 4, 5),
            prefix_b=(1, 2, 3, 6, 7),
            similarity=0.8,
            common_prefix=(1, 2, 3),
            merge_benefit=0.5,
        )
        
        result = merger.merge_prefixes(candidate)
        
        assert result.was_merged
        assert result.merged_prefix == (1, 2, 3)
    
    def test_analyze_prefix_set(self):
        """Test analyzing a prefix set."""
        merger = PrefixMerger()
        
        prefixes = [
            tuple(range(100)),  # Long prefix
            tuple(range(100)),  # Duplicate
            tuple(range(50, 150)),  # Partial overlap
        ]
        
        analysis = merger.analyze_prefix_set(prefixes)
        
        assert analysis["count"] == 3
        assert analysis["merge_candidates"] >= 1
    
    def test_estimate_memory_savings(self):
        """Test estimating memory savings."""
        merger = PrefixMerger(block_size=16)
        
        prefixes = [
            tuple(range(100)),
            tuple(range(100)),  # Duplicate - can save
        ]
        
        savings = merger.estimate_memory_savings(prefixes)
        
        assert savings["total_blocks"] > 0
        assert savings["merge_candidates"] >= 1


class TestIntegration:
    """Integration tests for the radix module."""
    
    def test_full_workflow(self):
        """Test a complete workflow with all components."""
        # Create components
        tree = RadixTree(block_size=256)
        ref_manager = RefCountManager()
        index = RadixPrefixIndex()
        merger = PrefixMerger()
        
        # Simulate batch of requests
        requests = [
            ([1, 2, 3, 4, 5] * 100, 1),  # Shared system prompt
            ([1, 2, 3, 4, 5] * 100 + [6, 7, 8], 2),  # Same system prompt
            ([1, 2, 3, 4, 5] * 100 + [9, 10, 11], 3),  # Same system prompt
        ]
        
        # Index requests
        for tokens, req_id in requests:
            index.index_request(req_id, tokens)
        
        # Check sharing
        summary = index.get_batch_sharing_summary()
        assert summary["shared_prefixes"] >= 1
        
        # Find merge candidates
        all_prefixes = [tuple(t) for t, _ in requests]
        candidates = merger.find_merge_candidates(all_prefixes)
        
        # Should find merge candidates
        assert len(candidates) >= 1
    
    def test_radix_tree_with_ref_count(self):
        """Test radix tree with reference counting integration."""
        tree = RadixTree()
        ref_manager = RefCountManager()
        
        # Insert and register blocks
        tokens = [1, 2, 3, 4, 5]
        kv_blocks = [100, 101]
        
        node = tree.insert(tokens, kv_blocks=kv_blocks)
        
        # Register blocks with ref manager
        for block_id in kv_blocks:
            ref_manager.register_block(block_id)
            ref_manager.increment_ref(block_id)
        
        # Check state
        assert ref_manager.active_refs == 2
        
        # Release references
        for block_id in kv_blocks:
            ref_manager.decrement_ref(block_id)
        
        assert ref_manager.active_refs == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
