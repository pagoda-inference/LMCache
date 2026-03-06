# SPDX-License-Identifier: Apache-2.0
"""
Radix-based Prefix Index for Batch-Internal KV Sharing.

This module provides an efficient prefix index for finding shared
prefixes within a batch of requests, similar to SGLang's Radix Attention.

Key features:
1. O(k) prefix lookup for batch requests
2. Automatic prefix sharing detection
3. Integration with LMCache storage tiers
"""

# Standard
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Set
import time
import threading

# First Party
from lmcache.v1.radix.radix_tree import RadixTree, RadixNode, PrefixMatch


@dataclass
class IndexConfig:
    """
    Configuration for the radix prefix index.
    
    Attributes:
        block_size: Number of tokens per KV block
        enable_auto_merge: Whether to automatically merge similar prefixes
        merge_threshold: Minimum similarity for merging (0.0 - 1.0)
        max_index_size: Maximum number of entries in the index
        gc_interval_seconds: Interval for garbage collection
    """
    block_size: int = 256
    enable_auto_merge: bool = True
    merge_threshold: float = 0.8
    max_index_size: int = 100000
    gc_interval_seconds: float = 60.0


@dataclass
class IndexStats:
    """
    Statistics for the prefix index.
    
    Attributes:
        total_entries: Total number of indexed entries
        total_prefixes: Total number of unique prefixes
        shared_prefixes: Number of prefixes shared by multiple requests
        avg_prefix_length: Average prefix length
        hit_rate: Cache hit rate
        lookup_count: Total number of lookups
        hit_count: Number of cache hits
    """
    total_entries: int = 0
    total_prefixes: int = 0
    shared_prefixes: int = 0
    avg_prefix_length: float = 0.0
    hit_rate: float = 0.0
    lookup_count: int = 0
    hit_count: int = 0
    
    def update_hit_rate(self):
        """Update the hit rate based on current counts."""
        self.hit_rate = (
            self.hit_count / self.lookup_count
            if self.lookup_count > 0 else 0.0
        )


@dataclass
class BatchPrefixResult:
    """
    Result of batch prefix matching.
    
    Attributes:
        request_id: The request identifier
        match: The prefix match result
        shared_with: Other requests sharing this prefix
        reuse_ratio: Ratio of reused tokens
    """
    request_id: int
    match: PrefixMatch
    shared_with: List[int] = field(default_factory=list)
    reuse_ratio: float = 0.0
    
    @property
    def has_shared_prefix(self) -> bool:
        """Check if this prefix is shared with other requests."""
        return len(self.shared_with) > 0


class RadixPrefixIndex:
    """
    Radix-based prefix index for batch-internal KV sharing.
    
    This class provides:
    1. Efficient prefix lookup for batch requests
    2. Detection of shared prefixes across requests
    3. Integration with LMCache storage tiers
    
    Usage:
        index = RadixPrefixIndex()
        
        # Index a request
        index.index_request(1, [1, 2, 3, 4, 5], kv_blocks=[100, 101])
        
        # Find shared prefixes in a batch
        results = index.find_batch_prefixes([
            ([1, 2, 3, 4, 5, 6], 2),
            ([1, 2, 3, 7, 8], 3),
        ])
        
        # Get statistics
        stats = index.get_stats()
    """
    
    def __init__(self, config: Optional[IndexConfig] = None):
        """
        Initialize the prefix index.
        
        Args:
            config: Configuration for the index
        """
        self.config = config or IndexConfig()
        self._tree = RadixTree(block_size=self.config.block_size)
        self._lock = threading.RLock()
        
        # Request tracking
        self._request_prefixes: Dict[int, Tuple[Tuple[int, ...], List[int]]] = {}
        self._prefix_requests: Dict[Tuple[int, ...], Set[int]] = {}
        
        # Statistics
        self._stats = IndexStats()
        self._last_gc_time = time.time()
    
    @property
    def stats(self) -> IndexStats:
        """Get current statistics."""
        return self._stats
    
    @property
    def tree(self) -> RadixTree:
        """Get the underlying radix tree."""
        return self._tree
    
    def index_request(
        self,
        request_id: int,
        tokens: Sequence[int],
        kv_blocks: Optional[List[int]] = None,
    ) -> RadixNode:
        """
        Index a request's token sequence.
        
        Args:
            request_id: Unique identifier for the request
            tokens: Token sequence
            kv_blocks: Associated KV block IDs
            
        Returns:
            The radix tree node for this sequence
        """
        tokens = tuple(tokens)
        kv_blocks = kv_blocks or []
        
        with self._lock:
            # Remove existing entry if any
            if request_id in self._request_prefixes:
                self._remove_request(request_id)
            
            # Insert into radix tree
            node = self._tree.insert(tokens, kv_blocks, increment_ref=True)
            
            # Track request -> prefix mapping
            self._request_prefixes[request_id] = (tokens, kv_blocks)
            
            # Track prefix -> requests mapping (for sharing detection)
            if tokens not in self._prefix_requests:
                self._prefix_requests[tokens] = set()
            self._prefix_requests[tokens].add(request_id)
            
            # Update statistics
            self._stats.total_entries = len(self._request_prefixes)
            self._stats.total_prefixes = self._tree.node_count
            self._update_shared_count()
            
            return node
    
    def _remove_request(self, request_id: int) -> None:
        """Remove a request from the index."""
        if request_id not in self._request_prefixes:
            return
        
        tokens, kv_blocks = self._request_prefixes[request_id]
        
        # Remove from prefix -> requests mapping
        if tokens in self._prefix_requests:
            self._prefix_requests[tokens].discard(request_id)
            if not self._prefix_requests[tokens]:
                del self._prefix_requests[tokens]
        
        # Remove from radix tree
        self._tree.remove(tokens, decrement_ref=True)
        
        # Remove from request -> prefix mapping
        del self._request_prefixes[request_id]
    
    def _update_shared_count(self) -> None:
        """Update the shared prefix count."""
        count = 0
        for requests in self._prefix_requests.values():
            if len(requests) > 1:
                count += 1
        self._stats.shared_prefixes = count
    
    def find_prefix(
        self,
        tokens: Sequence[int],
    ) -> PrefixMatch:
        """
        Find the longest prefix match for a token sequence.
        
        Args:
            tokens: Token sequence to match
            
        Returns:
            PrefixMatch result
        """
        with self._lock:
            self._stats.lookup_count += 1
            
            match = self._tree.find_longest_prefix(tokens)
            
            if match.has_match:
                self._stats.hit_count += 1
            
            self._stats.update_hit_rate()
            return match
    
    def find_batch_prefixes(
        self,
        requests: Sequence[Tuple[Sequence[int], int]],
    ) -> List[BatchPrefixResult]:
        """
        Find shared prefixes across a batch of requests.
        
        This is the core function for batch-internal KV sharing,
        detecting which requests can share prefixes.
        
        Args:
            requests: List of (tokens, request_id) tuples
            
        Returns:
            List of BatchPrefixResult for each request
        """
        results = []
        # matched_prefix_tokens -> request_ids
        prefix_to_requests: Dict[Tuple[int, ...], List[int]] = {}
        request_tokens_map = {rid: tuple(tokens) for tokens, rid in requests}
        
        with self._lock:
            for tokens, request_id in requests:
                match = self._tree.find_longest_prefix(tokens)
                
                # Track which requests share the same matched prefix.
                if match.matched_length > 0:
                    matched_prefix = tuple(tokens[: match.matched_length])
                    if matched_prefix not in prefix_to_requests:
                        prefix_to_requests[matched_prefix] = []
                    prefix_to_requests[matched_prefix].append(request_id)
                
                results.append(BatchPrefixResult(
                    request_id=request_id,
                    match=match,
                    reuse_ratio=match.matched_length / len(tokens) if tokens else 0.0,
                ))
            
            # Update shared_with for each result
            for result in results:
                if result.match.matched_length > 0:
                    req_tokens = request_tokens_map.get(result.request_id, ())
                    matched_prefix = req_tokens[: result.match.matched_length]
                    shared = prefix_to_requests.get(matched_prefix, [])
                    result.shared_with = [
                        rid for rid in shared if rid != result.request_id
                    ]
        
        return results
    
    def get_shared_prefixes(self) -> Dict[Tuple[int, ...], List[int]]:
        """
        Get all prefixes that are shared by multiple requests.
        
        Returns:
            Dict mapping prefix tokens to list of request IDs
        """
        with self._lock:
            result = {}
            for prefix, requests in self._prefix_requests.items():
                if len(requests) > 1:
                    result[prefix] = list(requests)
            return result
    
    def get_request_prefix(self, request_id: int) -> Optional[Tuple[Tuple[int, ...], List[int]]]:
        """
        Get the prefix for a specific request.
        
        Args:
            request_id: The request identifier
            
        Returns:
            Tuple of (tokens, kv_blocks) or None if not found
        """
        return self._request_prefixes.get(request_id)
    
    def remove_request(self, request_id: int) -> bool:
        """
        Remove a request from the index.
        
        Args:
            request_id: The request identifier
            
        Returns:
            True if the request was removed
        """
        with self._lock:
            if request_id not in self._request_prefixes:
                return False
            
            self._remove_request(request_id)
            self._stats.total_entries = len(self._request_prefixes)
            self._update_shared_count()
            return True
    
    def get_batch_sharing_summary(self) -> Dict[str, Any]:
        """
        Get a summary of prefix sharing in the current batch.
        
        Returns:
            Dict with sharing statistics
        """
        with self._lock:
            total_requests = len(self._request_prefixes)
            unique_prefixes = len(self._prefix_requests)
            shared_prefixes = sum(
                1 for requests in self._prefix_requests.values()
                if len(requests) > 1
            )
            requests_with_shared: Set[int] = set()
            shared_prefix_pairs = 0
            total_shared_tokens = 0

            request_items = list(self._request_prefixes.items())
            for i in range(len(request_items)):
                req_i, (tokens_i, _) = request_items[i]
                for j in range(i + 1, len(request_items)):
                    req_j, (tokens_j, _) = request_items[j]
                    common_len = self._common_prefix_len(tokens_i, tokens_j)
                    if common_len > 0:
                        shared_prefix_pairs += 1
                        total_shared_tokens += common_len
                        requests_with_shared.add(req_i)
                        requests_with_shared.add(req_j)
            
            # Calculate potential memory savings
            total_tokens = sum(len(tokens) for tokens, _ in self._request_prefixes.values())
            unique_tokens = sum(len(tokens) for tokens in self._prefix_requests.keys())
            saved_tokens = total_tokens - unique_tokens
            
            effective_shared_prefixes = max(shared_prefixes, shared_prefix_pairs)

            return {
                "total_requests": total_requests,
                "unique_prefixes": unique_prefixes,
                "shared_prefixes": effective_shared_prefixes,
                "sharing_ratio": (
                    effective_shared_prefixes / unique_prefixes
                    if unique_prefixes > 0
                    else 0
                ),
                "requests_with_shared": len(requests_with_shared),
                "total_tokens": total_tokens,
                "saved_tokens": saved_tokens,
                "savings_ratio": saved_tokens / total_tokens if total_tokens > 0 else 0,
                "avg_shared_prefix_len": (
                    total_shared_tokens / shared_prefix_pairs
                    if shared_prefix_pairs > 0
                    else 0.0
                ),
            }

    def _common_prefix_len(
        self, a: Sequence[int], b: Sequence[int]
    ) -> int:
        common = 0
        for x, y in zip(a, b):
            if x != y:
                break
            common += 1
        return common
    
    def run_gc(self, force: bool = False) -> int:
        """
        Run garbage collection to remove stale entries.
        
        Args:
            force: Force GC regardless of interval
            
        Returns:
            Number of entries removed
        """
        current_time = time.time()
        if not force and current_time - self._last_gc_time < self.config.gc_interval_seconds:
            return 0
        
        self._last_gc_time = current_time
        
        # Clean up empty or stale entries
        removed = 0
        
        with self._lock:
            # Get tree stats for comparison
            tree_stats = self._tree.get_stats()
            
            # If tree has significantly more nodes than requests, clean up
            if tree_stats["node_count"] > len(self._request_prefixes) * 2:
                # Force tree cleanup
                # This is a simplified GC - in production, would need more sophisticated logic
                pass
            
        return removed
    
    def clear(self) -> None:
        """Clear the entire index."""
        with self._lock:
            self._tree.clear()
            self._request_prefixes.clear()
            self._prefix_requests.clear()
            self._stats = IndexStats()
    
    def optimize(self) -> Dict[str, Any]:
        """
        Optimize the index structure.
        
        Returns:
            Dict with optimization results
        """
        with self._lock:
            before_stats = self._tree.get_stats()
            
            # Trigger cleanup in the radix tree
            # (In a full implementation, this could restructure the tree)
            
            after_stats = self._tree.get_stats()
            
            return {
                "before_nodes": before_stats["node_count"],
                "after_nodes": after_stats["node_count"],
                "before_tokens": before_stats["total_tokens"],
                "after_tokens": after_stats["total_tokens"],
            }
