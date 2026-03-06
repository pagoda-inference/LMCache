# SPDX-License-Identifier: Apache-2.0
"""
Automatic Prefix Merging for KV Cache Storage Efficiency.

This module implements intelligent prefix merging strategies to
maximize storage efficiency while maintaining lookup performance.

Key features:
1. Similarity-based prefix merging
2. Memory-aware merge decisions
3. Configurable merge policies
"""

# Standard
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Set
import time
import threading
from difflib import SequenceMatcher


class MergeStrategy(Enum):
    """Strategy for prefix merging."""
    GREEDY = "greedy"          # Merge whenever possible
    CONSERVATIVE = "conservative"  # Only merge high similarity
    COST_AWARE = "cost_aware"  # Consider memory vs compute tradeoff


@dataclass
class MergeConfig:
    """
    Configuration for prefix merging.
    
    Attributes:
        strategy: The merge strategy to use
        similarity_threshold: Minimum similarity for merging (0.0 - 1.0)
        min_prefix_length: Minimum prefix length to consider merging
        max_merge_size: Maximum size of merged prefix (in tokens)
        enable_partial_merge: Whether to allow partial prefix merging
        merge_interval_seconds: Interval between merge operations
    """
    strategy: MergeStrategy = MergeStrategy.COST_AWARE
    similarity_threshold: float = 0.8
    min_prefix_length: int = 64
    max_merge_size: int = 4096
    enable_partial_merge: bool = True
    merge_interval_seconds: float = 30.0


@dataclass
class MergeResult:
    """
    Result of a merge operation.
    
    Attributes:
        merged_prefix: The resulting merged prefix
        source_prefixes: The original prefixes that were merged
        saved_blocks: Number of KV blocks saved
        similarity: The similarity score of the merge
        merge_time_ms: Time taken for the merge operation
    """
    merged_prefix: Tuple[int, ...] = field(default_factory=tuple)
    source_prefixes: List[Tuple[int, ...]] = field(default_factory=list)
    saved_blocks: int = 0
    similarity: float = 0.0
    merge_time_ms: float = 0.0
    
    @property
    def was_merged(self) -> bool:
        """Check if a merge actually occurred."""
        return len(self.source_prefixes) > 1


@dataclass
class MergeCandidate:
    """
    A candidate for prefix merging.
    
    Attributes:
        prefix_a: First prefix
        prefix_b: Second prefix
        similarity: Similarity score
        common_prefix: The common prefix portion
        merge_benefit: Estimated benefit of merging
    """
    prefix_a: Tuple[int, ...]
    prefix_b: Tuple[int, ...]
    similarity: float
    common_prefix: Tuple[int, ...]
    merge_benefit: float = 0.0
    
    def __lt__(self, other: "MergeCandidate") -> bool:
        """Compare by merge benefit (for sorting)."""
        return self.merge_benefit < other.merge_benefit


class PrefixMerger:
    """
    Automatic prefix merger for KV cache storage efficiency.
    
    This class provides:
    1. Similarity detection between prefixes
    2. Optimal merge candidate selection
    3. Memory-aware merge decisions
    
    Usage:
        merger = PrefixMerger(config)
        
        # Find merge candidates
        candidates = merger.find_merge_candidates([
            (1, 2, 3, 4, 5, 6),
            (1, 2, 3, 7, 8, 9),
            (1, 2, 3, 4, 5, 10),
        ])
        
        # Perform merge
        result = merger.merge_prefixes(candidates[0])
        
        # Get merge statistics
        stats = merger.get_stats()
    """
    
    def __init__(
        self,
        config: Optional[MergeConfig] = None,
        block_size: int = 256,
    ):
        """
        Initialize the prefix merger.
        
        Args:
            config: Configuration for merging
            block_size: Number of tokens per KV block
        """
        self.config = config or MergeConfig()
        self.block_size = block_size
        self._lock = threading.RLock()
        
        # Statistics
        self._total_merges = 0
        self._total_blocks_saved = 0
        self._total_merge_time_ms = 0.0
        self._last_merge_time = time.time()
    
    def compute_similarity(
        self,
        prefix_a: Sequence[int],
        prefix_b: Sequence[int],
    ) -> float:
        """
        Compute similarity between two prefixes.
        
        Uses a combination of:
        1. Common prefix length ratio
        2. Token-level similarity (using SequenceMatcher)
        
        Args:
            prefix_a: First prefix
            prefix_b: Second prefix
            
        Returns:
            Similarity score (0.0 - 1.0)
        """
        if not prefix_a or not prefix_b:
            return 0.0
        
        # Compute common prefix length
        common_len = 0
        for a, b in zip(prefix_a, prefix_b):
            if a == b:
                common_len += 1
            else:
                break
        
        # Common prefix ratio
        common_ratio = common_len / max(len(prefix_a), len(prefix_b))
        
        # Overall similarity using SequenceMatcher
        # This captures both prefix and general similarity
        overall_similarity = SequenceMatcher(
            None,
            list(prefix_a),
            list(prefix_b),
        ).ratio()
        
        # Weight common prefix more heavily
        return 0.7 * common_ratio + 0.3 * overall_similarity
    
    def find_common_prefix(
        self,
        prefix_a: Sequence[int],
        prefix_b: Sequence[int],
    ) -> Tuple[int, ...]:
        """
        Find the common prefix between two sequences.
        
        Args:
            prefix_a: First prefix
            prefix_b: Second prefix
            
        Returns:
            The common prefix as a tuple
        """
        common = []
        for a, b in zip(prefix_a, prefix_b):
            if a == b:
                common.append(a)
            else:
                break
        return tuple(common)
    
    def find_merge_candidates(
        self,
        prefixes: Sequence[Tuple[int, ...]],
        max_candidates: int = 10,
    ) -> List[MergeCandidate]:
        """
        Find the best merge candidates from a list of prefixes.
        
        Args:
            prefixes: List of prefixes to analyze
            max_candidates: Maximum number of candidates to return
            
        Returns:
            List of MergeCandidate sorted by benefit (descending)
        """
        candidates = []
        n = len(prefixes)
        
        # Compare all pairs
        for i in range(n):
            for j in range(i + 1, n):
                prefix_a = prefixes[i]
                prefix_b = prefixes[j]
                
                if len(prefix_a) < self.config.min_prefix_length:
                    continue
                if len(prefix_b) < self.config.min_prefix_length:
                    continue
                
                similarity = self.compute_similarity(prefix_a, prefix_b)
                
                if similarity >= self.config.similarity_threshold:
                    common = self.find_common_prefix(prefix_a, prefix_b)
                    
                    # Calculate merge benefit
                    benefit = self._calculate_merge_benefit(
                        prefix_a, prefix_b, common, similarity
                    )
                    
                    candidates.append(MergeCandidate(
                        prefix_a=prefix_a,
                        prefix_b=prefix_b,
                        similarity=similarity,
                        common_prefix=common,
                        merge_benefit=benefit,
                    ))
        
        # Sort by benefit (descending)
        candidates.sort(reverse=True, key=lambda c: c.merge_benefit)
        
        return candidates[:max_candidates]
    
    def _calculate_merge_benefit(
        self,
        prefix_a: Tuple[int, ...],
        prefix_b: Tuple[int, ...],
        common: Tuple[int, ...],
        similarity: float,
    ) -> float:
        """
        Calculate the benefit of merging two prefixes.
        
        Higher benefit = better merge candidate.
        
        Args:
            prefix_a: First prefix
            prefix_b: Second prefix
            common: Common prefix
            similarity: Similarity score
            
        Returns:
            Benefit score (higher is better)
        """
        if not common:
            return 0.0
        
        # Estimate saved blocks
        common_blocks = len(common) // self.block_size
        unique_a_blocks = (len(prefix_a) - len(common)) // self.block_size
        unique_b_blocks = (len(prefix_b) - len(common)) // self.block_size
        
        # Without merge: total blocks = blocks(a) + blocks(b)
        # With merge: total blocks = common_blocks + unique_a + unique_b
        # Saved = common_blocks (from deduplication)
        saved_blocks = max(0, common_blocks)
        
        # Benefit = saved_blocks * similarity (quality factor)
        # Also factor in the absolute prefix lengths
        benefit = saved_blocks * similarity * (len(common) / 1000.0)
        
        return benefit
    
    def merge_prefixes(
        self,
        candidate: MergeCandidate,
    ) -> MergeResult:
        """
        Merge two prefixes based on the candidate.
        
        Args:
            candidate: The merge candidate
            
        Returns:
            MergeResult with the merged prefix
        """
        start_time = time.perf_counter()
        
        with self._lock:
            # For now, the "merged" prefix is the common prefix
            # In a full implementation, this could create a shared prefix
            # with separate suffixes
            
            merged = candidate.common_prefix
            
            # Calculate saved blocks
            common_blocks = len(merged) // self.block_size
            saved_blocks = common_blocks
            
            # Update statistics
            self._total_merges += 1
            self._total_blocks_saved += saved_blocks
            self._last_merge_time = time.time()
            
            merge_time_ms = (time.perf_counter() - start_time) * 1000
            self._total_merge_time_ms += merge_time_ms
            
            return MergeResult(
                merged_prefix=merged,
                source_prefixes=[candidate.prefix_a, candidate.prefix_b],
                saved_blocks=saved_blocks,
                similarity=candidate.similarity,
                merge_time_ms=merge_time_ms,
            )
    
    def batch_merge(
        self,
        prefixes: Sequence[Tuple[int, ...]],
        max_merges: int = 5,
    ) -> List[MergeResult]:
        """
        Perform multiple merges on a set of prefixes.
        
        Args:
            prefixes: List of prefixes to merge
            max_merges: Maximum number of merges to perform
            
        Returns:
            List of MergeResult for each merge
        """
        results = []
        remaining = list(prefixes)
        
        while len(results) < max_merges and len(remaining) >= 2:
            candidates = self.find_merge_candidates(remaining, max_candidates=1)
            
            if not candidates:
                break
            
            candidate = candidates[0]
            result = self.merge_prefixes(candidate)
            
            if result.was_merged:
                results.append(result)
                
                # Update remaining prefixes
                # Remove merged prefixes and add the merged result
                if candidate.prefix_a in remaining:
                    remaining.remove(candidate.prefix_a)
                if candidate.prefix_b in remaining:
                    remaining.remove(candidate.prefix_b)
                remaining.append(result.merged_prefix)
        
        return results
    
    def analyze_prefix_set(
        self,
        prefixes: Sequence[Tuple[int, ...]],
    ) -> Dict[str, Any]:
        """
        Analyze a set of prefixes for merge potential.
        
        Args:
            prefixes: List of prefixes to analyze
            
        Returns:
            Dict with analysis results
        """
        if not prefixes:
            return {
                "count": 0,
                "avg_length": 0,
                "potential_savings": 0,
                "merge_candidates": 0,
            }
        
        # Basic stats
        total_tokens = sum(len(p) for p in prefixes)
        avg_length = total_tokens / len(prefixes)
        
        # Find merge candidates
        candidates = self.find_merge_candidates(prefixes)
        
        # Estimate potential savings
        potential_savings = sum(c.merge_benefit for c in candidates)
        
        # Count unique prefix starters (first few tokens)
        starters = set()
        for p in prefixes:
            if len(p) >= 3:
                starters.add(p[:3])
            elif p:
                starters.add(p)
        
        return {
            "count": len(prefixes),
            "total_tokens": total_tokens,
            "avg_length": avg_length,
            "unique_starters": len(starters),
            "potential_savings": potential_savings,
            "merge_candidates": len(candidates),
            "top_similarity": candidates[0].similarity if candidates else 0,
            "similarity_threshold": self.config.similarity_threshold,
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get merger statistics."""
        with self._lock:
            avg_merge_time = (
                self._total_merge_time_ms / self._total_merges
                if self._total_merges > 0 else 0
            )
            
            return {
                "total_merges": self._total_merges,
                "total_blocks_saved": self._total_blocks_saved,
                "avg_merge_time_ms": avg_merge_time,
                "last_merge_time": self._last_merge_time,
            }
    
    def should_merge(self, prefix_a: Tuple[int, ...], prefix_b: Tuple[int, ...]) -> bool:
        """
        Check if two prefixes should be merged.
        
        Args:
            prefix_a: First prefix
            prefix_b: Second prefix
            
        Returns:
            True if they should be merged
        """
        if len(prefix_a) < self.config.min_prefix_length:
            return False
        if len(prefix_b) < self.config.min_prefix_length:
            return False
        
        similarity = self.compute_similarity(prefix_a, prefix_b)
        return similarity >= self.config.similarity_threshold
    
    def estimate_memory_savings(
        self,
        prefixes: Sequence[Tuple[int, ...]],
    ) -> Dict[str, Any]:
        """
        Estimate memory savings from merging prefixes.
        
        Args:
            prefixes: List of prefixes to analyze
            
        Returns:
            Dict with memory savings estimates
        """
        # Find all merge candidates
        candidates = self.find_merge_candidates(prefixes)
        
        # Calculate potential savings
        total_tokens = sum(len(p) for p in prefixes)
        total_blocks = sum(len(p) // self.block_size for p in prefixes)
        
        saved_blocks = 0
        merged_tokens = set()
        
        for candidate in candidates:
            # Only count each prefix once
            if candidate.prefix_a not in merged_tokens and \
               candidate.prefix_b not in merged_tokens:
                saved_blocks += len(candidate.common_prefix) // self.block_size
                merged_tokens.add(candidate.prefix_a)
                merged_tokens.add(candidate.prefix_b)
        
        # Estimate bytes saved (assuming float16 KV cache)
        bytes_per_token = 2 * 2 * 4096  # float16 * K+V * hidden_dim (approximate)
        saved_bytes = saved_blocks * self.block_size * bytes_per_token
        
        return {
            "total_tokens": total_tokens,
            "total_blocks": total_blocks,
            "saved_blocks": saved_blocks,
            "saved_bytes": saved_bytes,
            "savings_ratio": saved_blocks / total_blocks if total_blocks > 0 else 0,
            "merge_candidates": len(candidates),
        }
