# SPDX-License-Identifier: Apache-2.0
"""
Prefix Matcher for Chunk-Keyed KV Reuse.

This module implements the longest-prefix-hit detection for KV cache reuse:
1. Computes chunk key chain from token sequence
2. Queries tiers in order: Hot -> Local -> Remote
3. Returns longest continuous prefix match

See DEV_UNIFIED_PLAN.md Section 5.1 for the Fast Path details.
"""

# Standard
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import time

# First Party
from lmcache.logging import init_logger
from lmcache.utils import CacheEngineKey
from lmcache.v1.keying import TwoLevelKeyBuilder

logger = init_logger(__name__)


class CacheTier(Enum):
    """Cache tier enumeration for tiered lookup."""
    HOT = "hot"      # In-memory hot cache
    LOCAL = "local"  # Local storage (SSD/NVMe)
    REMOTE = "remote"  # Remote storage (distributed cache)


@dataclass
class MatchResult:
    """
    Result of a prefix match operation.
    
    Attributes:
        hit_length: Number of tokens that hit in cache (0 if no hit)
        hit_blocks: List of (block_hash, tier) for hit blocks
        partial_hit: Whether this is a partial prefix hit
        tier: The tier where the match was found
        lookup_latency_ms: Time taken for lookup in milliseconds
    """
    hit_length: int = 0
    hit_blocks: List[Tuple[Any, CacheTier]] = field(default_factory=list)
    partial_hit: bool = False
    tier: Optional[CacheTier] = None
    lookup_latency_ms: float = 0.0
    
    @property
    def has_hit(self) -> bool:
        """Check if there was any cache hit."""
        return self.hit_length > 0
    
    def __repr__(self) -> str:
        return (
            f"MatchResult(hit_length={self.hit_length}, "
            f"tier={self.tier}, partial={self.partial_hit}, "
            f"latency={self.lookup_latency_ms:.2f}ms)"
        )


@dataclass
class ChunkKeyChain:
    """
    Chain of chunk keys for a token sequence.
    
    This represents the rolling hash chain for prefix caching:
    K(i) = Hash(K(i-1), tokens_i, extra_i)
    """
    # The chunk keys (final keys after two-level keying)
    chunk_keys: List[Any]
    
    # The corresponding token ranges (start, end) for each chunk
    token_ranges: List[Tuple[int, int]]
    
    # The block size used for chunking
    block_size: int
    
    def __len__(self) -> int:
        return len(self.chunk_keys)
    
    def __iter__(self):
        return iter(self.chunk_keys)
    
    def get_key(self, chunk_idx: int) -> Any:
        """Get the chunk key at the given index."""
        return self.chunk_keys[chunk_idx]
    
    def get_token_range(self, chunk_idx: int) -> Tuple[int, int]:
        """Get the token range for the given chunk."""
        return self.token_ranges[chunk_idx]


class TieredLookupStrategy:
    """
    Strategy for tiered cache lookup.
    
    Implements the Hot -> Local -> Remote lookup order with:
    - Configurable timeouts per tier
    - Early termination on first miss
    - Metrics collection per tier
    """
    
    def __init__(
        self,
        enable_hot: bool = True,
        enable_local: bool = True,
        enable_remote: bool = True,
        hot_timeout_ms: float = 1.0,
        local_timeout_ms: float = 10.0,
        remote_timeout_ms: float = 100.0,
    ):
        """
        Initialize the tiered lookup strategy.
        
        Args:
            enable_hot: Whether to enable hot tier lookup
            enable_local: Whether to enable local tier lookup
            enable_remote: Whether to enable remote tier lookup
            hot_timeout_ms: Timeout for hot tier lookup
            local_timeout_ms: Timeout for local tier lookup
            remote_timeout_ms: Timeout for remote tier lookup
        """
        self.enable_hot = enable_hot
        self.enable_local = enable_local
        self.enable_remote = enable_remote
        self.hot_timeout_ms = hot_timeout_ms
        self.local_timeout_ms = local_timeout_ms
        self.remote_timeout_ms = remote_timeout_ms
        
        # Tier order for lookup
        self.tier_order = []
        if enable_hot:
            self.tier_order.append(CacheTier.HOT)
        if enable_local:
            self.tier_order.append(CacheTier.LOCAL)
        if enable_remote:
            self.tier_order.append(CacheTier.REMOTE)
    
    def get_tier_timeout(self, tier: CacheTier) -> float:
        """Get timeout for a specific tier in milliseconds."""
        if tier == CacheTier.HOT:
            return self.hot_timeout_ms
        elif tier == CacheTier.LOCAL:
            return self.local_timeout_ms
        else:
            return self.remote_timeout_ms


class PrefixMatcher:
    """
    Prefix matcher for chunk-keyed KV cache reuse.
    
    This class coordinates:
    1. Building chunk key chains from token sequences
    2. Tiered lookup across Hot/Local/Remote
    3. Finding the longest continuous prefix match
    
    Usage:
        matcher = PrefixMatcher(storage_manager, key_builder, strategy)
        result = matcher.find_longest_prefix_hit(token_ids, block_size)
    """
    
    def __init__(
        self,
        storage_manager,  # LMCache storage manager
        key_builder: TwoLevelKeyBuilder,
        strategy: Optional[TieredLookupStrategy] = None,
        hash_func: Optional[Callable[[Any], int]] = None,
        none_hash: int = 0,
        key_maker: Optional[Callable[[int], Any]] = None,
        request_configs: Optional[dict] = None,
    ):
        """
        Initialize the prefix matcher.
        
        Args:
            storage_manager: The LMCache storage manager for cache lookup
            key_builder: The TwoLevelKeyBuilder for computing final keys
            strategy: The tiered lookup strategy (uses default if None)
        """
        self.storage_manager = storage_manager
        self.key_builder = key_builder
        self.strategy = strategy or TieredLookupStrategy()
        self._hash_func = hash_func or hash
        self._none_hash = none_hash
        self._key_maker = key_maker or self._build_default_key_maker(request_configs)
        
        # Metrics
        self._lookup_count = 0
        self._total_hit_length = 0
        self._total_lookup_time_ms = 0.0
        self._tier_hit_counts: Dict[CacheTier, int] = {
            tier: 0 for tier in CacheTier
        }
    
    def compute_chunk_key_chain(
        self,
        token_ids: Sequence[int],
        block_size: int,
        extra_keys: Optional[Sequence[Any]] = None,
    ) -> ChunkKeyChain:
        """
        Compute the chunk key chain for a token sequence.
        
        This implements the rolling hash:
        K(i) = Hash(K(i-1), tokens[i*block_size:(i+1)*block_size], extra_i)
        
        Args:
            token_ids: The token sequence
            block_size: The block size for chunking
            extra_keys: Optional extra keys for each block
            
        Returns:
            ChunkKeyChain: The computed chunk key chain
        """
        num_tokens = len(token_ids)
        num_full_blocks = num_tokens // block_size
        
        chunk_keys: List[Any] = []
        token_ranges: List[Tuple[int, int]] = []
        
        # Initialize rolling hash state
        # This mirrors vLLM's hash_block_tokens logic
        prev_hash = self._none_hash
        
        for i in range(num_full_blocks):
            start = i * block_size
            end = start + block_size
            
            # Get tokens for this block
            block_tokens = tuple(token_ids[start:end])
            
            # Get extra keys for this block (if any)
            extra = None
            if extra_keys is not None and i < len(extra_keys):
                extra = extra_keys[i]
            
            # Compute content hash (rolling hash)
            content_hash = self._compute_block_hash(prev_hash, block_tokens, extra)
            
            # Apply two-level keying to get final key
            final_key = self.key_builder.build_final_key(content_hash)
            
            chunk_keys.append(final_key)
            token_ranges.append((start, end))
            
            # Update rolling hash state
            prev_hash = content_hash
        
        return ChunkKeyChain(
            chunk_keys=chunk_keys,
            token_ranges=token_ranges,
            block_size=block_size,
        )
    
    def find_longest_prefix_hit(
        self,
        token_ids: Sequence[int],
        block_size: int,
        max_hit_length: Optional[int] = None,
        extra_keys: Optional[Sequence[Any]] = None,
    ) -> MatchResult:
        """
        Find the longest prefix cache hit for a token sequence.
        
        This implements the tiered lookup:
        1. Compute chunk key chain
        2. Query tiers in order: Hot -> Local -> Remote
        3. Return longest continuous prefix match
        
        Args:
            token_ids: The token sequence
            block_size: The block size for chunking
            max_hit_length: Maximum hit length (defaults to len(token_ids) - 1)
            extra_keys: Optional extra keys for each block
            
        Returns:
            MatchResult: The match result with hit length and metadata
        """
        start_time = time.perf_counter()
        
        if max_hit_length is None:
            max_hit_length = len(token_ids)
        
        # Compute chunk key chain
        key_chain = self.compute_chunk_key_chain(token_ids, block_size, extra_keys)
        
        if len(key_chain) == 0:
            return MatchResult(hit_length=0)
        
        # Find longest prefix hit
        hit_blocks: List[Tuple[Any, CacheTier]] = []
        hit_tier: Optional[CacheTier] = None
        num_hit_blocks = 0
        
        for i, chunk_key in enumerate(key_chain):
            # Check if we've exceeded max hit length
            token_range = key_chain.get_token_range(i)
            if token_range[1] > max_hit_length:
                break
            
            # Try to find in cache (tiered lookup)
            found = False
            for tier in self.strategy.tier_order:
                if self._lookup_in_tier(chunk_key, tier):
                    hit_blocks.append((self._to_storage_key(chunk_key), tier))
                    num_hit_blocks += 1
                    if hit_tier is None:
                        hit_tier = tier
                    found = True
                    break
            
            if not found:
                # Miss - stop searching (prefix must be continuous)
                break
        
        # Compute results
        hit_length = num_hit_blocks * block_size
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        # Update metrics
        self._lookup_count += 1
        self._total_hit_length += hit_length
        self._total_lookup_time_ms += latency_ms
        if hit_tier is not None:
            self._tier_hit_counts[hit_tier] += 1
        
        result = MatchResult(
            hit_length=hit_length,
            hit_blocks=hit_blocks,
            partial_hit=hit_length > 0 and hit_length < len(token_ids),
            tier=hit_tier,
            lookup_latency_ms=latency_ms,
        )
        
        logger.debug(
            f"PrefixMatcher: found {hit_length} token hit "
            f"({num_hit_blocks} blocks) in {hit_tier}, "
            f"latency={latency_ms:.2f}ms"
        )
        
        return result
    
    def find_longest_prefix_hit_from_chain(
        self,
        key_chain: ChunkKeyChain,
        max_hit_length: Optional[int] = None,
    ) -> MatchResult:
        """
        Find the longest prefix cache hit from a pre-computed key chain.
        
        This is useful when the key chain is already computed elsewhere.
        
        Args:
            key_chain: The pre-computed chunk key chain
            max_hit_length: Maximum hit length in tokens
            
        Returns:
            MatchResult: The match result with hit length and metadata
        """
        start_time = time.perf_counter()
        
        if len(key_chain) == 0:
            return MatchResult(hit_length=0)
        
        if max_hit_length is None:
            max_hit_length = key_chain.token_ranges[-1][1]
        
        hit_blocks: List[Tuple[Any, CacheTier]] = []
        hit_tier: Optional[CacheTier] = None
        num_hit_blocks = 0
        
        for i, chunk_key in enumerate(key_chain):
            token_range = key_chain.get_token_range(i)
            if token_range[1] > max_hit_length:
                break
            
            found = False
            for tier in self.strategy.tier_order:
                if self._lookup_in_tier(chunk_key, tier):
                    hit_blocks.append((self._to_storage_key(chunk_key), tier))
                    num_hit_blocks += 1
                    if hit_tier is None:
                        hit_tier = tier
                    found = True
                    break
            
            if not found:
                break
        
        hit_length = num_hit_blocks * key_chain.block_size
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        self._lookup_count += 1
        self._total_hit_length += hit_length
        self._total_lookup_time_ms += latency_ms
        if hit_tier is not None:
            self._tier_hit_counts[hit_tier] += 1
        
        return MatchResult(
            hit_length=hit_length,
            hit_blocks=hit_blocks,
            partial_hit=hit_length > 0 and hit_length < max_hit_length,
            tier=hit_tier,
            lookup_latency_ms=latency_ms,
        )
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get lookup metrics."""
        avg_hit_length = (
            self._total_hit_length / self._lookup_count
            if self._lookup_count > 0 else 0
        )
        avg_latency = (
            self._total_lookup_time_ms / self._lookup_count
            if self._lookup_count > 0 else 0
        )
        
        return {
            "lookup_count": self._lookup_count,
            "total_hit_length": self._total_hit_length,
            "avg_hit_length": avg_hit_length,
            "avg_lookup_latency_ms": avg_latency,
            "tier_hit_counts": {
                tier.value: count for tier, count in self._tier_hit_counts.items()
            },
        }
    
    def _compute_block_hash(
        self,
        prev_hash: int,
        block_tokens: Tuple[int, ...],
        extra: Optional[Any],
    ) -> int:
        """
        Compute the content hash for a block.
        
        This mirrors vLLM's hash_block_tokens:
        hash = Hash(prev_hash, block_tokens, extra)
        
        Args:
            prev_hash: The hash of the previous block
            block_tokens: The tokens in this block
            extra: Optional extra keys
            
        Returns:
            int: The computed hash
        """
        if extra is None:
            canonical_extra: Tuple[Any, ...] = ()
        elif isinstance(extra, tuple):
            canonical_extra = extra
        elif isinstance(extra, list):
            canonical_extra = tuple(extra)
        else:
            canonical_extra = (extra,)

        # Keep the same tuple shape as TokenDatabase hashing logic:
        # (prefix_hash, tokens_tuple, extra_tuple)
        return self._hash_func((prev_hash, block_tokens, canonical_extra))
    
    def _lookup_in_tier(self, chunk_key: Any, tier: CacheTier) -> bool:
        """
        Lookup a chunk key in a specific tier.
        
        Args:
            chunk_key: The chunk key to lookup
            tier: The tier to search in
            
        Returns:
            bool: True if found, False otherwise
        """
        storage_key = self._to_storage_key(chunk_key)
        search_range = self._get_search_range_for_tier(tier)

        # Primary path: LMCache StorageManager.contains(key, search_range=...)
        if hasattr(self.storage_manager, "contains"):
            try:
                result = self.storage_manager.contains(
                    storage_key, search_range=search_range, pin=False
                )
            except TypeError:
                # Fall back for adapters with different signatures
                try:
                    result = self.storage_manager.contains(storage_key, search_range)
                except Exception:
                    return False

            if isinstance(result, bool):
                return result
            return result is not None

        # Adapter path
        if hasattr(self.storage_manager, "contains_key"):
            try:
                return bool(self.storage_manager.contains_key(storage_key, tier.value))
            except Exception:
                return False

        return False

    def _build_default_key_maker(
        self,
        request_configs: Optional[dict],
    ) -> Callable[[int], Any]:
        metadata = getattr(self.storage_manager, "metadata", None)
        required = ("model_name", "world_size", "worker_id", "kv_dtype")
        if metadata is None or not all(hasattr(metadata, attr) for attr in required):
            return lambda chunk_hash: chunk_hash

        def _make_key(chunk_hash: int) -> CacheEngineKey:
            return CacheEngineKey(
                model_name=metadata.model_name,
                world_size=metadata.world_size,
                worker_id=metadata.worker_id,
                chunk_hash=chunk_hash,
                dtype=metadata.kv_dtype,
                request_configs=request_configs,
            )

        return _make_key

    def _to_storage_key(self, chunk_key: Any) -> Any:
        if isinstance(chunk_key, int):
            return self._key_maker(chunk_key)
        return chunk_key

    def _get_search_range_for_tier(self, tier: CacheTier) -> List[str]:
        if tier == CacheTier.HOT:
            return ["LocalCPUBackend"]
        if tier == CacheTier.LOCAL:
            return ["LocalDiskBackend"]
        return ["RemoteBackend", "P2PBackend", "PDBackend", "NixlStorageBackend"]
