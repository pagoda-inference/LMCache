# SPDX-License-Identifier: Apache-2.0
"""Unit tests for lookup matcher/coordinator."""

# Standard
import asyncio
from types import SimpleNamespace

# Third Party
import torch

# First Party
from lmcache.v1.keying import TwoLevelKeyBuilder
from lmcache.v1.lookup import (
    CacheTier,
    ChunkKeyChain,
    LookupCoordinator,
    MatchResult,
    PrefixMatcher,
    TieredLookupStrategy,
)


def _stable_hash(payload):
    prefix_hash, token_tuple, extra_tuple = payload
    value = int(prefix_hash)
    for idx, token in enumerate(token_tuple):
        value = (value * 257 + (idx + 3) * int(token)) & ((1 << 63) - 1)
    value = (value * 31 + len(extra_tuple)) & ((1 << 63) - 1)
    return value


class _LookupStorage:
    def __init__(self):
        self.metadata = SimpleNamespace(
            model_name="lookup-model",
            world_size=1,
            worker_id=0,
            kv_dtype=torch.float16,
        )
        self.hot = set()
        self.local = set()
        self.remote = set()
        self.last_get_keys = None

    def contains(self, key, search_range=None, pin=False):
        search_range = search_range or []
        for tier_name in search_range:
            if tier_name == "LocalCPUBackend" and key in self.hot:
                return tier_name
            if tier_name == "LocalDiskBackend" and key in self.local:
                return tier_name
            if tier_name in {
                "RemoteBackend",
                "P2PBackend",
                "PDBackend",
                "NixlStorageBackend",
            } and key in self.remote:
                return tier_name
        return None

    def batched_get(self, keys, location=None):
        self.last_get_keys = list(keys)
        return [f"block:{idx}" for idx, _ in enumerate(keys)]


def test_tiered_lookup_strategy_configuration():
    strategy = TieredLookupStrategy(
        enable_hot=True,
        enable_local=False,
        enable_remote=True,
        hot_timeout_ms=2.0,
        remote_timeout_ms=30.0,
    )

    assert strategy.tier_order == [CacheTier.HOT, CacheTier.REMOTE]
    assert strategy.get_tier_timeout(CacheTier.HOT) == 2.0
    assert strategy.get_tier_timeout(CacheTier.REMOTE) == 30.0


def test_match_result_has_hit_property():
    miss = MatchResult(hit_length=0)
    hit = MatchResult(hit_length=128)

    assert miss.has_hit is False
    assert hit.has_hit is True


def test_compute_chunk_key_chain_uses_rolling_hash():
    storage = _LookupStorage()
    matcher = PrefixMatcher(
        storage_manager=storage,
        key_builder=TwoLevelKeyBuilder(),
        hash_func=_stable_hash,
        none_hash=11,
    )

    chain = matcher.compute_chunk_key_chain(token_ids=[1, 2, 3, 4], block_size=2)

    assert isinstance(chain, ChunkKeyChain)
    assert len(chain.chunk_keys) == 2
    assert chain.token_ranges == [(0, 2), (2, 4)]


def test_find_longest_prefix_hit_stops_on_first_miss():
    storage = _LookupStorage()
    matcher = PrefixMatcher(
        storage_manager=storage,
        key_builder=TwoLevelKeyBuilder(),
        hash_func=_stable_hash,
        none_hash=0,
    )

    token_ids = [10, 11, 12, 13, 14, 15]
    chain = matcher.compute_chunk_key_chain(token_ids=token_ids, block_size=2)

    # Hit first two blocks in hot tier, miss third.
    storage.hot.add(matcher._to_storage_key(chain.chunk_keys[0]))
    storage.hot.add(matcher._to_storage_key(chain.chunk_keys[1]))

    result = matcher.find_longest_prefix_hit(token_ids=token_ids, block_size=2)

    assert result.hit_length == 4
    assert result.partial_hit is True
    assert len(result.hit_blocks) == 2
    assert result.tier == CacheTier.HOT


def test_find_longest_prefix_hit_from_chain_with_max_limit():
    storage = _LookupStorage()
    matcher = PrefixMatcher(
        storage_manager=storage,
        key_builder=TwoLevelKeyBuilder(),
        hash_func=_stable_hash,
    )

    token_ids = [21, 22, 23, 24, 25, 26]
    chain = matcher.compute_chunk_key_chain(token_ids=token_ids, block_size=2)

    # Put all blocks in local storage.
    for key in chain.chunk_keys:
        storage.local.add(matcher._to_storage_key(key))

    # Only allow first 4 tokens to be considered.
    result = matcher.find_longest_prefix_hit_from_chain(chain, max_hit_length=4)

    assert result.hit_length == 4
    assert len(result.hit_blocks) == 2


def test_prefix_matcher_metrics():
    storage = _LookupStorage()
    matcher = PrefixMatcher(
        storage_manager=storage,
        key_builder=TwoLevelKeyBuilder(),
        hash_func=_stable_hash,
    )

    token_ids = [1, 2, 3, 4]
    chain = matcher.compute_chunk_key_chain(token_ids=token_ids, block_size=2)
    storage.hot.add(matcher._to_storage_key(chain.chunk_keys[0]))

    matcher.find_longest_prefix_hit(token_ids=token_ids, block_size=2)

    metrics = matcher.get_metrics()
    assert metrics["lookup_count"] == 1
    assert metrics["total_hit_length"] == 2


class _AsyncBatchStorage(_LookupStorage):
    async def get_batch_async(self, keys, location=None):
        self.last_get_keys = list(keys)
        return [f"async:{idx}" for idx, _ in enumerate(keys)]


def test_lookup_coordinator_success_path():
    storage = _LookupStorage()
    key_builder = TwoLevelKeyBuilder()
    coordinator = LookupCoordinator(
        storage_manager=storage,
        key_builder=key_builder,
        hash_func=_stable_hash,
    )

    token_ids = [31, 32, 33, 34]
    chain = coordinator.prefix_matcher.compute_chunk_key_chain(token_ids, block_size=2)

    # Make both blocks visible in hot tier.
    for key in chain.chunk_keys:
        storage.hot.add(coordinator.prefix_matcher._to_storage_key(key))

    result = asyncio.run(
        coordinator.lookup_and_load(
            request_id="lookup-1",
            token_ids=token_ids,
            block_size=2,
        )
    )

    assert result.success is True
    assert result.has_hit is True
    assert result.hit_length == 4
    assert result.needs_recompute is False
    assert storage.last_get_keys is not None
    assert len(storage.last_get_keys) == 2


def test_lookup_coordinator_miss_path():
    storage = _LookupStorage()
    coordinator = LookupCoordinator(
        storage_manager=storage,
        key_builder=TwoLevelKeyBuilder(),
        hash_func=_stable_hash,
    )

    result = asyncio.run(
        coordinator.lookup_and_load(
            request_id="lookup-2",
            token_ids=[1, 2, 3, 4],
            block_size=2,
        )
    )

    assert result.has_hit is False
    assert result.needs_recompute is True
    assert result.recompute_start == 0


def test_lookup_coordinator_async_load_adapter():
    storage = _AsyncBatchStorage()
    coordinator = LookupCoordinator(
        storage_manager=storage,
        key_builder=TwoLevelKeyBuilder(),
        hash_func=_stable_hash,
        max_load_timeout_ms=1000,
    )

    token_ids = [41, 42, 43, 44]
    chain = coordinator.prefix_matcher.compute_chunk_key_chain(token_ids, block_size=2)
    for key in chain.chunk_keys:
        storage.hot.add(coordinator.prefix_matcher._to_storage_key(key))

    result = asyncio.run(
        coordinator.lookup_and_load(
            request_id="lookup-3",
            token_ids=token_ids,
            block_size=2,
        )
    )

    assert result.has_hit is True
    assert result.kv_blocks == ["async:0", "async:1"]


def test_lookup_coordinator_fallback_on_load_error():
    storage = _LookupStorage()
    coordinator = LookupCoordinator(
        storage_manager=storage,
        key_builder=TwoLevelKeyBuilder(),
        hash_func=_stable_hash,
    )

    async def _broken_loader(*args, **kwargs):
        raise RuntimeError("load failed")

    async def _fake_find_prefix_hit(*args, **kwargs):
        return MatchResult(
            hit_length=2,
            hit_blocks=[("k0", CacheTier.HOT)],
            tier=CacheTier.HOT,
        )

    coordinator._async_load_kv_blocks = _broken_loader  # type: ignore[method-assign]
    coordinator._async_find_prefix_hit = _fake_find_prefix_hit  # type: ignore[method-assign]

    result = asyncio.run(
        coordinator.lookup_and_load(
            request_id="lookup-4",
            token_ids=[1, 2],
            block_size=2,
        )
    )

    assert result.success is False
    assert result.fallback_reason is not None
    assert "load_error" in result.fallback_reason
