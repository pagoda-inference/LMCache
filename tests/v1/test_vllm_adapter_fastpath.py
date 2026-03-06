# SPDX-License-Identifier: Apache-2.0

# Standard
from types import SimpleNamespace
from typing import Optional

# Third Party
import pytest

pytest.importorskip("vllm")

# First Party
from lmcache.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl
from lmcache.v1.keying import TwoLevelKeyBuilder
from lmcache.v1.recompute import SuffixRecomputePlanner


def _stable_hash(payload):
    prefix_hash, token_tuple, extra_tuple = payload
    value = int(prefix_hash)
    for idx, token in enumerate(token_tuple):
        value = (value * 131 + (idx + 5) * int(token)) & ((1 << 63) - 1)
    value = (value * 17 + len(extra_tuple)) & ((1 << 63) - 1)
    return value


class _FakeTokenDatabase:
    def __init__(self, chunk_size: int):
        self.chunk_size = chunk_size
        self.hash_func = _stable_hash

    def _get_init_hash(self) -> int:
        return 0

    def _make_key_by_hash(
        self,
        chunk_hash: int,
        request_configs: Optional[dict] = None,
    ):
        del request_configs
        return chunk_hash

    def process_tokens(self, tokens, make_key=True, request_configs=None):
        del request_configs
        prefix_hash = self._get_init_hash()
        for start in range(0, len(tokens), self.chunk_size):
            end = min(start + self.chunk_size, len(tokens))
            block_tokens = tuple(tokens[start:end])
            if len(block_tokens) < self.chunk_size:
                break
            prefix_hash = self.hash_func((prefix_hash, block_tokens, ()))
            if make_key:
                yield start, end, self._make_key_by_hash(prefix_hash)
            else:
                yield start, end, prefix_hash


class _FakeStorageManager:
    def __init__(self):
        self.hit_keys = set()

    def contains(self, key, search_range=None, pin=False):
        del search_range
        del pin
        return "LocalCPUBackend" if key in self.hit_keys else None


class _FakeEngine:
    def __init__(self, token_database, storage_manager):
        self.token_database = token_database
        self.storage_manager = storage_manager
        self.lookup_calls = []

    def lookup(
        self,
        tokens=None,
        hashes=None,
        offsets=None,
        search_range=None,
        lookup_id=None,
        pin=False,
        request_configs=None,
    ):
        del tokens
        del search_range
        del request_configs
        self.lookup_calls.append(
            {
                "hashes": hashes,
                "offsets": offsets,
                "lookup_id": lookup_id,
                "pin": pin,
            }
        )
        return sum(offsets or [])


class _FakeLookupClient:
    def __init__(self, lookup_result: int):
        self.lookup_result = lookup_result
        self.lookup_calls = []

    def lookup_cache(self, lookup_id: str):
        del lookup_id
        return -1

    def lookup(self, token_ids, lookup_id: str, request_configs=None):
        self.lookup_calls.append((list(token_ids), lookup_id, request_configs))
        return self.lookup_result

    def clear_lookup_status(self, lookup_id: str):
        del lookup_id

    def supports_producer_reuse(self):
        return True

    def close(self):
        return None


def _make_connector(
    *,
    chunk_size: int = 2,
    min_retrieve_tokens: int = 0,
    fastpath_enabled: bool = True,
):
    token_database = _FakeTokenDatabase(chunk_size=chunk_size)
    storage_manager = _FakeStorageManager()
    engine = _FakeEngine(token_database=token_database, storage_manager=storage_manager)
    lookup_client = _FakeLookupClient(lookup_result=5)

    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector.kv_role = "kv_both"
    connector.skip_last_n_tokens = 0
    connector._lmcache_chunk_size = chunk_size
    connector._block_size = chunk_size
    connector.load_specs = {}
    connector._requests_priority = {}
    connector._fastpath_enabled = fastpath_enabled
    connector._fastpath_pin_hits = True
    connector._fastpath_lookup_cache = {}
    connector._fastpath_recompute_plan_tokens = {}
    connector._fastpath_lookup_coordinator = None
    connector._fastpath_key_builder = TwoLevelKeyBuilder().enable(False)
    connector._fastpath_recompute_planner = SuffixRecomputePlanner(
        key_builder=connector._fastpath_key_builder,
        storage_manager=None,
        enable_backfill=False,
        default_chunk_size=chunk_size,
        hash_func=token_database.hash_func,
        none_hash=0,
        key_maker=lambda chunk_hash: token_database._make_key_by_hash(chunk_hash),
    )
    connector.config = SimpleNamespace(
        min_retrieve_tokens=min_retrieve_tokens,
        chunk_size=chunk_size,
    )
    connector._manager = SimpleNamespace(
        lmcache_engine=engine,
        lookup_client=lookup_client,
    )
    return connector, engine, storage_manager, token_database, lookup_client


def _make_request(req_id: str, token_ids: list[int], priority: int = 3):
    return SimpleNamespace(
        request_id=req_id,
        prompt_token_ids=token_ids,
        all_token_ids=token_ids,
        num_tokens=len(token_ids),
        sampling_params=None,
        priority=priority,
    )


def _mark_prefix_hits(storage_manager, token_database, token_ids, hit_chunks: int):
    for idx, (_, _, key) in enumerate(
        token_database.process_tokens(token_ids, make_key=True)
    ):
        if idx >= hit_chunks:
            break
        storage_manager.hit_keys.add(key)


def test_fastpath_returns_hit_and_pins_prefix():
    connector, engine, storage_manager, token_database, _ = _make_connector(
        chunk_size=2,
        min_retrieve_tokens=0,
        fastpath_enabled=True,
    )
    req = _make_request("req-fast-hit", [11, 12, 13, 14, 15, 16])
    _mark_prefix_hits(storage_manager, token_database, req.all_token_ids, hit_chunks=2)

    need_to_allocate = connector.get_num_new_matched_tokens(req, num_computed_tokens=1)

    assert need_to_allocate == 3  # hit=4, computed=1
    assert connector.load_specs[req.request_id].lmcache_cached_tokens == 4
    assert len(engine.lookup_calls) == 1
    assert engine.lookup_calls[0]["lookup_id"] == req.request_id
    assert engine.lookup_calls[0]["pin"] is True
    assert engine.lookup_calls[0]["offsets"] == [2, 2]
    assert connector._fastpath_recompute_plan_tokens[req.request_id] == 4


def test_fastpath_respects_min_retrieve_but_records_load_spec():
    connector, _, storage_manager, token_database, _ = _make_connector(
        chunk_size=2,
        min_retrieve_tokens=2,
        fastpath_enabled=True,
    )
    req = _make_request("req-fast-min", [1, 2, 3, 4, 5, 6])
    _mark_prefix_hits(storage_manager, token_database, req.all_token_ids, hit_chunks=2)

    need_to_allocate = connector.get_num_new_matched_tokens(req, num_computed_tokens=3)

    assert need_to_allocate == 0  # 4 - 3 = 1 < min_retrieve(2)
    assert connector.load_specs[req.request_id].lmcache_cached_tokens == 4


def test_fastpath_falls_back_to_lookup_client_when_fastpath_fails():
    connector, engine, _, _, lookup_client = _make_connector(
        chunk_size=2,
        min_retrieve_tokens=0,
        fastpath_enabled=True,
    )
    # Force fastpath failure in matcher construction.
    engine.storage_manager = None
    req = _make_request("req-fast-fallback", [7, 8, 9, 10, 11, 12])

    need_to_allocate = connector.get_num_new_matched_tokens(req, num_computed_tokens=1)

    assert need_to_allocate == 4  # fallback lookup_result=5, computed=1
    assert len(lookup_client.lookup_calls) == 1


def test_fastpath_lookup_is_idempotent_before_state_update():
    connector, engine, storage_manager, token_database, _ = _make_connector(
        chunk_size=2,
        min_retrieve_tokens=0,
        fastpath_enabled=True,
    )
    req = _make_request("req-fast-idempotent", [21, 22, 23, 24, 25, 26])
    _mark_prefix_hits(storage_manager, token_database, req.all_token_ids, hit_chunks=2)

    first = connector.get_num_new_matched_tokens(req, num_computed_tokens=0)
    second = connector.get_num_new_matched_tokens(req, num_computed_tokens=0)

    assert first == 4
    assert second == 4
    assert len(engine.lookup_calls) == 1
