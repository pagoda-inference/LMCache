# SPDX-License-Identifier: Apache-2.0
"""Unit tests for suffix recompute planner."""

# Standard
import asyncio
from types import SimpleNamespace

# Third Party
import torch

# First Party
from lmcache.v1.keying import TwoLevelKeyBuilder
from lmcache.v1.recompute import RecomputeStrategy, SuffixRecomputePlanner


class _DummyMemoryObj:
    def __init__(self, shape, dtype):
        self.tensor = torch.zeros(shape, dtype=dtype)


class _StorageWithBatch:
    def __init__(self):
        self.metadata = SimpleNamespace(
            model_name="test-model",
            world_size=1,
            worker_id=0,
            kv_dtype=torch.float16,
        )
        self.put_calls = []

    def contains(self, key):
        return False

    def allocate(self, shape, dtype, busy_loop=False):
        return _DummyMemoryObj(shape, dtype)

    def batched_put(self, keys, memory_objs):
        self.put_calls.append((list(keys), list(memory_objs)))


class _StorageWithSinglePut(_StorageWithBatch):
    def __init__(self):
        super().__init__()
        self.single_put_calls = []

    def put(self, key, memory_obj):
        self.single_put_calls.append((key, memory_obj))


class _StorageOnlyPut(_StorageWithSinglePut):
    # Make sure planner cannot take the batched_put branch.
    batched_put = None


def _stable_hash(payload):
    prefix_hash, token_tuple, extra_tuple = payload
    value = int(prefix_hash)
    for idx, token in enumerate(token_tuple):
        value = (value * 131 + (idx + 1) * int(token)) & ((1 << 63) - 1)
    value = (value * 17 + len(extra_tuple)) & ((1 << 63) - 1)
    return value


def _build_expected_hashes(token_ids, block_size, none_hash):
    prev = none_hash
    out = []
    for start in range(0, len(token_ids), block_size):
        end = start + block_size
        if end > len(token_ids):
            break
        prev = _stable_hash((prev, tuple(token_ids[start:end]), ()))
        out.append(prev)
    return out


def test_create_plan_partial_backfill_enabled():
    planner = SuffixRecomputePlanner(
        key_builder=TwoLevelKeyBuilder(),
        storage_manager=_StorageWithBatch(),
        enable_backfill=True,
    )

    plan = planner.create_plan(hit_length=8, total_tokens=20, block_size=4)

    assert plan.strategy == RecomputeStrategy.CHUNKED_BACKFILL
    assert plan.start_token == 8
    assert plan.end_token == 20
    assert plan.num_tokens == 12
    assert plan.needs_backfill is True


def test_create_plan_full_hit_and_skip_prefill():
    planner = SuffixRecomputePlanner(
        key_builder=TwoLevelKeyBuilder(),
        storage_manager=None,
    )

    plan = planner.create_plan(hit_length=16, total_tokens=16, block_size=4)

    assert plan.num_tokens == 0
    assert planner.should_skip_prefill(plan) is True


class _AsyncChunkRunner:
    async def execute_chunked_prefill(
        self,
        request_id,
        token_ids,
        prefix_length,
        chunk_size,
    ):
        assert request_id == "req-1"
        assert token_ids == [5, 6, 7, 8]
        assert prefix_length == 4
        assert chunk_size == 4
        return {"kv_blocks": [torch.ones((2, 2), dtype=torch.float16)]}


class _SyncModelRunner:
    def execute_model(self, input_ids, start_pos, chunk_size):
        assert input_ids == [9, 10]
        assert start_pos == 8
        assert chunk_size == 2
        return [torch.full((2, 2), 3.0, dtype=torch.float16)]


def test_execute_chunked_compute_supports_async_adapter():
    planner = SuffixRecomputePlanner(
        key_builder=TwoLevelKeyBuilder(),
        storage_manager=None,
    )

    kv_blocks, latency_ms = asyncio.run(
        planner._execute_chunked_compute(
            request_id="req-1",
            suffix_tokens=[5, 6, 7, 8],
            prefix_length=4,
            model_runner=_AsyncChunkRunner(),
            chunk_size=4,
        )
    )

    assert isinstance(kv_blocks, list)
    assert len(kv_blocks) == 1
    assert latency_ms >= 0


def test_execute_chunked_compute_supports_execute_model_fallback():
    planner = SuffixRecomputePlanner(
        key_builder=TwoLevelKeyBuilder(),
        storage_manager=None,
    )

    kv_blocks, _ = asyncio.run(
        planner._execute_chunked_compute(
            request_id="req-2",
            suffix_tokens=[9, 10],
            prefix_length=8,
            model_runner=_SyncModelRunner(),
            chunk_size=2,
        )
    )

    assert isinstance(kv_blocks, list)
    assert len(kv_blocks) == 1


def test_backfill_uses_rolling_hash_and_batched_put():
    storage = _StorageWithBatch()
    builder = TwoLevelKeyBuilder()
    planner = SuffixRecomputePlanner(
        key_builder=builder,
        storage_manager=storage,
        hash_func=_stable_hash,
        none_hash=7,
    )

    token_ids = [1, 2, 3, 4, 5, 6, 7, 8]
    kv_blocks = [
        torch.ones((2, 2), dtype=torch.float16),
        torch.full((2, 2), 2.0, dtype=torch.float16),
    ]

    ok = asyncio.run(
        planner._backfill_kv_cache(
            request_id="req-3",
            token_ids=token_ids,
            kv_blocks=kv_blocks,
            prefix_length=4,
            block_size=2,
        )
    )

    assert ok is True
    assert len(storage.put_calls) == 1

    keys, memory_objs = storage.put_calls[0]
    assert len(keys) == 2
    assert len(memory_objs) == 2

    # Blocks are [1,2], [3,4], [5,6], [7,8], suffix starts at block index 2.
    content_hashes = _build_expected_hashes(token_ids, block_size=2, none_hash=7)
    assert keys[0].chunk_hash == content_hashes[2]
    assert keys[1].chunk_hash == content_hashes[3]


def test_backfill_falls_back_to_single_put():
    storage = _StorageOnlyPut()
    builder = TwoLevelKeyBuilder()
    planner = SuffixRecomputePlanner(
        key_builder=builder,
        storage_manager=storage,
        hash_func=_stable_hash,
        none_hash=0,
    )

    ok = asyncio.run(
        planner._backfill_kv_cache(
            request_id="req-4",
            token_ids=[11, 12, 13, 14],
            kv_blocks=[torch.ones((2, 2), dtype=torch.float16)],
            prefix_length=2,
            block_size=2,
        )
    )

    assert ok is True
    assert len(storage.single_put_calls) == 1


def test_execute_recompute_end_to_end_partial_hit():
    storage = _StorageWithBatch()
    builder = TwoLevelKeyBuilder()
    planner = SuffixRecomputePlanner(
        key_builder=builder,
        storage_manager=storage,
        hash_func=_stable_hash,
        none_hash=0,
    )

    plan = planner.create_plan(hit_length=4, total_tokens=8, block_size=2)

    async def _runner(request_id, token_ids, prefix_length, chunk_size):
        assert request_id == "req-5"
        assert token_ids == [5, 6, 7, 8]
        assert prefix_length == 4
        assert chunk_size == plan.chunk_size
        return [
            torch.ones((2, 2), dtype=torch.float16),
            torch.full((2, 2), 2.0, dtype=torch.float16),
        ]

    result = asyncio.run(
        planner.execute_recompute(
            request_id="req-5",
            plan=plan,
            token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
            model_runner=_runner,
            block_size=2,
        )
    )

    assert result.success is True
    assert result.tokens_computed == 4
    assert result.backfill_done is True
    assert result.compute_latency_ms >= 0
