# SPDX-License-Identifier: Apache-2.0
"""Contract tests for vLLM-style model_runner interfaces in recompute path."""

# Standard
import asyncio

# Third Party
import torch

# First Party
from lmcache.v1.keying import TwoLevelKeyBuilder
from lmcache.v1.recompute import SuffixRecomputePlanner


def _build_planner() -> SuffixRecomputePlanner:
    return SuffixRecomputePlanner(
        key_builder=TwoLevelKeyBuilder(),
        storage_manager=None,
        enable_backfill=False,
    )


class _VLLMSyncRunner:
    def execute_model(self, scheduler_output, intermediate_tensors=None):
        assert scheduler_output.request_id == "req-vllm-sync"
        assert scheduler_output.token_ids == [11, 12, 13]
        assert scheduler_output.prefix_length == 8
        assert scheduler_output.chunk_size == 3
        assert scheduler_output.total_num_scheduled_tokens == 3
        assert scheduler_output.num_scheduled_tokens == {"req-vllm-sync": 3}
        return {"kv_blocks": [torch.ones((2, 2), dtype=torch.float16)]}


class _VLLMAsyncRunner:
    async def execute_model(self, scheduler_output, intermediate_tensors=None):
        assert scheduler_output.request_id == "req-vllm-async"
        assert scheduler_output.input_ids == [21, 22]
        return [torch.full((2, 2), 3.0, dtype=torch.float16)]


class _RunnerOutputObj:
    def __init__(self, kv_blocks):
        self.kv_blocks = kv_blocks


class _VLLMObjectRunner:
    def execute_model(self, scheduler_output):
        assert scheduler_output.start_pos == 6
        return _RunnerOutputObj([torch.zeros((2, 2), dtype=torch.float16)])


class _VLLMExtendedSigRunner:
    def execute_model(
        self,
        scheduler_output,
        request_id=None,
        chunk_size=None,
        prefix_length=None,
    ):
        # Extended signature seen in wrappers/adapters around vLLM worker.
        assert request_id == "req-vllm-extended"
        assert chunk_size == 2
        assert prefix_length == 4
        assert scheduler_output.token_ids == [31, 32]
        return [torch.ones((1, 1), dtype=torch.float16)]


class _BrokenVLLMRunner:
    def execute_model(self, scheduler_output, required_without_default):
        # This signature cannot be satisfied by adapter and should fail cleanly.
        _ = scheduler_output
        _ = required_without_default
        return []


def test_execute_chunked_compute_with_vllm_sync_execute_model():
    planner = _build_planner()

    kv_blocks, latency_ms = asyncio.run(
        planner._execute_chunked_compute(
            request_id="req-vllm-sync",
            suffix_tokens=[11, 12, 13],
            prefix_length=8,
            model_runner=_VLLMSyncRunner(),
            chunk_size=3,
        )
    )

    assert isinstance(kv_blocks, list)
    assert len(kv_blocks) == 1
    assert latency_ms >= 0


def test_execute_chunked_compute_with_vllm_async_execute_model():
    planner = _build_planner()

    kv_blocks, _ = asyncio.run(
        planner._execute_chunked_compute(
            request_id="req-vllm-async",
            suffix_tokens=[21, 22],
            prefix_length=10,
            model_runner=_VLLMAsyncRunner(),
            chunk_size=2,
        )
    )

    assert isinstance(kv_blocks, list)
    assert len(kv_blocks) == 1


def test_extract_kv_blocks_from_vllm_like_output_object():
    planner = _build_planner()

    kv_blocks, _ = asyncio.run(
        planner._execute_chunked_compute(
            request_id="req-vllm-object",
            suffix_tokens=[41, 42],
            prefix_length=6,
            model_runner=_VLLMObjectRunner(),
            chunk_size=2,
        )
    )

    assert isinstance(kv_blocks, list)
    assert len(kv_blocks) == 1


def test_execute_model_extended_signature_receives_context():
    planner = _build_planner()

    kv_blocks, _ = asyncio.run(
        planner._execute_chunked_compute(
            request_id="req-vllm-extended",
            suffix_tokens=[31, 32],
            prefix_length=4,
            model_runner=_VLLMExtendedSigRunner(),
            chunk_size=2,
        )
    )

    assert isinstance(kv_blocks, list)
    assert len(kv_blocks) == 1


def test_execute_recompute_with_vllm_style_runner_end_to_end():
    planner = _build_planner()
    plan = planner.create_plan(hit_length=4, total_tokens=8, block_size=2)

    result = asyncio.run(
        planner.execute_recompute(
            request_id="req-vllm-e2e",
            plan=plan,
            token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
            model_runner=lambda scheduler_output: _RunnerOutputObj(
                [torch.ones((2, 2), dtype=torch.float16)]
            ),
            block_size=2,
        )
    )

    assert result.success is True
    assert result.tokens_computed == 4
    assert result.backfill_done is False


def test_vllm_signature_mismatch_fails_cleanly():
    planner = _build_planner()

    result = asyncio.run(
        planner.execute_recompute(
            request_id="req-vllm-fail",
            plan=planner.create_plan(hit_length=2, total_tokens=4, block_size=2),
            token_ids=[1, 2, 3, 4],
            model_runner=_BrokenVLLMRunner(),
            block_size=2,
        )
    )

    assert result.success is False
    assert result.error is not None
    assert "All model runner adapters failed" in result.error
