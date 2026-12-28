# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy-on-write accounting in the request-energy step trace.

The scheduler, requests and KV-cache manager are real, built with the
tests/v1/core/utils.py helpers, so copies come from real partial
prefix-cache hits: with a hash block size finer than the scheduler block
size a hit can end inside a block, and the KV cache manager then gives
the hitting request a private copy of the shared block. Only the external
SDK writer is substituted, at its module boundary, which tests/AGENTS.md
permits for external services.
"""

import sys
from types import ModuleType
from typing import Any

import pytest
import torch

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.metrics.request_energy import WorkerEnergyTrace
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

BLOCK_SIZE = 4
HASH_BLOCK_SIZE = 2


class FakeLifecycle:
    """Stand-in for the external SDK's LifecycleTracer (the JSONL writer)."""

    def __init__(self, engine, tag, **kwargs):
        pass

    def hold(self, execution_id):
        pass

    def release_hold(self, execution_id):
        pass

    def admit(self, request_id, client_id=None):
        pass

    def request(self, request_id, event, **kwargs):
        pass


def enable_trace(monkeypatch, tmp_path):
    """Enable the energy trace, routed to the fake SDK writer."""
    monkeypatch.setenv("REQUEST_ENERGY_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("REQUEST_ENERGY_INSTANCE_ID", "test")
    instrumentation: Any = ModuleType("request_energy.instrumentation")
    instrumentation.LifecycleTracer = FakeLifecycle
    sdk: Any = ModuleType("request_energy")
    sdk.instrumentation = instrumentation
    monkeypatch.setitem(sys.modules, "request_energy", sdk)
    monkeypatch.setitem(sys.modules, "request_energy.instrumentation", instrumentation)


def make_scheduler(monkeypatch, tmp_path, **kwargs):
    """A real hybrid scheduler matching the partial-hit setups in
    tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py.

    Full-attention plus align-mode Mamba groups with a hash block size
    finer than the scheduler block size: a cache hit can then end inside
    a block, which is what makes the KV cache manager queue a
    copy-on-write copy.
    """
    enable_trace(monkeypatch, tmp_path)
    config = {
        "enable_prefix_caching": True,
        "block_size": BLOCK_SIZE,
        "max_num_batched_tokens": 64,
    }
    config.update(kwargs)
    base = create_scheduler(**config)
    kv_cache_config = KVCacheConfig(
        num_blocks=10000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["full"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            KVCacheGroupSpec(
                ["mamba"],
                MambaSpec(
                    block_size=BLOCK_SIZE,
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                    mamba_cache_mode="align",
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=HASH_BLOCK_SIZE,
                ),
            ),
        ],
    )
    return Scheduler(
        vllm_config=base.vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        hash_block_size=HASH_BLOCK_SIZE,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(base.vllm_config),
    )


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    return make_scheduler(monkeypatch, tmp_path)


def owners(output):
    """The step's owner records, by request ID."""
    trace = output.request_energy_trace
    assert trace is not None, "energy trace produced no owner records"
    return {o["request_id"]: o for o in trace["owners"]}


def block_table(scheduler, request_id):
    """The request's real block IDs across all KV cache groups."""
    return [
        block_id
        for group in scheduler.kv_cache_manager.get_block_ids(request_id)
        for block_id in group
    ]


def step_output(scheduler, output, token=1000):
    """Model output for every request the step scheduled.

    No tokens are sampled: with a hash block size of two, single sampled
    tokens would violate the hash granularity, and these tests finish
    requests explicitly instead of decoding.
    """
    scheduled = [
        r
        for r in scheduler.requests.values()
        if r.request_id in output.num_scheduled_tokens
    ]
    return ModelRunnerOutput(
        req_ids=[r.request_id for r in scheduled],
        req_id_to_index={r.request_id: i for i, r in enumerate(scheduled)},
        sampled_token_ids=[[] for _ in scheduled],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
    )


def step(scheduler, token=1000):
    """One scheduler step, with model output for everything it scheduled."""
    output = scheduler.schedule()
    scheduler.update_from_output(output, step_output(scheduler, output, token))
    return output


def prefill(scheduler, request, token=1000):
    """Add the request and run scheduler steps until its prompt is computed."""
    scheduler.add_request(request)
    while request.num_computed_tokens < request.num_prompt_tokens:
        output = step(scheduler, token=token)
        assert output.num_scheduled_tokens.get(request.request_id, 0) > 0
    return output


def finish(scheduler, request, status=RequestStatus.FINISHED_STOPPED):
    scheduler.finish_requests(request.request_id, status)


def test_partial_hit_copy_is_charged_to_the_hitting_request(tmp_path, monkeypatch):
    # "a" caches a seven-token prompt: one full block and a partial tail.
    # The reachable replay boundary is num_tokens - 1 = 6, which ends inside
    # the second block, so both groups cache a partial tail there. "b"
    # shares the prompt and continues past it: its hit ends inside the tail
    # block and the manager gives "b" a private copy of it.
    scheduler = make_scheduler(monkeypatch, tmp_path)
    (a,) = create_requests(
        num_requests=1,
        num_tokens=7,
        same_prompt=True,
        block_size=HASH_BLOCK_SIZE,
        req_ids=["a"],
    )
    (b,) = create_requests(
        num_requests=1,
        num_tokens=10,
        same_prompt=True,
        block_size=HASH_BLOCK_SIZE,
        req_ids=["b"],
    )
    prefill(scheduler, a)
    finish(scheduler, a)

    scheduler.add_request(b)
    output = step(scheduler)
    record = owners(output)[b.request_id]

    assert record["cache_reused_tokens"] == 6
    copies = output.kv_cache_block_copies
    # One copy per KV cache group (full attention and Mamba), each target
    # sitting in the hitting request's block table.
    assert len(copies) == 2
    copy_targets = {c.dst_block_id for c in copies}
    b_blocks = set(block_table(scheduler, b.request_id))
    assert copy_targets <= b_blocks
    assert record["copy_operations"] == len(copy_targets)


def test_copy_is_charged_only_to_the_request_whose_hit_caused_it(tmp_path, monkeypatch):
    # "b" shares "a"'s prompt and partial-hits it; "c" has an unrelated
    # prompt. Both are scheduled in the same step, but only "b"'s hit
    # queues copies, so only "b" is charged.
    scheduler = make_scheduler(monkeypatch, tmp_path)
    (a,) = create_requests(
        num_requests=1,
        num_tokens=7,
        same_prompt=True,
        block_size=HASH_BLOCK_SIZE,
        req_ids=["a"],
    )
    (b,) = create_requests(
        num_requests=1,
        num_tokens=10,
        same_prompt=True,
        block_size=HASH_BLOCK_SIZE,
        req_ids=["b"],
    )
    _, c = create_requests(
        num_requests=2,
        num_tokens=6,
        block_size=HASH_BLOCK_SIZE,
        req_ids=["c0", "c"],
    )
    prefill(scheduler, a)
    finish(scheduler, a)

    scheduler.add_request(b)
    scheduler.add_request(c)
    output = step(scheduler)
    records = owners(output)

    assert set(records) == {b.request_id, c.request_id}
    assert records[b.request_id]["cache_reused_tokens"] == 6
    assert records[b.request_id]["copy_operations"] == 2
    assert records[c.request_id]["cache_reused_tokens"] == 0
    assert records[c.request_id]["copy_operations"] == 0


def test_copy_count_is_absent_without_prefix_caching(tmp_path, monkeypatch):
    enable_trace(monkeypatch, tmp_path)
    scheduler = create_scheduler(
        enable_prefix_caching=False,
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=64,
    )
    (a,) = create_requests(
        num_requests=1, num_tokens=6, block_size=BLOCK_SIZE, req_ids=["a"]
    )
    record = owners(prefill(scheduler, a))[a.request_id]
    assert record["copy_operations"] is None


def test_sampling_interval_does_not_count_the_copy_again():
    pytest.importorskip("request_energy")

    class FakeTracer:
        def begin(self, key, owners, **kwargs):
            self.owners = owners

    worker = WorkerEnergyTrace(device=None, rank=0)
    worker.tracer = FakeTracer()
    worker.context = {
        "execution_id": "s:1",
        "supported": True,
        "owners": [
            {"request_id": "a", "phase": "prefill", "copy_operations": 1},
            {"request_id": "b", "phase": "decode", "copy_operations": None},
        ],
    }
    worker.begin_sample()
    assert [o["copy_operations"] for o in worker.tracer.owners] == [0, None]


def test_sampling_interval_does_not_count_the_prefix_build_again():
    pytest.importorskip("request_energy")

    class FakeTracer:
        def begin(self, key, owners, **kwargs):
            self.owners = owners

    worker = WorkerEnergyTrace(device=None, rank=0)
    worker.tracer = FakeTracer()
    worker.context = {
        "execution_id": "s:1",
        "supported": True,
        "owners": [
            {
                "request_id": "a",
                "phase": "prefill",
                "prefix_role": "build",
                "prefix_build_tokens": 16,
                "prefix_hit_tokens": 0,
            },
            {
                "request_id": "b",
                "phase": "decode",
                "prefix_role": "hit",
                "prefix_build_tokens": 0,
                "prefix_hit_tokens": 8,
            },
            {
                "request_id": "c",
                "phase": "prefill",
                "prefix_role": None,
                "prefix_build_tokens": None,
                "prefix_hit_tokens": None,
            },
        ],
    }
    worker.begin_sample()
    owners_ = worker.tracer.owners
    assert [o["prefix_role"] for o in owners_] == [None, None, None]
    assert [o["prefix_build_tokens"] for o in owners_] == [0, 0, None]
    assert [o["prefix_hit_tokens"] for o in owners_] == [0, 0, None]
