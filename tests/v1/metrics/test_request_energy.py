# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix-cache provenance in the request-energy step trace.

The scheduler, requests and KV-cache manager are real, built with the
tests/v1/core/utils.py helpers, so cache lookups, eviction and preemption
follow the engine's actual ordering. Only the llm-request-energy SDK writer
is substituted, at its module boundary: it is an external service, which
tests/AGENTS.md permits to mock.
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
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

BLOCK_SIZE = 4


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
    """Enable the energy trace, routed to the fake SDK writer.

    The env vars are set before scheduler construction so the scheduler
    wires its energy tracer up; the SDK module is replaced at its boundary
    so no trace files are written.
    """
    monkeypatch.setenv("REQUEST_ENERGY_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("REQUEST_ENERGY_INSTANCE_ID", "test")
    instrumentation: Any = ModuleType("request_energy.instrumentation")
    instrumentation.LifecycleTracer = FakeLifecycle
    sdk: Any = ModuleType("request_energy")
    sdk.instrumentation = instrumentation
    monkeypatch.setitem(sys.modules, "request_energy", sdk)
    monkeypatch.setitem(sys.modules, "request_energy.instrumentation", instrumentation)


def make_scheduler(monkeypatch, tmp_path, **kwargs):
    enable_trace(monkeypatch, tmp_path)
    config = {
        "enable_prefix_caching": True,
        "block_size": BLOCK_SIZE,
        "max_num_batched_tokens": 64,
    }
    config.update(kwargs)
    return create_scheduler(**config)


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    return make_scheduler(monkeypatch, tmp_path)


def owners(output):
    """The step's owner records, by request ID."""
    trace = output.request_energy_trace
    assert trace is not None, "energy trace produced no owner records"
    return {o["request_id"]: o for o in trace["owners"]}


def block_table(scheduler, request_id):
    """The request's real block table, read where the tracer reads it."""
    manager = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    return manager.req_to_blocks.get(request_id, [])


def step_output(scheduler, output, token=1000):
    """Model output for every request the step scheduled.

    schedule() has already advanced num_computed_tokens past this step, so
    a request whose prefill just finished samples one token; a still
    prefilling request samples none. The default token is non-zero so
    decode output never extends the all-zero shared prompt in the cache.
    """
    scheduled = [
        r
        for r in scheduler.requests.values()
        if r.request_id in output.num_scheduled_tokens
    ]
    return ModelRunnerOutput(
        req_ids=[r.request_id for r in scheduled],
        req_id_to_index={r.request_id: i for i, r in enumerate(scheduled)},
        sampled_token_ids=[
            [token] if r.num_computed_tokens >= r.num_prompt_tokens else []
            for r in scheduled
        ],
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


def finish(scheduler, request):
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)


def test_a_hit_is_credited_to_the_request_that_computed_the_blocks(scheduler):
    a, b = create_requests(
        num_requests=2,
        num_tokens=10,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["a", "b"],
    )
    prefill(scheduler, a)

    scheduler.add_request(b)
    output = step(scheduler)
    record = owners(output)[b.request_id]

    # Ten prompt tokens fill two blocks and half of a third; only the two
    # full blocks are cached, so the real lookup hits eight tokens.
    assert record["cache_reused_tokens"] == 8
    assert record["prefix_sources"] == [[a.request_id, 8]]
    assert record["prefix_role"] == "build"
    assert record["prefix_build_tokens"] == 2
    assert record["prefix_hit_tokens"] == 8


def test_a_prefix_built_by_two_requests_lists_both_in_order(tmp_path, monkeypatch):
    # A token budget of one block per step lets each request build exactly
    # one block before it is finished and the next one hits it.
    scheduler = make_scheduler(
        monkeypatch, tmp_path, max_num_batched_tokens=BLOCK_SIZE, max_num_seqs=1
    )
    a, c, d = create_requests(
        num_requests=3,
        num_tokens=12,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["a", "c", "d"],
    )

    scheduler.add_request(a)
    step(scheduler)  # a builds block 0
    finish(scheduler, a)

    scheduler.add_request(c)
    step(scheduler)  # c hits block 0, builds block 1
    finish(scheduler, c)

    scheduler.add_request(d)
    output = step(scheduler)  # d hits blocks 0 and 1
    record = owners(output)[d.request_id]

    assert record["cache_reused_tokens"] == 8
    assert record["prefix_sources"] == [[a.request_id, 4], [c.request_id, 4]]


def test_of_two_duplicate_copies_the_hit_names_the_one_it_reads(scheduler):
    # Prompt logprobs forbid a cache hit, so "b" recomputes "a"'s cached
    # prompt into a fresh block: two blocks with equal content hashes but
    # different IDs exist, built by different requests. The tracer keys
    # builders by block ID, so the hit must name the builder of the block
    # actually returned; a tracer keyed by content hash would collapse both
    # copies into one entry and could name the wrong builder.
    (a,) = create_requests(
        num_requests=1,
        num_tokens=4,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["a"],
    )
    (b,) = create_requests(
        num_requests=1,
        num_tokens=4,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["b"],
        prompt_logprobs=BLOCK_SIZE,
    )
    (c,) = create_requests(
        num_requests=1,
        num_tokens=8,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["c"],
    )

    prefill(scheduler, a)
    a_block = block_table(scheduler, a.request_id)[0]
    finish(scheduler, a)

    scheduler.add_request(b)
    output_b = step(scheduler)
    b_block = block_table(scheduler, b.request_id)[0]
    # The logprobs request recomputed the cached content instead of hitting it.
    assert owners(output_b)[b.request_id]["cache_reused_tokens"] == 0
    finish(scheduler, b)

    # Two blocks with equal hashes but different IDs and different builders.
    assert a_block.block_hash == b_block.block_hash
    assert a_block.block_id != b_block.block_id

    scheduler.add_request(c)
    output = step(scheduler)
    record = owners(output)[c.request_id]
    returned = block_table(scheduler, c.request_id)[0]

    # The hit names the builder of the block actually returned, whichever
    # copy the cache handed out.
    builders = {a_block.block_id: a.request_id, b_block.block_id: b.request_id}
    assert returned.block_id in builders
    assert record["cache_reused_tokens"] == BLOCK_SIZE
    assert record["prefix_sources"] == [[builders[returned.block_id], BLOCK_SIZE]]


def test_an_evicted_block_belongs_to_the_request_that_computed_it_again(
    tmp_path, monkeypatch
):
    # Three blocks of pool (one is reserved as the null block) force real
    # evictions: each new request evicts the least recently used cached
    # block and computes into it.
    scheduler = make_scheduler(monkeypatch, tmp_path, num_blocks=3)
    (a,) = create_requests(
        num_requests=1,
        num_tokens=4,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["a"],
    )
    _, p1, p2 = create_requests(
        num_requests=3, num_tokens=4, block_size=BLOCK_SIZE, req_ids=["p0", "p1", "p2"]
    )
    (e,) = create_requests(
        num_requests=1,
        num_tokens=4,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["e"],
    )
    (f,) = create_requests(
        num_requests=1,
        num_tokens=8,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["f"],
    )

    prefill(scheduler, a)  # block A cached with a's prompt
    finish(scheduler, a)
    prefill(scheduler, p1)  # block B cached with p1's prompt
    finish(scheduler, p1)
    prefill(scheduler, p2)  # evicts A, computes into it
    finish(scheduler, p2)
    prefill(scheduler, e)  # misses, evicts B, recomputes a's prompt into it
    finish(scheduler, e)

    scheduler.add_request(f)
    output = step(scheduler)
    record = owners(output)[f.request_id]

    # f's lookup reads e's copy of the block, so the hit names e, not the
    # evicted original builder a.
    assert record["cache_reused_tokens"] == 4
    assert record["prefix_sources"] == [[e.request_id, 4]]


def test_decoded_tokens_are_credited_when_they_start_a_new_block(scheduler):
    # Sampled zeros extend the all-zero prompt, so the hitting request's
    # prompt matches the builder's prompt plus its decode output.
    (a,) = create_requests(
        num_requests=1,
        num_tokens=6,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["a"],
    )
    (b,) = create_requests(
        num_requests=1,
        num_tokens=16,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["b"],
    )
    prefill(scheduler, a, token=0)  # 6 prompt tokens: block 0 full, block 1 half
    for _ in range(6):
        step(scheduler, token=0)  # decodes fill block 1, then block 2

    # The builder really computed twelve tokens, so a twelve-token hit is a
    # state the real cache can produce: all three blocks are full and cached.
    scheduler.add_request(b)
    output = step(scheduler)
    record = owners(output)[b.request_id]

    assert record["cache_reused_tokens"] == 12
    assert record["prefix_sources"] == [[a.request_id, 12]]


def test_a_block_the_trace_never_saw_computed_has_no_builder(tmp_path, monkeypatch):
    # Tracing starts after the blocks were cached: the scheduler is real and
    # constructed without the trace env, so its first steps record nothing.
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=64,
    )
    (a,) = create_requests(
        num_requests=1,
        num_tokens=8,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["a"],
    )
    (b,) = create_requests(
        num_requests=1,
        num_tokens=12,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["b"],
    )
    prefill(scheduler, a)
    finish(scheduler, a)

    # Attach the external SDK writer late; scheduler, requests and KV-cache
    # manager stay real.
    scheduler._energy_trace.lifecycle = FakeLifecycle("vllm", "scheduler")

    scheduler.add_request(b)
    output = step(scheduler)
    record = owners(output)[b.request_id]

    assert record["cache_reused_tokens"] == 8
    assert record["prefix_sources"] == [[None, 8]]


def test_only_a_requests_first_step_reuses_the_cache(scheduler):
    (a,) = create_requests(
        num_requests=1, num_tokens=10, block_size=BLOCK_SIZE, req_ids=["a"]
    )
    first = owners(prefill(scheduler, a))[a.request_id]
    assert first["cache_reused_tokens"] == 0
    assert first["prefix_sources"] == []

    output = step(scheduler)
    later = owners(output)[a.request_id]
    assert later["cache_reused_tokens"] is None
    assert later["prefix_sources"] is None


def test_a_resumed_request_reports_the_hit_of_its_new_cache_lookup(
    tmp_path, monkeypatch
):
    # A budget of two blocks per step leaves the request mid-prefill when it
    # is preempted, so the resume performs a real second cache lookup.
    scheduler = make_scheduler(
        monkeypatch, tmp_path, max_num_batched_tokens=8, max_num_seqs=1
    )
    (a,) = create_requests(
        num_requests=1,
        num_tokens=12,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["a"],
    )
    scheduler.add_request(a)
    step(scheduler)  # computes 8 tokens; blocks 0 and 1 are cached
    assert a.num_computed_tokens == 8

    scheduler.running.remove(a)
    scheduler._preempt_request(a, 0.0)
    assert a.status == RequestStatus.PREEMPTED

    output = step(scheduler)  # rescheduled: real lookup hits its own blocks
    record = owners(output)[a.request_id]
    assert record["cache_reused_tokens"] == 8
    assert record["prefix_sources"] == [[a.request_id, 8]]

    later = owners(step(scheduler))[a.request_id]
    assert later["cache_reused_tokens"] is None
    assert later["prefix_sources"] is None


def test_a_hit_on_a_block_computed_in_the_same_step_finds_its_builder(
    tmp_path, monkeypatch
):
    # Async scheduling caches blocks optimistically at schedule time, so a
    # request later in the same schedule() call can hit blocks another
    # request computes in that very step.
    scheduler = make_scheduler(monkeypatch, tmp_path, async_scheduling=True)
    (r,) = create_requests(
        num_requests=1,
        num_tokens=8,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["r"],
    )
    (s,) = create_requests(
        num_requests=1,
        num_tokens=12,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["s"],
    )
    scheduler.add_request(r)
    scheduler.add_request(s)

    output = scheduler.schedule()
    record = owners(output)[s.request_id]
    assert record["prefix_sources"] == [[r.request_id, 8]]


def test_without_prefix_caching_no_builder_is_tracked(tmp_path, monkeypatch):
    enable_trace(monkeypatch, tmp_path)
    scheduler = create_scheduler(
        enable_prefix_caching=False,
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=64,
    )
    (a,) = create_requests(
        num_requests=1, num_tokens=10, block_size=BLOCK_SIZE, req_ids=["a"]
    )
    record = owners(prefill(scheduler, a))[a.request_id]
    assert record["prefix_role"] is None
    assert record["prefix_build_tokens"] is None
    assert record["prefix_hit_tokens"] is None
    assert record["prefix_sources"] == []


def test_hybrid_models_have_no_single_block_table_so_builders_are_unknown(
    tmp_path, monkeypatch
):
    enable_trace(monkeypatch, tmp_path)
    base = create_scheduler(
        enable_prefix_caching=True,
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=64,
    )
    vllm_config = base.vllm_config
    kv_cache_config = KVCacheConfig(
        num_blocks=10000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer1"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            KVCacheGroupSpec(
                ["layer2"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
        ],
    )
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    (a,) = create_requests(
        num_requests=1,
        num_tokens=8,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["a"],
    )
    (b,) = create_requests(
        num_requests=1,
        num_tokens=12,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["b"],
    )
    prefill(scheduler, a)
    finish(scheduler, a)

    scheduler.add_request(b)
    output = step(scheduler)
    record = owners(output)[b.request_id]

    # Two KV-cache groups mean no single block table, so the hit is reported
    # but its builders cannot be named.
    assert record["cache_reused_tokens"] == 8
    assert record["prefix_sources"] is None
