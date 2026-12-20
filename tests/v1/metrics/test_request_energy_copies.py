# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy-on-write accounting in the request-energy step trace."""

from types import SimpleNamespace

import pytest

from vllm.v1.metrics.request_energy import SchedulerEnergyTrace, WorkerEnergyTrace


class FakeLifecycle:
    def hold(self, execution_id):
        pass

    def admit(self, request_id, client_id=None):
        pass


def make_config(prefix_caching=True):
    return SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, data_parallel_size=1),
        model_config=SimpleNamespace(
            is_multimodal_model=False,
            runner_type="generate",
            hf_text_config=SimpleNamespace(),
        ),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0),
            prefetch=SimpleNamespace(offload_group_size=0),
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching),
    )


def make_request(rid, prompt_tokens, computed_tokens):
    return SimpleNamespace(
        request_id=rid,
        num_prompt_tokens=prompt_tokens,
        num_computed_tokens=computed_tokens,
        sampling_params=None,
        prefill_stats=None,
    )


def make_scheduler(blocks):
    """`blocks` maps request ID to its block IDs in one KV cache group."""
    manager = SimpleNamespace(
        req_to_blocks={
            rid: [SimpleNamespace(block_id=b, is_null=False) for b in ids]
            for rid, ids in blocks.items()
        },
        block_size=16,
    )
    return SimpleNamespace(
        requests={rid: make_request(rid, 100, 0) for rid in blocks},
        kv_cache_manager=SimpleNamespace(
            get_block_ids=lambda rid: (list(blocks[rid]),),
            coordinator=SimpleNamespace(single_type_managers=(manager,)),
        ),
        has_mamba_layers=False,
        connector=None,
        is_encoder_decoder=False,
    )


def make_output(scheduled, copies=None):
    return SimpleNamespace(
        num_scheduled_tokens=scheduled,
        total_num_scheduled_tokens=sum(scheduled.values()),
        kv_cache_block_copies=[
            SimpleNamespace(src_block_id=src, dst_block_id=dst)
            for src, dst in copies or ()
        ]
        or None,
        request_energy_trace=None,
    )


def snapshot(config, scheduler, output):
    trace = SchedulerEnergyTrace(config)
    trace.lifecycle = FakeLifecycle()
    trace.snapshot(scheduler, output)
    return output.request_energy_trace


def test_copy_is_charged_to_the_request_whose_block_it_fills():
    # "b" hit a cached prefix that ends inside block 7 and got the private
    # copy 12; "a" shares the step but caused no copy.
    scheduler = make_scheduler({"a": [3, 4], "b": [5, 12, 13]})
    output = make_output({"a": 16, "b": 40}, copies=[(7, 12)])
    trace = snapshot(make_config(), scheduler, output)
    owners = {o["request_id"]: o for o in trace["owners"]}
    assert owners["b"]["copy_operations"] == 1
    assert owners["a"]["copy_operations"] == 0
    assert trace["supported"]


def test_copies_in_several_kv_cache_groups_are_counted_separately():
    blocks = {"a": [5, 12]}
    scheduler = make_scheduler(blocks)
    scheduler.kv_cache_manager.get_block_ids = lambda rid: ([5, 12], [20, 21])
    output = make_output({"a": 40}, copies=[(7, 12), (9, 21)])
    trace = snapshot(make_config(), scheduler, output)
    assert trace["owners"][0]["copy_operations"] == 2


def test_without_prefix_caching_no_copy_can_occur_so_the_count_is_absent():
    scheduler = make_scheduler({"a": [3]})
    trace = snapshot(
        make_config(prefix_caching=False), scheduler, make_output({"a": 16})
    )
    assert trace["owners"][0]["copy_operations"] is None


def test_a_copy_without_a_scheduled_owner_makes_the_step_unsupported():
    scheduler = make_scheduler({"a": [3]})
    output = make_output({"a": 16}, copies=[(7, 99)])
    trace = snapshot(make_config(), scheduler, output)
    assert trace["owners"][0]["copy_operations"] == 0
    assert not trace["supported"]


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
    owners = worker.tracer.owners
    assert [o["prefix_role"] for o in owners] == [None, None, None]
    assert [o["prefix_build_tokens"] for o in owners] == [0, 0, None]
    assert [o["prefix_hit_tokens"] for o in owners] == [0, 0, None]
