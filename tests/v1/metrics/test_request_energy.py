# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix-cache provenance in the request-energy step trace."""

from types import SimpleNamespace

from vllm.v1.metrics.request_energy import SchedulerEnergyTrace

BLOCK_SIZE = 4


class FakeLifecycle:
    def hold(self, execution_id):
        pass

    def admit(self, request_id, client_id=None):
        pass

    def request(self, request_id, event, **kwargs):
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


class FakeEngine:
    """A scheduler whose block tables and cache hits the test sets by hand."""

    def __init__(self, prefix_caching=True, groups=1):
        self.trace = SchedulerEnergyTrace(make_config(prefix_caching))
        self.trace.lifecycle = FakeLifecycle()
        self.tables = {}
        manager = SimpleNamespace(req_to_blocks=self.tables, block_size=BLOCK_SIZE)
        self.scheduler = SimpleNamespace(
            requests={},
            kv_cache_manager=SimpleNamespace(
                coordinator=SimpleNamespace(single_type_managers=(manager,) * groups)
            ),
            has_mamba_layers=False,
            connector=None,
            is_encoder_decoder=False,
        )

    def admit(self, rid, blocks, hit=0, prompt=100):
        """A request enters with `blocks`; its first `hit` tokens are cached."""
        self.tables[rid] = [SimpleNamespace(block_id=b) for b in blocks]
        self.scheduler.requests[rid] = SimpleNamespace(
            request_id=rid,
            num_prompt_tokens=prompt,
            num_computed_tokens=hit,
            sampling_params=None,
            prefill_stats=None,
        )

    def preempt(self, rid, blocks, hit):
        """Preemption frees the blocks; rescheduling hits the cache anew."""
        self.trace.release(self.scheduler.requests[rid])
        self.admit(rid, blocks, hit)

    def step(self, scheduled):
        """Schedule {rid: tokens}; return the owners, by request ID."""
        output = SimpleNamespace(
            num_scheduled_tokens=scheduled,
            total_num_scheduled_tokens=sum(scheduled.values()),
            kv_cache_block_copies=None,
            request_energy_trace=None,
        )
        self.trace.snapshot(self.scheduler, output)
        for rid, count in scheduled.items():
            self.scheduler.requests[rid].num_computed_tokens += count
        return {o["request_id"]: o for o in output.request_energy_trace["owners"]}


def test_a_hit_is_credited_to_the_request_that_computed_the_blocks():
    engine = FakeEngine()
    engine.admit("a", [10, 11])
    engine.step({"a": 8})
    engine.admit("b", [10, 11, 20], hit=8)
    b = engine.step({"b": 4})["b"]
    assert b["cache_reused_tokens"] == 8
    assert b["prefix_sources"] == [["a", 8]]


def test_a_prefix_built_by_two_requests_lists_both_in_order():
    engine = FakeEngine()
    engine.admit("a", [10])
    engine.step({"a": 4})
    engine.admit("c", [10, 11], hit=4)
    engine.step({"c": 4})
    engine.admit("d", [10, 11, 12], hit=8)
    assert engine.step({"d": 4})["d"]["prefix_sources"] == [["a", 4], ["c", 4]]


def test_an_evicted_block_belongs_to_the_request_that_computed_it_again():
    engine = FakeEngine()
    engine.admit("a", [10])
    engine.step({"a": 4})
    # Block 10 was evicted and handed to "e", which computes into it.
    engine.admit("e", [10])
    engine.step({"e": 4})
    engine.admit("f", [10, 13], hit=4)
    assert engine.step({"f": 4})["f"]["prefix_sources"] == [["e", 4]]


def test_of_two_duplicate_copies_the_hit_names_the_one_it_reads():
    engine = FakeEngine()
    engine.admit("a", [10])
    engine.admit("b", [30])
    engine.step({"a": 4, "b": 4})
    engine.admit("c", [30, 31], hit=4)
    assert engine.step({"c": 4})["c"]["prefix_sources"] == [["b", 4]]


def test_a_hit_on_a_block_computed_in_the_same_step_finds_its_builder():
    engine = FakeEngine()
    engine.admit("s", [40, 41], hit=4)
    engine.admit("r", [40])
    owners = engine.step({"s": 4, "r": 4})
    assert owners["s"]["prefix_sources"] == [["r", 4]]


def test_decoded_tokens_are_credited_when_they_start_a_new_block():
    engine = FakeEngine()
    engine.admit("a", [10, 11, 12], prompt=6)
    engine.step({"a": 6})  # prompt fills block 10 and half of block 11
    engine.step({"a": 1})  # stays in block 11
    engine.step({"a": 1})
    engine.step({"a": 1})  # position 8 starts block 12
    engine.admit("b", [10, 11, 12, 20], hit=12)
    assert engine.step({"b": 4})["b"]["prefix_sources"] == [["a", 12]]


def test_a_block_the_trace_never_saw_computed_has_no_builder():
    engine = FakeEngine()
    engine.admit("a", [50, 51], hit=4)
    assert engine.step({"a": 4})["a"]["prefix_sources"] == [[None, 4]]


def test_only_a_requests_first_step_reuses_the_cache():
    engine = FakeEngine()
    engine.admit("a", [10, 11])
    first = engine.step({"a": 4})["a"]
    later = engine.step({"a": 4})["a"]
    assert first["cache_reused_tokens"] == 0 and first["prefix_sources"] == []
    assert later["cache_reused_tokens"] is None and later["prefix_sources"] is None


def test_a_resumed_request_reports_the_hit_of_its_new_cache_lookup():
    engine = FakeEngine()
    engine.admit("a", [10, 11, 12])
    engine.step({"a": 8})
    # Preempted; on rescheduling its own first block is still cached.
    engine.preempt("a", [10, 21, 22], hit=4)
    resumed = engine.step({"a": 8})["a"]
    assert resumed["cache_reused_tokens"] == 4
    assert resumed["prefix_sources"] == [["a", 4]]
    assert resumed["recompute_tokens"] == 4
    assert engine.step({"a": 1})["a"]["cache_reused_tokens"] is None


def test_without_prefix_caching_no_builder_is_tracked():
    engine = FakeEngine(prefix_caching=False)
    engine.admit("a", [10])
    assert engine.step({"a": 4})["a"]["prefix_sources"] == []
    assert engine.trace.builders == {}


def test_hybrid_models_have_no_single_block_table_so_builders_are_unknown():
    engine = FakeEngine(groups=2)
    engine.admit("a", [10, 11], hit=4)
    a = engine.step({"a": 4})["a"]
    assert a["cache_reused_tokens"] == 4 and a["prefix_sources"] is None
