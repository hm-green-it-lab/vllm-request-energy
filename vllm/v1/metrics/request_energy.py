# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal request snapshots; hardware collection lives outside vLLM."""

import itertools
import os
import uuid


def _sdk():
    try:
        from request_energy import instrumentation
    except ImportError as error:
        raise RuntimeError(
            "Tracing requires llm-request-energy in the engine environment. "
            "Install the tested 0.2.1 wheel from "
            "https://github.com/hm-green-it-lab/inference-energy-attributor"
        ) from error
    return instrumentation


class SchedulerEnergyTrace:
    def __init__(self, config):
        self.lifecycle = None
        self.step = 0
        self.ranges = {}
        # Which request last computed into each KV block, by block ID; see
        # `register_builders`. Bounded by the number of KV blocks.
        self.builders: dict[int, str] = {}
        # Requests preempted since they were last scheduled: their next step
        # starts from a fresh cache lookup, like a first step.
        self.resumed: set[str] = set()
        self.config = config
        if os.environ.get("REQUEST_ENERGY_TRACE_DIR"):
            self.lifecycle = _sdk().LifecycleTracer("vllm", "scheduler")
        self.session = uuid.uuid4().hex

    def close(self):
        if self.lifecycle is not None:
            self.lifecycle.close()
            self.lifecycle = None

    @staticmethod
    def client_id(request):
        params = request.sampling_params
        extra = params.extra_args if params is not None else None
        return extra.get("request_energy_client_id") if extra else None

    def arrive(self, request):
        if self.lifecycle:
            self.lifecycle.request(
                request.request_id, "arrive", client_id=self.client_id(request)
            )

    def finish(self, request):
        if self.lifecycle:
            self.lifecycle.request(
                request.request_id,
                "cancel" if "ABORT" in request.status.name else "finish",
                outcome=request.status.name,
            )
            self.ranges.pop(request.request_id, None)
            self.resumed.discard(request.request_id)

    def release(self, request):
        if self.lifecycle:
            self.lifecycle.request(request.request_id, "release")
            self.resumed.add(request.request_id)

    @staticmethod
    def block_tables(scheduler):
        """Each request's KV blocks in token order, and the tokens per block.

        Builders are tracked per block, which needs one block table per
        request: None for hybrid models, whose KV cache groups each have their
        own blocks, and for prefill context parallelism.
        """
        managers = scheduler.kv_cache_manager.coordinator.single_type_managers
        if len(managers) != 1 or getattr(scheduler, "pcp_world_size", 1) > 1:
            return None, 0
        return managers[0].req_to_blocks, managers[0].block_size

    def register_builders(self, blocks, block_size, start, end, builder):
        """Record `builder` as the request computing tokens [start, end).

        A computed token's KV lands in the block covering its position, so
        that block's KV is the builder's work. A cache hit later hands another
        request this very block, so its builder is exact: a duplicate copy of
        the same tokens is a different block, and an evicted block is only
        reused for new tokens, which its new owner computes - overwriting the
        entry - before anyone can hit it.
        """
        # A block the range starts inside already holds earlier tokens of
        # this request: cache hits are whole blocks, so a partly filled block
        # is the request's own, registered when it computed into it first,
        # and private until full. Skipping it makes a decode step register
        # one block in `block_size` steps instead of one in every step.
        last = min(len(blocks), -(-end // block_size))
        for index in range(-(-start // block_size), last):
            if not blocks[index].is_null:
                self.builders[blocks[index].block_id] = builder

    def prefix_sources(self, blocks, block_size, reused):
        """Builders of the first `reused` tokens, as [[builder, tokens], ...].

        These are the leading blocks a cache hit put into the request's block
        table. A builder is None for a block the trace never saw computed.
        """
        runs: list[list] = []
        for start in range(0, reused, block_size):
            index = start // block_size
            builder = (
                self.builders.get(blocks[index].block_id)
                if index < len(blocks)
                else None
            )
            tokens = min(block_size, reused - start)
            if runs and runs[-1][0] == builder:
                runs[-1][1] += tokens
            else:
                runs.append([builder, tokens])
        return runs

    @staticmethod
    def copy_owners(scheduler, output):
        """Charge each of this step's copy-on-write block copies to its request.

        A prefix-cache hit that ends inside a block shares that block's
        leading tokens, but the request must write its own tokens after them.
        The KV cache manager therefore gives the request a private copy of the
        shared block (`_apply_cow`), and the worker copies the block before the
        forward pass of the step that carries it in `kv_cache_block_copies`.
        The copy's destination is that fresh private block, which sits in the
        block table of exactly the request that caused it, so the request is
        found by its block IDs.

        Returns the number of block copies per request ID and whether every
        copy was matched to a request scheduled in this step. An unmatched
        copy is work this step does for no owner it records.
        """
        copies = output.kv_cache_block_copies
        if not copies:
            return {}, True
        pending = {copy.dst_block_id for copy in copies}
        counts = {}
        for rid in output.num_scheduled_tokens:
            block_ids = scheduler.kv_cache_manager.get_block_ids(rid)
            matched = pending.intersection(itertools.chain.from_iterable(block_ids))
            if matched:
                counts[rid] = len(matched)
                pending -= matched
        return counts, not pending

    def snapshot(self, scheduler, output):
        if not self.lifecycle:
            return
        self.step += 1
        execution_id = f"{self.session}:{self.step}"
        if output.total_num_scheduled_tokens:
            self.lifecycle.hold(execution_id)
        owners = []
        supported = (
            self.config.speculative_config is None
            and self.config.parallel_config.pipeline_parallel_size == 1
            and self.config.parallel_config.data_parallel_size == 1
            and not scheduler.has_mamba_layers
            and scheduler.connector is None
            and not scheduler.is_encoder_decoder
            and not self.config.model_config.is_multimodal_model
            and not getattr(self.config.offload_config.uva, "cpu_offload_gb", 0)
            and not self.config.offload_config.prefetch.offload_group_size
            and self.config.model_config.runner_type == "generate"
        )
        # Prefix caching has to be on for a prefix role to mean anything:
        # with it off nothing is shared, so there is no builder and no warm
        # hit, and the attribution must see an absent role rather than a
        # zero that looks like a measured "built nothing".
        prefix_caching = bool(
            getattr(self.config.cache_config, "enable_prefix_caching", False)
        )
        # Register this step's builders before looking up any hit, so that a
        # hit on a block computed in this same step finds its builder.
        tables, block_size = (
            self.block_tables(scheduler) if prefix_caching else (None, 0)
        )
        if tables is not None:
            requests = scheduler.requests
            for rid, count in output.num_scheduled_tokens.items():
                before = requests[rid].num_computed_tokens
                # Only a step that starts a new block registers anything; most
                # decode steps stay inside a block the request already began.
                if -(-before // block_size) < -(-(before + count) // block_size):
                    self.register_builders(
                        tables.get(rid, ()), block_size, before, before + count, rid
                    )
        # Copy-on-write only follows a prefix-cache hit, so with prefix caching
        # off no copy can occur and the count is absent rather than zero, as
        # for the prefix role. A copy that matches no scheduled owner would be
        # charged to whoever shares the step, so the step is not trusted.
        copies, copies_matched = self.copy_owners(scheduler, output)
        copies_possible = prefix_caching or bool(output.kv_cache_block_copies)
        supported = supported and copies_matched
        for rid, count in output.num_scheduled_tokens.items():
            request = scheduler.requests[rid]
            before = request.num_computed_tokens
            prompt = max(0, min(count, request.num_prompt_tokens - before))
            decode = count - prompt
            previous = self.ranges.get(rid, [])
            repeated = sum(
                max(0, min(before + count, right) - max(before, left))
                for left, right in previous
            )
            merged: list[tuple[int, int]] = []
            for left, right in sorted([*previous, (before, before + count)]):
                if merged and left <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
                else:
                    merged.append((left, right))
            self.ranges[rid] = merged
            phase = "mixed" if prompt and decode else "prefill" if prompt else "decode"
            # Shared-prefix role, for builder-pays attribution. `prefill_stats`
            # is set when the request is first scheduled and carries how many
            # prompt tokens the prefix cache supplied; the rest of the prompt
            # is computed here and written into the cache for later requests
            # to reuse. So the tokens this step computes are what this owner
            # contributes to the shared prefix, and `num_cached_tokens` is
            # what it took from one.
            #
            # `num_cache_creation_tokens` is deliberately not used: it is only
            # computed in `PrefillStats.finalize`, at request completion, and
            # ownership has to be recorded while the step is running.
            stats = getattr(request, "prefill_stats", None)
            hit = int(getattr(stats, "num_cached_tokens", 0) or 0) if stats else 0
            built = prompt if prefix_caching else 0
            prefix_role = None
            if prefix_caching:
                # Building wins a mixed step: the owner is charged for the
                # part it built, and the hit count stays for diagnostics.
                prefix_role = "build" if built else ("hit" if hit else None)
            # Tokens the request did not compute because the prefix cache held
            # them. A request takes them in its first step, and again after a
            # preemption: that frees its blocks, and rescheduling looks the
            # prompt up in the cache anew. Both lookups start the request at
            # `before`. vLLM's own `prefill_stats` record only the first.
            resumed = rid in self.resumed
            self.resumed.discard(rid)
            reused = before if not previous or resumed else None
            sources = None
            if reused == 0 and not prefix_caching:
                sources = []
            elif reused is not None and tables is not None:
                sources = self.prefix_sources(tables.get(rid, ()), block_size, reused)
            self.lifecycle.admit(rid, client_id=self.client_id(request))
            owners.append(
                {
                    "request_id": rid,
                    "phase": phase,
                    "computed_tokens": count,
                    "prefill_tokens": prompt,
                    "decode_tokens": decode,
                    "context_tokens": before + count,
                    "recompute_tokens": repeated,
                    "prefix_role": prefix_role,
                    "prefix_build_tokens": built if prefix_caching else None,
                    "prefix_hit_tokens": hit if prefix_caching else None,
                    "kv_read_token_pairs": (
                        None
                        if getattr(
                            self.config.model_config.hf_text_config,
                            "sliding_window",
                            None,
                        )
                        else count * before + count * (count + 1) // 2
                    ),
                    "cache_reused_tokens": reused,
                    # Who computed the reused tokens; sums to
                    # cache_reused_tokens. Null in steps without a cache
                    # lookup, and for hybrid models, whose builders are not
                    # tracked.
                    "prefix_sources": sources,
                    "copy_operations": (
                        copies.get(rid, 0) if copies_possible else None
                    ),
                    "flops_estimate": None,
                    "read_bytes_estimate": None,
                    "write_bytes_estimate": None,
                }
            )
        output.request_energy_trace = {
            "execution_id": execution_id,
            "owners": owners,
            "supported": supported,
        }

    def complete(self, output):
        if self.lifecycle and output.request_energy_trace:
            self.lifecycle.release_hold(output.request_energy_trace["execution_id"])


class WorkerEnergyTrace:
    def __init__(self, device, rank):
        self.tracer = None
        self.context = None
        if os.environ.get("REQUEST_ENERGY_TRACE_DIR"):
            self.tracer = _sdk().CudaStepTracer("vllm", f"worker-{rank}", device=device)

    def close(self):
        if self.tracer is not None:
            self.tracer.close()
            self.tracer = None

    def begin_forward(self, output):
        self.context = getattr(output, "request_energy_trace", None)
        if self.tracer and self.context and output.total_num_scheduled_tokens:
            key = self.context["execution_id"] + ":forward"
            self.tracer.begin(
                key,
                self.context["owners"],
                supported=self.context["supported"],
                logical_step_id=self.context["execution_id"],
            )
            return key
        return None

    def begin_sample(self):
        if self.tracer and self.context:
            from request_energy.instrumentation import sampling_owners

            key = self.context["execution_id"] + ":sampling"
            # The block copies run before the forward pass and are recorded
            # there; carried into the sampling interval they would count twice.
            # The same holds for the shared-prefix build: SEAM's activity
            # vector reads prefix_build_tokens off every owner row, so the
            # sampling row must not carry it again.
            owners = [
                {
                    **owner,
                    "copy_operations": (
                        0 if owner.get("copy_operations") is not None else None
                    ),
                    "prefix_role": None,
                    "prefix_build_tokens": (
                        0 if owner.get("prefix_build_tokens") is not None else None
                    ),
                    "prefix_hit_tokens": (
                        0 if owner.get("prefix_hit_tokens") is not None else None
                    ),
                }
                for owner in sampling_owners(self.context["owners"])
            ]
            self.tracer.begin(
                key,
                owners,
                supported=self.context["supported"],
                work_kind="sampling",
                logical_step_id=self.context["execution_id"],
            )
            return key
        return None

    def end(self, key):
        if self.tracer and key:
            self.tracer.end(key)
