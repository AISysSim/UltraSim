# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""vLLM 0.18's V1 `Scheduler` behind the loop's `Scheduler` protocol. vLLM is imported inside
`__init__`, never at module import; the configs come from `EngineArgs` with the real launch's flags
and the KV block count from the recorded launch line."""

from __future__ import annotations

import json
from pathlib import Path

from ultrasim.frontend.serving.loop import Batch, BatchEntry, Prompt


def accepted_now(drafts: int, tokens_left: int, accepted_left: int) -> int:
    """Remaining accepted tokens spread evenly over the remaining verify steps. `tokens_left -
    accepted_left` is the verify steps left and drops by exactly one a step whatever is accepted, so
    a request with no draft shortfall takes exactly `L - 1 - A` verify steps. Capped by scheduled
    drafts and tokens left; a shortfall is carried.
    """
    steps_left = tokens_left - accepted_left
    wanted = accepted_left if steps_left <= 0 else -(-accepted_left // steps_left)
    return min(drafts, wanted, tokens_left - 1)


SHARED_PREFIX_ID = -1


def first_ids(first_id: int, prefix_length: int, prompt_tokens: int) -> tuple[int, ...]:
    """A first-turn prompt's ids: the step's shared prefix, then its own id, so every prompt of the
    step hits the prefix's blocks and none past them."""
    return (SHARED_PREFIX_ID,) * prefix_length + (first_id,) * (prompt_tokens - prefix_length)


def continued_ids(first_ids: tuple[int, ...], prompt_tokens: int) -> tuple[int, ...]:
    """A later turn's prompt ids: turn 0's, then 0 for every later token, which `update` fed back
    for each sampled one; so turn k+1's prefix hashes to turn k's blocks."""
    return first_ids + (0,) * (prompt_tokens - len(first_ids))


class VllmScheduler:
    def __init__(
        self, engine_args, kv_blocks: int, kv_cache_groups: list, batch_table: Path
    ) -> None:
        from vllm.usage.usage_lib import UsageContext
        from vllm.utils.hashing import get_hash_fn_by_name
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
        from vllm.v1.kv_cache_interface import KVCacheConfig
        from vllm.v1.structured_output import StructuredOutputManager

        vllm_config = engine_args.create_engine_config(UsageContext.OPENAI_API_SERVER)
        cache_config = vllm_config.cache_config
        cache_config.num_gpu_blocks = kv_blocks
        # The model's own groups (`TracedModel.kv_cache_groups`), at the instance's block count.
        kv_cache_config = KVCacheConfig(
            num_blocks=kv_blocks, kv_cache_tensors=[], kv_cache_groups=kv_cache_groups
        )
        scheduler_class = vllm_config.scheduler_config.get_scheduler_cls()
        self.scheduler = scheduler_class(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=cache_config.block_size,
            log_stats=False,
        )
        self.block_hasher = None
        if cache_config.enable_prefix_caching:
            hash_fn = get_hash_fn_by_name(cache_config.prefix_caching_hash_algo)
            init_none_hash(hash_fn)
            self.block_hasher = get_request_block_hasher(cache_config.block_size, hash_fn)
        self.vllm_config = vllm_config
        self.batch_table = batch_table
        batch_table.write_text("", encoding="utf-8")
        # opened once with a 1 MiB buffer: a step's line reaches the disk when the buffer fills or
        # the scheduler is collected; nothing reads the table during the run, and a flush a step
        # was a write system call a step
        self.table = batch_table.open("a", encoding="utf-8", buffering=1 << 20)
        self.iteration = 0
        self.output = None
        self.considered = 0
        speculative_config = vllm_config.speculative_config
        self.drafts = (
            speculative_config.num_speculative_tokens if speculative_config is not None else 0
        )
        self.accepted_left: dict[str, int] = {}

    def _validate(self, prompt: Prompt) -> None:
        """The one validation point for `requests.jsonl` and a step's requests of `workload.json`,
        refusing with the prompt id: `accepted_tokens` given with no drafts; None with drafts (no
        fixed rate: nothing defaults); negative; `A > drafts * (L - 1 - A)`."""
        accepted = prompt.accepted_tokens
        if accepted is None:
            if self.drafts:
                raise ValueError(
                    f"prompt {prompt.id}: no accepted_tokens with {self.drafts} speculative tokens"
                )
            return
        if not self.drafts:
            raise ValueError(
                f"prompt {prompt.id}: accepted_tokens {accepted} with no speculative_config"
            )
        if accepted < 0:
            raise ValueError(f"prompt {prompt.id}: accepted_tokens {accepted} is negative")
        verify_steps = prompt.output_tokens - 1 - accepted
        if accepted > self.drafts * verify_steps:
            raise ValueError(
                f"prompt {prompt.id}: accepted_tokens {accepted} exceeds {self.drafts} drafts x "
                f"{verify_steps} verify steps"
            )

    def add(self, prompt: Prompt, now_ns: int) -> None:
        self._validate(prompt)
        self.accepted_left[str(prompt.id)] = prompt.accepted_tokens or 0
        self.scheduler.add_request(self._request(prompt, now_ns))

    def add_prefilled(self, prompt: Prompt, kv_tokens: int, now_ns: int) -> None:
        """`prompt` with its first `kv_tokens` already in KV, as vLLM's scheduler takes a request
        whose remote KV has landed (`_update_waiting_for_remote_kv`): waiting with those tokens
        computed, its blocks allocated at its first schedule, which computes the rest."""
        self._validate(prompt)
        self.accepted_left[str(prompt.id)] = prompt.accepted_tokens or 0
        request = self._request(prompt, now_ns)
        request.num_computed_tokens = kv_tokens
        self.scheduler.add_request(request)

    def cached_tokens(self, prompt: Prompt) -> int:
        """The prompt tokens the prefix cache holds for `prompt`, as vLLM's scheduler finds them on
        admitting a request (`get_computed_blocks`): whole blocks, every token but the last at
        most, 0 without prefix caching. With `log_stats` off it changes no state."""
        _, tokens = self.scheduler.kv_cache_manager.get_computed_blocks(self._request(prompt, 0))
        return tokens

    def _request(self, prompt: Prompt, now_ns: int):
        from vllm.sampling_params import SamplingParams
        from vllm.v1.request import Request

        # The real token ids, so vLLM's prefix cache hits where the real one did; without them,
        # distinct ids a prompt (as vLLM's own test requests), which share no block.
        token_ids = list(prompt.prompt_token_ids) or [prompt.id] * prompt.prompt_tokens
        return Request(
            request_id=str(prompt.id),
            prompt_token_ids=token_ids,
            sampling_params=SamplingParams(max_tokens=prompt.output_tokens, ignore_eos=True),
            pooling_params=None,
            arrival_time=now_ns / 1e9,
            block_hasher=self.block_hasher,
        )

    def schedule(self, now_ns: int) -> Batch:
        """`scheduler.schedule()`; a request with prompt tokens still to prefill, or a chunk past
        the prompt of more than 1 + drafts tokens, is a `prefill` entry of that chunk, else
        `decode`; an entry samples a token when its chunk completes the request's tokens. The
        iteration's row goes to `batch_table` (JSONL)."""
        # vLLM's waiting loop stops once the running requests reach max_num_seqs: a full batch
        # visits no waiting request (`host_spans.targets.visited_requests`)
        self.considered = min(
            len(self.scheduler.running)
            + len(self.scheduler.waiting)
            + len(self.scheduler.skipped_waiting),
            self.scheduler.max_num_running_reqs,
        )
        self.output = self.scheduler.schedule()
        entries = []
        for request_id, tokens in self.output.num_scheduled_tokens.items():
            request = self.scheduler.requests[request_id]
            prior_computed_tokens = request.num_computed_tokens - tokens
            # vLLM splits decodes from prefills at 1 + drafts tokens: a recompute past the prompt is
            # a prefill chunk
            past_prompt = prior_computed_tokens >= request.num_prompt_tokens
            phase = "decode" if past_prompt and tokens <= 1 + self.drafts else "prefill"
            context = prior_computed_tokens if phase == "prefill" else 0
            samples = 0
            if not request.is_prefill_chunk:
                drafts = len(self.output.scheduled_spec_decode_tokens.get(request_id, ()))
                tokens_left = request.max_tokens - request.num_output_tokens
                samples = 1 + accepted_now(drafts, tokens_left, self.accepted_left[request_id])
            entries.append(
                BatchEntry(int(request_id), phase, tokens, samples=samples, kv_tokens=context)
            )
        # Without speculation a step samples or not, written as the real hook writes it.
        samples = [entry.samples if self.drafts else bool(entry.samples) for entry in entries]
        preempted = sorted(int(request_id) for request_id in self.output.preempted_req_ids or ())
        self.table.write(
            json.dumps(
                {
                    "iteration": self.iteration,
                    "request_ids": [entry.prompt_id for entry in entries],
                    "phase": [entry.phase for entry in entries],
                    "tokens": [entry.tokens for entry in entries],
                    "samples": samples,
                    "preempted": preempted,
                }
            )
            + "\n"
        )
        self.iteration += 1
        return tuple(entries)

    def close(self) -> None:
        """The batch table flushed and closed: its lines are on disk for a reader while the
        scheduler lives."""
        self.table.close()

    def counts(self) -> dict[str, int]:
        """The last schedule's `visited_requests`: the requests running and waiting when it was
        called, at most `max_num_seqs`."""
        return {"visited_requests": self.considered}

    def update(self, batch: Batch, now_ns: int) -> None:
        """`scheduler.update_from_output(...)` with each entry's `samples` tokens, then
        `self.drafts` draft tokens for every request still running, as the drafter proposes them
        (vLLM skips prefill chunks and finished requests).
        """
        from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput

        request_ids = [str(entry.prompt_id) for entry in batch]
        for entry in batch:
            self.accepted_left[str(entry.prompt_id)] -= max(entry.samples - 1, 0)
        self.scheduler.update_from_output(
            self.output,
            ModelRunnerOutput(
                req_ids=request_ids,
                req_id_to_index={request_id: index for index, request_id in enumerate(request_ids)},
                sampled_token_ids=[[0] * entry.samples for entry in batch],
            ),
        )
        self.scheduler.update_draft_token_ids(
            DraftTokenIds(request_ids, [[0] * self.drafts] * len(request_ids))
        )

    def abort(self, prompt_ids: list[int]) -> None:
        """`scheduler.finish_requests(..., FINISHED_ABORTED)`, then `reset_prefix_cache()`: an abort
        of every request pauses generation and clears the cache."""
        from vllm.v1.request import RequestStatus

        request_ids = [str(prompt_id) for prompt_id in prompt_ids]
        self.scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)
        for request_id in request_ids:
            del self.accepted_left[request_id]
        self.scheduler.reset_prefix_cache()


def launch_engine_args(
    model_config: Path, directory: Path, *, tensor_parallel_size: int, enable_expert_parallel: bool
):
    """`EngineArgs` with the reference launch's flags over the model's HF `config.json` alone (no
    weights, no tokenizer)."""
    from vllm.engine.arg_utils import EngineArgs

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_bytes(model_config.read_bytes())
    # One visible gpu cannot host tensor parallel above 1; "mp" only names the executor no one
    # builds here.
    return EngineArgs(
        model=str(directory),
        tensor_parallel_size=tensor_parallel_size,
        enable_expert_parallel=enable_expert_parallel,
        async_scheduling=False,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        skip_tokenizer_init=True,
        distributed_executor_backend="mp",
    )
