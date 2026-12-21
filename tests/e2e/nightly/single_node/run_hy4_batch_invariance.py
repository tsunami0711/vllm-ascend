# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Opt-in HY4 BF16 regression on eight NPUs, outside automatic pytest collection.

Run from the checkout with a local HY4 checkpoint and an installed vLLM Ascend:

    export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
    python tests/e2e/nightly/single_node/run_hy4_batch_invariance.py --model LOCAL_CHECKPOINT --batch-size 4

The final JSON line reports generated tokens per second including prefill.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

TP_SIZE = 8
MAX_MODEL_LEN = 2176
LOGP_LIMIT = 0.01
PROMPTS = (
    "Continue counting: 1, 2, 3,",
    "Name three planets in the solar system.",
    "A box holds two green balls and four red balls. How many balls are inside?",
    "Write a short sentence explaining why the sky looks blue during the day and orange at sunset.",
)


class BatchObserver:
    """Record actual scheduler widths on the host without reading NPU tensors."""

    model_runner: Any

    def start_hy4_probe(self):
        self.hy4_widths = []

        def observe(module, inputs):
            self.hy4_widths.append(self.model_runner.input_batch.num_reqs)

        self.hy4_hook = self.model_runner.model.register_forward_pre_hook(observe)

    def finish_hy4_probe(self):
        self.hy4_hook.remove()
        return self.hy4_widths


def generate(llm, prompts, sampling):
    # Queue the entire batch before its first prefill, including on a busy host.
    core = llm.llm_engine.engine_core
    llm.collective_rpc("start_hy4_probe")
    try:
        start = time.perf_counter()
        core.call_utility("pause_scheduler", "keep", False)
        try:
            llm.enqueue(prompts, sampling_params=sampling, use_tqdm=False)
        finally:
            core.call_utility("resume_scheduler")
        results = llm.wait_for_completion(use_tqdm=False)
        elapsed = time.perf_counter() - start
    finally:
        widths = llm.collective_rpc("finish_hy4_probe")

    expected = [len(prompts)] * sampling.max_tokens
    if len(widths) != TP_SIZE or any(list(rank) != expected for rank in widths):
        raise AssertionError(f"Expected {expected} on all {TP_SIZE} ranks, observed {widths}")

    # Completion order can change with the batch size.
    outputs = {tuple(result.prompt_token_ids): result.outputs[0] for result in results}
    if len(results) != len(prompts) or len(outputs) != len(prompts):
        raise AssertionError("Missing or duplicated completions")
    rows = []
    for prompt in prompts:
        output = outputs[tuple(prompt["prompt_token_ids"])]
        if len(output.token_ids) != sampling.max_tokens or not output.logprobs:
            raise AssertionError("Incomplete output or missing logprobs")
        row = []
        for token, scores in zip(output.token_ids, output.logprobs, strict=True):
            logp = scores[token].logprob
            if not math.isfinite(logp):
                raise AssertionError("Non-finite selected-token logprob")
            row.append((token, logp))
        rows.append(row)
    return rows, elapsed


def compare(reference, batch):
    max_diff = 0.0
    for index, (solo, grouped) in enumerate(zip(reference, batch, strict=True)):
        for step, (expected, actual) in enumerate(zip(solo, grouped, strict=True)):
            diff = abs(expected[1] - actual[1])
            if expected[0] != actual[0] or diff >= LOGP_LIMIT:
                raise AssertionError(f"Prompt {index}, token {step}: solo={expected}, batched={actual}, diff={diff}")
            max_diff = max(max_diff, diff)
    return max_diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local HY4 BF16 checkpoint directory")
    parser.add_argument("--batch-size", type=int, choices=(2, 4), default=4)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("--model must point to a local checkpoint directory")
    if args.tokens < 4 or args.repeats < 2:
        parser.error("Use at least 4 tokens and 2 timed repeats")

    # Import only on explicit execution so collection and --help need no NPU runtime.
    from vllm import LLM, SamplingParams

    sampling = SamplingParams(temperature=0.0, max_tokens=args.tokens, logprobs=1, ignore_eos=True, detokenize=False)
    llm = LLM(
        model=str(args.model.resolve()),
        seed=42,
        tensor_parallel_size=TP_SIZE,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        worker_extension_cls=f"{Path(__file__).stem}.BatchObserver",
        trust_remote_code=False,
        dtype="bfloat16",
        load_format="safetensors",
        generation_config="vllm",
        enforce_eager=True,
        block_size=128,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        async_scheduling=False,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=args.batch_size,
        mm_processor_cache_gb=0,
        gpu_memory_utilization=0.5,
        logprobs_mode="processed_logprobs",
        additional_config={"hy4_batch_invariance": True},
    )
    try:
        tokenizer = llm.get_tokenizer()
        prompts = [{"prompt_token_ids": tokenizer.encode(text)} for text in PROMPTS[: args.batch_size]]
        reference = [generate(llm, [prompt], sampling)[0][0] for prompt in prompts]
        warmup, _ = generate(llm, prompts, sampling)
        max_diff = compare(reference, warmup)
        durations = []
        for _ in range(args.repeats):
            batch, elapsed = generate(llm, prompts, sampling)
            max_diff = max(max_diff, compare(reference, batch))
            durations.append(elapsed)
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(
        json.dumps(
            {
                "batch_size": args.batch_size,
                "tokens_per_request": args.tokens,
                "max_abs_logp_diff": max_diff,
                "timed_batch_seconds": durations,
                "output_tokens_per_second": args.batch_size * args.tokens * args.repeats / sum(durations),
            }
        )
    )


if __name__ == "__main__":
    main()
