# HY4 BF16 inference baseline

## Tested software stack

| Component | Version |
| --- | --- |
| Accelerator | Ascend A5 (Ascend950DT) |
| Host OS | openEuler 24.03 LTS-SP4 |
| Host Ascend driver | `25.1.rc3` |
| vLLM-Ascend | `codex/hy4-bf16-baseline` based on `hy4-v0.30.0@2e47626d5` |
| vLLM | `ced6857afa0ea7b2e3f0846a62e1394e90f15607` with the bundled sink patch |
| CANN | `9.2.1` |
| Python | `3.12.16` |
| PyTorch | `2.10.0+cpu` |
| torch-npu | `2.10.0.post7` |
| Triton-Ascend | `3.6.0.post2` (Triton module version `3.6.0`) |
| Transformers | `5.14.1` |
| Checkpoint source | `tencent/Hy4@c10c0de5b6`, native BF16 |

The validation runs mounted the two Python source checkouts and reused the
native extensions and custom operator package in image `d8988501ab82`.

```text
quay.nju.edu.cn/ascend/vllm-ascend@sha256:405288f86ee6355b476474e086639cc436506e04b5cbc7c04eed970f87ed89a1
```

## Prepare the paired vLLM checkout

The HCCL and NPU IPC weight-transfer fixes and BF16 DFly support are
already in this vLLM-Ascend branch. The sink reload patch is the only
patch to apply separately.

Apply the [companion patch](./vllm-ced6857afa-sink-loader.patch) from this
checkout. Set `VLLM_SOURCE` to the local vLLM checkout at the pinned commit.

```bash
ASCEND_SOURCE=$(git rev-parse --show-toplevel)
test "$(git -C "$VLLM_SOURCE" rev-parse HEAD)" = "$(cat "$ASCEND_SOURCE/.github/vllm-main-verified.commit")"
patch="$ASCEND_SOURCE/docs/developer_guide/hy4/vllm-ced6857afa-sink-loader.patch"
git -C "$VLLM_SOURCE" apply --check "$patch"
git -C "$VLLM_SOURCE" apply "$patch"
```

Use the prepared checkouts for vLLM and vLLM-Ascend together. The vLLM
patch passes the existing TP slice of the HY4 attention sink to the
parameter's weight loader, so layerwise reload can account for that
parameter and update the active storage.

## Optional aligned GRPO rollout

When running the unquantized BF16 A5 HY4 VL model with TP8, EP8 and top-8 routing,
set the following options on the verl rollout worker.

```bash
actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.hy4_decode_allgather=True
```

The v1 runner forwards the requested scoring mode to the sampler.
`hy4_decode_allgather` defaults to false. It changes non-draft MC2
dispatch to AllGather for 1–8 tokens, including padding to a TP group.
This also affects very short prefills. Fused MC2 and larger batches keep
their original dispatch. The reference workload uses one request at a
time, eager execution, no prefix caching and no chunked prefill. Check
the worker log for `HY4 TP8/EP8 alignment selected AllGather` and compare
masked rollout log probabilities with actor scores before policy updates.

### HY4 Batch Invariance

Set `additional_config.hy4_batch_invariance` to `true` on every rollout
worker to reproduce the small-batch BF16 policy. It defaults to `false`.
For verl, use the following overrides with the aligned actor and rollout
configuration above. The new flag enables `hy4_decode_allgather` automatically,
so the separate AllGather override is optional.

```bash
actor_rollout_ref.rollout.max_num_seqs=4
actor_rollout_ref.rollout.enforce_eager=True
actor_rollout_ref.rollout.enable_prefix_caching=False
actor_rollout_ref.rollout.enable_chunked_prefill=False
actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
+actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False
+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.hy4_batch_invariance=True
```

For a direct vLLM launch, use
`--additional-config '{"hy4_batch_invariance": true}'` with the same engine
settings. To roll back, omit the new flag or set it to `false` and restart
the workers. An explicitly enabled `hy4_decode_allgather` remains independent.
The generic `rl_config.enable_batch_invariant` is unchanged.

Use this with the 78-layer, hidden-size 6144, top-8 HY4 VL BF16 checkpoint
on a single A5 node with TP8/EP8 and the V1 eager runner. The supported
request cap is 1–4. Use unpadded batches with no sequence or context
parallelism, shared expert DP, LoRA, speculative decoding, fused MC2 or
prefill MC2.
The switch leaves sampling, KV layout and the packed attention call intact.

- Prefill and mixed batches split the local attention projections, dense
  FFN, router, shared experts and TP sums at request boundaries. The vision
  encoder processes each image grid separately.
- Pure decode keeps local projections batched and groups each TP sum into
  pairs of rows with a final single row for odd batches. This preserves
  the small-message BF16 reduction order observed on A5.
- Both phases split the hyper-connection (HC) operations by request and
  the vocabulary projection by output row. Extra launches cost throughput
  compared with unrestricted batching.

Run the opt-in eight-NPU smoke test from the checkout with the pinned vLLM
and a local BF16 checkpoint. It checks actual batch widths on every rank,
greedy token IDs and selected-token log probabilities against single-request
runs, then reports output tokens per second including prefill.

```bash
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
for cap in 2 4; do
    python tests/e2e/nightly/single_node/run_hy4_batch_invariance.py --model "$HY4_MODEL" --batch-size "$cap"
done
```

For GRPO, also compare the rollout and actor log probabilities on the same
masked response tokens before each update. Check that every absolute
difference is finite and below 0.01. Repeat this check after changes to
the hardware, communication library, model or batch policy.

## Start the inference service

When mounting the checkouts into the pinned image, make its packaged
native extensions visible in the mounted Ascend source package. The test
image uses the paths below. An editable installation with the correct
native build provides the same files.

```bash
image_ascend=/vllm-workspace/vllm-ascend/vllm_ascend
for asset in "$image_ascend"/vllm_ascend_C*.so "$image_ascend/_cann_ops_custom"; do
    test -e "$asset"
    ln -sfn "$asset" "$ASCEND_SOURCE/vllm_ascend/$(basename "$asset")"
done
ln -sfn /vllm-workspace/vllm/vllm/_version.py "$VLLM_SOURCE/vllm/_version.py"
HY4_OPP_VENDOR="$image_ascend/_cann_ops_custom/vendors/custom_transformer"
```

After sourcing the CANN environment, set `HY4_OPP_VENDOR` to the installed
custom transformer vendor directory containing
`op_api/lib/libcust_opapi.so`. The prebuilt test image already contained
that directory. Preserve the CANN environment and put the vendor first so
the HY4 sparse attention call can use paged KV and return softmax LSE.

```bash
test -f "$HY4_OPP_VENDOR/op_api/lib/libcust_opapi.so"
export ASCEND_CUSTOM_OPP_PATH="$HY4_OPP_VENDOR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$HY4_OPP_VENDOR/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_OP_EXPANSION_MODE=AIV
export PYTHONPATH="$ASCEND_SOURCE:$VLLM_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
```

The upstream-base 78-layer, single-node BF16 smoke used TP8, EP8,
DP1, eager mode, a 4,096-token context and 2 GiB of KV per worker. It used
`--offload-backend prefetch --offload-group-size 6 --offload-num-in-group 4
--offload-prefetch-step 1 --offload-params w13_weight w2_weight` to fit
its routed expert weights.

The combined baseline feature tests use real eight-layer BF16 weights.
Choose the corresponding runtime configuration for each case.

| Feature | Configuration |
| --- | --- |
| HTTP routed experts | `VLLM_USE_V2_MODEL_RUNNER=1`, `--enable-return-routed-experts`, `FULL_DECODE_ONLY` |
| Sleep and checkpoint reload | `VLLM_USE_V2_MODEL_RUNNER=0`, `VLLM_SERVER_DEV_MODE=1`, `--enable-sleep-mode --no-async-scheduling --no-enable-prefix-caching`, `rl_config.enabled=true` in the additional configuration |
| HCCL and NPU IPC | Use the sleep configuration and select the appropriate `--weight-transfer-config` backend. The passing checkpoint producers enabled CPU staging. HCCL used a separate physical producer, and IPC used a colocated producer per worker. |
| BF16 DFly | `VLLM_USE_V2_MODEL_RUNNER=0`, `FULL_DECODE_ONLY`, `--no-async-scheduling --no-enable-prefix-caching`, `--speculative-config '{"method":"mtp","num_speculative_tokens":5}'` |

HCCL passes the checkpoint to a single streaming weight load. NPU IPC
stages packed chunks across the update and loads the complete checkpoint
at finish. CPU staging is selected by the producer and requires a host
memory budget. A one-shot HCCL producer should close its communicator
after the update finishes and before process exit. BF16 DFly accepts an unquantized BF16 checkpoint and
retains the existing checks for block FP8 exports.

## Validation

The same-checkpoint reload acceptance criterion is equality of text,
token sequence and finite logprobs on both HTTP generation interfaces.
Removing the vLLM sink patch allowed the reload call and the subsequent
requests to succeed, but all four comparisons failed. The unmodified
upstream pair failed the same comparison. Both CPU TP-slice tests also
failed without the companion patch and passed with it.

The historical expert-map and expert-slice compatibility patch was
removed from this baseline. Same-checkpoint reload and NPU IPC each
passed all four output comparisons without it. HCCL and NPU IPC each
transferred 960 tensors and passed all four comparisons with CPU
staging. The first HCCL producer exited with SIGSEGV after writing its
passing report. A repeat with explicit communicator closure exited
normally and passed the same comparisons. The unmodified upstream
branch rejected BF16 DFly during configuration. The baseline passed
five BF16 DFly requests and recorded 770 proposed tokens and one
accepted token in the reduced-model smoke run. The combined source
also passed five dual-HTTP routing probes and two concurrent chunked
prefill probes. The selected CPU suites passed 100 tests.

DCP and PCP greater than one remain blocked by this HY4 attention-sink
implementation. Dataset accuracy and full-model weight updates are
outside this baseline validation.

AI assistance was used.
