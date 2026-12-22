# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Opt-in request isolation for the eager HY4 VL BF16 rollout path on A5.

The scheduler and attention still see the entire packed batch. Only operations
sensitive to the number of rows are split. All ranks derive their collective
schedule from the same host-side request lengths, never from tensor values.
"""

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from math import prod
from numbers import Integral
from typing import Any

import torch

_GROUP_SIZE = 8
_HIDDEN_SIZE = 6144
_NUM_LAYERS = 78
_MAX_REQUESTS = 4
_DECODE_GROUP = 2
_MISSING = object()


def _is_hy4_vl_model(model, active_config) -> bool:
    hf = model.hf_config
    if hf.model_type == "hy_v4_vl":
        return True
    # init_vllm_registered_model calls with_hf_config, which validates a
    # copy for the text decoder while the VL parent is still active.
    # Never opt a standalone HY4 text engine into the VL policy.
    parent = getattr(active_config, "model_config", None)
    return (
        hf.model_type == "hy_v4"
        and parent is not None
        and parent.hf_config.model_type == "hy_v4_vl"
        and parent.model == model.model
        and model.is_multimodal_model
        and hf.architectures == ["HYV4ForCausalLM"]
    )


def validate_hy4_batch_invariance(config, *, is_a5: bool, use_mc2: bool, active_config=None) -> None:
    model = config.model_config
    parallel = config.parallel_config
    scheduler = config.scheduler_config
    text = model.hf_text_config
    top_k = getattr(text, "num_experts_per_tok", getattr(text, "top_k_experts", None))
    if (
        not is_a5
        or not _is_hy4_vl_model(model, active_config)
        or model.dtype != torch.bfloat16
        or model.quantization is not None
        or config.quant_config is not None
        or top_k != _GROUP_SIZE
        or text.num_hidden_layers != _NUM_LAYERS
        or text.hidden_size != _HIDDEN_SIZE
    ):
        raise ValueError("hy4_batch_invariance requires A5 HY4 VL BF16 (78 layers, hidden size 6144, top-8)")
    if (
        not parallel.enable_expert_parallel
        or parallel.tensor_parallel_size != _GROUP_SIZE
        or parallel.world_size_across_dp != _GROUP_SIZE
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or use_mc2
    ):
        raise ValueError("hy4_batch_invariance requires TP8/EP8, DP/PP/CP 1 and no prefill or fused MC2")
    if (
        not model.enforce_eager
        or config.use_v2_model_runner
        or config.speculative_config is not None
        or config.lora_config is not None
        or scheduler.async_scheduling
        or scheduler.enable_chunked_prefill
        or config.cache_config.enable_prefix_caching
        or not 1 <= scheduler.max_num_seqs <= _MAX_REQUESTS
    ):
        raise ValueError(
            "hy4_batch_invariance requires eager V1, max_num_seqs=1..4, no speculative decoding, "
            "LoRA, async scheduling, chunked prefill or prefix caching"
        )


def _parts(x: torch.Tensor, widths: Sequence[int]):
    # A contiguous view can still have a nonzero storage offset. Give each
    # kernel the same input layout it would receive for an isolated request.
    for part in x.split(widths, dim=0):
        yield part.clone(memory_format=torch.contiguous_format)


def _map_rows(fn: Callable, x: torch.Tensor, widths: Sequence[int], *, linear: bool = False):
    """Preserve the HC stream dimension. Only GEMMs flatten leading axes."""
    rows = x.reshape(-1, x.shape[-1]) if linear else x
    if rows.ndim < 2 or rows.shape[0] != sum(widths):
        raise ValueError("Expected all packed HY4 rows without padding")
    outputs = [fn(part) for part in _parts(rows, widths)]

    def merge(parts):
        if all(t is None for t in parts):
            return None
        if any(t is None or t.shape[0] != n for t, n in zip(parts, widths, strict=True)):
            raise ValueError("Unexpected HY4 per-request output layout")
        result = torch.cat(parts, dim=0)
        return result.reshape(*x.shape[:-1], -1) if linear else result

    if isinstance(outputs[0], tuple):
        return tuple(merge(parts) for parts in zip(*outputs, strict=True))
    return merge(outputs)


def _moe_runner(experts):
    candidates = [experts, getattr(experts, "runner", None), getattr(experts, "_runner", None), *experts.modules()]
    runners = {id(m): m for m in candidates if callable(getattr(m, "_maybe_reduce_final_output", None))}
    if len(runners) != 1:
        raise ValueError("Expected one HY4 MoE runner per block")
    runner = next(iter(runners.values()))
    cfg = runner.moe_config
    if cfg.ep_size != _GROUP_SIZE or cfg.dp_size != 1 or cfg.is_sequence_parallel:
        raise ValueError("Expected unsharded HY4 inputs to EP8")
    return runner


@contextmanager
def _overrides(bindings):
    """Override only this worker's instances and restore even on forward failure."""
    saved = []
    try:
        for obj, attr, replacement in bindings:
            namespace = vars(obj)
            saved.append((namespace, attr, namespace.get(attr, _MISSING)))
            namespace[attr] = replacement
        yield
    finally:
        for namespace, attr, value in reversed(saved):
            if value is _MISSING:
                del namespace[attr]
            else:
                namespace[attr] = value


class HY4BatchInvariance:
    """One plan per eager runner. Cache bound methods, never activations."""

    def __init__(self, all_reduce: Callable[[torch.Tensor], torch.Tensor]):
        self._all_reduce = all_reduce
        self._model = None
        self._widths: tuple[int, ...] = ()
        self._groups: tuple[int, ...] = ()
        self._common: list[tuple[Any, str, Any]] = []
        self._prefill: list[tuple[Any, str, Any]] = []
        self._seen: set[int] = set()
        self._hits = 0

    def _record(self, target):
        self._seen.add(id(target))
        self._hits += 1

    def _reduce(self, fn, states):
        if states.dtype != torch.bfloat16 or states.shape != (sum(self._widths), _HIDDEN_SIZE):
            raise ValueError("Expected packed BF16 [tokens, 6144] for HY4 TP reduction")
        return _map_rows(fn, states, self._groups)

    def _projection(self, layer):
        if (
            type(layer).__name__ not in {"RowParallelLinear", "AscendRowParallelLinear"}
            or not layer.input_is_parallel
            or not layer.reduce_results
            or layer.tp_size != _GROUP_SIZE
            or layer.output_size != _HIDDEN_SIZE
        ):
            raise ValueError("Expected HY4 row-parallel output projection")
        original = layer.forward

        def forward(*args, **kwargs):
            # The native row-parallel forward still applies rank-local bias.
            # Only its final SUM moves outside the projection.
            self._record(forward)
            partial = original(*args, **kwargs)
            if isinstance(partial, tuple):
                result, bias = partial
                return self._reduce(self._all_reduce, result), bias
            return self._reduce(self._all_reduce, partial)

        self._common.extend([(layer, "reduce_results", False), (layer, "forward", forward)])

    def _moe(self, runner):
        original = runner._maybe_reduce_final_output

        def reduce_output(states, *args, **kwargs):
            self._record(reduce_output)
            if runner._should_reduce_routed_before_combine() or runner._fused_output_is_reduced:
                raise RuntimeError("HY4 batch invariance requires the native final MoE SUM")
            return self._reduce(lambda part: original(part, *args, **kwargs), states)

        self._common.append((runner, "_maybe_reduce_final_output", reduce_output))

    def _local(self, module, *, prefill=False):
        original = module.forward

        def forward(*args, **kwargs):
            self._record(forward)
            if args:
                return _map_rows(lambda part: original(part, *args[1:], **kwargs), args[0], self._widths)
            (key,) = [k for k, v in kwargs.items() if isinstance(v, torch.Tensor)]
            return _map_rows(lambda part: original(**{**kwargs, key: part}), kwargs[key], self._widths)

        if getattr(module, "reduce_results", False):
            raise ValueError("Expected a local HY4 operator without TP reduction")
        targets = self._prefill if prefill else self._common
        targets.append((module, "forward", forward))

    def _linear(self, method, targets):
        original = method.apply

        def apply(layer, x, *args, **kwargs):
            # Multiple layers may reuse a quant method, including unrelated ones.
            if id(layer) not in targets:
                return original(layer, x, *args, **kwargs)
            self._record(layer)
            return _map_rows(lambda part: original(layer, part, *args, **kwargs), x, self._widths, linear=True)

        self._prefill.append((method, "apply", apply))

    def _build(self, model):
        (decoder,) = [m for m in model.modules() if all(hasattr(m, k) for k in ("layers", "norm", "hc_head"))]
        if len(decoder.layers) != _NUM_LAYERS:
            raise ValueError("Expected a 78-layer HY4 decoder")
        self._model = None
        self._common.clear()
        self._prefill.clear()
        methods: dict[int, tuple[Any, set[int]]] = {}

        def linear(layer):
            method = layer.quant_method
            if getattr(layer, "custom_op", None) is not None or type(method).__name__ not in {
                "UnquantizedLinearMethod",
                "AscendUnquantizedLinearMethod",
            }:
                raise ValueError("Expected native unquantized HY4 projections")
            methods.setdefault(id(method), (method, set()))[1].add(id(layer))

        for index, block in enumerate(decoder.layers):
            impl = block.self_attn.mla_attn.mla_attn.impl
            if impl.tp_size != _GROUP_SIZE or getattr(impl.preprocess_type, "name", impl.preprocess_type) != "NATIVE":
                raise ValueError("Expected native TP8 HY4 attention")
            linear(impl.fused_qkv_a_proj)
            linear(impl.q_proj)
            linear(getattr(impl.g_proj, "projection", impl.g_proj))
            linear(impl.o_proj)
            self._projection(impl.o_proj)
            self._local(block.hc_attn_layer.hc_pre)
            self._local(block.hc_mlp_layer.hc_pre)
            mlp = block.mlp
            if index == 0:
                linear(mlp.gate_up_proj)
                linear(mlp.down_proj)
                self._projection(mlp.down_proj)
                self._local(mlp.act_fn, prefill=True)
            else:
                self._moe(_moe_runner(mlp.experts))
                self._local(mlp.gate, prefill=True)
                self._local(mlp.shared_experts.gate_up_proj, prefill=True)
                self._local(mlp.shared_experts.down_proj, prefill=True)
        self._local(decoder.hc_head)
        for method, targets in methods.values():
            self._linear(method, targets)
        self._model = model

    @contextmanager
    def forward(self, model, tokens: Sequence[int], num_tokens_padded: int):
        if self._widths:
            raise RuntimeError("Nested HY4 model forward")
        if (
            not 1 <= len(tokens) <= _MAX_REQUESTS
            or any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in tokens)
            or sum(tokens) != num_tokens_padded
        ):
            raise ValueError("HY4 batch invariance requires 1..4 positive request lengths and no padding")
        if len(tokens) == 1:
            yield
            return
        if model is not self._model:
            self._build(model)
        decode = max(tokens) == 1
        self._widths = tuple(map(int, tokens))
        self._groups = self._widths
        self._hits = 0
        self._seen.clear()
        try:
            # Two 6144-wide BF16 rows retain the small-message reduction order
            # on A5. Never combine rows across prefill boundaries.
            if decode:
                pairs, tail = divmod(len(tokens), _DECODE_GROUP)
                self._groups = (_DECODE_GROUP,) * pairs + (1,) * tail
            with _overrides(self._common if decode else self._common + self._prefill):
                yield
            # Each block has two TP sums and two HC pre ops, plus a final HC
            # head. Prefill adds four attention and three FFN ops per block.
            expected = (4 if decode else 11) * _NUM_LAYERS + 1
            if self._hits != expected or len(self._seen) != expected:
                raise RuntimeError(
                    f"HY4 covered {len(self._seen)} operators in {self._hits} calls, expected {expected}"
                )
        finally:
            self._widths = self._groups = ()

    @staticmethod
    @contextmanager
    def vision(model):
        visual = getattr(model, "visual", None)
        if visual is None:
            yield
            return
        original = visual.forward

        def forward(values, grids, *args, **kwargs):
            if len(grids) < 2:
                return original(values, grids, *args, **kwargs)
            sizes = [prod(grid) for grid in grids]
            if min(sizes) < 1 or sum(sizes) != len(values):
                raise ValueError("Image grids do not match packed HY4 visual data")
            outputs = []
            for part, grid in zip(_parts(values, sizes), grids, strict=True):
                (image,) = original(part, [grid], *args, **kwargs)
                outputs.append(image)
            return tuple(outputs)

        with _overrides([(visual, "forward", forward)]):
            yield

    @staticmethod
    def compute_logits(model, hidden: torch.Tensor):
        if len(hidden) < 2:
            return model.compute_logits(hidden)
        logits = _map_rows(model.compute_logits, hidden, (1,) * len(hidden))
        if logits is None:
            raise RuntimeError("Expected full HY4 logits on each TP rank")
        return logits
