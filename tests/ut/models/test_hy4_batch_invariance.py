# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""CPU checks with row-count-sensitive local operators and in-place collectives."""

import unittest
from types import SimpleNamespace as NS

import torch
from torch import nn

from vllm_ascend.patch.hy4_vl.batch_invariance import HY4BatchInvariance, validate_hy4_batch_invariance

WIDTH = 6144


def all_reduce(x):
    return x.add_(len(x))


class UnquantizedLinearMethod:
    def apply(self, layer, x, bias=None):
        return x + x.reshape(-1, x.shape[-1]).size(0)


class RowParallelLinear(nn.Module):
    custom_op = None
    input_is_parallel = reduce_results = return_bias = True
    tp_size = 8
    tp_rank = 0
    output_size = WIDTH

    def __init__(self, method):
        super().__init__()
        self.quant_method = method

    def forward(self, x):
        y = self.quant_method.apply(self, x)
        if self.reduce_results:
            y = all_reduce(y)
        return (y, None) if self.return_bias else y


class Local(nn.Module):
    def __init__(self, kind=None):
        super().__init__()
        self.kind = kind

    def forward(self, x):
        y = x + len(x)
        if self.kind == "hc":
            return y, y + 1
        if self.kind == "router":
            return y, None
        return y


class Visual(nn.Module):
    def forward(self, values, grids):
        return tuple(x + len(values) for x in values.split([t * h * w for t, h, w in grids]))


class MoE(nn.Module):
    moe_config = NS(ep_size=8, dp_size=1, is_sequence_parallel=False)
    _fused_output_is_reduced = False

    def _should_reduce_routed_before_combine(self):
        return False

    def _maybe_reduce_final_output(self, states, trunc_size, output_is_reduced=False):
        return all_reduce(states)[..., :trunc_size]


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.method = method = UnquantizedLinearMethod()
        self.norm = Local()
        self.hc_head = Local()
        self.visual = Visual()
        self.layers = []
        for i in range(78):
            impl = NS(
                tp_size=8,
                preprocess_type="NATIVE",
                q_proj=NS(quant_method=method),
                fused_qkv_a_proj=NS(quant_method=method),
                g_proj=NS(projection=NS(quant_method=method)),
                o_proj=RowParallelLinear(method),
            )
            if i:
                mlp = NS(
                    gate=Local("router"), shared_experts=NS(gate_up_proj=Local(), down_proj=Local()), experts=MoE()
                )
            else:
                mlp = NS(gate_up_proj=NS(quant_method=method), act_fn=Local(), down_proj=RowParallelLinear(method))
            self.layers.append(
                NS(
                    self_attn=NS(mla_attn=NS(mla_attn=NS(impl=impl))),
                    hc_attn_layer=NS(hc_pre=Local("hc")),
                    hc_mlp_layer=NS(hc_pre=Local("hc")),
                    mlp=mlp,
                )
            )

    def compute_logits(self, hidden):
        return hidden + len(hidden)


class TestHY4Configuration(unittest.TestCase):
    def setUp(self):
        self.config = NS(
            model_config=NS(
                hf_config=NS(model_type="hy_v4_vl"),
                hf_text_config=NS(num_hidden_layers=78, hidden_size=WIDTH, top_k_experts=8),
                dtype=torch.bfloat16,
                quantization=None,
                enforce_eager=True,
            ),
            parallel_config=NS(
                enable_expert_parallel=True,
                tensor_parallel_size=8,
                world_size_across_dp=8,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            scheduler_config=NS(async_scheduling=False, enable_chunked_prefill=False, max_num_seqs=4),
            cache_config=NS(enable_prefix_caching=False),
            quant_config=None,
            speculative_config=None,
            lora_config=None,
            use_v2_model_runner=False,
        )

    def test_supported(self):
        for cap in (1, 2, 4):
            self.config.scheduler_config.max_num_seqs = cap
            validate_hy4_batch_invariance(self.config, is_a5=True, use_mc2=False)

    def test_nested_language_model(self):
        model = self.config.model_config
        parent = NS(model_config=NS(hf_config=model.hf_config, model="hy4-vl"))
        model.model = "hy4-vl"
        model.is_multimodal_model = True
        model.hf_config = NS(model_type="hy_v4", architectures=["HYV4ForCausalLM"])

        def validate(active):
            validate_hy4_batch_invariance(self.config, is_a5=True, use_mc2=False, active_config=active)

        validate(parent)
        for active in (None, self.config):
            with self.assertRaises(ValueError):
                validate(active)
        for target, key, invalid in (
            (parent.model_config, "model", "other"),
            (model, "is_multimodal_model", False),
            (model.hf_config, "architectures", ["OtherForCausalLM"]),
            (model.hf_text_config, "top_k_experts", 4),
            (model, "dtype", torch.float16),
        ):
            with self.subTest(key=key):
                saved = getattr(target, key)
                setattr(target, key, invalid)
                with self.assertRaises(ValueError):
                    validate(parent)
                setattr(target, key, saved)

    def test_reject_unsupported(self):
        cfg = self.config
        for target, field, value in (
            (cfg.model_config.hf_config, "model_type", "other"),
            (cfg.model_config.hf_text_config, "top_k_experts", 4),
            (cfg.model_config, "dtype", torch.float16),
            (cfg.model_config, "enforce_eager", False),
            (cfg, "quant_config", object()),
            (cfg.parallel_config, "enable_expert_parallel", False),
            (cfg.parallel_config, "world_size_across_dp", 16),
            (cfg.scheduler_config, "async_scheduling", True),
            (cfg.scheduler_config, "max_num_seqs", 8),
            (cfg.scheduler_config, "enable_chunked_prefill", True),
            (cfg.cache_config, "enable_prefix_caching", True),
            (cfg, "use_v2_model_runner", True),
            (cfg, "speculative_config", object()),
        ):
            with self.subTest(field=field):
                saved = getattr(target, field)
                setattr(target, field, value)
                with self.assertRaisesRegex(ValueError, "hy4_batch_invariance"):
                    validate_hy4_batch_invariance(cfg, is_a5=True, use_mc2=False)
                setattr(target, field, saved)
        for a5, mc2 in ((False, False), (True, True)):
            with self.assertRaises(ValueError):
                validate_hy4_batch_invariance(cfg, is_a5=a5, use_mc2=mc2)


class TestBatchInvariance(unittest.TestCase):
    def setUp(self):
        self.model = Decoder()
        self.policy = HY4BatchInvariance(all_reduce)

    def check_restored(self):
        model = self.model
        self.assertNotIn("apply", vars(model.method))
        self.assertNotIn("forward", vars(model.hc_head))
        self.assertNotIn("forward", vars(model.layers[0].mlp.down_proj))
        self.assertTrue(model.layers[0].mlp.down_proj.reduce_results)
        self.assertNotIn("_maybe_reduce_final_output", vars(model.layers[1].mlp.experts))

    def test_packed_forwards(self):
        # Reuse the same model across phase changes to catch stale request boundaries.
        for widths, groups in (
            ((4, 2), (4, 2)),
            ((1, 3), (1, 3)),
            ((1, 1, 1), (2, 1)),
            ((1, 1, 1, 1), (2, 2)),
            ((3,), (3,)),
            ((1,), (1,)),
        ):
            with self.subTest(widths=widths):
                self.check_forward(widths, groups)
                self.check_restored()

    def check_forward(self, widths, groups):
        model = self.model
        x = torch.arange(sum(widths), dtype=torch.bfloat16)[:, None].repeat(1, WIDTH)
        request = torch.cat([part + len(part) for part in x.split(widths)])
        local = request if max(widths) > 1 else x + len(x)
        reduced = torch.cat([part + len(part) for part in x.split(groups)])
        hc = x[:, None, :8].expand(-1, 2, -1)
        hc_expected = request[:, None, :8].expand_as(hc)
        with self.policy.forward(model, widths, len(x)):
            for layer in model.layers:
                attn = layer.self_attn.mla_attn.mla_attn.impl
                for proj in (attn.fused_qkv_a_proj, attn.q_proj, attn.g_proj.projection):
                    self.assertTrue(torch.equal(model.method.apply(layer=proj, x=x[None]), local[None]))
                for unit in (layer.hc_attn_layer, layer.hc_mlp_layer):
                    a, b = unit.hc_pre(hc)
                    self.assertTrue(torch.equal(a, hc_expected))
                    self.assertTrue(torch.equal(b, hc_expected + 1))
                mlp = layer.mlp
                if hasattr(mlp, "experts"):
                    a, b = mlp.gate(x=x)
                    self.assertTrue(torch.equal(a, local))
                    self.assertIsNone(b)
                    for proj in (mlp.shared_experts.gate_up_proj, mlp.shared_experts.down_proj):
                        self.assertTrue(torch.equal(proj(x), local))
                    out = mlp.experts._maybe_reduce_final_output(x.clone(), trunc_size=64)
                    self.assertTrue(torch.equal(out, reduced[:, :64]))
                else:
                    self.assertTrue(torch.equal(model.method.apply(mlp.gate_up_proj, x), local))
                    self.assertTrue(torch.equal(mlp.act_fn(x), local))
                rows = (attn.o_proj,) if hasattr(mlp, "experts") else (attn.o_proj, mlp.down_proj)
                for row in rows:
                    output, bias = row(x)
                    self.assertIsNone(bias)
                    self.assertTrue(torch.equal(output, local + reduced - x))
            self.assertTrue(torch.equal(model.hc_head(hc), hc_expected))
            # Unrelated projections can share the exact same quantization method.
            self.assertTrue(torch.equal(model.method.apply(object(), x), x + len(x)))

    def test_vision_and_logits(self):
        pixels = torch.arange(8)
        grids = [[1, 2, 3], [1, 2, 1]]
        with self.policy.vision(self.model):
            a, b = self.model.visual(pixels, grids)
            self.assertTrue(torch.equal(a, pixels[:6] + 6))
            self.assertTrue(torch.equal(b, pixels[6:] + 2))
        self.assertNotIn("forward", vars(self.model.visual))
        hidden = torch.arange(12).reshape(4, 3)
        self.assertTrue(torch.equal(self.policy.compute_logits(self.model, hidden), hidden + 1))

    def test_wrong_moe_path(self):
        moe = self.model.layers[1].mlp.experts
        moe._fused_output_is_reduced = True
        with self.assertRaisesRegex(RuntimeError, "final MoE SUM"), self.policy.forward(self.model, (1, 1), 2):
            moe._maybe_reduce_final_output(torch.zeros(2, WIDTH, dtype=torch.bfloat16), WIDTH)
        self.check_restored()

    def test_padding_and_restoration(self):
        with self.assertRaises(ValueError), self.policy.forward(self.model, (1, 2), 4):
            pass
        self.check_restored()
        with self.assertRaisesRegex(RuntimeError, "cover"), self.policy.forward(self.model, (1, 2), 3):
            pass
        self.check_restored()
        with self.assertRaisesRegex(ValueError, "native failure"), self.policy.forward(self.model, (1, 2), 3):
            raise ValueError("native failure")
        self.check_restored()


if __name__ == "__main__":
    unittest.main()
