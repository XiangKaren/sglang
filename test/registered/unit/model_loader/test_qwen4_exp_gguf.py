import os
import tempfile
import unittest
from unittest.mock import patch

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType as QT
from gguf.quants import dequantize, quantize

from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
from sglang.srt.hf_transformers.gguf_native import (
    build_gguf_config,
    gguf_shard_paths,
    has_native_gguf_support,
)
from sglang.srt.model_loader import gguf_qwen4_exp
from sglang.srt.model_loader.gguf_name_maps import (
    GGUF_HF_NAME_MAP_BUILDERS,
    GGUF_TENSOR_TRANSFORMS,
)
from sglang.srt.model_loader.weight_utils import gguf_quant_weights_iterator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Tiny qwen4exp: 3 GDN layers + 1 full-attention layer, then one MTP block.
H, HC, LOWRANK = 32, 2, 8
NK, NV, DK, DV = 2, 4, 32, 32
QK, VD = 2 * NK * DK, NV * DV
NUM_LAYERS, PLE_LAYER = 4, 1
PLE_SIZES = [11, 13, 17, 19]  # next primes from base 11, ngram_size 3 x 2 heads
PLE_ROWS, PLE_DIM = 64, 4  # 60 ids padded to a multiple of 8
P = "model.language_model."


def _grouped_to_tiled(x, axis, head_dim):
    """llama.cpp's V-head tiling, the inverse of what the loader undoes."""
    s = x.shape
    x = x.reshape(*s[:axis], NK, NV // NK, head_dim, *s[axis + 1 :])
    return np.swapaxes(x, axis, axis + 1).reshape(s)


def _q8(x):
    return quantize(x.astype(np.float32), QT.Q8_0)


def _q8_roundtrip(x):
    return dequantize(_q8(x), QT.Q8_0)


class _Checkpoint:
    """Random HF-layout weights and the qwen4exp GGUF llama.cpp would write for them."""

    def __init__(self, path):
        rng = np.random.default_rng(0)
        r = lambda *shape: rng.standard_normal(shape).astype(np.float32)  # noqa: E731
        self.hf = {}
        w = gguf.GGUFWriter(path, "qwen4exp")
        self._write_metadata(w)

        self._add(w, "token_embd.weight", f"{P}embed_tokens.weight", r(64, H), QT.Q8_0)
        self._add(w, "output.weight", "lm_head.weight", r(64, H), QT.Q8_0)
        for layer in range(NUM_LAYERS):
            self._add_common_layer(w, layer, r)
            if layer == NUM_LAYERS - 1:
                self._add_full_attn_layer(w, layer, r)
            else:
                self._add_linear_attn_layer(w, layer, r)
        self._add_ple(w, r)
        # MTP block: must not reach the target model.
        w.add_tensor(
            f"blk.{NUM_LAYERS}.attn_q.weight", _q8(r(64, H)), raw_dtype=QT.Q8_0
        )

        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    def _add(self, w, gguf_name, hf_name, hf_value, qtype, gguf_value=None):
        gguf_value = hf_value if gguf_value is None else gguf_value
        if qtype == QT.Q8_0:
            w.add_tensor(gguf_name, _q8(gguf_value), raw_dtype=QT.Q8_0)
            self.hf[hf_name] = _q8_roundtrip(hf_value)
        elif qtype == QT.F16:
            w.add_tensor(gguf_name, gguf_value.astype(np.float16))
            self.hf[hf_name] = hf_value.astype(np.float16).astype(np.float32)
        else:
            w.add_tensor(gguf_name, gguf_value.astype(np.float32))
            self.hf[hf_name] = hf_value

    def _add_common_layer(self, w, layer, r):
        b, h = f"blk.{layer}.", f"{P}layers.{layer}."
        for g, hn in (
            ("attn", "attn_hyper_connection"),
            ("ffn", "mlp_hyper_connection"),
        ):
            down, inject = r(LOWRANK, HC * H), r(HC, HC * H)
            w.add_tensor(
                f"{b}hc_{g}_down_inject.weight",
                _q8(np.concatenate([down, inject])),
                raw_dtype=QT.Q8_0,
            )
            self.hf[f"{h}{hn}.input_mix_weight_down.weight"] = _q8_roundtrip(down)
            self.hf[f"{h}{hn}.block_inject_weight.weight"] = _q8_roundtrip(inject)
            self._add(
                w,
                f"{b}hc_{g}_up.weight",
                f"{h}{hn}.input_mix_weight_up.weight",
                r(HC * H, LOWRANK),
                QT.F16,
            )
            norm = r(HC * H)
            self._add(
                w,
                f"{b}hc_{g}_norm.weight",
                f"{h}{hn}.hc_norm.weight",
                norm,
                QT.F32,
                norm + 1,
            )
        shexp_gate = r(H)
        self._add(
            w,
            f"{b}ffn_gate_inp_shexp.weight",
            f"{h}mlp.shared_expert_gate.weight",
            shexp_gate[None, :],
            QT.F32,
            shexp_gate,
        )
        self._add(
            w,
            f"{b}ffn_up_shexp.weight",
            f"{h}mlp.shared_expert.up_proj.weight",
            r(16, H),
            QT.Q8_0,
        )

    def _add_linear_attn_layer(self, w, layer, r):
        b, h = f"blk.{layer}.", f"{P}layers.{layer}.linear_attn."
        qkv, z = r(QK + VD, H), r(VD, H)
        tiled_qkv = np.concatenate([qkv[:QK], _grouped_to_tiled(qkv[QK:], 0, DV)])
        w.add_tensor(
            f"{b}attn_qkv_gate.weight",
            _q8(np.concatenate([tiled_qkv, _grouped_to_tiled(z, 0, DV)])),
            raw_dtype=QT.Q8_0,
        )
        self.hf[f"{h}in_proj_qkv.weight"] = _q8_roundtrip(qkv)
        self.hf[f"{h}in_proj_z.weight"] = _q8_roundtrip(z)
        beta, alpha = r(NV, H), r(NV, H)
        w.add_tensor(
            f"{b}ssm_beta_alpha.weight",
            _q8(
                np.concatenate(
                    [_grouped_to_tiled(beta, 0, 1), _grouped_to_tiled(alpha, 0, 1)]
                )
            ),
            raw_dtype=QT.Q8_0,
        )
        self.hf[f"{h}in_proj_b.weight"] = _q8_roundtrip(beta)
        self.hf[f"{h}in_proj_a.weight"] = _q8_roundtrip(alpha)
        a_log, dt = r(NV), r(NV)
        self._add(
            w,
            f"{b}ssm_a",
            f"{h}A_log",
            a_log,
            QT.F32,
            _grouped_to_tiled(-np.exp(a_log), 0, 1),
        )
        self._add(
            w, f"{b}ssm_dt.bias", f"{h}dt_bias", dt, QT.F32, _grouped_to_tiled(dt, 0, 1)
        )
        conv = r(QK + VD, 4)
        tiled_conv = np.concatenate([conv[:QK], _grouped_to_tiled(conv[QK:], 0, DV)])
        self._add(
            w,
            f"{b}ssm_conv1d.weight",
            f"{h}conv1d.weight",
            conv[:, None, :],
            QT.F32,
            tiled_conv,
        )
        norm = r(DV)
        self._add(
            w, f"{b}ssm_norm.weight", f"{h}norm.weight", norm, QT.F32
        )  # no +1 here
        out = r(H, VD)
        self._add(
            w,
            f"{b}ssm_out.weight",
            f"{h}out_proj.weight",
            out,
            QT.Q8_0,
            _grouped_to_tiled(out, 1, DV),
        )

    def _add_full_attn_layer(self, w, layer, r):
        b, h = f"blk.{layer}.", f"{P}layers.{layer}.self_attn."
        self._add(w, f"{b}attn_q.weight", f"{h}q_proj.weight", r(64, H), QT.Q8_0)
        q_norm = r(32)
        self._add(
            w, f"{b}attn_q_norm.weight", f"{h}q_norm.weight", q_norm, QT.F32, q_norm + 1
        )
        iq, ik = r(64, H), r(32, H)
        w.add_tensor(f"{b}indexer.k_proj.weight", ik.astype(np.float16))
        w.add_tensor(f"{b}indexer.q_proj.weight", iq.astype(np.float16))
        self.hf[f"{h}indexer.index_qk_proj.weight"] = (
            np.concatenate([iq, ik]).astype(np.float16).astype(np.float32)
        )
        k_norm = r(32)
        self._add(
            w,
            f"{b}indexer.k_norm.weight",
            f"{h}indexer.k_layernorm.weight",
            k_norm,
            QT.F32,
            k_norm + 1,
        )

    def _add_ple(self, w, r):
        b, h = f"blk.{PLE_LAYER}.", f"{P}layers.{PLE_LAYER}.ple."
        conv = r(HC * H, 4)
        self._add(
            w,
            f"{b}ple_conv1d.weight",
            f"{h}conv1d.weight",
            conv[:, None, :],
            QT.F16,
            conv,
        )
        norm = r(HC * H)
        self._add(
            w, f"{b}ple_norm_key.weight", f"{h}norm_key.weight", norm, QT.F32, norm + 1
        )
        table = r(PLE_ROWS, PLE_DIM)
        w.add_tensor("per_layer_token_embd.weight", table.astype(np.float16))
        table = table.astype(np.float16).astype(np.float32)
        rows = -(-PLE_ROWS // 128)
        for shard in range(128):
            self.hf[f"{h}ple_embedding.ngram_embedding.shard_{shard}.weight"] = table[
                shard * rows : (shard + 1) * rows
            ]

    @staticmethod
    def _write_metadata(w):
        a = "qwen4exp."
        for key, value in {
            "block_count": NUM_LAYERS + 1,
            "nextn_predict_layers": 1,
            "context_length": 4096,
            "embedding_length": H,
            "attention.head_count": 2,
            "attention.head_count_kv": 1,
            "attention.key_length": 32,
            "attention.value_length": 32,
            "rope.dimension_count": 8,
            "expert_count": 4,
            "expert_used_count": 2,
            "expert_feed_forward_length": 16,
            "expert_shared_feed_forward_length": 16,
            "ssm.conv_kernel": 4,
            "ssm.state_size": DK,
            "ssm.group_count": NK,
            "ssm.time_step_rank": NV,
            "ssm.inner_size": VD,
            "full_attention_interval": 4,
            "hyper_connection.count": HC,
            "hyper_connection.low_rank": LOWRANK,
            "attention.indexer.head_count": 2,
            "attention.indexer.key_length": 32,
            "attention.indexer.top_k": 64,
            "ple.ngram_size": 3,
            "ple.heads_per_ngram": 2,
            "ple.conv_kernel": 4,
            "ple.eos_token_id": 60,
            "ple.image_token_id": 61,
            "embedding_length_per_layer_input": PLE_DIM,
        }.items():
            w.add_uint32(a + key, value)
        w.add_float32(a + "rope.freq_base", 1e7)
        w.add_float32(a + "attention.layer_norm_rms_epsilon", 1e-6)
        w.add_array(a + "rope.dimension_sections", [2, 1, 1, 0])
        w.add_array(a + "attention.recurrent_layers", [True, True, True, False, False])
        w.add_array(a + "attention.compress_ratios", [0, 0, 0, 4, 4])
        w.add_array(a + "ple.layers", [PLE_LAYER])
        w.add_array(a + "ple.head_vocab_sizes", PLE_SIZES)
        w.add_array(a + "ple.head_offsets", [0, 11, 24, 41])


class TestQwen4ExpGGUF(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls._dir.name, "qwen4.gguf")
        cls.ckpt = _Checkpoint(cls.path)
        cls.config = build_gguf_config(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def test_config_from_gguf_metadata(self):
        self.assertTrue(has_native_gguf_support(self.path))
        self.assertIsInstance(self.config, Qwen4ExpConfig)
        self.assertTrue(self.config.language_model_only)
        text = self.config.text_config
        self.assertEqual(text.num_hidden_layers, NUM_LAYERS)
        self.assertEqual(
            text.layer_types, ["linear_attention"] * 3 + ["full_attention"]
        )
        self.assertEqual(text.linear_value_head_dim, DV)
        self.assertEqual(text.ple_layer_ids, [PLE_LAYER + 1])
        self.assertEqual(text.short_conv_layer_ids, [PLE_LAYER])
        self.assertEqual(text.ple_embed_dim, PLE_DIM * 4)
        self.assertEqual(text.make_ngram_vocab_size_divisible_by, 8)
        self.assertEqual(text.partial_rotary_factor, 0.25)
        self.assertEqual(text.rope_parameters["mrope_section"], [2, 1, 1])
        self.assertEqual(text.eos_token_id, 60)
        self.assertFalse(text.tie_word_embeddings)

    def test_ple_vocab_must_follow_next_prime_rule(self):
        from sglang.srt.configs.qwen4_exp import _check_ple_vocab

        with self.assertRaises(ValueError):
            _check_ple_vocab(
                {"ngram_vocab_size_base": 11}, [11, 13, 19, 23], [0, 11, 24, 43]
            )

    def _load(self):
        name_map = GGUF_HF_NAME_MAP_BUILDERS[self.config.model_type](self.config)
        transform = GGUF_TENSOR_TRANSFORMS[self.config.model_type](self.config)
        qtypes, weights = {}, {}
        for name, t in gguf_quant_weights_iterator(
            self.path, name_map, tensor_transform=transform
        ):
            if name.endswith(".qweight_type"):
                qtypes[name[: -len(".qweight_type")]] = QT(int(t))
            elif name.endswith(".qweight"):
                base = name[: -len(".qweight")]
                raw = t.view(torch.uint8) if t.dtype == torch.bfloat16 else t
                weights[base + ".weight"] = dequantize(raw.numpy(), qtypes[base])
            else:
                weights[name] = t.numpy()
        return weights

    def test_loaded_weights_match_hf_layout(self):
        weights = self._load()
        self.assertEqual(sorted(weights), sorted(self.ckpt.hf))
        for name, expected in self.ckpt.hf.items():
            with self.subTest(name=name):
                np.testing.assert_allclose(
                    weights[name].reshape(expected.shape),
                    expected,
                    rtol=1e-5,
                    atol=1e-5,
                )
                self.assertEqual(weights[name].shape, expected.shape)

    def test_out_proj_dequantizes_when_a_head_splits_quant_blocks(self):
        name = f"{P}layers.0.linear_attn.out_proj.weight"
        with patch.object(gguf_qwen4_exp, "_block_size", return_value=2 * DV):
            weights = self._load()
        np.testing.assert_allclose(
            weights[name], self.ckpt.hf[name], rtol=1e-2, atol=1e-2
        )

    def test_shard_paths(self):
        self.assertEqual(gguf_shard_paths("/m/a.gguf"), ["/m/a.gguf"])
        self.assertEqual(
            gguf_shard_paths("/m/a-00001-of-00002.gguf"),
            ["/m/a-00001-of-00002.gguf", "/m/a-00002-of-00002.gguf"],
        )


if __name__ == "__main__":
    unittest.main()
