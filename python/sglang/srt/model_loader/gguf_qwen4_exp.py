# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""GGUF -> HF tensor names and layouts for Qwen4 (llama.cpp arch ``qwen4exp``).

llama.cpp's converter does not store every Qwen4 tensor as-is: it merges some
projections, tiles the GDN value heads, folds ``+1`` into the Gemma-style norm
weights and stores ``-exp(A_log)``. The transform here undoes each of those, so
``Qwen4ExpForConditionalGeneration.load_weights`` sees the HF checkpoint names
and layouts. Quantized tensors stay quantized wherever the inverse is a whole
row or a whole quant block; weights of unquantized modules are dequantized.
"""

from typing import Callable, Dict, Iterator, List, Mapping, Tuple

import numpy as np
from transformers import PretrainedConfig

# Callable[[], np.ndarray] defers the copy to the pass that yields the data.
GGUFTensorThunk = Callable[[], np.ndarray]
# (name, quant type, data, every tensor of the checkpoint by name) -> HF-layout tensors.
GGUFTensorTransform = Callable[
    [str, "GGMLQuantizationType", np.ndarray, Mapping[str, "ReaderTensor"]],  # noqa: F821
    Iterator[Tuple[str, "GGMLQuantizationType", GGUFTensorThunk]],  # noqa: F821
]

_HF_PREFIX = "model.language_model."

_GLOBAL_TENSORS = {
    "token_embd": "embed_tokens",
    "output_hc_down": "hyper_connection_mixer.input_mix_weight_down",
    "output_hc_up": "hyper_connection_mixer.input_mix_weight_up",
    "output_hc_norm": "hyper_connection_mixer.hc_norm",
}

_COMMON_LAYER_TENSORS = {
    # hc_*_down_inject is split by the transform into the two names below.
    "hc_attn_down": "attn_hyper_connection.input_mix_weight_down",
    "hc_attn_inject": "attn_hyper_connection.block_inject_weight",
    "hc_attn_up": "attn_hyper_connection.input_mix_weight_up",
    "hc_attn_norm": "attn_hyper_connection.hc_norm",
    "hc_ffn_down": "mlp_hyper_connection.input_mix_weight_down",
    "hc_ffn_inject": "mlp_hyper_connection.block_inject_weight",
    "hc_ffn_up": "mlp_hyper_connection.input_mix_weight_up",
    "hc_ffn_norm": "mlp_hyper_connection.hc_norm",
    "ffn_gate_inp": "mlp.gate",
    "ffn_gate_inp_shexp": "mlp.shared_expert_gate",
    "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
    "ffn_up_shexp": "mlp.shared_expert.up_proj",
    "ffn_down_shexp": "mlp.shared_expert.down_proj",
}

_FULL_ATTN_LAYER_TENSORS = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    # indexer.q_proj and indexer.k_proj are concatenated into this one by the transform.
    "indexer.qk_proj": "self_attn.indexer.index_qk_proj",
    "indexer.q_norm": "self_attn.indexer.q_layernorm",
    "indexer.k_norm": "self_attn.indexer.k_layernorm",
}

_LINEAR_ATTN_LAYER_TENSORS = {
    # attn_qkv_gate and ssm_beta_alpha are split by the transform.
    "attn_qkv": "linear_attn.in_proj_qkv",
    "attn_gate": "linear_attn.in_proj_z",
    "ssm_beta": "linear_attn.in_proj_b",
    "ssm_alpha": "linear_attn.in_proj_a",
    "ssm_conv1d": "linear_attn.conv1d",
    "ssm_norm": "linear_attn.norm",
    "ssm_out": "linear_attn.out_proj",
}

# Neither side of these ends in ".weight".
_LINEAR_ATTN_RAW_TENSORS = {
    "ssm_a": "linear_attn.A_log",
    "ssm_dt.bias": "linear_attn.dt_bias",
}

_PLE_LAYER_TENSORS = {
    "ple_key": "ple.key_proj",
    "ple_value": "ple.value_proj",
    "ple_conv1d": "ple.conv1d",
    "ple_norm_key": "ple.norm_key",
    "ple_norm_query": "ple.norm_query",
    "ple_norm_conv": "ple.norm_conv",
}

_PLE_TABLE = "per_layer_token_embd.weight"


def _ple_layer_ids(text_config: PretrainedConfig) -> List[int]:
    return text_config.short_conv_layer_ids


def build_qwen4_exp_name_map(config: PretrainedConfig) -> Dict[str, str]:
    """Complete GGUF -> HF map for the text model; the MTP block (blk.N, N >= num_hidden_layers) is left out."""
    text_config = config.get_text_config()
    name_map = {"output.weight": "lm_head.weight"}
    name_map.update(
        {
            f"{gguf}.weight": f"{_HF_PREFIX}{hf}.weight"
            for gguf, hf in _GLOBAL_TENSORS.items()
        }
    )
    ple_layers = set(_ple_layer_ids(text_config))
    for layer, layer_type in enumerate(text_config.layer_types):
        hf_layer = f"{_HF_PREFIX}layers.{layer}"
        tensors = dict(_COMMON_LAYER_TENSORS)
        if layer_type == "linear_attention":
            tensors.update(_LINEAR_ATTN_LAYER_TENSORS)
            for gguf, hf in _LINEAR_ATTN_RAW_TENSORS.items():
                name_map[f"blk.{layer}.{gguf}"] = f"{hf_layer}.{hf}"
        else:
            tensors.update(_FULL_ATTN_LAYER_TENSORS)
        if layer in ple_layers:
            tensors.update(_PLE_LAYER_TENSORS)
            for shard in range(text_config.split_ngram_parts):
                name_map[f"blk.{layer}.ple_table.shard_{shard}"] = (
                    f"{hf_layer}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
                )
        for gguf, hf in tensors.items():
            name_map[f"blk.{layer}.{gguf}.weight"] = f"{hf_layer}.{hf}.weight"
    return name_map


def _is_offset_norm(name: str) -> bool:
    # ple_norm_{key,query,conv} do not end in "norm.weight".
    return ("norm.weight" in name or "_norm_" in name) and not name.endswith(
        "ssm_norm.weight"
    )


def _dequantize(data: np.ndarray, qtype) -> np.ndarray:
    from gguf.quants import dequantize

    return dequantize(np.ascontiguousarray(data), qtype)


def _block_size(qtype) -> int:
    from gguf.constants import GGML_QUANT_SIZES

    return GGML_QUANT_SIZES[qtype][0]


def _tiled_to_grouped(
    x: np.ndarray, axis: int, num_k_heads: int, head_dim: int
) -> np.ndarray:
    """Undo llama.cpp's GDN V-head tiling along ``axis``: (r, k, d) -> (k, r, d)."""
    shape = x.shape
    num_v_per_k = shape[axis] // (num_k_heads * head_dim)
    split = shape[:axis] + (num_v_per_k, num_k_heads, head_dim) + shape[axis + 1 :]
    return np.swapaxes(x.reshape(split), axis, axis + 1).reshape(shape)


class Qwen4ExpGGUFTransform:
    """Maps one GGUF tensor to the HF-layout tensors it holds (see the module docstring)."""

    def __init__(self, config: PretrainedConfig):
        from gguf import GGMLQuantizationType

        text_config = config.get_text_config()
        self._f32 = GGMLQuantizationType.F32
        self._bf16 = GGMLQuantizationType.BF16
        self._num_layers = text_config.num_hidden_layers
        self._hc_lowrank = text_config.hc_lowrank
        self._num_k_heads = text_config.linear_num_key_heads
        self._num_v_heads = text_config.linear_num_value_heads
        self._qk_dim = (
            2 * text_config.linear_num_key_heads * text_config.linear_key_head_dim
        )
        self._v_dim = (
            text_config.linear_num_value_heads * text_config.linear_value_head_dim
        )
        self._v_head_dim = text_config.linear_value_head_dim
        self._ple_parts = text_config.split_ngram_parts
        self._ple_layer = _ple_layer_ids(text_config)

    def __call__(self, name: str, qtype, data: np.ndarray, tensors: Mapping):
        layer, _, suffix = self._split_name(name)
        if layer is not None and layer >= self._num_layers:
            return  # MTP block: loaded with the draft model, not here.
        if name == _PLE_TABLE:
            yield from self._ple_table(qtype, data)
        elif suffix in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
            yield from self._hc_down_inject(name, qtype, data)
        elif suffix in ("indexer.q_proj.weight", "indexer.k_proj.weight"):
            yield from self._indexer_qk(name, qtype, data, tensors)
        elif suffix == "attn_qkv_gate.weight":
            yield from self._qkv_gate(name, qtype, data)
        elif suffix == "ssm_beta_alpha.weight":
            yield from self._beta_alpha(name, qtype, data)
        elif suffix == "ssm_out.weight":
            yield name, *self._v_columns(qtype, data)
        elif suffix in ("ssm_a", "ssm_dt.bias"):
            yield from self._ssm_vector(name, suffix, data)
        elif suffix == "ssm_conv1d.weight":
            yield name, self._f32, lambda: self._conv1d(data, v_reorder=True)
        elif suffix == "ple_conv1d.weight":
            yield (
                name,
                self._f32,
                lambda: self._conv1d(self._dense(name, qtype, data), v_reorder=False),
            )
        elif name.startswith("output_hc_") or suffix.startswith("hc_"):
            # Weights of plain nn.Linear / norm modules: dequantize.
            yield name, self._f32, lambda: self._dense(name, qtype, data)
        elif suffix == "ffn_gate_inp_shexp.weight":
            yield name, self._f32, lambda: np.asarray(data, np.float32)[None, :]
        elif _is_offset_norm(suffix):
            # The converter adds 1 to every Gemma-style norm weight but the GDN output norm.
            yield name, self._f32, lambda: np.asarray(data, np.float32) - 1.0
        else:
            yield name, qtype, lambda: data

    @staticmethod
    def _split_name(name: str):
        if not name.startswith("blk."):
            return None, None, name
        _, layer, suffix = name.split(".", 2)
        return int(layer), f"blk.{layer}.", suffix

    def _dense(self, name: str, qtype, data: np.ndarray) -> np.ndarray:
        values = np.asarray(data) if qtype == self._f32 else _dequantize(data, qtype)
        if _is_offset_norm(name):
            values = values - 1.0
        return values.astype(np.float32, copy=False)

    def _hc_down_inject(self, name: str, qtype, data: np.ndarray):
        # [hc_lowrank + hc_count, in]: the low-rank down rows, then the inject rows.
        base = name[: -len("_down_inject.weight")]
        lowrank = self._hc_lowrank
        yield (
            f"{base}_down.weight",
            self._f32,
            lambda: _dequantize(data[:lowrank], qtype),
        )
        yield (
            f"{base}_inject.weight",
            self._f32,
            lambda: _dequantize(data[lowrank:], qtype),
        )

    def _indexer_qk(self, name: str, qtype, data: np.ndarray, tensors: Mapping):
        # index_qk_proj is the q rows then the k rows; emitted once, with the q half.
        if name.endswith("k_proj.weight"):
            return
        base = name[: -len("q_proj.weight")]
        k = tensors[f"{base}k_proj.weight"]
        if k.tensor_type != qtype:
            raise ValueError(
                f"{base}q_proj is {qtype.name} but k_proj is {k.tensor_type.name}"
            )
        yield (
            f"{base}qk_proj.weight",
            qtype,
            lambda: np.concatenate([data, k.data], axis=0),
        )

    def _qkv_gate(self, name: str, qtype, data: np.ndarray):
        # Rows: q, k, tiled v, then the tiled z gate.
        base = name[: -len("qkv_gate.weight")]
        qkv_rows = self._qk_dim + self._v_dim

        def qkv():
            v = _tiled_to_grouped(
                data[self._qk_dim : qkv_rows], 0, self._num_k_heads, self._v_head_dim
            )
            return np.concatenate([data[: self._qk_dim], v], axis=0)

        yield f"{base}qkv.weight", qtype, qkv
        yield (
            f"{base}gate.weight",
            qtype,
            lambda: _tiled_to_grouped(
                data[qkv_rows:], 0, self._num_k_heads, self._v_head_dim
            ),
        )

    def _beta_alpha(self, name: str, qtype, data: np.ndarray):
        base = name[: -len("beta_alpha.weight")]
        nv = self._num_v_heads
        yield (
            f"{base}beta.weight",
            qtype,
            lambda: _tiled_to_grouped(data[:nv], 0, self._num_k_heads, 1),
        )
        yield (
            f"{base}alpha.weight",
            qtype,
            lambda: _tiled_to_grouped(data[nv:], 0, self._num_k_heads, 1),
        )

    def _v_columns(self, qtype, data: np.ndarray):
        # out_proj columns are V-head tiled; a head of whole quant blocks moves as bytes.
        if qtype != self._f32 and self._v_head_dim % _block_size(qtype) != 0:
            return self._bf16, lambda: self._v_columns_bf16(qtype, data)

        def load():
            heads = data.reshape(data.shape[0], self._num_v_heads, -1)
            return _tiled_to_grouped(heads, 1, self._num_k_heads, 1).reshape(data.shape)

        return qtype, load

    def _v_columns_bf16(self, qtype, data: np.ndarray) -> np.ndarray:
        values = _tiled_to_grouped(
            _dequantize(data, qtype), 1, self._num_k_heads, self._v_head_dim
        )
        return _f32_to_bf16_bytes(values)

    def _ssm_vector(self, name: str, suffix: str, data: np.ndarray):
        def load():
            values = np.asarray(data, np.float32)
            if suffix == "ssm_a":
                values = np.log(-values)  # The converter stores -exp(A_log).
            return _tiled_to_grouped(values, 0, self._num_k_heads, 1)

        yield name, self._f32, load

    def _conv1d(self, values: np.ndarray, v_reorder: bool) -> np.ndarray:
        values = np.asarray(values, np.float32)
        if v_reorder:
            v = _tiled_to_grouped(
                values[self._qk_dim :], 0, self._num_k_heads, self._v_head_dim
            )
            values = np.concatenate([values[: self._qk_dim], v], axis=0)
        return values[
            :, None, :
        ]  # [channels, kernel] -> nn.Conv1d [channels, 1, kernel]

    def _ple_table(self, qtype, data: np.ndarray):
        # Rows are the HF shards concatenated in order; the PLE embedding is unquantized.
        rows_per_shard = -(-data.shape[0] // self._ple_parts)
        for shard in range(self._ple_parts):
            rows = data[shard * rows_per_shard : (shard + 1) * rows_per_shard]
            yield (
                f"blk.{self._ple_layer[0]}.ple_table.shard_{shard}",
                self._f32,
                lambda rows=rows: _dequantize(rows, qtype),
            )


def _f32_to_bf16_bytes(values: np.ndarray) -> np.ndarray:
    import torch

    bf16 = torch.from_numpy(np.ascontiguousarray(values, np.float32)).to(torch.bfloat16)
    return bf16.view(torch.uint8).numpy()
