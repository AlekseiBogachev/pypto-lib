# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi-Linear-48B-A3B-Base architecture and parallel deployment configuration.

Field values are read from the published checkpoint's ``config.json`` and
cross-checked against ``model.safetensors.index.json`` (20,493 tensors,
98,245,528,576 bytes of BF16 weights = 49.12 B parameters; 19,968 routed
expert tensors over 26 MoE layers -- 256 experts x w1/w2/w3; 7 MLA layers;
20 KDA layers; one dense layer 0; a separate untied ``lm_head``).

Two checkpoint spellings are worth recording: the position limit ships as
``model_max_length`` (carried here under the standard name), and the
top-level ``head_dim`` 72 (2304 / 32 heads) is vestigial --
``modeling_kimi.py`` never reads it.

The full-attention layers are DeepSeek-v3-style MLA with NoPE:
``qk_rope_head_dim`` is 64 and the rope channels exist in ``q_proj`` /
``kv_a_proj_with_mqa``, but ``mla_use_nope`` is asserted true in
``modeling_kimi.py`` and no rotary embedding is ever applied -- the rope
channels pass through unrotated, as in the GLM-5.3-Flash NoPE-MLA port.
``rope_theta`` therefore never affects a kernel and is carried for
completeness only.

The KDA layers are Kimi Delta Attention with 32 unified heads (no key/value
head split): q, k and v are each ``32 * 128 = 4096`` channels wide. The decay
gate is the two-stage low-rank ``f_a_proj -> f_b_proj`` MLP with ``A_log`` and
``dt_bias``; the output-norm gate is ``g_a_proj -> g_b_proj``; ``beta`` comes
from ``b_proj`` per head. This matches the GLM-5.3-Flash KDA port's structure
at half the head count and hidden 2304 instead of 4096.

The deployment weights are the msmodelslim W8A8 conversion of this BF16
release: the a2a3 cube has no fp8/MX ``mmad``, so INT8 is the only quantized
path (see the index.md "Why W8A8" section).

A compatibility surface at the end of ``KimiLinearConfig`` carries GLM's
field spelling (``n_routed_experts``, ``swiglu_limit``, ``dsa_layer_ids``,
...) for the files lifted from ``models/glm5_3_flash``; TODO(kimi): remove it
as each file's adaptation lands.
"""

import sys
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class AttentionKind(str, Enum):
    """Attention families in the Kimi-Linear hybrid backbone."""

    KDA = "linear_attention"
    MLA = "mla_full_attention"


class MlpKind(str, Enum):
    """Feed-forward families selected per layer."""

    DENSE = "dense"
    SPARSE = "sparse"


@dataclass(frozen=True)
class KimiLayerConfig:
    """Resolved attention family and MLP family for one layer."""

    layer_id: int
    attention_kind: AttentionKind
    mlp_kind: MlpKind


@dataclass(frozen=True)
class KimiLinearConfig:
    """Kimi-Linear-48B-A3B-Base configuration mirrored from the checkpoint.

    Field names follow the published ``config.json`` (HuggingFace names where
    one exists). The checkpoint ships no MTP layer (``num_nextn_predict_layers``
    is 0), no vision tower, no indexer and no hyper-connections, so those
    families have no fields here.
    """

    name: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    first_k_dense_replace: int
    intermediate_size: int
    rms_norm_eps: float
    max_position_embeddings: int
    tie_word_embeddings: bool

    # Token ids: serving stop conditions and padding.
    bos_token_id: int
    eos_token_id: int
    pad_token_id: int

    # MLA full attention (DeepSeek-v3 style, NoPE). q_lora_rank is None: q_proj
    # maps hidden straight to 32 * (qk_nope + qk_rope) wide heads.
    num_attention_heads: int
    num_key_value_heads: int
    q_lora_rank: Optional[int]
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    mla_use_nope: bool
    rope_theta: float

    # KDA linear attention (linear_attn_config).
    linear_num_heads: int
    linear_head_dim: int
    linear_conv_kernel_dim: int
    linear_lower_bound: float

    # MoE.
    num_experts: int
    num_experts_per_token: int
    num_shared_experts: int
    moe_intermediate_size: int
    moe_layer_freq: int
    moe_router_activation_func: str
    moe_renormalize: bool
    use_grouped_topk: bool
    routed_scaling_factor: float
    num_expert_group: int
    topk_group: int

    # Multi-token prediction: the Base checkpoint ships none.
    num_nextn_predict_layers: int

    # Deployment dtype and quantization.
    dtype: str
    quant_method: str
    activation_scheme: str

    # ------------------------------------------------------------------
    # GLM-5.3-Flash carry-overs, NOT checkpoint fields. TODO(kimi): remove
    # with each lifted file's adaptation -- they exist only so the donor
    # code lifted from models/glm5_3_flash still reads its GLM spelling.
    # ------------------------------------------------------------------
    swiglu_limit: float  # inf: Kimi's MLPs are plain silu, the clamp is a no-op
    mhc: bool  # False: Kimi has no hyper-connections
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float

    def __post_init__(self) -> None:
        self._validate_dimensions()
        self._validate_layer_schedule()

    @property
    def q_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def num_checkpoint_layers(self) -> int:
        """27: the Base checkpoint ships no MTP layer."""
        return self.num_hidden_layers + self.num_nextn_predict_layers

    @property
    def mtp_layer_id(self) -> int:
        """One past the last backbone layer, for the lifted GLM files' range checks.

        TODO(kimi): the Base checkpoint ships no MTP layer; remove this
        together with the MTP references still carried by the lifted files.
        """
        return self.num_hidden_layers

    @property
    def full_attention_layer_ids(self) -> Tuple[int, ...]:
        """Backbone layers running MLA: 3, 7, 11, 15, 19, 23 and the last layer 26.

        Read from the checkpoint's ``linear_attn_config.full_attn_layers``
        (1-indexed there): every fourth layer from 3, plus the final layer.
        Confirmed against the tensor inventory -- those 7 layers carry
        ``kv_a_proj_with_mqa`` / ``kv_b_proj`` weights, the other 20 carry
        the KDA gate and conv weights.
        """
        return (3, 7, 11, 15, 19, 23, 26)

    @property
    def kda_layer_ids(self) -> Tuple[int, ...]:
        """Backbone layers running Kimi Delta Attention (the default mixer)."""
        return tuple(
            layer_id
            for layer_id in range(self.num_hidden_layers)
            if layer_id not in self.full_attention_layer_ids
        )

    def layer_config(self, layer_id: int) -> KimiLayerConfig:
        """Resolve the attention family and MLP family of one layer."""
        if not 0 <= layer_id < self.num_hidden_layers:
            raise ValueError(
                f"layer_id must be in [0, {self.num_hidden_layers - 1}], got {layer_id}"
            )

        attention_kind = (
            AttentionKind.MLA if layer_id in self.full_attention_layer_ids else AttentionKind.KDA
        )
        mlp_kind = MlpKind.DENSE if layer_id < self.first_k_dense_replace else MlpKind.SPARSE
        return KimiLayerConfig(
            layer_id=layer_id, attention_kind=attention_kind, mlp_kind=mlp_kind
        )

    # ------------------------------------------------------------------
    # GLM-5.3-Flash compatibility surface. TODO(kimi): remove together with
    # the per-file adaptation; every alias below exists only so the lifted
    # donor code stays importable while it still carries GLM's spelling.
    # ------------------------------------------------------------------

    @property
    def qk_head_dim(self) -> int:
        """GLM's spelling of q_head_dim (utils.py attention helpers)."""
        return self.q_head_dim

    @property
    def dsa_layer_ids(self) -> Tuple[int, ...]:
        """GLM's spelling of full_attention_layer_ids (utils.py staging)."""
        return self.full_attention_layer_ids

    @property
    def n_routed_experts(self) -> int:
        """GLM's spelling of num_experts (gate.py, utils.py staging)."""
        return self.num_experts

    @property
    def num_experts_per_tok(self) -> int:
        """GLM's spelling of num_experts_per_token."""
        return self.num_experts_per_token

    @property
    def norm_topk_prob(self) -> bool:
        """GLM's spelling of moe_renormalize."""
        return self.moe_renormalize

    @property
    def n_group(self) -> int:
        """GLM's spelling of num_expert_group."""
        return self.num_expert_group

    @property
    def scoring_func(self) -> str:
        """GLM's spelling of moe_router_activation_func."""
        return self.moe_router_activation_func

    @property
    def topk_method(self) -> str:
        """noaux-tc: the correction bias affects the choice, not the weights."""
        return "noaux_tc"

    @property
    def hc_dim(self) -> int:
        """Placeholder for GLM's mHC staging; mhc is False for Kimi."""
        return self.hc_mult * self.hidden_size

    @property
    def mix_hc(self) -> int:
        """Placeholder for GLM's mHC staging; mhc is False for Kimi."""
        return (2 + self.hc_mult) * self.hc_mult

    def _validate_dimensions(self) -> None:
        if self.hidden_size <= 0 or self.vocab_size <= 0:
            raise ValueError("hidden_size and vocab_size must be positive")
        if self.q_lora_rank is not None:
            raise ValueError("the checkpoint's q_lora_rank is null; q_proj is direct")
        if self.num_experts < self.num_experts_per_token:
            raise ValueError("num_experts must cover num_experts_per_token")
        if self.moe_layer_freq < 1:
            raise ValueError("moe_layer_freq must be positive")
        if self.linear_num_heads * self.linear_head_dim <= 0:
            raise ValueError("the KDA head layout must be positive")
        if not self.mla_use_nope:
            raise ValueError("the checkpoint asserts mla_use_nope; RoPE is never applied")

    def _validate_layer_schedule(self) -> None:
        if self.first_k_dense_replace > self.num_hidden_layers:
            raise ValueError("first_k_dense_replace exceeds the backbone depth")
        if len(self.kda_layer_ids) + len(self.full_attention_layer_ids) != self.num_hidden_layers:
            raise ValueError("the hybrid attention schedule must cover every backbone layer")


KIMI = KimiLinearConfig(
    name="kimi_linear_48b_a3b", vocab_size=163840, hidden_size=2304, num_hidden_layers=27,
    first_k_dense_replace=1, intermediate_size=9216,
    rms_norm_eps=1e-5, max_position_embeddings=1048576, tie_word_embeddings=False,
    bos_token_id=163584, eos_token_id=163586, pad_token_id=163839,
    num_attention_heads=32, num_key_value_heads=32, q_lora_rank=None,
    kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
    mla_use_nope=True, rope_theta=10000.0,
    linear_num_heads=32, linear_head_dim=128, linear_conv_kernel_dim=4,
    linear_lower_bound=-5.0,  # TODO(kimi): confirm against fla's fused_kda_gate
    num_experts=256, num_experts_per_token=8, num_shared_experts=1,
    moe_intermediate_size=1024, moe_layer_freq=1,
    moe_router_activation_func="sigmoid", moe_renormalize=True,
    use_grouped_topk=True, routed_scaling_factor=2.446,
    num_expert_group=1, topk_group=1,
    num_nextn_predict_layers=0,
    dtype="bfloat16", quant_method="w8a8", activation_scheme="dynamic",
    swiglu_limit=float("inf"), mhc=False, hc_mult=1, hc_sinkhorn_iters=0, hc_eps=0.0,
)

# TODO(kimi): rename every FLASH / Glm53FlashConfig reference in the files
# lifted from models/glm5_3_flash once their adaptation starts; the alias
# keeps those files importable while they still carry GLM's spelling.
FLASH = KIMI
Glm53FlashConfig = KimiLinearConfig

D = KIMI.hidden_size
HIDDEN = KIMI.hidden_size
VOCAB = KIMI.vocab_size
DENSE_INTER = KIMI.intermediate_size

# MLA (the 7 full-attention layers). MQA-style latent: the 512 + 64 compressed
# stream is shared by all 32 heads; kv_b_proj widens it per head.
MLA_H = KIMI.num_attention_heads
KV_LORA = KIMI.kv_lora_rank
QK_DIM = KIMI.q_head_dim
V_DIM = KIMI.v_head_dim
QK_NOPE_DIM = KIMI.qk_nope_head_dim
QK_ROPE_DIM = KIMI.qk_rope_head_dim
MLA_LATENT_DIM = KV_LORA + QK_ROPE_DIM

# KDA (the 20 linear-attention layers): 32 unified heads, no key/value split.
KDA_H = KIMI.linear_num_heads
KDA_DIM = KIMI.linear_head_dim
KDA_QKV_DIM = KDA_H * KDA_DIM
KDA_CONV_K = KIMI.linear_conv_kernel_dim
KDA_GATE_LOWER_BOUND = KIMI.linear_lower_bound  # TODO(kimi): confirm against fla's fused_kda_gate
KDA_GATE_BOTTLENECK = KDA_DIM  # f_a_proj / g_a_proj output width (head dim 128)

N_EXPERTS = KIMI.num_experts
TOPK = KIMI.num_experts_per_token
N_SHARED_EXPERTS = KIMI.num_shared_experts
MOE_INTER = KIMI.moe_intermediate_size

SUPPORTED_TP_SIZES = (1, 2, 4, 8, 16)
SUPPORTED_EP_SIZES = (1, 2, 4, 8, 16)


def _parse_parallel_size(name: str, default: int) -> int:
    flag = f"--{name}"
    for index, argument in enumerate(sys.argv):
        if argument == flag and index + 1 < len(sys.argv):
            return int(sys.argv[index + 1])
        if argument.startswith(f"{flag}="):
            return int(argument.split("=", 1)[1])
    return default


EP_SIZE = _parse_parallel_size("ep", 8)
TP_SIZE = _parse_parallel_size("tp", EP_SIZE)
if TP_SIZE not in SUPPORTED_TP_SIZES:
    raise ValueError(f"--tp must be one of {SUPPORTED_TP_SIZES}, got {TP_SIZE}")
if EP_SIZE not in SUPPORTED_EP_SIZES:
    raise ValueError(f"--ep must be one of {SUPPORTED_EP_SIZES}, got {EP_SIZE}")
if EP_SIZE % TP_SIZE:
    raise ValueError(f"EP{EP_SIZE} must be divisible by TP{TP_SIZE}")
if MLA_H % TP_SIZE:
    raise ValueError(f"{MLA_H} MLA heads cannot be evenly sharded across TP{TP_SIZE}")
if KDA_H % TP_SIZE:
    raise ValueError(f"{KDA_H} KDA heads cannot be evenly sharded across TP{TP_SIZE}")
if N_EXPERTS % EP_SIZE:
    raise ValueError(f"{N_EXPERTS} routed experts cannot be evenly sharded across EP{EP_SIZE}")
if VOCAB % TP_SIZE:
    raise ValueError(f"{VOCAB} vocabulary rows cannot be evenly sharded across TP{TP_SIZE}")
if DENSE_INTER % TP_SIZE:
    raise ValueError(f"{DENSE_INTER} dense intermediate cannot be evenly sharded across TP{TP_SIZE}")
if MOE_INTER % TP_SIZE:
    raise ValueError(f"{MOE_INTER} shared-expert intermediate cannot be evenly sharded across TP{TP_SIZE}")

DP_SIZE = EP_SIZE // TP_SIZE
LOCAL_MLA_H = MLA_H // TP_SIZE
LOCAL_KDA_H = KDA_H // TP_SIZE
LOCAL_KDA_QKV_DIM = LOCAL_KDA_H * KDA_DIM
LOCAL_DENSE_INTER = DENSE_INTER // TP_SIZE
LOCAL_MOE_INTER = MOE_INTER // TP_SIZE
LOCAL_VOCAB = VOCAB // TP_SIZE
N_LOCAL_EXPERTS = N_EXPERTS // EP_SIZE
# The MQA latent (576 wide) and the router weights stay replicated on every
# rank; MLA never needs KV-head replication the GQA layouts did.
# Paged-attention block size, in tokens (*): fixed in Phase 1 alongside the
# attention-history cache group's shape contract.
BLOCK_SIZE = 128
