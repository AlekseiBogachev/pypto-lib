# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Chunk-capable shared layer: tensor layouts, communication epochs, ring heaps.

New composition over glm5_3_flash/layer.py: one layer body serving both
phases, resolved per layer_id by config.layer_config() -- 20 KDA layers and
7 NoPE-MLA layers; one dense SwiGLU layer 0 and 26 routed-MoE layers with
the single shared expert added after the combine.

TODO(kimi): port from models/glm5_3_flash/layer.py dropping everything Kimi
lacks -- mHC residual streams, Sinkhorn mixing, the kpool indexer and the
MTP layer -- in favor of the plain pre-norm residual with the fused
residual-add + RMSNorm (models/qwen3_8_27b_bf16/norm_comm.py shows the
fusion). Own the per-rank tensor layouts and communication-epoch bounds
shared by prefill and decode; prefill_fwd.py and decode_fwd.py must not
import each other.
"""
