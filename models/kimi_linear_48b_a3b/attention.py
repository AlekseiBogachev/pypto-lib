# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""MLA projections, latent cache, paged attention and the output projection.

New composition: the 7 full-attention layers are DeepSeek-v3-style MLA with
NoPE. Port the projections from models/glm5_3_flash/attention.py and drop
its kpool indexer (Kimi has none): q_proj (2304 -> 32 * 192), the MQA latent
kv_a_proj_with_mqa (2304 -> 576) with its RMSNorm, kv_b_proj (512 ->
32 * 256) and o_proj (4096 -> 2304).

NoPE: the 64 rope channels exist in q_proj and kv_a_proj_with_mqa but no
rotary is ever applied (modeling_kimi.py asserts mla_use_nope) -- they pass
through unrotated, exactly the GLM NoPE-MLA port at different widths. No
rope.py is needed in this model.

TODO(kimi): decide the cache form (compressed 576-wide latent vs the
expanded per-head 192/128 streams the reference caches), the paged
attention-history layout, and the TP split (q / kv_b / o sharded by head,
the latent replicated).
"""
