# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Lazy safetensors store, the W8A8 slab layout and per-layer weight fetching.

New file per the index.md directory skeleton: the checkpoint machinery moves
here from utils.py, which still carries GLM's staging as the porting base.
The published Base checkpoint is BF16: 20,493 tensors, 98,245,528,576 bytes
= 49.12 B parameters -- 19,968 routed-expert tensors over 26 MoE layers
(256 experts x w1/w2/w3), 20 KDA layers, 7 MLA layers, one dense layer 0,
and the top-level model.embed_tokens.weight / model.norm.weight /
lm_head.weight (untied).

TODO(kimi) before anything stages a weight:
- Move the lazy safetensors store and the msmodelslim W8A8 slab layout out of
  utils.py, replacing GLM's tensor names with the checkpoint's (see the
  index.md "Checkpoint shape" table); --layer N --fetch per index.md.
- Per-rank resident payload planning for the TP8/EP8 and TP16/EP16
  geometries; the parameter-group accounting must sum to the published
  49.12 B total, and the per-rank W8A8 plan must be re-measured on the
  staged slabs.
"""
