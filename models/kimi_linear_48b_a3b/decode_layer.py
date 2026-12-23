# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Decode composition over each rank's local token rows.

TODO(kimi): port from models/glm5_3_flash/decode_layer.py: one decode token
per active request row -- KDA conv-state and recurrent-state rows through
the rolling cache group (16-token chunks, checkpoints at 128-token
boundaries), the single-token MLA latent append and SplitKV attention over
the paged history, router + routed experts at decode capacity plus the
shared expert, and the plain pre-norm residual. Chunk-capable shared pieces
come from layer.py.
"""
