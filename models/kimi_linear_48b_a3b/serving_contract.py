# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Serving scheduling and shape limits, importable without PyPTO.

Pattern: models/qwen3_8_27b/serving_contract.py; the one allowed test file
is tests/contract/test_kimi_linear_serving_contract.py.

TODO(kimi): the forward ABI v1 surfaces (forward_parameter_names,
forward_tensor_layouts, forward_geometry), request-slot and capacity limits
for TP8/EP8 and TP16/EP16, and the two cache groups per index.md: the
attention-history group over the 7 MLA layers' paged latent (block size
fixed with the attention port) and the rolling KDA-state group -- conv
state [3, 4096] per q/k/v tensor and recurrent state [32, 128, 128] with
the GLM row contract (seed / private working / destination rows,
128-token checkpoints, reset_requests() before slot reuse).
"""
