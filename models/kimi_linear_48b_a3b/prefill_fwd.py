# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Complete prefill backbone loop, L3 entry and CPU reference checks.

TODO(kimi): port from models/glm5_3_flash/prefill_fwd.py at 27 layers:
nonterminal prompt chunks aligned to the KDA 16-token boundary (any-length
final tail), MLA paged history writes for the 7 full-attention layers, KDA
state publication at 128-token boundaries, cache-maintenance kernels, CPU
weight payload planning and independent CPU reference checks. One L3
orchestration covers all 27 layers, the final model.norm and the untied
vocabulary head. Owns forward ABI v1: forward_parameter_names(),
forward_tensor_layouts(), forward_geometry(). Must not import
decode_fwd.py.
"""
