# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Complete decode backbone loop, L3 entry and NPU embedding gather.

TODO(kimi): port from models/glm5_3_flash/decode_fwd.py at 27 layers: the
NPU embedding gather over vocab shards, one decode token per active request
row, rolling KDA conv/recurrent state rows, single-token MLA latent
appends, router + routed experts plus the shared expert at decode capacity,
the final model.norm and the untied vocabulary head. One L3 orchestration
per decode step; shares layouts and communication epochs with layer.py;
must not import prefill_fwd.py.
"""
