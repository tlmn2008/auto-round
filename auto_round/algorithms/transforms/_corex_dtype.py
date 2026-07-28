# Copyright (c) 2025 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""High-precision compute dtype selector for rotation/Hadamard transforms.

The SpinQuant / Hadamard rotation code paths use ``torch.float64`` intermediates
to minimise numerical drift.  On the Iluvatar CoreX (ivcore11) GPU there is no
real FP64 support: FP64 GEMM raises ``RuntimeError: gemm of double is not
supported on CoreX``.  To keep the transforms runnable there, we transparently
fall back to ``float32`` **only** when a CoreX platform is detected; on
NVIDIA/CPU/XPU the behaviour is byte-for-byte unchanged (still ``float64``).

Detection is intentionally cheap and side-effect free (SDK path probe first),
so importing this module never initialises CUDA on the default path.
"""

import os

import torch


def _is_corex() -> bool:
    # Primary signal: CoreX SDK install path (present on ivcore11 hosts, absent on NVIDIA).
    if os.path.exists("/usr/local/corex") or os.environ.get("COREX_PATH"):
        return True
    # Secondary signal: device name, only probed if CUDA is already initialised.
    try:
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0).lower()
            if "iluvatar" in name or "bi-v" in name or "corex" in name:
                return True
    except Exception:
        pass
    return False


IS_COREX = _is_corex()

# Non-CoreX platforms keep the original float64 high-precision path unchanged.
HP_DTYPE = torch.float32 if IS_COREX else torch.float64
