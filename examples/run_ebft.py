# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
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

"""EBFT (Energy-Based Fine-Tuning) recipe — structured mode.

Structured EBFT is GRPO with the verifier reward replaced by the feature-matching
reward, so this recipe simply runs the GRPO entrypoint with a config that wires
``env.feature_matching`` (see ``examples/configs/ebft.yaml`` and
``docs/design-docs/ebft.md``). It delegates to ``run_grpo.py`` to avoid
duplicating the training loop; the only difference is the default config.
"""

import os
import runpy
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    if "--config" not in sys.argv:
        sys.argv += ["--config", os.path.join(_THIS_DIR, "configs", "ebft.yaml")]
    runpy.run_path(os.path.join(_THIS_DIR, "run_grpo.py"), run_name="__main__")
