# Copyright 2026 The Modelplane Authors.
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

"""Which pods run off the pool they were placed on.

Standard library only, so the no-cluster table test in e2e/test_placement.py
runs in the e2e-legs check's pytest-only venv.
"""

import collections.abc


def misplaced(
    pods: collections.abc.Mapping[str, str | None], node_pools: collections.abc.Mapping[str, str], pool: str
) -> list[str]:
    """Return one message per pod not running on a node of the pool.

    pods maps each pod's name to the node it's bound to (None if unscheduled);
    node_pools maps each node's name to its modelplane.ai/pool label.
    """
    bad = []
    for name, node in sorted(pods.items()):
        if node is None:
            bad.append(f"{name} is not scheduled")
        elif node not in node_pools:
            bad.append(f"{name} runs on {node}, which is in no pool")
        elif node_pools[node] != pool:
            bad.append(f"{name} runs on {node}, in pool {node_pools[node]} rather than {pool}")
    return bad
