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

"""The local e2e offers pools a wrong placement would land on.

With one pool the fleet scheduler has one candidate, so every placement looks
right. The local InferenceCluster declares decoy pools whose classes fall
below the mock engine's >= 20Gi device selector, so gpu-synthetic is the only
valid pick and a pick of a decoy is observable. Needs no cluster: it reads
the manifests bring-up applies.
"""

import dataclasses
import pathlib

import pytest
import yaml

from e2e import placement

MANIFESTS = pathlib.Path(__file__).resolve().parent / "manifests"


@dataclasses.dataclass
class Case:
    name: str
    reason: str
    pool: str
    want: tuple[str | None, str | None]


POOL_CASES = [
    Case(
        name="real-pool-keeps-80gi-class",
        reason="gpu-synthetic is the pool the replica must land on; its class matches the >= 20Gi selector.",
        pool="gpu-synthetic",
        want=("synthetic-gpu", "80Gi"),
    ),
    Case(
        name="small-decoy-below-selector",
        reason="gpu-small must be declared with an 8Gi class so the scheduler has a pool it must reject.",
        pool="gpu-small",
        want=("synthetic-gpu-small", "8Gi"),
    ),
    Case(
        name="medium-decoy-near-boundary",
        reason="gpu-medium must be declared with a 16Gi class, just under the 20Gi selector.",
        pool="gpu-medium",
        want=("synthetic-gpu-medium", "16Gi"),
    ),
]


@pytest.mark.parametrize("case", POOL_CASES, ids=lambda case: case.name)
def test_local_cluster_offers_pools_to_place_on(case: Case) -> None:
    (cluster,) = yaml.safe_load_all((MANIFESTS / "30-inference-cluster.yaml").read_text())
    classes = yaml.safe_load_all((MANIFESTS / "20-inference-class.yaml").read_text())
    memory = {c["metadata"]["name"]: c["spec"]["devices"][0]["capacity"]["memory"]["value"] for c in classes}
    class_name = {p["name"]: p["className"] for p in cluster["spec"]["nodePools"]}.get(case.pool)

    got = (class_name, memory.get(class_name))

    assert got == case.want, case.reason


@dataclasses.dataclass
class MisplacedCase:
    name: str
    reason: str
    pods: dict[str, str | None]
    want: list[str]


NODE_POOLS = {"real": "gpu-synthetic", "kwok-gpu-small-0": "gpu-small", "kwok-gpu-medium-0": "gpu-medium"}

MISPLACED_CASES = [
    MisplacedCase(
        name="all-on-pool",
        reason="pods on the real node are where the scheduler put them",
        pods={"mock-0": "real", "mock-1": "real"},
        want=[],
    ),
    MisplacedCase(
        name="no-pods",
        reason="nothing to place is nothing misplaced; the caller asserts pods exist",
        pods={},
        want=[],
    ),
    MisplacedCase(
        name="pod-on-decoy",
        reason="a pod on a decoy node is named with the pool it landed in",
        pods={"mock-0": "real", "mock-1": "kwok-gpu-medium-0"},
        want=["mock-1 runs on kwok-gpu-medium-0, in pool gpu-medium rather than gpu-synthetic"],
    ),
    MisplacedCase(
        name="unscheduled",
        reason="a pod bound to no node is named",
        pods={"mock-0": None},
        want=["mock-0 is not scheduled"],
    ),
    MisplacedCase(
        name="node-without-pool-label",
        reason="a node outside every pool can't be the pool the scheduler picked",
        pods={"mock-0": "worker"},
        want=["mock-0 runs on worker, which is in no pool"],
    ),
]


@pytest.mark.parametrize("case", MISPLACED_CASES, ids=lambda case: case.name)
def test_pods_off_the_picked_pool_are_named(case: MisplacedCase) -> None:
    got = placement.misplaced(case.pods, NODE_POOLS, "gpu-synthetic")

    assert got == case.want, case.reason
