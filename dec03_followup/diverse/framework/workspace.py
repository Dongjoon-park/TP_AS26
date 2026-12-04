"""Workspace loading: the single layer group, the hardware and the per-node split limits."""

from __future__ import annotations

import copy
import functools
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


class WorkspaceError(Exception):
    """The workspace cannot be used by this DSE."""


def is_weight_tensor(name: str) -> bool:
    """Same rule as the pass_info generator: weight traffic is not simulated."""
    return "weight" in name


@functools.lru_cache(maxsize=None)
def factorizations(n: int, caps: Tuple[int, ...]) -> Tuple[Tuple[int, ...], ...]:
    """All partition_dims d with prod(d) == n and d[i] <= caps[i] (row-major order)."""
    if n < 1:
        return ()
    divs = [d for d in range(1, n + 1) if n % d == 0]
    return tuple(x for x in itertools.product(divs, repeat=len(caps))
                 if math.prod(x) == n and all(f <= c for f, c in zip(x, caps)))


@dataclass
class Workspace:
    root: Path
    group_id: str
    stage3_dir: Path
    lg_file: Path
    lg: dict                 # layer group graph (stage 3)
    hardware_file: Path
    hardware: dict
    lpsm_file: Path
    init_lpsm: dict          # the whole initial LP-SM file (with _meta)
    cores: List[int]
    drams: List[int]
    grid_x: int
    grid_y: int
    cut_x: List[int]
    cut_y: List[int]

    # ----- graph helpers -------------------------------------------------------------------
    def node(self, name: str) -> dict:
        return self.lg["nodes"][name]

    def tensor_shape(self, tensor: str) -> List[int]:
        return list(self.lg["tensor_registry"]["tensors"][tensor]["shape"])

    def node_tensor(self, name: str) -> str:
        """Output tensor of a compute node, or the tensor held by a DRAM tensor node."""
        node = self.node(name)
        edges = node.get("output_edges") or node.get("input_edges")
        return self.lg["edges"][edges[0]]["tensor_ref"]

    def out_labels(self, name: str) -> str:
        return self.node(name)["einsum_equation"].split("->")[1]

    def out_shape(self, name: str) -> List[int]:
        return self.tensor_shape(self.node_tensor(name))

    def caps(self, name: str) -> Tuple[int, ...]:
        """Largest allowed split of every output dimension (no_split -> 1, aligned:k -> size // k)."""
        cons = self.node(name).get("partition_constraints") or {}
        caps = []
        for lab, size in zip(self.out_labels(name), self.out_shape(name)):
            rule = str(cons.get(lab, ""))
            if "no_split" in rule:
                caps.append(1)
            elif "aligned" in rule:
                caps.append(max(1, size // int(rule.split(":")[1])))
            else:
                caps.append(size)
        return tuple(caps)

    def compute_nodes(self) -> List[str]:
        return [n for n, d in self.lg["nodes"].items() if d.get("resource_type") == "core"]

    def movable_tensors(self, lpsm_group: dict) -> List[str]:
        """DRAM tensor entries the operators may change (not weights, not references)."""
        out = []
        for name, ent in lpsm_group["tensor_nodes"].items():
            node = self.lg["nodes"].get(name)
            if (node is not None and node.get("resource_type") == "dram" and not ent.get("is_reference")
                    and not is_weight_tensor(name)):
                out.append(name)
        return out

    # ----- hardware helpers ----------------------------------------------------------------
    def xy(self, router: int) -> Tuple[int, int]:
        return router % self.grid_x, router // self.grid_x

    def _block(self, pos: int, cuts: List[int]) -> int:
        edge = 0
        for i, width in enumerate(cuts):
            edge += width
            if pos < edge:
                return i
        return len(cuts) - 1

    def chiplet(self, router: int) -> int:
        x, y = self.xy(router)
        return self._block(y, self.cut_y) * len(self.cut_x) + self._block(x, self.cut_x)

    def hops(self, a: int, b: int) -> int:
        (ax, ay), (bx, by) = self.xy(a), self.xy(b)
        return abs(ax - bx) + abs(ay - by)

    def d2d_hops(self, a: int, b: int) -> int:
        (ax, ay), (bx, by) = self.xy(a), self.xy(b)
        return (abs(self._block(ax, self.cut_x) - self._block(bx, self.cut_x))
                + abs(self._block(ay, self.cut_y) - self._block(by, self.cut_y)))

    def group_lpsm(self, lpsm_full: dict) -> dict:
        return lpsm_full["partitions"][self.group_id]

    def full_lpsm(self, lpsm_group: dict) -> dict:
        full = copy.deepcopy(self.init_lpsm)
        full["partitions"][self.group_id] = copy.deepcopy(lpsm_group)
        return full


def _group_ids(stage3: Path) -> List[str]:
    """Same rule as Stage4PassInfoGenerator: config.json groups, else layer_group_*.json."""
    cfg = stage3 / "config.json"
    if cfg.exists():
        data = json.loads(cfg.read_text())
        if "groups" in data:
            return list(data["groups"].keys())
    return [p.stem for p in sorted(stage3.glob("layer_group_*.json"))]


def load_workspace(path: Path) -> Workspace:
    root = Path(path).resolve()
    stage3 = root / "stage_3_layer_grouping"
    hw_file = root / "hardware.json"
    lpsm_file = root / "stage_4_simulation" / "LP-SM.json"
    for need in (hw_file, stage3, lpsm_file):
        if not need.exists():
            raise WorkspaceError(f"workspace {root}: missing {need.relative_to(root)}")
    groups = _group_ids(stage3)
    if len(groups) != 1:
        raise WorkspaceError(f"workspace {root}: this DSE needs exactly one layer group, found "
                             f"{len(groups)} ({', '.join(groups) or 'none'})")
    gid = groups[0]
    lg_file = stage3 / f"{gid}.json"
    if not lg_file.exists():
        raise WorkspaceError(f"workspace {root}: missing {lg_file.relative_to(root)}")
    inner = json.loads(lg_file.read_text()).get("group_id")
    if inner is not None and f"layer_group_{inner}" != gid:
        # pass_info generation and tlm_sim name the group "layer_group_<group_id field>"
        raise WorkspaceError(f"{lg_file}: group_id field '{inner}' does not match the group name '{gid}' "
                             f"(expected '{gid[len('layer_group_'):]}')")
    hw = json.loads(hw_file.read_text())
    lpsm = json.loads(lpsm_file.read_text())
    if gid not in (lpsm.get("partitions") or {}):
        raise WorkspaceError(f"{lpsm_file}: no partitions for {gid}")
    mapping = hw["component_mapping"]
    chip = hw.get("chiplet_config") or {}
    grid = hw["grid_config"]
    return Workspace(
        root=root, group_id=gid, stage3_dir=stage3, lg_file=lg_file,
        lg=json.loads(lg_file.read_text()), hardware_file=hw_file, hardware=hw,
        lpsm_file=lpsm_file, init_lpsm=lpsm,
        cores=sorted(c["router_id"] for c in mapping if c["type"] == "core"),
        drams=sorted(c["router_id"] for c in mapping if c["type"] == "dram"),
        grid_x=grid["grid_x"], grid_y=grid["grid_y"],
        cut_x=list(chip.get("cut_x") or [grid["grid_x"]]),
        cut_y=list(chip.get("cut_y") or [grid["grid_y"]]),
    )


WORKSPACE_SEED = 0   # --seeds 0: the run starts from the workspace LP-SM


class _Stage3View:
    """Duck-typed WorkspaceManager for Stage4LPSMGenerator (it only asks for the stage 3 dir)."""

    def __init__(self, stage3: Path):
        self.stage3 = stage3

    def get_stage_path(self, name, stage):
        return self.stage3


def start_lpsm(ws: Workspace, seed: int) -> dict:
    """Initial LP-SM of a run (whole file).

    seed 0: the workspace LP-SM (stage_4_simulation/LP-SM.json).
    other:  a random LP-SM drawn with the seed by the generator of run_manual --init-lp-sm random
            (roofline core counts, random partition_dims and core/DRAM placement). Only what the
            operators may change is taken from it: router_ids and partition_dims of the compute nodes
            and of the movable DRAM tensors. Weights, references and _meta stay those of the workspace.
    """
    if seed == WORKSPACE_SEED:
        return copy.deepcopy(ws.init_lpsm)
    from nettlm_dse.pipeline.stages.components.stage4_lp_sm_generator import Stage4LPSMGenerator

    gen = Stage4LPSMGenerator(_Stage3View(ws.stage3_dir), ws.root.name, seed=seed)
    stage3_result = {"data": {"group_ids": [ws.group_id[len("layer_group_"):]], "tensor_ownership": {}}}
    rand = gen._create_partitions_section(stage3_result, {ws.group_id: ws.lg}, ws.hardware,
                                          ws.hardware["component_mapping"])[ws.group_id]
    full = copy.deepcopy(ws.init_lpsm)
    g = ws.group_lpsm(full)
    for kind, names in (("compute_nodes", list(g["compute_nodes"])), ("tensor_nodes", ws.movable_tensors(g))):
        for name in names:
            if name not in ws.lg["nodes"]:
                continue
            src = rand[kind].get(name)
            if src is None:
                raise WorkspaceError(f"random LP-SM (seed {seed}) has no {kind} entry '{name}'")
            g[kind][name] = dict(g[kind][name], router_ids=list(src["router_ids"]),
                                 partition_dims=list(src["partition_dims"]))
    return full
