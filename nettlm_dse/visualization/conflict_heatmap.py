"""SA conflict heatmap visualization for Stage 4 simulation logs.

Reads ``sa_fail_by_port.csv`` and renders per-link conflict counts on the
mesh topology, reusing the same drawing primitives as the traffic heatmap.
A DAG of the layer group is drawn on the left side of the figure.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from nettlm_dse.visualization.base_plotter import BasePlotter, lg_label
from nettlm_dse.visualization.traffic_heatmap import (
    TrafficPlotOptions,
    draw_traffic_heatmap,
    rid_to_xy,
    xy_to_rid,
)


logger = logging.getLogger(__name__)

# Port direction enum matching the simulator:
# LOCAL=0, NORTH=1, EAST=2, SOUTH=3, WEST=4
_PORT_DIR_DELTA: Dict[int, Tuple[int, int]] = {
    1: (0, -1),   # NORTH: y decreases
    2: (1, 0),    # EAST:  x increases
    3: (0, 1),    # SOUTH: y increases
    4: (-1, 0),   # WEST:  x decreases
}


def _port_to_neighbor(
    router_id: int, port_id: int, grid_x: int, grid_y: int
) -> Optional[int]:
    """Return the neighbour router reached via *port_id*, or ``None`` if the
    port points outside the mesh (boundary) or is the local port."""
    delta = _PORT_DIR_DELTA.get(port_id)
    if delta is None:
        return None
    x, y = rid_to_xy(router_id, grid_x, grid_y)
    nx, ny = int(x) + delta[0], int(y) + delta[1]
    if not (0 <= nx < grid_x and 0 <= ny < grid_y):
        return None
    return xy_to_rid(nx, ny, grid_x, grid_y)


# ------------------------------------------------------------------
# DAG helpers
# ------------------------------------------------------------------

def _topo_sort_all_nodes(
    dag_data: dict,
) -> Tuple[List[str], List[str]]:
    """Topologically sort all nodes in the DAG.

    Returns two lists: ordered compute node names and ordered tensor node
    names, both in topological order.
    """
    nodes = dag_data.get("nodes", {})
    edges = dag_data.get("edges", {})

    # Exclude weight tensors (operation_type == "weight_read")
    all_names = [
        n for n in nodes
        if nodes[n].get("operation_type") != "weight_read"
    ]
    name_set = set(all_names)
    in_degree: Dict[str, int] = {n: 0 for n in all_names}
    successors: Dict[str, List[str]] = {n: [] for n in all_names}

    for edge in edges.values():
        src = edge.get("source_node")
        dst = edge.get("target_node")
        if src in name_set and dst in name_set:
            successors[src].append(dst)
            in_degree[dst] += 1

    queue: deque = deque(sorted(n for n in all_names if in_degree[n] == 0))
    ordered: List[str] = []
    while queue:
        node = queue.popleft()
        ordered.append(node)
        for succ in sorted(successors[node]):
            in_degree[succ] -= 1
            if in_degree[succ] == 0:
                queue.append(succ)

    # Include any nodes that weren't reachable (shouldn't happen in a valid DAG)
    seen = set(ordered)
    ordered += [n for n in all_names if n not in seen]

    compute_ordered: List[str] = []
    tensor_ordered: List[str] = []
    for name in ordered:
        resource = nodes.get(name, {}).get("resource_type", "")
        if resource == "core":
            compute_ordered.append(name)
        else:
            tensor_ordered.append(name)

    return compute_ordered, tensor_ordered


def _build_dag_label_map(
    dag_data: dict,
) -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
    """Build label map (node_name -> "L0"/"T0") and edge list for drawing.

    Returns (label_map, edge_list) where edge_list contains
    (source_label, target_label) pairs.
    """
    compute_ordered, tensor_ordered = _topo_sort_all_nodes(dag_data)

    label_map: Dict[str, str] = {}
    for i, name in enumerate(compute_ordered):
        label_map[name] = f"L{i}"
    for i, name in enumerate(tensor_ordered):
        label_map[name] = f"T{i}"

    edges = dag_data.get("edges", {})
    edge_list: List[Tuple[str, str]] = []
    for edge in edges.values():
        src = edge.get("source_node")
        dst = edge.get("target_node")
        if src in label_map and dst in label_map:
            edge_list.append((label_map[src], label_map[dst]))

    return label_map, edge_list


def _draw_dag(
    ax: plt.Axes,
    dag_data: dict,
    label_map: Dict[str, str],
    edge_list: List[Tuple[str, str]],
) -> None:
    """Draw the DAG on the given axes using a layered layout.

    Tensor nodes connected to exactly one compute node are placed beside
    that compute node (same row) with a horizontal arrow instead of a
    diagonal.  Compute nodes (L*) are circles, tensor nodes (T*) are
    rectangles.
    """
    all_labels = list(label_map.values())

    node_radius = 0.45
    rect_half = 0.45
    spacing_x = 1.6
    spacing_y = 1.5
    side_offset_x = 1.8  # horizontal distance for side-placed tensors

    # ---- Build adjacency --------------------------------------------------
    predecessors: Dict[str, List[str]] = {lbl: [] for lbl in all_labels}
    successors: Dict[str, List[str]] = {lbl: [] for lbl in all_labels}
    for src_lbl, dst_lbl in edge_list:
        successors[src_lbl].append(dst_lbl)
        predecessors[dst_lbl].append(src_lbl)

    # ---- Identify side-placed tensors -------------------------------------
    # A tensor is side-placed if it connects to exactly one compute node
    # (either as input or output).
    side_placed: Dict[str, str] = {}       # tensor_lbl -> compute_lbl
    side_direction: Dict[str, str] = {}    # tensor_lbl -> "left" or "right"

    for lbl in all_labels:
        if not lbl.startswith("T"):
            continue
        # Collect all connected compute nodes
        connected_computes: Set[str] = set()
        is_input = False   # tensor feeds into compute
        is_output = False  # compute feeds into tensor
        for succ in successors[lbl]:
            if succ.startswith("L"):
                connected_computes.add(succ)
                is_input = True
        for pred in predecessors[lbl]:
            if pred.startswith("L"):
                connected_computes.add(pred)
                is_output = True
        if len(connected_computes) == 1:
            compute_lbl = next(iter(connected_computes))
            side_placed[lbl] = compute_lbl
            # Input tensors go on the left, output tensors on the right
            side_direction[lbl] = "right" if is_output else "left"

    # ---- Layered layout for non-side-placed nodes -------------------------
    main_labels = [lbl for lbl in all_labels if lbl not in side_placed]
    in_deg: Dict[str, int] = {lbl: 0 for lbl in main_labels}
    main_succ: Dict[str, List[str]] = {lbl: [] for lbl in main_labels}
    for src_lbl, dst_lbl in edge_list:
        if src_lbl in in_deg and dst_lbl in in_deg:
            main_succ[src_lbl].append(dst_lbl)
            in_deg[dst_lbl] += 1

    layer: Dict[str, int] = {}
    queue: deque = deque()
    for lbl in main_labels:
        if in_deg[lbl] == 0:
            layer[lbl] = 0
            queue.append(lbl)
    while queue:
        node = queue.popleft()
        for succ in main_succ[node]:
            layer[succ] = max(layer.get(succ, 0), layer[node] + 1)
            in_deg[succ] -= 1
            if in_deg[succ] == 0:
                queue.append(succ)
    for lbl in main_labels:
        if lbl not in layer:
            layer[lbl] = 0

    layers: Dict[int, List[str]] = {}
    for lbl, ly in layer.items():
        layers.setdefault(ly, []).append(lbl)
    for ly in layers:
        layers[ly].sort()

    # Positions for main nodes (centre of each layer)
    pos: Dict[str, Tuple[float, float]] = {}
    for ly, members in layers.items():
        n = len(members)
        for i, lbl in enumerate(members):
            x = (i - (n - 1) / 2.0) * spacing_x
            y = -ly * spacing_y
            pos[lbl] = (x, y)

    # Place side tensors: prefer vertical (above for input, below for output),
    # fall back to horizontal if the vertical slot is already occupied.
    min_clearance = max(node_radius, rect_half) * 2 + 0.2

    def _is_occupied(tx: float, ty: float) -> bool:
        for existing in pos.values():
            if abs(existing[0] - tx) < min_clearance and abs(existing[1] - ty) < min_clearance:
                return True
        return False

    for t_lbl in sorted(side_placed.keys()):
        c_lbl = side_placed[t_lbl]
        direction = side_direction[t_lbl]
        cx, cy = pos[c_lbl]

        if direction == "right":
            # Output tensor: always below (more negative y), push further
            # down if occupied
            tx, ty = cx, cy - spacing_y
            while _is_occupied(tx, ty):
                ty -= spacing_y
            pos[t_lbl] = (tx, ty)
        else:
            # Input tensor: prefer above, fallback to RIGHT of own compute.
            tx, ty = cx, cy + spacing_y
            if not _is_occupied(tx, ty):
                pos[t_lbl] = (tx, ty)
            else:
                # Place to the right of the compute node, push further
                # right if occupied.
                tx = cx + side_offset_x
                while _is_occupied(tx, cy):
                    tx += side_offset_x
                pos[t_lbl] = (tx, cy)

    # ---- Draw nodes -------------------------------------------------------
    compute_color = "#a8d8ea"
    tensor_color = "#f9c6c9"

    for lbl in all_labels:
        x, y = pos[lbl]
        is_compute = lbl.startswith("L")
        color = compute_color if is_compute else tensor_color
        if is_compute:
            patch = Circle(
                (x, y), radius=node_radius,
                facecolor=color, edgecolor="#4a4a4a", linewidth=0.8, zorder=2,
            )
        else:
            patch = Rectangle(
                (x - rect_half, y - rect_half * 0.7),
                rect_half * 2, rect_half * 1.4,
                facecolor=color, edgecolor="#4a4a4a", linewidth=0.8, zorder=2,
            )
        ax.add_patch(patch)
        ax.text(x, y, lbl, ha="center", va="center",
                fontsize=12, fontweight="bold", zorder=3)

    # ---- Draw edges -------------------------------------------------------
    def _edge_endpoints(
        s_lbl: str, d_lbl: str,
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Compute connection points between two nodes based on positions."""
        sx, sy = pos[s_lbl]
        dx, dy = pos[d_lbl]
        s_is_circle = s_lbl.startswith("L")
        d_is_circle = d_lbl.startswith("L")
        s_r = node_radius if s_is_circle else rect_half
        s_rh = node_radius if s_is_circle else rect_half * 0.7
        d_r = node_radius if d_is_circle else rect_half
        d_rh = node_radius if d_is_circle else rect_half * 0.7

        horizontal = abs(sy - dy) < min_clearance * 0.5
        if horizontal:
            # Horizontal connection
            if sx < dx:
                return (sx + s_r, sy), (dx - d_r, dy)
            else:
                return (sx - s_r, sy), (dx + d_r, dy)
        else:
            # Vertical connection (top/bottom)
            if sy < dy:
                return (sx, sy + s_rh), (dx, dy - d_rh)
            else:
                return (sx, sy - s_rh), (dx, dy + d_rh)

    for src_lbl, dst_lbl in edge_list:
        start, end = _edge_endpoints(src_lbl, dst_lbl)
        arrow = FancyArrowPatch(
            start, end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.5,
            color="#666666",
            zorder=1,
        )
        ax.add_patch(arrow)

    # ---- Limits -----------------------------------------------------------
    if pos:
        all_x = [p[0] for p in pos.values()]
        all_y = [p[1] for p in pos.values()]
        margin = 1.0
        ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
        ax.set_ylim(min(all_y) - margin, max(all_y) + margin)

    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title("DAG", fontsize=16, fontweight="bold")


def _build_router_labels(
    label_map: Dict[str, str],
    partition: Mapping[str, Any],
    all_partitions: Mapping[str, Any],
    grid_x: int,
    grid_y: int,
) -> Dict[int, str]:
    """Build router_id -> label string from LP-SM partition and DAG labels.

    Multiple nodes on the same router are joined with newlines.
    Unmapped routers get an empty string so the default label is suppressed.
    Reference tensors (is_reference=True) are resolved from their source group.
    """
    router_labels: Dict[int, List[str]] = {}

    for section_key in ("compute_nodes", "tensor_nodes"):
        section = partition.get(section_key, {})
        if not isinstance(section, Mapping):
            continue
        for node_name, info in section.items():
            if not isinstance(info, Mapping):
                continue
            lbl = label_map.get(node_name)
            if lbl is None:
                continue

            router_ids = info.get("router_ids", [])
            if not router_ids and info.get("is_reference"):
                # Resolve from source group
                source_group = f"layer_group_{info['source_group']}"
                source_partition = all_partitions.get(source_group, {})
                source_section = source_partition.get(section_key, {})
                source_info = source_section.get(node_name, {})
                router_ids = source_info.get("router_ids", [])

            for rid in router_ids:
                router_labels.setdefault(int(rid), []).append(lbl)

    result: Dict[int, str] = {}
    for rid in range(grid_x * grid_y):
        if rid in router_labels:
            result[rid] = "\n".join(sorted(set(router_labels[rid])))
        else:
            result[rid] = ""
    return result


class ConflictHeatmapPlotter(BasePlotter):
    """Generate SA-conflict heatmaps from ``sa_fail_by_port.csv``."""

    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)
        defaults = {
            "enabled": True,
            "figure_width": 8.0,
            "colormap": "YlOrRd",
            "output_prefix": "conflict_heatmap",
            "groups": [],
        }
        config_entry = self.get_plot_config("conflict_heatmap", defaults)
        self._enabled = bool(config_entry.get("enabled", False))
        self._vmax_override = config_entry.get("vmax")
        self._options = self._build_plot_options(config_entry)
        if not self._enabled:
            return
        self._hardware = self._load_hardware_config()
        self._grid_x = int(self._hardware["grid_config"]["grid_x"])
        self._grid_y = int(self._hardware["grid_config"]["grid_y"])
        mapping_entries = self._hardware.get("component_mapping", [])
        self._types_by_router: Dict[int, str] = {
            int(entry["router_id"]): str(entry.get("type", "core"))
            for entry in mapping_entries
            if isinstance(entry, Mapping) and "router_id" in entry
        }
        self._current_group: Optional[str] = None

        # Load LP-SM.json for node-to-router mapping
        self._partitions: Dict[str, Any] = {}
        lpsm_candidates = [
            self.workspace_path / "stage_4_simulation" / "LP-SM.json",
            self.workspace_path / "LP-SM.json",
        ]
        for lpsm_path in lpsm_candidates:
            if lpsm_path.exists():
                with lpsm_path.open("r", encoding="utf-8") as f:
                    lpsm = json.load(f)
                self._partitions = lpsm.get("partitions", {})
                break

        # Load stage 3 DAG data
        self._dag_data: Dict[str, dict] = {}
        stage3_dir = self.workspace_path / "stage_3_layer_grouping"
        if stage3_dir.exists():
            for group_id in self._partitions.keys():
                lg_file = stage3_dir / f"{group_id}.json"
                if lg_file.exists():
                    try:
                        with lg_file.open("r", encoding="utf-8") as f:
                            self._dag_data[group_id] = json.load(f)
                    except Exception:
                        pass

    # ------------------------------------------------------------------
    # Group discovery
    # ------------------------------------------------------------------

    def discover_groups(self) -> List[str]:
        if not self.log_path.exists():
            return []
        return sorted(
            p.name for p in self.log_path.iterdir()
            if p.is_dir() and p.name.startswith("layer_group_")
        )

    # ------------------------------------------------------------------
    # Main generation loop
    # ------------------------------------------------------------------

    def generate(self):
        if not getattr(self, "_enabled", True):
            print("Conflict heatmap plot disabled via config (plots.conflict_heatmap.enabled=false).")
            return

        groups = self.discover_groups()
        if not groups:
            print(f"No layer groups found in {self.log_path}")
            return

        if self._options.groups:
            groups = [g for g in groups if g in self._options.groups]
            if not groups:
                print("No layer groups matched conflict heatmap configuration.")
                return

        for group_id in groups:
            self._current_group = group_id
            try:
                super().generate()
            except FileNotFoundError as exc:
                print(f"  - Skipping {group_id}: {exc}")
            except Exception as exc:
                print(f"  - Failed to generate conflict heatmap for {group_id}: {exc}")

        self._current_group = None

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_data(self) -> Dict[str, object]:
        if not self._current_group:
            raise RuntimeError("No active layer group selected.")

        csv_path = self.log_path / self._current_group / "sa_fail_by_port.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"SA fail log not found: {csv_path}")

        df = pd.read_csv(csv_path, skipinitialspace=True)
        if df.empty:
            raise RuntimeError("sa_fail_by_port.csv is empty")

        link_values: Dict[Tuple[int, int], float] = {}
        for row in df.itertuples(index=False):
            router_id = int(row.router_id)
            port_id = int(row.port_id)
            total = float(row.total_sa_fail)
            neighbor = _port_to_neighbor(
                router_id, port_id, self._grid_x, self._grid_y
            )
            if neighbor is None:
                continue
            edge = (router_id, neighbor)
            link_values[edge] = link_values.get(edge, 0.0) + total

        # Build DAG labels and router labels
        dag_data = self._dag_data.get(self._current_group, {})
        partition = self._partitions.get(self._current_group, {})
        label_map: Dict[str, str] = {}
        edge_list: List[Tuple[str, str]] = []
        router_labels: Dict[int, str] = {}

        if dag_data:
            label_map, edge_list = _build_dag_label_map(dag_data)
        if label_map and partition:
            router_labels = _build_router_labels(label_map, partition, self._partitions, self._grid_x, self._grid_y)

        return {
            "link_values": link_values,
            "inject_values": {},
            "eject_values": {},
            "colorbar_label": "Conflict count",
            "group_id": self._current_group,
            "dag_data": dag_data,
            "label_map": label_map,
            "edge_list": edge_list,
            "router_labels": router_labels,
        }

    # ------------------------------------------------------------------
    # Plot & save
    # ------------------------------------------------------------------

    def plot(self, data: Mapping[str, object]):
        dag_data = data.get("dag_data", {})
        label_map = data.get("label_map", {})
        edge_list = data.get("edge_list", [])
        router_labels = data.get("router_labels", {})
        has_dag = bool(dag_data and label_map)

        vmax_override = None
        if self._vmax_override is not None:
            try:
                vmax_override = float(self._vmax_override)
            except (TypeError, ValueError):
                vmax_override = None

        tile_fontsize = max(9, int(self._options.figure_width / max(self._grid_x, 1) * 10))

        if has_dag:
            heatmap_height = self._options.figure_width * (self._grid_y / max(self._grid_x, 1))
            fig = plt.figure(figsize=(self._options.figure_width * 1.6, max(heatmap_height, 6)))
            gs = fig.add_gridspec(1, 2, width_ratios=[1, 2], wspace=-0.1)
            ax_dag = fig.add_subplot(gs[0])
            ax_heatmap = fig.add_subplot(gs[1])

            _draw_dag(ax_dag, dag_data, label_map, edge_list)

            draw_traffic_heatmap(
                data["link_values"],
                self._grid_x,
                self._grid_y,
                self._types_by_router,
                self._options,
                data["colorbar_label"],
                data["inject_values"],
                data["eject_values"],
                router_labels=router_labels,
                fig_ax=(fig, ax_heatmap),
                label_fontsize=tile_fontsize,
                highlight_bottleneck=False,
                vmax_override=vmax_override,
            )
        else:
            fig, _ = draw_traffic_heatmap(
                data["link_values"],
                self._grid_x,
                self._grid_y,
                self._types_by_router,
                self._options,
                data["colorbar_label"],
                data["inject_values"],
                data["eject_values"],
                router_labels=router_labels,
                label_fontsize=tile_fontsize,
                highlight_bottleneck=False,
                vmax_override=vmax_override,
            )

        return fig

    def save(self, fig: plt.Figure):
        if not self._current_group:
            raise RuntimeError("No active group while saving figure.")
        outfile_name = f"{self._options.output_prefix}_{lg_label(self._current_group)}.png"
        outfile = self.output_path / outfile_name
        fig.savefig(outfile, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  - Saved: {outfile}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_plot_options(self, config_data: Mapping[str, object]) -> TrafficPlotOptions:
        figure_width = float(config_data.get("figure_width", 8.0))
        colormap = str(config_data.get("colormap", "YlOrRd"))
        output_prefix = str(config_data.get("output_prefix", "conflict_heatmap"))

        groups_raw = config_data.get("groups")
        groups: Optional[Set[str]] = None
        if isinstance(groups_raw, (list, set, tuple)):
            groups = set()
            for item in groups_raw:
                if isinstance(item, int):
                    groups.add(f"layer_group_{item}")
                else:
                    groups.add(str(item))
            if not groups:
                groups = None

        return TrafficPlotOptions(
            figure_width=figure_width,
            colormap=colormap,
            output_prefix=output_prefix,
            groups=groups,
        )

    def _load_hardware_config(self) -> Mapping[str, object]:
        hardware_candidates = [
            self.workspace_path / "hardware.json",
            self.workspace_path.parent.parent / "hardware.json",
        ]
        hardware_path = next((p for p in hardware_candidates if p.exists()), None)
        if not hardware_path:
            raise FileNotFoundError(
                f"hardware.json not found. Checked: {', '.join(str(p) for p in hardware_candidates)}"
            )
        with hardware_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate SA conflict heatmaps.")
    parser.add_argument("--workspace", type=Path, required=True, help="Path to the workspace directory.")
    args = parser.parse_args()

    plotter = ConflictHeatmapPlotter(args.workspace)
    plotter.generate()
