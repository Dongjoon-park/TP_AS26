"""Layer-group mapping visualization for Stage 4 simulation logs."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib import colors as mcolors

from nettlm_dse.visualization.base_plotter import BasePlotter, lg_label


logger = logging.getLogger(__name__)

# Extra layer-mapping view: each router shows "<layer>[<partition>]" and "-> <router id>"
PARTITION_VIEW = "layer_partition"


@dataclass(frozen=True)
class MappingPlotOptions:
    figure_width: float = 8.0
    chiplet_gap: float = 0.12
    hide_weights: bool = False
    label: str = "logical"
    groups: Optional[frozenset] = None
    partition_view: bool = True


class LayerMappingPlotter(BasePlotter):
    """Render per-layer-group mappings over the NoC grid."""

    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)
        defaults = {
            "enabled": True,
            "figure_width": 8.0,
            "chiplet_gap": 0.12,
            "hide_weights": False,
            "label": "logical",
            "groups": [],
            "partition_view": True,
        }
        config_entry = self.get_plot_config("layer_mapping", defaults)
        config_entry = self.merge_legacy_config("vis_mapping_config.json", config_entry)
        self._enabled = bool(config_entry.get("enabled", False))
        normalized_label = self._normalize_label_mode(config_entry.get("label", defaults["label"]))
        raw_groups = config_entry.get("groups", [])
        groups_filter = frozenset(str(g) for g in raw_groups) if raw_groups else None
        self._options = MappingPlotOptions(
            figure_width=float(config_entry.get("figure_width", defaults["figure_width"])),
            chiplet_gap=float(config_entry.get("chiplet_gap", defaults["chiplet_gap"])),
            hide_weights=bool(config_entry.get("hide_weights", defaults["hide_weights"])),
            label=normalized_label or "",
            groups=groups_filter,
            partition_view=bool(config_entry.get("partition_view", defaults["partition_view"])),
        )
        self._label_mode = normalized_label
        self._view = normalized_label
        if not self._enabled:
            return

        # Resolve config path (prefer stage_4_simulation, fallback to workspace root)
        stage4_dir = self.workspace_path / "stage_4_simulation"
        config_path = (
            stage4_dir / "LP-SM.json" if stage4_dir.exists() else self.workspace_path / "LP-SM.json"
        )
        if not config_path.exists():
            raise FileNotFoundError(f"Stage 4 partition placement not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as handle:
            self._stage4_config = json.load(handle)

        # Resolve hardware path (prefer current workspace, fallback to parent)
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
            hardware = json.load(handle)

        grid_cfg = hardware.get("grid_config") or {}
        self._grid_x = int(grid_cfg.get("grid_x", 0))
        self._grid_y = int(grid_cfg.get("grid_y", 0))
        if self._grid_x <= 0 or self._grid_y <= 0:
            raise ValueError("hardware.json must provide positive grid_x/grid_y")

        comp_mapping = hardware.get("component_mapping", [])
        self._type_by_router: Dict[int, str] = {
            int(entry.get("router_id")): str(entry.get("type", "unknown"))
            for entry in comp_mapping
            if isinstance(entry, Mapping) and "router_id" in entry
        }

        core_routers = sorted(rid for rid, t in self._type_by_router.items() if t.lower() == "core")
        dram_routers = sorted(rid for rid, t in self._type_by_router.items() if t.lower() == "dram")
        self._core_phys_idx: Dict[int, int] = {rid: i for i, rid in enumerate(core_routers)}
        self._dram_phys_idx: Dict[int, int] = {rid: i for i, rid in enumerate(dram_routers)}

        chiplet_cfg = hardware.get("chiplet_config") or {}
        self._cut_x: Optional[Sequence[int]] = chiplet_cfg.get("cut_x")
        self._cut_y: Optional[Sequence[int]] = chiplet_cfg.get("cut_y")

        self._x_positions, self._grid_width = self._build_axis_positions(
            self._grid_x, self._cut_x, self._options.chiplet_gap
        )
        self._y_positions, self._grid_height = self._build_axis_positions(
            self._grid_y, self._cut_y, self._options.chiplet_gap
        )

        partitions = self._stage4_config.get("partitions", {})
        if not partitions:
            raise ValueError("Stage 4 partition placement does not contain any partitions")
        self._partitions: Mapping[str, Mapping[str, object]] = partitions

        self._color_by_layer = self._build_layer_color_map(partitions)
        self._tensor_colors: Dict[str, str] = self._build_tensor_color_map(partitions)
        self._current_group: Optional[str] = None

        # Load stage 3 layer_group JSONs for DAG topological ordering
        stage3_dir = self.workspace_path / "stage_3_layer_grouping"
        self._layer_group_data: Dict[str, dict] = {}
        for group_id in partitions.keys():
            lg_file = stage3_dir / f"{group_id}.json"
            if lg_file.exists():
                try:
                    with lg_file.open("r", encoding="utf-8") as f:
                        self._layer_group_data[group_id] = json.load(f)
                except Exception:
                    pass

    def discover_groups(self) -> List[str]:
        return sorted(self._partitions.keys())

    def generate(self):  # type: ignore[override]
        if not getattr(self, "_enabled", True):
            print("Layer mapping plot disabled via vis_report_config.json (plots.layer_mapping.enabled=false).")
            return

        groups = self.discover_groups()
        if not groups:
            print(f"No layer groups found in {self.workspace_path}")
            return

        if self._options.groups:
            groups = [g for g in groups if g in self._options.groups]
            if not groups:
                print("No layer groups matched layer_mapping configuration.")
                return

        # The configured view, plus layer[partition] -> router id (layer_mapping_partition_LG<i>.png)
        views = [self._label_mode]
        if self._options.partition_view:
            views.append(PARTITION_VIEW)

        for group_id in groups:
            self._current_group = group_id
            try:
                data = self.load_data()
                for view in views:
                    self._view = view
                    self.save(self.plot(data))
            except FileNotFoundError as exc:
                print(f"  - Skipping {group_id}: {exc}")
            except ValueError as exc:
                print(f"  - Failed to plot mapping for {group_id}: {exc}")
            except Exception as exc:
                print(f"  - Unexpected error for {group_id}: {exc}")
        self._current_group = None
        self._view = self._label_mode

    # BasePlotter interface -------------------------------------------------
    def load_data(self) -> Dict[str, object]:  # type: ignore[override]
        if self._current_group is None:
            raise ValueError("No active group selected for plotting")

        partition = self._partitions.get(self._current_group)
        if not partition:
            raise ValueError(f"Partition not found for group {self._current_group}")

        # (kind, name, part_idx, part_tuple, counted logical id, LP-SM logical id, router_id)
        placed: List[Tuple[str, str, int, Tuple[int, ...], int, Optional[int], int]] = []

        global_compute_idx = 0
        compute_nodes = partition.get("compute_nodes") or {}
        if isinstance(compute_nodes, Mapping):
            lg_data = self._layer_group_data.get(self._current_group, {})
            ordered_names = self._topo_sort_compute_nodes(
                lg_data, list(compute_nodes.keys())
            )
            for name in ordered_names:
                info = compute_nodes.get(name)
                if not isinstance(info, Mapping):
                    continue
                router_ids = info.get("router_ids", []) or []
                tuples = self._expand_partition_tuples(info.get("partition_dims"), len(router_ids))
                part_idx = 0
                for rid, part_tuple in zip(router_ids, tuples):
                    try:
                        router_id = int(rid)
                    except (TypeError, ValueError):
                        continue
                    lpsm_lid = self._lpsm_logical_id(info, part_idx, len(router_ids))
                    placed.append(("compute", str(name), part_idx, part_tuple, global_compute_idx, lpsm_lid, router_id))
                    part_idx += 1
                    global_compute_idx += 1

        global_tensor_idx = 0
        tensor_nodes = partition.get("tensor_nodes") or {}
        tensor_names: Set[str] = set()
        if isinstance(tensor_nodes, Mapping):
            for name, info in tensor_nodes.items():
                if not isinstance(info, Mapping):
                    continue
                if "weight" in name:
                    continue
                entries = self._resolve_tensor_assignments(
                    self._current_group,
                    str(name),
                    info,
                    set(),
                )
                if not entries:
                    continue
                tensor_names.add(str(name))
                for router_id, part_idx, part_tuple in entries:
                    lpsm_lid = self._lpsm_logical_id(info, part_idx, len(entries))
                    placed.append(("tensor", str(name), part_idx, part_tuple, global_tensor_idx, lpsm_lid, router_id))
                    global_tensor_idx += 1

        for name in tensor_names:
            self._ensure_tensor_color(name)

        # Show the logical_ids written in LP-SM.json when every placed partition has one;
        # otherwise (older or hand-edited LP-SM) number them here instead.
        use_lpsm_ids = bool(placed) and all(p[5] is not None for p in placed)
        assignment: Dict[int, List[Tuple[str, str, int, Tuple[int, ...], int]]] = defaultdict(list)
        for kind, name, part_idx, part_tuple, counted, lpsm_lid, router_id in placed:
            logical_id = lpsm_lid if use_lpsm_ids else counted
            assignment[router_id].append((kind, name, part_idx, part_tuple, logical_id))

        return {
            "group_id": self._current_group,
            "assignment": dict(assignment),
        }

    def plot(self, data: Mapping[str, object]):  # type: ignore[override]
        group_id = str(data["group_id"])
        assignment: Mapping[int, List[Tuple[str, str, int, Tuple[int, ...], int]]] = data["assignment"]
        view = self._view

        width = self._grid_width
        height = self._grid_height
        figure_width = self._options.figure_width
        if view == PARTITION_VIEW:
            figure_width = max(figure_width, 1.5 * self._grid_x)  # room for "<layer>[<i>]"
        figure_height = figure_width * (height / width if width > 0 else 1.0)
        fig, ax = plt.subplots(figsize=(figure_width, figure_height))
        rect_linewidth = self._options.figure_width * 0.2

        pad = 0.1
        tile_pts = 0.0
        if view == PARTITION_VIEW:
            ax.set_xlim(-pad, width + pad)
            ax.set_ylim(height + pad, -pad)
            ax.set_aspect("equal", adjustable="box")
            ax.apply_aspect()
            tile_pts = ax.get_position().width * figure_width * 72 / (width + 2 * pad)

        layer_names_in_plot: Set[str] = set()
        tensor_names_in_plot: Set[str] = set()

        for router_id in range(self._grid_x * self._grid_y):
            x = router_id % self._grid_x
            y = router_id // self._grid_x
            x0 = self._x_positions[x]
            y0 = self._y_positions[y]
            entries = assignment.get(router_id)
            if entries:
                segment_count = len(entries)
                segment_height = 1.0 / segment_count
                for idx, (kind, name, part_idx, part_tuple, global_logical_idx) in enumerate(entries):
                    if kind == "compute":
                        facecolor = self._color_by_layer.get(name, "#6baed6")
                        layer_names_in_plot.add(name)
                    else:
                        tensor_names_in_plot.add(name)
                        facecolor = self._tensor_colors.get(name, "#fdd0a2")

                    segment_y = y0 + idx * segment_height
                    rect = Rectangle(
                        (x0, segment_y),
                        1.0,
                        segment_height,
                        facecolor=facecolor,
                        edgecolor="#4a4a4a",
                        linewidth=rect_linewidth/2,
                    )
                    ax.add_patch(rect)

                    if view == PARTITION_VIEW:
                        self._draw_partition_label(
                            ax, x0 + 0.5, segment_y + segment_height / 2,
                            f"{name}[{part_idx}]", f"\u2192 {router_id}", segment_height, tile_pts,
                            facecolor,
                        )
                    elif view == "logical":
                        top_label, bottom_label = self._format_logical_label(kind, global_logical_idx, router_id)
                        # Adaptive font size: scale with tile width and height
                        tile_width_pts = figure_width / self._grid_x * 72  # approx points per tile
                        # Two stacked lines must fit within segment_height; allow ~12*segment_height per line
                        fontsize = max(5, min(12, int(tile_width_pts / 8), int(segment_height * 12)))
                        cx = x0 + 0.5
                        cy = segment_y + segment_height / 2
                        ax.text(
                            cx, cy, f"{top_label}\n{bottom_label}",
                            ha="center", va="center",
                            fontsize=fontsize, color="#1a1a1a",
                            linespacing=0.95,
                        )
                    else:
                        label_text = self._format_segment_label(router_id, part_idx, part_tuple)
                        fontsize = 14 if segment_height >= 0.3 else max(10, int(14 * segment_height * 2))
                        if label_text is not None:
                            ax.text(
                                x0 + 0.5,
                                segment_y + segment_height / 2,
                                label_text,
                                ha="center",
                                va="center",
                                fontsize=fontsize,
                                color="#1a1a1a",
                            )
                rect = Rectangle(
                    (x0, y0),
                    1.0,
                    1.0,
                    facecolor="none",
                    edgecolor="#4a4a4a",
                    linewidth=rect_linewidth,
                )
                ax.add_patch(rect)
            else:
                facecolor = self._select_default_facecolor(router_id)
                rect = Rectangle(
                    (x0, y0),
                    1.0,
                    1.0,
                    facecolor=facecolor,
                    edgecolor="#4a4a4a",
                    linewidth=rect_linewidth,
                )
                ax.add_patch(rect)
                if view == PARTITION_VIEW:
                    ax.text(
                        x0 + 0.5, y0 + 0.5, str(router_id),
                        ha="center", va="center",
                        fontsize=min(10.0, 0.25 * tile_pts),
                        color="#777777",
                    )
                elif view == "logical":
                    phys_label = self._get_physical_label(router_id)
                    if phys_label:
                        tile_width_pts = figure_width / self._grid_x * 72
                        empty_fontsize = max(5, min(12, int(tile_width_pts / 8)))
                        ax.text(
                            x0 + 0.5, y0 + 0.5, phys_label,
                            ha="center", va="center",
                            fontsize=empty_fontsize,
                            color="#777777",
                        )

        ax.set_xlim(-pad, width + pad)
        ax.set_ylim(height + pad, -pad)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        title = f"Layer mapping: {lg_label(group_id)}"
        if view == PARTITION_VIEW:
            title += "  (layer[partition] \u2192 router id)"
        ax.set_title(title)

        legend_offset = 1.02
        layer_legend = None
        if layer_names_in_plot:
            layer_list = [
                Patch(facecolor=self._color_by_layer.get(name, "#6baed6"), edgecolor="#4a4a4a", label=name)
                for name in sorted(layer_names_in_plot)
            ]
            layer_legend = ax.legend(
                layer_list,
                [h.get_label() for h in layer_list],
                loc="upper left",
                bbox_to_anchor=(legend_offset, 1.0),
                borderaxespad=0.0,
                title="Layers",
                fontsize=8,
            )


        if tensor_names_in_plot:
            tensor_list = [
                Patch(facecolor=self._tensor_colors.get(name, "#fdd0a2"), edgecolor="#4a4a4a", label=name)
                for name in sorted(tensor_names_in_plot)
            ]
            ax.legend(
                tensor_list,
                [h.get_label() for h in tensor_list],
                loc="upper left",
                bbox_to_anchor=(legend_offset, 0.6),
                borderaxespad=0.0,
                title="I/O tensors",
                fontsize=8,
            )
            if layer_legend is not None:
                ax.add_artist(layer_legend)

        return fig

    def save(self, fig: plt.Figure):  # type: ignore[override]
        if not self._current_group:
            raise ValueError("No active group while saving figure")

        lg = lg_label(self._current_group)
        if self._view == PARTITION_VIEW:
            outfile_name = f"layer_mapping_partition_{lg}.png"
        else:
            outfile_name = f"layer_mapping_{lg}.png"
        outfile = self.output_path / outfile_name
        fig.savefig(outfile, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  - Saved mapping figure: {outfile}")

    # Helpers -----------------------------------------------------------------
    @staticmethod
    def _lpsm_logical_id(info: Mapping[str, object], part_idx: int, count: int) -> Optional[int]:
        """logical_ids[part_idx] from LP-SM.json, or None if it has no valid entry for every partition."""
        lids = info.get("logical_ids")
        if not isinstance(lids, list) or len(lids) != count or not all(isinstance(v, int) for v in lids):
            return None
        return lids[part_idx]

    @staticmethod
    def _draw_partition_label(ax, cx: float, cy: float, head: str, tail: str,
                              segment_height: float, tile_pts: float, facecolor: str) -> None:
        """Draw "<head>\\n<tail>" (or on one line, if that fits a larger font) inside one tile segment."""
        best_text, best_size = "", 0.0
        for text in (f"{head}\n{tail}", f"{head} {tail}"):
            lines = text.split("\n")
            longest = max(len(line) for line in lines)
            size = min(
                10.0,
                0.9 * tile_pts / (0.62 * longest),                       # width: ~0.62 em per glyph
                0.85 * segment_height * tile_pts / (1.2 * len(lines)),   # height: 1.2 em per line
            )
            if size > best_size:
                best_text, best_size = text, size
        r, g, b = mcolors.to_rgb(facecolor)
        text_color = "#ffffff" if 0.299 * r + 0.587 * g + 0.114 * b < 0.45 else "#1a1a1a"
        ax.text(cx, cy, best_text, ha="center", va="center",
                fontsize=max(best_size, 3.0), color=text_color, linespacing=1.0)

    def _build_axis_positions(
        self,
        length: int,
        cuts: Optional[Sequence[int]],
        gap: float,
    ) -> Tuple[List[float], float]:
        boundaries: Set[int] = set()
        if cuts:
            total = 0
            for width in cuts[:-1]:
                if not isinstance(width, int) or width <= 0:
                    continue
                total += width
                boundaries.add(total)

        starts: List[float] = []
        cursor = 0.0
        for idx in range(length):
            starts.append(cursor)
            cursor += 1.0
            if boundaries and (idx + 1) in boundaries:
                cursor += gap
        return starts, cursor

    def _build_layer_color_map(
        self,
        partitions: Mapping[str, Mapping[str, object]],
    ) -> Dict[str, str]:
        layer_names: List[str] = []
        for part in partitions.values():
            compute_nodes = part.get("compute_nodes") or {}
            if isinstance(compute_nodes, Mapping):
                layer_names.extend(str(name) for name in compute_nodes.keys())

        unique_names = sorted(set(layer_names))
        cmap = matplotlib.cm.get_cmap("tab20")
        return self._assign_palette(unique_names, cmap)

    def _build_tensor_color_map(
        self,
        partitions: Mapping[str, Mapping[str, object]],
    ) -> Dict[str, str]:
        tensor_names: Set[str] = set()
        for part in partitions.values():
            tensor_nodes = part.get("tensor_nodes") or {}
            if not isinstance(tensor_nodes, Mapping):
                continue
            for raw_name, info in tensor_nodes.items():
                if not isinstance(info, Mapping):
                    continue
                name = str(raw_name)
                if "weight" in name:
                    continue
                if self._options.hide_weights and bool(info.get("is_weight")):
                    continue
                tensor_names.add(name)
                if bool(info.get("is_reference")):
                    source_tensor = str(info.get("source_tensor", name))
                    tensor_names.add(source_tensor)

        palette = matplotlib.cm.get_cmap("tab20b")
        return self._assign_palette(sorted(tensor_names), palette, pastel=True)

    def _name_to_stable_color(self, name: str, pastel: bool = False) -> str:
        """Pick a stable color from Set2 (compute) or Pastel2 (tensor) by name hash.

        Same name always produces the same color regardless of context.
        Different names may share a color only if >8 unique names exist per category.
        """
        digest = int(hashlib.md5(name.encode()).hexdigest(), 16)
        cmap_name = "tab20b" if pastel else "tab20"
        cmap = matplotlib.cm.get_cmap(cmap_name)
        idx = digest % cmap.N
        rgba = cmap(idx)
        return mcolors.to_hex(rgba)

    def _assign_palette(
        self,
        names: Sequence[str],
        palette: matplotlib.colors.Colormap,
        pastel: bool = False,
    ) -> Dict[str, str]:
        return {name: self._name_to_stable_color(name, pastel) for name in names}

    def _allocate_tensor_color(self, name: str) -> str:
        return self._name_to_stable_color(name, pastel=True)

    def _ensure_tensor_color(self, name: str) -> None:
        if name not in self._tensor_colors:
            self._tensor_colors[name] = self._allocate_tensor_color(name)

    def _select_default_facecolor(self, router_id: int) -> str:
        comp_type = self._type_by_router.get(router_id, "").lower()
        if comp_type == "dram":
            return "#d9d9d9"
        if comp_type == "core":
            return "#f0f0f0"
        return "#ffffff"

    def _resolve_tensor_assignments(
        self,
        group_key: str,
        tensor_name: str,
        tensor_info: Mapping[str, object],
        visited: Set[Tuple[str, str]],
    ) -> List[Tuple[int, int, Tuple[int, ...]]]:
        key = (group_key, tensor_name)
        if key in visited:
            logger.warning("Detected circular tensor reference for %s in %s", tensor_name, group_key)
            return []
        visited = visited | {key}

        if self._options.hide_weights and bool(tensor_info.get("is_weight")):
            return []

        if bool(tensor_info.get("is_reference")):
            source_group_raw = tensor_info.get("source_group")
            if source_group_raw is None:
                logger.warning(
                    "Tensor %s in %s marked as reference without source_group",
                    tensor_name,
                    group_key,
                )
                return []
            if isinstance(source_group_raw, int):
                source_group = f"layer_group_{source_group_raw}"
            else:
                candidate = str(source_group_raw)
                source_group = candidate if candidate.startswith("layer_group_") else f"layer_group_{candidate}"

            source_tensor = str(tensor_info.get("source_tensor", tensor_name))
            partition = self._partitions.get(source_group)
            if not partition:
                logger.warning(
                    "Referenced group %s not found for tensor %s in %s",
                    source_group,
                    tensor_name,
                    group_key,
                )
                return []
            source_nodes = partition.get("tensor_nodes", {}) or {}
            referenced_info = source_nodes.get(source_tensor)
            if not isinstance(referenced_info, Mapping):
                logger.warning(
                    "Tensor %s in %s references %s in %s, but entry is missing",
                    tensor_name,
                    group_key,
                    source_tensor,
                    source_group,
                )
                return []
            return self._resolve_tensor_assignments(
                source_group,
                source_tensor,
                referenced_info,
                visited,
            )

        router_ids = tensor_info.get("router_ids", []) or []
        tuples = self._expand_partition_tuples(tensor_info.get("partition_dims"), len(router_ids))
        results: List[Tuple[int, int, Tuple[int, ...]]] = []
        part_idx = 0
        for rid, part_tuple in zip(router_ids, tuples):
            try:
                router_id = int(rid)
            except (TypeError, ValueError):
                continue
            results.append((router_id, part_idx, part_tuple))
            part_idx = part_idx + 1
        return results

    def _expand_partition_tuples(
        self,
        raw_dims: Optional[Sequence[object]],
        count: int,
    ) -> List[Tuple[int, ...]]:
        dims: List[int] = []
        if raw_dims:
            for value in raw_dims:
                try:
                    dim = int(value)
                except (TypeError, ValueError):
                    continue
                if dim > 0:
                    dims.append(dim)

        if not dims:
            dims = [count if count > 0 else 1]

        product = 1
        for dim in dims:
            product *= dim

        if count > 0 and product != count:
            logger.warning(
                "Partition dims %s product (%d) does not match number of physical ids (%d); using sequential mapping.",
                dims,
                product,
                count,
            )
            dims = [count]
            product = count

        tuples: List[Tuple[int, ...]] = []
        if count == 0:
            return tuples

        for index in range(count):
            remainder = index
            coords: List[int] = []
            for size in reversed(dims):
                coords.append(remainder % size)
                remainder //= size
            coords.reverse()
            tuples.append(tuple(coords))
        return tuples

    @staticmethod
    def _topo_sort_compute_nodes(lg_data: dict, compute_names: List[str]) -> List[str]:
        """Return compute node names in DAG topological order (Kahn's algorithm).

        Falls back to original order for nodes not found in the graph.
        """
        compute_set = set(compute_names)
        nodes = lg_data.get("nodes", {})
        edges = lg_data.get("edges", {})

        in_degree: Dict[str, int] = {name: 0 for name in compute_set}
        successors: Dict[str, List[str]] = {name: [] for name in compute_set}

        for edge in edges.values():
            src = edge.get("source_node")
            dst = edge.get("target_node")
            if src in compute_set and dst in compute_set:
                successors[src].append(dst)
                in_degree[dst] += 1

        queue: deque = deque(sorted(n for n in compute_set if in_degree[n] == 0))
        result: List[str] = []
        while queue:
            node = queue.popleft()
            result.append(node)
            for succ in sorted(successors[node]):
                in_degree[succ] -= 1
                if in_degree[succ] == 0:
                    queue.append(succ)

        # Include any nodes missing from the graph (e.g. lg_data not found)
        seen = set(result)
        result += [n for n in compute_names if n not in seen]
        return result

    @staticmethod
    def _normalize_label_mode(value: Any) -> str:
        """Return normalized label mode (empty string hides labels)."""
        if value is None:
            return ""
        mode = str(value).strip().lower()
        if not mode:
            return ""
        return mode

    def _get_physical_label(self, router_id: int) -> Optional[str]:
        """Return physical label in mathtext format ($C_{p_x}$ or $T_{p_x}$)."""
        comp_type = self._type_by_router.get(router_id, "").lower()
        if comp_type == "core":
            idx = self._core_phys_idx.get(router_id)
            return f"$C_{{P}}{idx}$" if idx is not None else None
        if comp_type == "dram":
            idx = self._dram_phys_idx.get(router_id)
            return f"$T_{{P}}{idx}$" if idx is not None else None
        return None

    def _format_logical_label(self, kind: str, global_logical_idx: int, router_id: int) -> Tuple[str, str]:
        """Return (top_line, bottom_line) labels in mathtext format.

        top_line: logical id (e.g. $C_{L}0$)
        bottom_line: arrow + physical id (e.g. $\\to C_{P}0$)
        """
        phys_raw = self._get_physical_label(router_id) or f"$r_{{{router_id}}}$"
        phys_inner = phys_raw[1:-1] if phys_raw.startswith("$") and phys_raw.endswith("$") else phys_raw
        prefix = "C" if kind == "compute" else "T"
        top = f"${prefix}_{{L}}{global_logical_idx}$"
        bottom = f"$\\to {phys_inner}$"
        return (top, bottom)

    def _format_segment_label(self, router_id: int, part_idx: int, part_tuple: Tuple[int, ...]) -> Optional[str]:
        """Derive cell label text based on label mode."""
        if self._label_mode == "position":
            return str(router_id)
        elif self._label_mode == "partition":
            return str(part_tuple)
        return None
