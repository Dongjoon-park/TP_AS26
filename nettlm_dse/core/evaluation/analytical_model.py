"""
Pure Python Analytical Model - Matches C++ analytical_model.h behavior.

This module provides a fast analytical estimation of simulation metrics
(execution time, energy, area, cost) without requiring the C++ TLM simulator.
It faithfully reproduces the routing, energy, area, and cost models from
the C++ analytical_model.h and tlm_sim.cpp.

Used when --sim-mode analytical is specified, bypassing the C++ binary entirely.
"""

import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from collections import deque
import orjson

logger = logging.getLogger(__name__)


def _parse_time_to_ns(time_str: str) -> float:
    """Parse time string (e.g., '5ns', '2.5ns') to nanoseconds."""
    s = time_str.strip().lower()
    if s.endswith("ns"):
        return float(s[:-2])
    elif s.endswith("ps"):
        return float(s[:-2]) / 1000.0
    elif s.endswith("us"):
        return float(s[:-2]) * 1000.0
    elif s.endswith("ms"):
        return float(s[:-2]) * 1_000_000.0
    return float(s)


# A link is represented as ((src_x, src_y, src_z), (dst_x, dst_y, dst_z))
# z=0: core/DRAM level, z=1: router level
Link = Tuple[Tuple[int, int, int], Tuple[int, int, int]]


class AnalyticalModel:
    """
    Pure Python analytical model matching C++ analytical_model.h + tlm_sim.cpp.

    Computes execution time, energy, area, and cost analytically from
    traffic patterns and hardware configuration, without SystemC simulation.
    """

    # SRAM capacity limit per core (bytes), matching C++ SRAM_LIMIT
    SRAM_LIMIT = 4_000_000

    def __init__(self, hardware_config: dict):
        """
        Initialize analytical model with hardware configuration.

        Args:
            hardware_config: Parsed hardware.json dict
        """
        grid = hardware_config.get("grid_config", {})
        self.grid_x: int = grid.get("grid_x", 8)
        self.grid_y: int = grid.get("grid_y", 6)

        chiplet = hardware_config.get("chiplet_config", {})
        self.cut_x: List[int] = chiplet.get("cut_x", [self.grid_x])
        self.cut_y: List[int] = chiplet.get("cut_y", [self.grid_y])

        core_cfg = hardware_config.get("core_config", {})
        self.num_mac_units_per_core: int = core_cfg.get("num_mac_units_per_core", 1024)

        timing = hardware_config.get("timing_config", {})
        self.noc_clk_ns: float = _parse_time_to_ns(timing.get("noc_clk_period", "5ns"))
        self.nop_clk_ns: float = _parse_time_to_ns(timing.get("nop_clk_period", "5ns"))
        self.core_clk_ns: float = _parse_time_to_ns(timing.get("core_clk_period", "2.5ns"))
        self.dram_clk_ns: float = _parse_time_to_ns(timing.get("dram_clk_period", "2.5ns"))

        # Network packet sizing (matches C++ runtime override in hardware.json `network_config`).
        # Default fallback: num_body_flit = MAX_NUM_BODY_FLIT (16) → packet = 17 flits = 544 bytes.
        # FLIT_WIDTH_BYTE is fixed at 32 in the simulator (router_common.h).
        net_cfg = hardware_config.get("network_config", {})
        self.flit_width_byte: int = 32
        nbf = int(net_cfg.get("num_body_flit", 0) or 0)
        self.num_body_flit: int = nbf if nbf > 0 else 16
        self.packet_flits: int = self.num_body_flit + 1            # 1 HEAD + body
        self.packet_bytes: int = self.num_body_flit * self.flit_width_byte

        # Build DRAM router set from component_mapping
        self.dram_routers: Set[int] = set()
        for entry in hardware_config.get("component_mapping", []):
            if entry.get("type") == "dram":
                self.dram_routers.add(entry["router_id"])

        # ---- Energy cost parameters (from C++ testbench::initialize) ----
        # IO_type = "USR", package_type = "SI"
        turnover_factor = 0.3 / 0.5

        self.e_sram_rd: float = 0.065678125 * 8 * turnover_factor  # pJ per access
        self.e_sram_wr: float = 0.064137500 * 8 * turnover_factor
        self.e_dram_rd: float = 10.5 * 8  # GDDR6X
        self.e_dram_wr: float = 10.5 * 8
        self.e_noc_hop: float = 0.4 * 8
        self.e_nop_hop: float = 2.4 * 8  # USR type
        self.e_mac_unit: float = 0.0873  # IEEE FP16

        # ---- Area cost parameters ----
        self.area_sram: float = 0.0964 * 8  # um^2 per byte
        self.area_mac: float = 57.9  # um^2 per MAC unit
        self.area_noc: float = 16781.312  # um^2 per (GB/s)
        self.area_dram: float = 5940.0 * 1100.0 / (14 // 8 * 32)  # GDDR6X
        self.area_nop: float = 960.816 * 1339.008 / 56  # USR

        # ---- Monetary cost parameters ----
        self.mon_dram: float = 3.5 / (14 // 8 * 32)

        # Pre-compute NoP link set
        self.nop_links: Set[Link] = self._find_nop_links()

    # ------------------------------------------------------------------
    # Grid helpers (matching C++ rID2pos / pos2rID)
    # ------------------------------------------------------------------

    def _rid_to_pos(self, rid: int) -> Tuple[int, int]:
        """Convert router ID to (x, y) grid position."""
        return (rid % self.grid_x, rid // self.grid_x)

    def _pos_to_rid(self, x: int, y: int) -> int:
        """Convert (x, y) grid position to router ID."""
        return y * self.grid_x + x

    def _is_dram_pos(self, x: int, y: int) -> bool:
        """Check if position (x, y) is a DRAM router (matching C++ x==0 || x==grid_x-1)."""
        return x == 0 or x == self.grid_x - 1

    # ------------------------------------------------------------------
    # NoP link detection (matching C++ find_nop_link)
    # ------------------------------------------------------------------

    def _find_nop_links(self) -> Set[Link]:
        """
        Find NoP (Network-on-Package / chiplet boundary) links.
        Matches C++ find_nop_link() in analytical_model.h.
        """
        nop_links: Set[Link] = set()

        # Y-direction cuts (horizontal boundaries between chiplet rows)
        y_cut_index = -1
        for y_ofs in self.cut_y:
            y_cut_index += y_ofs
            if y_cut_index < self.grid_y - 1:
                for x in range(self.grid_x):
                    nop_links.add(((x, y_cut_index, 1), (x, y_cut_index + 1, 1)))
                    nop_links.add(((x, y_cut_index + 1, 1), (x, y_cut_index, 1)))

        # X-direction cuts (vertical boundaries between chiplet columns)
        x_cut_index = -1
        for x_ofs in self.cut_x:
            x_cut_index += x_ofs
            if x_cut_index < self.grid_x - 1:
                for y in range(self.grid_y):
                    nop_links.add(((x_cut_index, y, 1), (x_cut_index + 1, y, 1)))
                    nop_links.add(((x_cut_index + 1, y, 1), (x_cut_index, y, 1)))

        return nop_links

    # ------------------------------------------------------------------
    # Traffic analysis (matching C++ calc_traffic)
    # ------------------------------------------------------------------

    def _calc_traffic(self, traffic: List[dict]) -> dict:
        """
        Analyse traffic to compute link usage, hop counts, and buffer accesses.
        Matches C++ calc_traffic() in analytical_model.h exactly.

        Routing: X-first (horizontal from src), then Y per destination.

        Returns dict with: link_usage, nop_hop_cnt, noc_hop_cnt,
                           lbuf_access, dram_access
        """
        link_usage: Dict[Link, int] = defaultdict(int)
        nop_hop_cnt: int = 0
        noc_hop_cnt: int = 0
        lbuf_access: Dict[int, Dict[str, int]] = defaultdict(lambda: {"read": 0, "write": 0})
        dram_access: Dict[int, Dict[str, int]] = defaultdict(lambda: {"read": 0, "write": 0})

        for trf in traffic:
            src_x, src_y = self._rid_to_pos(trf["src"])

            dst_positions: List[Tuple[int, int]] = []
            left_end = self.grid_x - 1
            right_end = 0

            for dst in trf["dst_list"]:
                dx, dy = self._rid_to_pos(dst)
                dst_positions.append((dx, dy))
                if dx < left_end:
                    left_end = dx
                if dx > right_end:
                    right_end = dx

            # Flit count matching TLM simulator packetization (component.h:763-794).
            # Per packet: 1 HEAD + ceil(bytes_in_packet / FLIT_WIDTH_BYTE) data flits.
            # bytes_per_packet = num_body_flit * FLIT_WIDTH_BYTE  (runtime, hardware.json).
            _b = trf["bytes"]
            if _b <= 0:
                amount = 0
            else:
                _pb = self.packet_bytes        # bytes per packet (runtime)
                _fw = self.flit_width_byte
                _num_packets = (_b + _pb - 1) // _pb     # ceil(bytes / packet_bytes)
                _data_flits  = (_b + _fw - 1) // _fw     # ceil(bytes / flit_width)
                amount = _num_packets + _data_flits

            used_links: Set[Link] = set()

            # Horizontal routing from source to left end
            if left_end < src_x:
                for x in range(src_x, left_end, -1):
                    used_links.add(((x, src_y, 1), (x - 1, src_y, 1)))

            # Horizontal routing from source to right end
            if right_end > src_x:
                for x in range(src_x, right_end):
                    used_links.add(((x, src_y, 1), (x + 1, src_y, 1)))

            # Vertical routing to each destination
            for dx, dy in dst_positions:
                if src_y < dy:
                    for y in range(src_y, dy):
                        used_links.add(((dx, y, 1), (dx, y + 1, 1)))
                elif src_y > dy:
                    for y in range(src_y, dy, -1):
                        used_links.add(((dx, y, 1), (dx, y - 1, 1)))

                # Router -> core/DRAM link at destination
                used_links.add(((dx, dy, 1), (dx, dy, 0)))

                # Buffer access at destination
                dst_rid = self._pos_to_rid(dx, dy)
                data_amount = (amount // self.packet_flits) * self.num_body_flit
                if self._is_dram_pos(dx, dy):
                    dram_access[dst_rid]["write"] += data_amount
                else:
                    lbuf_access[dst_rid]["write"] += data_amount

            # Core/DRAM -> router link at source
            used_links.add(((src_x, src_y, 0), (src_x, src_y, 1)))

            # Buffer access at source
            data_amount = (amount // self.packet_flits) * self.num_body_flit
            if self._is_dram_pos(src_x, src_y):
                dram_access[trf["src"]]["read"] += data_amount
            else:
                lbuf_access[trf["src"]]["read"] += data_amount

            # Accumulate link usage and classify hops
            for link in used_links:
                link_usage[link] += amount
                if link in self.nop_links:
                    nop_hop_cnt += amount
                else:
                    noc_hop_cnt += amount

        return {
            "link_usage": dict(link_usage),
            "nop_hop_cnt": nop_hop_cnt,
            "noc_hop_cnt": noc_hop_cnt,
            "lbuf_access": dict(lbuf_access),
            "dram_access": dict(dram_access),
        }
    

    # def _calc_traffic2(self, traffic: List[dict]) -> dict:
    #     """
    #     Analyse traffic to compute link usage, hop counts, and buffer accesses.
    #     Matches C++ calc_traffic() in analytical_model.h exactly.

    #     Routing: X-first (horizontal from src), then Y per destination.

    #     Returns dict with: link_usage, nop_hop_cnt, noc_hop_cnt,
    #                        lbuf_access, dram_access
    #     """
    #     link_usage: Dict[Link, int] = defaultdict(int)
    #     nop_hop_cnt: int = 0
    #     noc_hop_cnt: int = 0
    #     lbuf_access: Dict[int, Dict[str, int]] = defaultdict(lambda: {"read": 0, "write": 0})
    #     dram_access: Dict[int, Dict[str, int]] = defaultdict(lambda: {"read": 0, "write": 0})

    #     link_usage_ucast: Dict[Link, int] = defaultdict(int)
    #     link_usage_mcast: Dict[Link, int] = defaultdict(int)
    #     link_involve_flows: Dict[Link, Set[int]] = defaultdict(set)  # link -> set of flow indices
    #     flow_link_list: Dict[int, Set[Link]] = defaultdict(set)  # flow index -> set of involved links
    #     flow_load: Dict[int, int] = defaultdict(int)  # flow_id -> total load (amount)
    #     for trf in traffic:
    #         src_x, src_y = self._rid_to_pos(trf["src"])

    #         dst_positions: List[Tuple[int, int]] = []
    #         left_end = self.grid_x - 1
    #         right_end = 0

    #         for dst in trf["dst_list"]:
    #             dx, dy = self._rid_to_pos(dst)
    #             dst_positions.append((dx, dy))
    #             if dx < left_end:
    #                 left_end = dx
    #             if dx > right_end:
    #                 right_end = dx

    #         # Flit calculation (C++ integer arithmetic)
    #         amount: int = (trf["bytes"] // 32) * 17 // 16

    #         used_links: Set[Link] = set()

    #         # Horizontal routing from source to left end
    #         if left_end < src_x:
    #             for x in range(src_x, left_end, -1):
    #                 used_links.add(((x, src_y, 1), (x - 1, src_y, 1)))

    #         # Horizontal routing from source to right end
    #         if right_end > src_x:
    #             for x in range(src_x, right_end):
    #                 used_links.add(((x, src_y, 1), (x + 1, src_y, 1)))

    #         # Vertical routing to each destination
    #         for dx, dy in dst_positions:
    #             if src_y < dy:
    #                 for y in range(src_y, dy):
    #                     used_links.add(((dx, y, 1), (dx, y + 1, 1)))
    #             elif src_y > dy:
    #                 for y in range(src_y, dy, -1):
    #                     used_links.add(((dx, y, 1), (dx, y - 1, 1)))

    #             # Router -> core/DRAM link at destination
    #             used_links.add(((dx, dy, 1), (dx, dy, 0)))

    #             # Buffer access at destination
    #             dst_rid = self._pos_to_rid(dx, dy)
    #             data_amount = (amount // 33) * 32
    #             if self._is_dram_pos(dx, dy):
    #                 dram_access[dst_rid]["write"] += data_amount
    #             else:
    #                 lbuf_access[dst_rid]["write"] += data_amount

    #         # Core/DRAM -> router link at source
    #         used_links.add(((src_x, src_y, 0), (src_x, src_y, 1)))

    #         # Buffer access at source
    #         data_amount = (amount // 33) * 32
    #         if self._is_dram_pos(src_x, src_y):
    #             dram_access[trf["src"]]["read"] += data_amount
    #         else:
    #             lbuf_access[trf["src"]]["read"] += data_amount

    #         # Accumulate link usage and classify hops
    #         for link in used_links:
    #             flow_link_list[trf["flow_id"]].add(link)
    #             if len(trf["dst_list"]) == 1:
    #                 link_usage_ucast[link] += amount
    #                 link_involve_flows[link].add(trf["flow_id"])
    #             else:
    #                 link_usage_mcast[link] += amount
    #             if link in self.nop_links:
    #                 nop_hop_cnt += amount
    #             else:
    #                 noc_hop_cnt += amount

        
        
    #     for trf in traffic:
    #         if len(trf["dst_list"]) == 1:
    #             max_link = max((l for l in flow_link_list[trf["flow_id"]]), key=link_usage_ucast.get)
    #             if max_link is not None:
    #                 max_link_load = link_usage_ucast[max_link]
    #                 flow_load[trf["flow_id"]] = max_link_load

        
    #     for trf in traffic:
    #         if len(trf["dst_list"]) > 1:
    #             target_flow = trf["flow_id"]

    #             # 방문 기록을 남겨 무한 루프(순환 참조)를 방지합니다.
    #             visited_flows = {target_flow}
    #             visited_links = set()

    #             # 탐색을 위한 큐 초기화
    #             queue = deque([target_flow])

    #             while queue:
    #                 current_flow = queue.popleft()
                    
    #                 # 1. 현재 flow가 지나가는 링크들을 확인
    #                 for link in flow_link_list.get(current_flow, set()):
    #                     # 아직 확인하지 않은 링크라면 탐색
    #                     if link not in visited_links:
    #                         visited_links.add(link)
                            
    #                         # 2. 이 링크를 공유하는 다른 flow들을 확인
    #                         for next_flow in link_involve_flows.get(link, set()):
    #                             # 아직 발견하지 못한 새로운 flow라면 큐에 추가
    #                             if next_flow not in visited_flows:
    #                                 visited_flows.add(next_flow)
    #                                 queue.append(next_flow)

    #             # 본인(target_flow)은 결과에서 제외
    #             visited_flows.discard(target_flow)

    #             # 직/간접적으로 연결된 모든 flow 중 최대 load 추출
    #             max_indirect_load = max((flow_load[f] for f in visited_flows), default=0)
    #             print(f"Flow{target_flow}")
    #             print(f"간접 연결된 모든 Flow 수: {len(visited_flows)}")
    #             print(f"그 중 최대 부하(Load): {max_indirect_load}")

    #             amount: int = (trf["bytes"] // 32) * 17 // 16

    #             if max_indirect_load is not None:
    #                 flow_load[trf["flow_id"]] = amount + max_indirect_load + max_link = max((l for l in flow_link_list[trf["flow_id"]]), key=link_usage_mcast.get)

    #     for flow_id, load in flow_load.items():        
    #         logger.info(f"Flow {flow_id} load: {load} flits")

    #     return {
    #         "link_usage": dict(link_usage),
    #         "nop_hop_cnt": nop_hop_cnt,
    #         "noc_hop_cnt": noc_hop_cnt,
    #         "lbuf_access": dict(lbuf_access),
    #         "dram_access": dict(dram_access),
    #         "flow_load": dict(flow_load),
    #     }

    # ------------------------------------------------------------------
    # Traffic result arithmetic (for incremental / delta evaluation)
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_traffic_result() -> dict:
        """Return a zero-valued traffic result dict."""
        return {
            "link_usage": {},
            "nop_hop_cnt": 0,
            "noc_hop_cnt": 0,
            "lbuf_access": {},
            "dram_access": {},
        }

    @staticmethod
    def _add_traffic_results(base: dict, delta: dict) -> dict:
        """Return base + delta (element-wise addition of traffic results)."""
        link_usage = dict(base["link_usage"])
        for link, usage in delta["link_usage"].items():
            link_usage[link] = link_usage.get(link, 0) + usage

        nop_hop_cnt = base["nop_hop_cnt"] + delta["nop_hop_cnt"]
        noc_hop_cnt = base["noc_hop_cnt"] + delta["noc_hop_cnt"]

        lbuf_access = {}
        for rid, acc in base["lbuf_access"].items():
            lbuf_access[rid] = {"read": acc["read"], "write": acc["write"]}
        for rid, acc in delta["lbuf_access"].items():
            if rid in lbuf_access:
                lbuf_access[rid]["read"] += acc["read"]
                lbuf_access[rid]["write"] += acc["write"]
            else:
                lbuf_access[rid] = {"read": acc["read"], "write": acc["write"]}

        dram_access = {}
        for rid, acc in base["dram_access"].items():
            dram_access[rid] = {"read": acc["read"], "write": acc["write"]}
        for rid, acc in delta["dram_access"].items():
            if rid in dram_access:
                dram_access[rid]["read"] += acc["read"]
                dram_access[rid]["write"] += acc["write"]
            else:
                dram_access[rid] = {"read": acc["read"], "write": acc["write"]}

        return {
            "link_usage": link_usage,
            "nop_hop_cnt": nop_hop_cnt,
            "noc_hop_cnt": noc_hop_cnt,
            "lbuf_access": lbuf_access,
            "dram_access": dram_access,
        }

    @staticmethod
    def _sub_traffic_results(base: dict, delta: dict) -> dict:
        """Return base - delta (element-wise subtraction of traffic results)."""
        link_usage = dict(base["link_usage"])
        for link, usage in delta["link_usage"].items():
            new_val = link_usage.get(link, 0) - usage
            if new_val != 0:
                link_usage[link] = new_val
            else:
                link_usage.pop(link, None)

        nop_hop_cnt = base["nop_hop_cnt"] - delta["nop_hop_cnt"]
        noc_hop_cnt = base["noc_hop_cnt"] - delta["noc_hop_cnt"]

        lbuf_access = {}
        for rid, acc in base["lbuf_access"].items():
            lbuf_access[rid] = {"read": acc["read"], "write": acc["write"]}
        for rid, acc in delta["lbuf_access"].items():
            if rid in lbuf_access:
                lbuf_access[rid]["read"] -= acc["read"]
                lbuf_access[rid]["write"] -= acc["write"]

        dram_access = {}
        for rid, acc in base["dram_access"].items():
            dram_access[rid] = {"read": acc["read"], "write": acc["write"]}
        for rid, acc in delta["dram_access"].items():
            if rid in dram_access:
                dram_access[rid]["read"] -= acc["read"]
                dram_access[rid]["write"] -= acc["write"]

        return {
            "link_usage": link_usage,
            "nop_hop_cnt": nop_hop_cnt,
            "noc_hop_cnt": noc_hop_cnt,
            "lbuf_access": lbuf_access,
            "dram_access": dram_access,
        }

    # ------------------------------------------------------------------
    # Latency calculation (matching C++ analytical bottleneck model)
    # ------------------------------------------------------------------

    def _calc_latency(
        self,
        link_usage: Dict[Link, int],
        compute_operations: List[dict],
    ) -> float:
        """
        Calculate bottleneck latency = max(all link latencies, all compute latencies).
        Matches C++ tlm_sim.cpp analytical mode (lines 1834-1877).

        Core local-in/out (inject/eject) bandwidth is modeled via z=0 level links:
          - inject: ((x, y, 0), (x, y, 1)) — core → router, bounded by 32B/noc_clk
          - eject:  ((x, y, 1), (x, y, 0)) — router → core, bounded by 32B/noc_clk
        Each core's inject and eject link usages accumulate across all traffic flows,
        so the per-core BW constraint is captured in the global link max.

        DRAM single-port per chip: for each DRAM router, inject (read) and eject
        (write) link usages are summed — reads and writes share one physical bus
        per DRAM chip. The bottleneck is max across all independent DRAM routers.
        """
        latency, _ = self._calc_latency_with_bn(link_usage, compute_operations)
        return latency

    def _calc_latency_with_bn(
        self,
        link_usage: Dict[Link, int],
        compute_operations: List[dict],
    ):
        """Same as _calc_latency but also returns dominant term tag.

        Tags:
          - "compute"  : MAC compute latency dominates
          - "dram"     : per-DRAM read+write port BW dominates
          - "nop_link" : inter-chip NoP link BW dominates
          - "core_load": core inject link (core→router) BW dominates
          - "core_store": core eject link (router→core) BW dominates
          - "noc_link" : internal NoC link BW dominates
        """
        latency: float = 0.0
        tag: str = "none"
        dram_usage_per_router: Dict[Tuple[int, int], int] = defaultdict(int)

        for link, usage in link_usage.items():
            src_x, src_y, src_z = link[0]
            dst_x, dst_y, dst_z = link[1]

            if link in self.nop_links:
                link_latency = usage * self.nop_clk_ns
                if link_latency > latency:
                    latency = link_latency
                    tag = "nop_link"
            elif src_z == 0 and (src_x == 0 or src_x == self.grid_x - 1):
                dram_usage_per_router[(src_x, src_y)] += usage
            elif dst_z == 0 and (dst_x == 0 or dst_x == self.grid_x - 1):
                dram_usage_per_router[(dst_x, dst_y)] += usage
            else:
                link_latency = usage * self.noc_clk_ns
                if link_latency > latency:
                    latency = link_latency
                    # inject: core→router (src_z=0→dst_z=1) = core storing output = core_store
                    # eject:  router→core (src_z=1→dst_z=0) = core loading input  = core_load
                    if src_z == 1 and dst_z == 0:
                        tag = "core_load"
                    elif src_z == 0 and dst_z == 1:
                        tag = "core_store"
                    else:
                        tag = "noc_link"

        for dram_usage in dram_usage_per_router.values():
            dram_latency = dram_usage * self.dram_clk_ns
            if dram_latency > latency:
                latency = dram_latency
                tag = "dram"

        for comp_op in compute_operations:
            comp_latency = comp_op["ops"] / self.num_mac_units_per_core * self.core_clk_ns
            if comp_latency > latency:
                latency = comp_latency
                tag = "compute"

        return latency, tag
    
    def _calc_latency2(
        self,
        flow_load: Dict[int, int],
    ) -> float:
        """
        Calculate bottleneck latency = max(all link latencies, all compute latencies).
        Matches C++ tlm_sim.cpp analytical mode (lines 1834-1877).
        """
        latency: float = 0.0

        for flow, load in flow_load.items():
            flow_latency = load * self.noc_clk_ns

            if flow_latency > latency:
                latency = flow_latency

        return latency

    # ------------------------------------------------------------------
    # Energy calculation (matching C++ tlm_sim.cpp lines 1894-1951)
    # ------------------------------------------------------------------

    def _calc_energy(self, traffic_result: dict, mac_cnt: float) -> Tuple[float, dict]:
        """
        Calculate total energy and breakdown.

        Returns:
            (total_energy_mj, breakdown_dict)
        """
        lbuf_access = traffic_result["lbuf_access"]
        dram_access = traffic_result["dram_access"]
        noc_hop_cnt = traffic_result["noc_hop_cnt"]
        nop_hop_cnt = traffic_result["nop_hop_cnt"]

        tot_lbuf_rd = sum(v["read"] for v in lbuf_access.values())
        tot_lbuf_wr = sum(v["write"] for v in lbuf_access.values())
        tot_dram_rd = sum(v["read"] for v in dram_access.values())
        tot_dram_wr = sum(v["write"] for v in dram_access.values())

        e_sram = tot_lbuf_rd * self.e_sram_rd + tot_lbuf_wr * self.e_sram_wr
        e_dram = tot_dram_rd * self.e_dram_rd + tot_dram_wr * self.e_dram_wr
        # In analytical mode, noc_hop_cnt and nop_hop_cnt are mutually exclusive
        e_noc = noc_hop_cnt * self.e_noc_hop + nop_hop_cnt * self.e_nop_hop
        e_mac = mac_cnt * self.e_mac_unit

        tot_energy_pj = e_sram + e_dram + e_noc + e_mac
        tot_energy_mj = tot_energy_pj / 1_000_000_000  # pJ -> mJ

        breakdown = {
            "e_sram": e_sram,
            "e_dram": e_dram,
            "e_noc": e_noc,
            "e_mac": e_mac,
            "tot_lbuf_rd": tot_lbuf_rd,
            "tot_lbuf_wr": tot_lbuf_wr,
            "tot_dram_rd": tot_dram_rd,
            "tot_dram_wr": tot_dram_wr,
        }

        return tot_energy_mj, breakdown

    # ------------------------------------------------------------------
    # Area calculation (matching C++ tlm_sim.cpp lines 1953-2002)
    # ------------------------------------------------------------------

    def _calc_area(self) -> Tuple[float, dict]:
        """
        Calculate total chip area in mm^2.

        Returns:
            (total_area_mm2, breakdown_dict)
        """
        post_layout_scale = 2.2
        control_unit_prop = 1.05
        dft_prop = 1.05

        noc_clk_ns = self.noc_clk_ns
        nop_clk_ns = self.nop_clk_ns
        dram_clk_ns_area = self.dram_clk_ns / 3  # area uses dram_clk / 3

        cap_sram_per_core = self.SRAM_LIMIT

        sram_area_per_core = cap_sram_per_core * self.area_sram
        mac_area_per_core = 1024 * self.area_mac
        noc_area_per_core = (32 / noc_clk_ns) * self.area_noc
        area_per_core = (sram_area_per_core + mac_area_per_core + noc_area_per_core) * post_layout_scale

        # PCIe area
        pcie_area = 3_000_000 * (32 / dram_clk_ns_area) * 4 / 128

        # IO die area
        io_die_area = (
            (32 / dram_clk_ns_area) * 4 * self.area_dram
            + pcie_area
            + (self.area_nop * (32 / dram_clk_ns_area) * self.grid_y * 2)
        )
        io_die_area /= 1_000_000  # um^2 -> mm^2

        total_area_mm2 = io_die_area

        # Compute dies
        compute_die_areas: List[float] = []
        d2d_areas: List[float] = []

        for y in self.cut_y:
            for idx_x in range(1, len(self.cut_x) - 1):
                x = self.cut_x[idx_x]
                d2d_area = 2 * self.area_nop * (32 / nop_clk_ns) * (x + y)
                d2d_areas.append(d2d_area)

                tmp_die_area = d2d_area + x * y * area_per_core
                tmp_die_area *= control_unit_prop * dft_prop
                tmp_die_area /= 1_000_000  # um^2 -> mm^2

                compute_die_areas.append(tmp_die_area)
                total_area_mm2 += tmp_die_area

        breakdown = {
            "io_die_area_mm2": io_die_area,
            "compute_die_areas_mm2": compute_die_areas,
            "area_per_core_um2": area_per_core,
        }

        return total_area_mm2, breakdown

    # ------------------------------------------------------------------
    # Monetary cost calculation (matching C++ tlm_sim.cpp lines 2004-2092)
    # ------------------------------------------------------------------

    def _calc_cost(self, total_area_mm2: float) -> Tuple[float, dict]:
        """
        Calculate total monetary cost in USD using wafer yield model.

        Returns:
            (total_cost_usd, breakdown_dict)
        """
        nop_clk_ns = self.nop_clk_ns
        dram_clk_ns_area = self.dram_clk_ns / 3

        post_layout_scale = 2.2
        control_unit_prop = 1.05
        dft_prop = 1.05

        cap_sram_per_core = self.SRAM_LIMIT

        sram_area_per_core = cap_sram_per_core * self.area_sram
        mac_area_per_core = 1024 * self.area_mac
        noc_area_per_core = (32 / self.noc_clk_ns) * self.area_noc
        area_per_core = (sram_area_per_core + mac_area_per_core + noc_area_per_core) * post_layout_scale

        # IO die area (recalculate, same as _calc_area)
        pcie_area = 3_000_000 * (32 / dram_clk_ns_area) * 4 / 128
        io_die_area = (
            (32 / dram_clk_ns_area) * 4 * self.area_dram
            + pcie_area
            + (self.area_nop * (32 / dram_clk_ns_area) * self.grid_y * 2)
        )
        io_die_area /= 1_000_000  # mm^2

        # Compute die areas
        compute_die_areas: List[float] = []
        for y in self.cut_y:
            for idx_x in range(1, len(self.cut_x) - 1):
                x = self.cut_x[idx_x]
                d2d_area = 2 * self.area_nop * (32 / nop_clk_ns) * (x + y)
                tmp = d2d_area + x * y * area_per_core
                tmp *= control_unit_prop * dft_prop
                tmp /= 1_000_000
                compute_die_areas.append(tmp)

        # Wafer cost parameters (12nm)
        wafer_diameter = 300.0
        scribe_lane = 0.2
        edge_loss = 5.0
        critical_level = 10.0
        cost_wafer_die = 5992.0
        defect_density_die = 0.08

        # Organic substrate parameters
        cost_factor_os = 0.005
        bonding_yield_os = 0.99
        c4_bump_cost_factor = 0.005

        raw_chips = 0.0
        defect_chips = 0.0

        # IO die (split into 4 sub-dies)
        io_sub_area = io_die_area / 4
        area_chip = io_sub_area + scribe_lane * math.sqrt(io_sub_area) + scribe_lane**2
        n_total = (
            math.pi * (wafer_diameter / 2 - edge_loss) ** 2 / area_chip
            - math.pi * (wafer_diameter - 2 * edge_loss) / math.sqrt(2 * area_chip)
        )
        raw_chips += (cost_wafer_die / n_total + io_sub_area * c4_bump_cost_factor) * 4
        die_yield = (1 + defect_density_die / 100 * io_sub_area / critical_level) ** (-critical_level)
        defect_chips += (cost_wafer_die / (n_total * die_yield) - cost_wafer_die / n_total) * 4

        # Compute dies
        for comp_die_area in compute_die_areas:
            area_chip = comp_die_area + 2 * scribe_lane * math.sqrt(comp_die_area) + scribe_lane**2
            n_total = (
                math.pi * (wafer_diameter / 2 - edge_loss) ** 2 / area_chip
                - math.pi * (wafer_diameter - 2 * edge_loss) / math.sqrt(2 * area_chip)
            )
            raw_chips += cost_wafer_die / n_total + comp_die_area * c4_bump_cost_factor
            die_yield = (1 + defect_density_die / 100 * comp_die_area / critical_level) ** (
                -critical_level
            )
            defect_chips += cost_wafer_die / (n_total * die_yield) - cost_wafer_die / n_total

        # Package cost
        if total_area_mm2 > 30 * 30:
            factor = 2.0
        elif total_area_mm2 > 17 * 17:
            factor = 1.75
        else:
            factor = 1.5

        cost_raw_package = total_area_mm2 * cost_factor_os * factor

        # Bonding yield factor: number of bonding interfaces
        num_bonds = (len(self.cut_x) - 2) + len(self.cut_y) - 1 + 4
        bonding_factor = 1.0 / bonding_yield_os**num_bonds

        pkg_defect = cost_raw_package * bonding_factor
        wasted = (raw_chips + defect_chips) * bonding_factor

        # DDR cost
        ddr_cost = (32 / dram_clk_ns_area) * 4 * self.mon_dram

        total_cost = (raw_chips + defect_chips) + (cost_raw_package + pkg_defect + wasted) + ddr_cost

        breakdown = {
            "raw_chips": raw_chips,
            "defect_chips": defect_chips,
            "cost_raw_package": cost_raw_package,
            "pkg_defect": pkg_defect,
            "wasted": wasted,
            "ddr_cost": ddr_cost,
        }

        return total_cost, breakdown

    # ------------------------------------------------------------------
    # Main simulation entry point
    # ------------------------------------------------------------------

    def simulate(self, pass_data: dict) -> Dict[str, Any]:
        """
        Run full analytical simulation for one layer group.

        Args:
            pass_data: Dict with "traffic" and "compute_operations" lists
                       (one group's entry from pass_info.json)

        Returns:
            Dict matching TLMSimulator output format:
            {
                "execution_time": float,    # ns
                "throughput": float,         # OPS
                "energy": float,             # mJ
                "area": float,               # mm^2
                "cost": float,               # USD
                "power_efficiency": float,   # OPS/W
                "success": bool,
            }
        """
        traffic = pass_data.get("traffic", [])
        compute_operations = pass_data.get("compute_operations", [])

        # Step 1: Traffic analysis
        traffic_result = self._calc_traffic(traffic)

        # Step 2: Bottleneck latency (with dominant-term tag)
        sim_duration, ana_bn = self._calc_latency_with_bn(
            traffic_result["link_usage"], compute_operations
        )
        if sim_duration <= 0:
            sim_duration = 1.0  # avoid division by zero

        # Step 3: Total ops and MAC count
        # In external pass_mode, tot_ops = sum(compute_operations.ops) (C++ fallback)
        tot_ops = sum(op["ops"] for op in compute_operations)
        mac_cnt = sum(op["ops"] for op in compute_operations)

        # Step 4: Throughput
        throughput = (tot_ops / sim_duration) * 1_000_000_000  # OPS

        # Step 5: Energy
        energy_mj, _energy_breakdown = self._calc_energy(traffic_result, mac_cnt)

        # Step 6: Area
        area_mm2, _area_breakdown = self._calc_area()

        # Step 7: Monetary cost
        cost_usd, _cost_breakdown = self._calc_cost(area_mm2)

        # Step 8: Power & efficiency
        if energy_mj > 0 and sim_duration > 0:
            power_w = (energy_mj / 1000) / sim_duration * 1_000_000_000
            power_efficiency = throughput / power_w if power_w > 0 else 0.0
        else:
            power_efficiency = 0.0

        return {
            "execution_time": sim_duration,
            "throughput": throughput,
            "energy": energy_mj,
            "area": area_mm2,
            "cost": cost_usd,
            "power_efficiency": power_efficiency,
            "bottleneck": ana_bn,
            "success": True,
        }


def run_analytical_simulation(
    pass_info_path: Path,
    hardware_path: Path,
    group_id: str,
) -> Dict[str, Any]:
    """
    Convenience function: run analytical simulation for a single layer group.

    Args:
        pass_info_path: Path to pass_info.json
        hardware_path: Path to hardware.json
        group_id: Group identifier (e.g., "layer_group_0")

    Returns:
        Metrics dict (same format as TLMSimulator.run_simulation_with_config)
    """
    with open(hardware_path, "rb") as f:
        hw_config = orjson.loads(f.read())

    with open(pass_info_path, "rb") as f:
        pass_info = orjson.loads(f.read())

    if group_id not in pass_info:
        raise ValueError(
            f"Group '{group_id}' not found in pass_info.json. "
            f"Available groups: {list(pass_info.keys())}"
        )

    model = AnalyticalModel(hw_config)
    return model.simulate(pass_info[group_id])
    #traffic = pass_info[group_id].get("traffic", [])
    #model._calc_traffic2(traffic=traffic)
