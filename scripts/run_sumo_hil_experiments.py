from __future__ import annotations

import argparse
from hashlib import blake2b
import json
import math
import socket
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config  # noqa: E402
from risk_cognition_warning.sumo_tools import load_local_sumo  # noqa: E402


FEATURE_NAMES = [
    "speed_mps",
    "accel_mps2",
    "jerk_mps3",
    "yaw_rate_rps",
    "history_s",
    "hist_speed_mean",
    "hist_speed_max",
    "hist_accel_min",
    "hist_accel_max",
    "hist_abs_yaw_rate_mean",
    "hist_jerk_abs_max",
    "neighbor_count_50m",
    "min_distance_m",
    "min_gap_m",
    "relative_speed_mps",
    "relative_accel_mps2",
    "conflict_angle_deg",
    "path_crossing",
    "key_agent_present",
    "ttc_s_inv",
    "mttc_s_inv",
    "pet_s_inv",
    "drac_mps2",
    "thw_s_inv",
    "safety_margin_neg",
    "near_miss",
    "hard_decel",
    "hard_jerk",
]


@dataclass
class DensityConfig:
    depart_interval_s: float
    lead_gap_m: float
    ego_speed_mps: float
    lead_speed_mps: float


DENSITIES = {
    "low": DensityConfig(depart_interval_s=4.0, lead_gap_m=70.0, ego_speed_mps=18.0, lead_speed_mps=14.0),
    "medium": DensityConfig(depart_interval_s=2.2, lead_gap_m=48.0, ego_speed_mps=20.0, lead_speed_mps=12.0),
    "high": DensityConfig(depart_interval_s=1.2, lead_gap_m=34.0, ego_speed_mps=22.0, lead_speed_mps=10.0),
}

PAIR_TTC_S = 3.0
PAIR_GAP_M = 10.0
PAIR_DRAC_MPS2 = 3.5
PAIR_DISTANCE_CAP_M = 80.0


class HilClient:
    def __init__(self, host: str, port: int, timeout_s: float = 5.0):
        self.sock = socket.create_connection((host, port), timeout=timeout_s)
        self.sock.settimeout(timeout_s)
        self.reader = self.sock.makefile("r", encoding="utf-8", newline="\n")
        self.writer = self.sock.makefile("w", encoding="utf-8", newline="\n")
        self.counter = 0

    def request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.counter += 1
        payload = dict(payload)
        payload.setdefault("request_id", f"hil-{self.counter}")
        t0 = time.perf_counter()
        self.writer.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.writer.flush()
        line = self.reader.readline()
        if not line:
            raise RuntimeError("HIL server closed the connection.")
        response = json.loads(line)
        response["client_roundtrip_ms"] = (time.perf_counter() - t0) * 1000.0
        if response.get("type") == "error":
            raise RuntimeError(str(response.get("error", response)))
        return response

    def close(self) -> None:
        try:
            self.writer.close()
            self.reader.close()
            self.sock.close()
        except Exception:
            pass


class LocalMircBackend:
    def __init__(self, package_dir: Path):
        import torch

        self.torch = torch
        self.package_dir = package_dir
        self.meta = json.loads((package_dir / "metadata.json").read_text(encoding="utf-8"))
        scaler = np.load(package_dir / "data" / "feature_scaler.npz", allow_pickle=True)
        self.mean = np.asarray(scaler["mean"], dtype=np.float32)
        self.scale = np.asarray(scaler["scale"], dtype=np.float32)
        self.tau_values = [float(x) for x in self.meta.get("tau_values_s", [2.0, 3.2, 4.5, 6.0, 8.0])]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.jit.load(str(package_dir / "weights" / "mirc_net_traced.pt"), map_location=self.device)
        self.model.eval()
        self.counter = 0

    def request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.counter += 1
        raw = np.asarray(payload["features"], dtype=np.float32)
        x = ((raw - self.mean) / np.where(self.scale == 0.0, 1.0, self.scale)).reshape(1, -1)
        xt = self.torch.from_numpy(x.astype(np.float32)).to(self.device)
        t0 = time.perf_counter()
        with self.torch.inference_mode():
            score, level_logits, warning_logits, contribution, *_ = self.model(xt)
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        level_prob = self.torch.softmax(level_logits, dim=1).detach().cpu().numpy()[0]
        warning_prob = self.torch.sigmoid(warning_logits).detach().cpu().numpy()[0]
        return {
            "type": "prediction",
            "request_id": payload.get("request_id", f"local-{self.counter}"),
            "risk_score": float(score.detach().cpu().numpy()[0]),
            "risk_level": int(np.argmax(level_prob)),
            "level_prob": [float(x) for x in level_prob],
            "warning_prob": [float(x) for x in warning_prob],
            "tau_values_s": self.tau_values,
            "key_risk_contribution_prob": float(contribution.detach().cpu().numpy()[0]),
            "server_latency_ms": latency_ms,
            "client_roundtrip_ms": latency_ms,
            "device": str(self.device),
        }

    def close(self) -> None:
        pass


def _percentile(values: Iterable[float], q: float) -> float:
    vals = sorted(float(v) for v in values if np.isfinite(v))
    if not vals:
        return float("nan")
    idx = int(round((q / 100.0) * (len(vals) - 1)))
    return vals[min(len(vals) - 1, max(0, idx))]


def _xml_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace('"', "&quot;")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _positive(value: float) -> float:
    return max(float(value), 0.0)


def _sumo_velocity(speed_mps: float, angle_deg: float) -> np.ndarray:
    rad = math.radians(90.0 - angle_deg)
    return np.asarray([speed_mps * math.cos(rad), speed_mps * math.sin(rad)], dtype=float)


def _pair_risk_from_state(
    pos_i: np.ndarray,
    vel_i: np.ndarray,
    len_i: float,
    pos_j: np.ndarray,
    vel_j: np.ndarray,
    len_j: float,
) -> Dict[str, float]:
    delta_pos = pos_j - pos_i
    delta_vel = vel_j - vel_i
    distance = float(np.linalg.norm(delta_pos))
    gap = max(distance - 0.5 * (len_i + len_j), 0.0)
    closing_speed = 0.0
    if distance > 1e-6:
        closing_speed = _positive(-float(np.dot(delta_pos, delta_vel)) / (distance + 1e-6))
    ttc = gap / closing_speed if closing_speed > 1e-3 else 99.0
    drac = closing_speed * closing_speed / (2.0 * max(gap, 0.1)) if closing_speed > 1e-3 else 0.0
    risk = max(
        _positive(1.0 - ttc / PAIR_TTC_S),
        _positive(1.0 - gap / PAIR_GAP_M),
        min(drac / PAIR_DRAC_MPS2, 1.0),
    )
    return {
        "gap_m": float(gap),
        "ttc_s": float(min(ttc, 99.0)),
        "drac_mps2": float(drac),
        "pair_risk": float(np.clip(risk, 0.0, 1.0)),
    }


def scene_risk_metrics(traci: Any, ego_id: str = "ego") -> Dict[str, float]:
    vehicle_ids = list(traci.vehicle.getIDList())
    states: List[Tuple[str, np.ndarray, np.ndarray, float]] = []
    for vehicle_id in vehicle_ids:
        pos = np.asarray(traci.vehicle.getPosition(vehicle_id), dtype=float)
        speed = float(traci.vehicle.getSpeed(vehicle_id))
        angle = float(traci.vehicle.getAngle(vehicle_id))
        length = float(traci.vehicle.getLength(vehicle_id))
        states.append((vehicle_id, pos, _sumo_velocity(speed, angle), length))

    pair_risks: List[float] = []
    ego_pair_risks: List[float] = []
    ttc_values: List[float] = []
    gap_values: List[float] = []
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            id_i, pos_i, vel_i, len_i = states[i]
            id_j, pos_j, vel_j, len_j = states[j]
            if float(np.linalg.norm(pos_j - pos_i)) > PAIR_DISTANCE_CAP_M:
                continue
            metrics = _pair_risk_from_state(pos_i, vel_i, len_i, pos_j, vel_j, len_j)
            pair_risk = float(metrics["pair_risk"])
            pair_risks.append(pair_risk)
            if id_i == ego_id or id_j == ego_id:
                ego_pair_risks.append(pair_risk)
            ttc_values.append(float(metrics["ttc_s"]))
            gap_values.append(float(metrics["gap_m"]))

    risk_load = float(np.sum(pair_risks) / max(len(vehicle_ids), 1))
    ego_risk_load = float(np.sum(ego_pair_risks))
    return {
        "scene_vehicle_count": float(len(vehicle_ids)),
        "scene_pair_count": float(len(pair_risks)),
        "scene_risk_index": float(1.0 - math.exp(-risk_load)),
        "scene_conflict_load": risk_load,
        "scene_conflict_pair_count": float(np.sum(np.asarray(pair_risks) > 0.5)) if pair_risks else 0.0,
        "scene_mean_pair_risk": float(np.mean(pair_risks)) if pair_risks else 0.0,
        "ego_neighborhood_risk_index": float(1.0 - math.exp(-ego_risk_load)),
        "ego_conflict_pair_count": float(np.sum(np.asarray(ego_pair_risks) > 0.5)) if ego_pair_risks else 0.0,
        "scene_min_ttc_s": float(np.min(ttc_values)) if ttc_values else 99.0,
        "scene_min_gap_m": float(np.min(gap_values)) if gap_values else 99.0,
        "scene_unsafe": int(bool(pair_risks) and (np.max(pair_risks) > 0.5 or np.min(ttc_values) < 1.5)),
    }


def _vehicle_xml(veh_id: str, route: str, depart: float, speed: float, pos: Optional[float] = None, lane: str = "best") -> str:
    pos_attr = f' departPos="{pos:.2f}"' if pos is not None else ""
    return (
        f'<vehicle id="{_xml_escape(veh_id)}" type="car" route="{route}" depart="{depart:.2f}" '
        f'departSpeed="{speed:.2f}" departLane="{lane}"{pos_attr}/>'
    )


def _make_roundabout_routes(density: str, seed: int, duration_s: float) -> str:
    rng = np.random.default_rng(seed)
    dcfg = DENSITIES[density]
    route_defs = {
        "w_e": "in_w r4_3 r3_2 r2_1 r1_0 out_e",
        "s_w": "in_s r6_5 r5_4 out_w",
        "e_n": "in_e r0_7 r7_6 r6_5 r5_4 r4_3 r3_2 out_n",
        "n_e": "in_n r2_1 r1_0 out_e",
        "w_s": "in_w r4_3 r3_2 r2_1 r1_0 r0_7 r7_6 out_s",
        "s_e": "in_s r6_5 r5_4 r4_3 r3_2 r2_1 r1_0 out_e",
    }
    vehicles = [
        _vehicle_xml("ego", "w_e", 0.0, dcfg.ego_speed_mps),
        _vehicle_xml("lead", "w_e", 0.0, dcfg.lead_speed_mps, pos=min(dcfg.lead_gap_m, 92.0)),
    ]
    route_cycle = ["s_w", "e_n", "n_e", "w_s", "s_e", "w_e"]
    t = 0.45 * dcfg.depart_interval_s
    i = 0
    while t < duration_s:
        jitter = float(rng.uniform(-0.25, 0.25) * dcfg.depart_interval_s)
        depart = max(0.2, t + jitter)
        speed = max(5.0, float(rng.normal(dcfg.lead_speed_mps + 1.5, 1.4)))
        vehicles.append(_vehicle_xml(f"bg_{i:03d}", route_cycle[i % len(route_cycle)], depart, speed))
        i += 1
        t += dcfg.depart_interval_s
    route_lines = "\n  ".join(f'<route id="{route_id}" edges="{edges}"/>' for route_id, edges in route_defs.items())
    return (
        '<routes>\n'
        '  <vType id="car" accel="2.0" decel="4.5" emergencyDecel="7.0" length="4.7" minGap="1.0" maxSpeed="23"/>\n'
        f"  {route_lines}\n"
        f"  {' '.join(vehicles)}\n"
        '</routes>\n'
    )


def _make_routes(map_kind: str, density: str, seed: int, duration_s: float) -> str:
    if map_kind == "roundabout":
        return _make_roundabout_routes(density, seed, duration_s)
    rng = np.random.default_rng(seed)
    dcfg = DENSITIES[density]
    vehicles = [_vehicle_xml("ego", "r_ego", 0.0, dcfg.ego_speed_mps, lane="0")]
    if map_kind in {"corridor", "merge"}:
        vehicles.append(_vehicle_xml("lead", "r_ego", 0.0, dcfg.lead_speed_mps, pos=dcfg.lead_gap_m, lane="0"))
    else:
        vehicles.append(_vehicle_xml("lead", "r_ego", 0.0, dcfg.lead_speed_mps, pos=max(35.0, dcfg.lead_gap_m - 8.0), lane="0"))
    t = float(dcfg.depart_interval_s)
    i = 0
    while t < duration_s:
        jitter = float(rng.uniform(-0.25, 0.25) * dcfg.depart_interval_s)
        depart = max(0.2, t + jitter)
        speed = max(6.0, float(rng.normal(dcfg.lead_speed_mps + 2.0, 1.5)))
        if map_kind == "corridor":
            route = "r_ego"
        elif map_kind == "merge":
            route = "r_ramp" if i % 2 == 0 else "r_ego"
        else:
            route = "r_cross" if i % 2 == 0 else "r_opp"
        vehicles.append(_vehicle_xml(f"bg_{i:03d}", route, depart, speed))
        i += 1
        t += dcfg.depart_interval_s
    return (
        '<routes>\n'
        '  <vType id="car" accel="2.2" decel="4.5" emergencyDecel="7.0" length="4.7" minGap="1.0" maxSpeed="30"/>\n'
        '  <route id="r_ego" edges="{ego_edges}"/>\n'
        '{extra_routes}\n'
        '  {vehicles}\n'
        '</routes>\n'
    ).format(
        ego_edges={"corridor": "e0", "merge": "main_in main_out", "intersection": "w2c c2e"}[map_kind],
        extra_routes={
            "corridor": "",
            "merge": '  <route id="r_ramp" edges="ramp_in main_out"/>',
            "intersection": '  <route id="r_cross" edges="s2c c2n"/>\n  <route id="r_opp" edges="e2c c2w"/>',
        }[map_kind],
        vehicles="\n  ".join(vehicles),
    )


def build_sumo_scenario(local: Dict[str, str], work: Path, map_kind: str, density: str, seed: int, duration_s: float) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    if map_kind == "corridor":
        nodes = '<nodes><node id="n0" x="0" y="0" type="priority"/><node id="n1" x="850" y="0" type="priority"/></nodes>'
        edges = '<edges><edge id="e0" from="n0" to="n1" numLanes="2" speed="30"/></edges>'
    elif map_kind == "roundabout":
        radius = 48.0
        outer = 172.0
        node_lines: List[str] = []
        for idx in range(8):
            angle = math.radians(idx * 45.0)
            node_lines.append(f'<node id="r{idx}" x="{radius * math.cos(angle):.2f}" y="{radius * math.sin(angle):.2f}" type="priority"/>')
        node_lines.extend(
            [
                f'<node id="e" x="{outer:.2f}" y="0.00" type="priority"/>',
                f'<node id="n" x="0.00" y="{outer:.2f}" type="priority"/>',
                f'<node id="w" x="{-outer:.2f}" y="0.00" type="priority"/>',
                f'<node id="s" x="0.00" y="{-outer:.2f}" type="priority"/>',
            ]
        )
        edge_lines: List[str] = []
        for idx in range(8):
            nxt = (idx - 1) % 8
            edge_lines.append(f'<edge id="r{idx}_{nxt}" from="r{idx}" to="r{nxt}" numLanes="1" speed="13" priority="3"/>')
        for name, ridx in [("e", 0), ("n", 2), ("w", 4), ("s", 6)]:
            edge_lines.append(f'<edge id="in_{name}" from="{name}" to="r{ridx}" numLanes="1" speed="16" priority="1"/>')
            edge_lines.append(f'<edge id="out_{name}" from="r{ridx}" to="{name}" numLanes="1" speed="16" priority="2"/>')
        nodes = "<nodes>\n  " + "\n  ".join(node_lines) + "\n</nodes>\n"
        edges = "<edges>\n  " + "\n  ".join(edge_lines) + "\n</edges>\n"
    elif map_kind == "merge":
        nodes = (
            '<nodes><node id="m0" x="0" y="0" type="priority"/><node id="r0" x="150" y="-110" type="priority"/>'
            '<node id="j0" x="330" y="0" type="priority"/><node id="m1" x="850" y="0" type="priority"/></nodes>'
        )
        edges = (
            '<edges><edge id="main_in" from="m0" to="j0" numLanes="2" speed="28"/>'
            '<edge id="ramp_in" from="r0" to="j0" numLanes="1" speed="20"/>'
            '<edge id="main_out" from="j0" to="m1" numLanes="2" speed="30"/></edges>'
        )
    elif map_kind == "intersection":
        nodes = (
            '<nodes><node id="w" x="-320" y="0" type="priority"/><node id="e" x="320" y="0" type="priority"/>'
            '<node id="s" x="0" y="-320" type="priority"/><node id="n" x="0" y="320" type="priority"/>'
            '<node id="c" x="0" y="0" type="priority"/></nodes>'
        )
        edges = (
            '<edges><edge id="w2c" from="w" to="c" numLanes="1" speed="22"/><edge id="c2e" from="c" to="e" numLanes="1" speed="22"/>'
            '<edge id="e2c" from="e" to="c" numLanes="1" speed="22"/><edge id="c2w" from="c" to="w" numLanes="1" speed="22"/>'
            '<edge id="s2c" from="s" to="c" numLanes="1" speed="22"/><edge id="c2n" from="c" to="n" numLanes="1" speed="22"/>'
            '<edge id="n2c" from="n" to="c" numLanes="1" speed="22"/><edge id="c2s" from="c" to="s" numLanes="1" speed="22"/></edges>'
        )
    else:
        raise ValueError(f"unknown map kind: {map_kind}")
    nod = work / "hil.nod.xml"
    edg = work / "hil.edg.xml"
    rou = work / "hil.rou.xml"
    net = work / "hil.net.xml"
    cfg = work / "hil.sumocfg"
    _write(nod, nodes)
    _write(edg, edges)
    _write(rou, _make_routes(map_kind, density, seed, duration_s))
    proc = subprocess.run(
        [local["netconvert"], "-n", str(nod), "-e", str(edg), "-o", str(net), "--no-turnarounds", "true"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stdout)
    _write(
        cfg,
        '<configuration><input>'
        f'<net-file value="{net.as_posix()}"/><route-files value="{rou.as_posix()}"/>'
        '</input><time><step-length value="0.1"/></time></configuration>',
    )
    return cfg


def _angle_diff(a: float, b: float) -> float:
    d = abs((a - b + 180.0) % 360.0 - 180.0)
    return float(d)


def extract_features(traci: Any, ego_id: str, history: deque, prev: Dict[str, float], map_kind: str, dt: float) -> Tuple[List[float], Dict[str, float]]:
    ego_speed = float(traci.vehicle.getSpeed(ego_id))
    ego_pos = traci.vehicle.getPosition(ego_id)
    ego_angle = float(traci.vehicle.getAngle(ego_id))
    prev_speed = prev.get("speed", ego_speed)
    prev_accel = prev.get("accel", 0.0)
    prev_angle = prev.get("angle", ego_angle)
    accel = (ego_speed - prev_speed) / max(dt, 1e-6)
    jerk = (accel - prev_accel) / max(dt, 1e-6)
    yaw_rate = math.radians(_angle_diff(ego_angle, prev_angle)) / max(dt, 1e-6)
    history.append((ego_speed, accel, yaw_rate, jerk))
    hist = np.asarray(history, dtype=float)

    ids = [vid for vid in traci.vehicle.getIDList() if vid != ego_id]
    min_dist = 99.0
    min_gap = 99.0
    rel_speed = 0.0
    rel_accel = 0.0
    conflict_angle = 0.0
    key_agent_present = 0
    neighbor_count = 0
    leader_id = ""
    for vid in ids:
        pos = traci.vehicle.getPosition(vid)
        dist = float(math.hypot(pos[0] - ego_pos[0], pos[1] - ego_pos[1]))
        if dist <= 50.0:
            neighbor_count += 1
        if dist < min_dist:
            min_dist = dist
            other_speed = float(traci.vehicle.getSpeed(vid))
            rel_speed = max(ego_speed - other_speed, 0.0)
            rel_accel = accel
            conflict_angle = _angle_diff(ego_angle, float(traci.vehicle.getAngle(vid)))
            leader_id = vid
    try:
        leader = traci.vehicle.getLeader(ego_id, 100.0)
    except Exception:
        leader = None
    if leader:
        leader_id, gap = leader
        min_gap = max(float(gap), 0.05)
        lead_speed = float(traci.vehicle.getSpeed(leader_id))
        rel_speed = max(ego_speed - lead_speed, 0.0)
        key_agent_present = 1
    elif min_dist < 99.0 and map_kind in {"roundabout", "merge", "intersection"}:
        min_gap = max(min_dist - 4.7, 0.05)
        key_agent_present = int(min_dist < 35.0)
    else:
        min_gap = 99.0
        rel_speed = 0.0
        rel_accel = 0.0
        conflict_angle = 0.0
    closing = max(rel_speed, 0.0)
    ttc = min_gap / closing if closing > 1e-3 else 99.0
    mttc = ttc
    pet = min(99.0, min_gap / max(ego_speed, 0.1))
    drac = closing * closing / (2.0 * max(min_gap, 0.1)) if closing > 1e-3 else 0.0
    thw = min_gap / max(ego_speed, 0.1)
    safety_margin = min_gap - ego_speed * 1.5 - ego_speed * ego_speed / (2.0 * 3.0)
    near_miss = int(min_gap <= 2.5)
    hard_decel = int(accel <= -4.5)
    hard_jerk = int(abs(jerk) >= 6.0)
    path_crossing = int(map_kind in {"roundabout", "merge", "intersection"} and (min_dist < 45.0 or min_gap < 45.0))
    if path_crossing and conflict_angle < 20.0 and map_kind == "intersection":
        conflict_angle = 90.0
    features = {
        "speed_mps": ego_speed,
        "accel_mps2": accel,
        "jerk_mps3": jerk,
        "yaw_rate_rps": yaw_rate,
        "history_s": min(len(history) * dt, 3.0),
        "hist_speed_mean": float(hist[:, 0].mean()) if len(hist) else ego_speed,
        "hist_speed_max": float(hist[:, 0].max()) if len(hist) else ego_speed,
        "hist_accel_min": float(hist[:, 1].min()) if len(hist) else accel,
        "hist_accel_max": float(hist[:, 1].max()) if len(hist) else accel,
        "hist_abs_yaw_rate_mean": float(np.abs(hist[:, 2]).mean()) if len(hist) else abs(yaw_rate),
        "hist_jerk_abs_max": float(np.abs(hist[:, 3]).max()) if len(hist) else abs(jerk),
        "neighbor_count_50m": neighbor_count,
        "min_distance_m": min_dist,
        "min_gap_m": min_gap,
        "relative_speed_mps": rel_speed,
        "relative_accel_mps2": rel_accel,
        "conflict_angle_deg": conflict_angle,
        "path_crossing": path_crossing,
        "key_agent_present": key_agent_present,
        "ttc_s_inv": 1.0 / max(min(ttc, 99.0), 0.1),
        "mttc_s_inv": 1.0 / max(min(mttc, 99.0), 0.1),
        "pet_s_inv": 1.0 / max(min(pet, 99.0), 0.1),
        "drac_mps2": drac,
        "thw_s_inv": 1.0 / max(min(thw, 99.0), 0.1),
        "safety_margin_neg": max(-safety_margin, 0.0),
        "near_miss": near_miss,
        "hard_decel": hard_decel,
        "hard_jerk": hard_jerk,
    }
    state = {
        "speed": ego_speed,
        "accel": accel,
        "angle": ego_angle,
        "min_gap_m": min_gap,
        "min_distance_m": min_dist,
        "ttc_s": ttc,
        "drac_mps2": drac,
        "leader_id": leader_id,
        "unsafe": int(near_miss or ttc < 1.5 or drac > 3.5),
        "angle": ego_angle,
    }
    return [float(features[name]) for name in FEATURE_NAMES], state


def rule_score(features: List[float]) -> float:
    f = dict(zip(FEATURE_NAMES, features))
    ttc_score = min(f["ttc_s_inv"] / (1.0 / 1.5), 1.0)
    drac_score = min(f["drac_mps2"] / 3.5, 1.0)
    gap_score = min(f["safety_margin_neg"] / 20.0, 1.0)
    return float(np.clip(0.45 * ttc_score + 0.35 * drac_score + 0.20 * gap_score, 0.0, 1.0))


def policy_active(policy: str, features: List[float], state: Dict[str, float], pred: Optional[Dict[str, Any]], threshold: float) -> bool:
    if policy == "no_warning":
        return False
    if policy == "ttc_rule":
        return state["ttc_s"] < 3.0
    if policy == "drac_rule":
        return state["drac_mps2"] > 2.0
    if policy == "weighted_surrogate":
        return rule_score(features) >= threshold
    if policy == "mirc_hil":
        if not pred:
            return False
        warning = pred.get("warning_prob", [pred.get("risk_score", 0.0)])
        warning_2s = float(warning[0]) if warning else float(pred.get("risk_score", 0.0))
        f = dict(zip(FEATURE_NAMES, features))
        relevant_conflict = (
            state["ttc_s"] < 6.0
            or state["drac_mps2"] > 0.5
            or (f["key_agent_present"] > 0.5 and f["min_gap_m"] < 45.0)
            or (f["path_crossing"] > 0.5 and f["min_distance_m"] < 35.0)
        )
        return relevant_conflict and (warning_2s >= threshold or float(pred.get("risk_score", 0.0)) >= threshold)
    raise ValueError(policy)


def ego_advisory_speed_floor(map_kind: str, density: str) -> float:
    if map_kind == "merge":
        return 24.0
    if map_kind == "roundabout":
        return 6.0
    return 4.0


def vehicle_control_score(vehicle_id: str, seed: int) -> int:
    digest = blake2b(f"{seed}:{vehicle_id}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % 100


def is_controlled_vehicle(vehicle_id: str, penetration_pct: int, seed: int) -> bool:
    if penetration_pct <= 0:
        return False
    if penetration_pct >= 100:
        return True
    return vehicle_control_score(vehicle_id, seed) < penetration_pct


def fleet_candidate_priority(features: List[float], state: Dict[str, float]) -> float:
    f = dict(zip(FEATURE_NAMES, features))
    ttc_term = 1.0 - min(float(state["ttc_s"]), 8.0) / 8.0
    gap_term = 1.0 - min(float(f["min_gap_m"]), 45.0) / 45.0
    drac_term = min(float(state["drac_mps2"]) / PAIR_DRAC_MPS2, 1.0)
    crossing_term = 0.25 if f["path_crossing"] > 0.5 and f["min_distance_m"] < 45.0 else 0.0
    neighbor_term = min(float(f["neighbor_count_50m"]) / 12.0, 1.0) * 0.10
    return float(max(ttc_term, gap_term, drac_term, crossing_term) + neighbor_term)


def fleet_advisory_active(
    map_kind: str,
    density: str,
    features: List[float],
    state: Dict[str, float],
    pred: Dict[str, Any],
    threshold: float,
) -> bool:
    warning = pred.get("warning_prob", [pred.get("risk_score", 0.0)])
    warning_2s = float(warning[0]) if warning else float(pred.get("risk_score", 0.0))
    risk_score = float(pred.get("risk_score", 0.0))
    f = dict(zip(FEATURE_NAMES, features))
    model_high = warning_2s >= threshold or risk_score >= threshold
    urgent_kinematics = (
        state["ttc_s"] < 2.8
        or state["drac_mps2"] > 1.0
        or f["safety_margin_neg"] > 8.0
        or f["near_miss"] > 0.5
    )
    if density == "low":
        return False
    leader_conflict = state.get("leader_id", "") != "" and (
        state["ttc_s"] < 7.0 or state["drac_mps2"] > 0.25 or f["min_gap_m"] < 32.0
    )
    crossing_conflict = (
        map_kind in {"roundabout", "merge", "intersection"}
        and f["path_crossing"] > 0.5
        and f["min_distance_m"] < 32.0
        and state["speed"] > 6.0
    )
    controllable = state["speed"] > 2.5 and (leader_conflict or crossing_conflict or urgent_kinematics)
    return bool(controllable and (model_high or urgent_kinematics))


def fleet_target_speed(map_kind: str, features: List[float], state: Dict[str, float], pred: Dict[str, Any]) -> float:
    f = dict(zip(FEATURE_NAMES, features))
    speed = float(state["speed"])
    risk_score = float(np.clip(pred.get("risk_score", 0.5), 0.0, 1.0))
    ttc_risk = _positive(1.0 - min(float(state["ttc_s"]), 7.0) / 7.0)
    gap_risk = _positive(1.0 - min(float(f["min_gap_m"]), 36.0) / 36.0)
    drac_risk = min(float(state["drac_mps2"]) / PAIR_DRAC_MPS2, 1.0)
    control_risk = max(risk_score, ttc_risk, gap_risk, drac_risk)
    min_speed = 4.0 if map_kind in {"roundabout", "intersection"} else 3.0
    smooth_factor = 0.88 - 0.28 * control_risk
    headway_speed = max(min_speed, (float(f["min_gap_m"]) - 6.0) / 1.8)
    target = min(speed * smooth_factor, headway_speed)
    return float(max(min_speed, min(speed, target)))


def run_fleet_one(
    traci: Any,
    local: Dict[str, str],
    backend: Any,
    cfg_path: Path,
    map_kind: str,
    density: str,
    seed: int,
    penetration_pct: int,
    duration_s: float,
    threshold: float,
    query_cap: int,
) -> List[Dict[str, Any]]:
    cmd = [
        local["sumo"],
        "-c",
        str(cfg_path),
        "--no-step-log",
        "true",
        "--no-warnings",
        "true",
        "--collision.action",
        "warn",
    ]
    traci.start(cmd)
    dt = 0.1
    histories: Dict[str, deque] = {}
    prev_by_vehicle: Dict[str, Dict[str, float]] = {}
    rows: List[Dict[str, Any]] = []
    try:
        steps = int(round(duration_s / dt))
        for step in range(steps):
            traci.simulationStep()
            sim_t = step * dt
            vehicle_ids = list(traci.vehicle.getIDList())
            if not vehicle_ids:
                break
            scene_metrics = scene_risk_metrics(traci, ego_id="ego")
            controlled_ids = [vid for vid in vehicle_ids if is_controlled_vehicle(vid, penetration_pct, seed)]
            candidates: List[Tuple[float, str, List[float], Dict[str, float]]] = []
            for vehicle_id in controlled_ids:
                if vehicle_id not in traci.vehicle.getIDList():
                    continue
                history = histories.setdefault(vehicle_id, deque(maxlen=30))
                prev = prev_by_vehicle.get(vehicle_id, {})
                try:
                    features, state = extract_features(traci, vehicle_id, history, prev, map_kind, dt)
                except Exception:
                    continue
                prev_by_vehicle[vehicle_id] = {
                    "speed": state.get("speed", 0.0),
                    "accel": state.get("accel", 0.0),
                    "angle": state.get("angle", 0.0),
                }
                priority = fleet_candidate_priority(features, state)
                if priority > 0.05:
                    candidates.append((priority, vehicle_id, features, state))
            candidates.sort(key=lambda item: item[0], reverse=True)
            if query_cap > 0:
                candidates = candidates[:query_cap]

            active_count = 0
            warning_values: List[float] = []
            risk_values: List[float] = []
            server_latencies: List[float] = []
            roundtrip_latencies: List[float] = []
            for _, vehicle_id, features, state in candidates:
                pred = backend.request(
                    {
                        "type": "predict",
                        "features": features,
                        "standardized": False,
                        "request_id": f"fleet-{map_kind}-{density}-{seed}-{penetration_pct}-{step}-{vehicle_id}",
                    }
                )
                warning = pred.get("warning_prob", [np.nan])
                warning_2s = float(warning[0]) if warning else np.nan
                risk_score = float(pred.get("risk_score", np.nan))
                warning_values.append(warning_2s)
                risk_values.append(risk_score)
                server_latencies.append(float(pred.get("server_latency_ms", np.nan)))
                roundtrip_latencies.append(float(pred.get("client_roundtrip_ms", np.nan)))
                if fleet_advisory_active(map_kind, density, features, state, pred, threshold):
                    target_speed = fleet_target_speed(map_kind, features, state, pred)
                    traci.vehicle.slowDown(vehicle_id, target_speed, 0.8)
                    active_count += 1
            rows.append(
                {
                    "time_s": sim_t,
                    "map": map_kind,
                    "density": density,
                    "seed": seed,
                    "policy": "no_warning" if penetration_pct == 0 else f"mirc_fleet_{penetration_pct}",
                    "penetration_pct": int(penetration_pct),
                    "vehicle_count": float(len(vehicle_ids)),
                    "controlled_vehicle_count": float(len(controlled_ids)),
                    "queried_vehicle_count": float(len(candidates)),
                    "active_vehicle_count": float(active_count),
                    "active_vehicle_fraction": float(active_count / max(len(vehicle_ids), 1)),
                    "mean_warning_2s": float(np.nanmean(warning_values)) if warning_values else np.nan,
                    "max_warning_2s": float(np.nanmax(warning_values)) if warning_values else np.nan,
                    "mean_mirc_risk_score": float(np.nanmean(risk_values)) if risk_values else np.nan,
                    "server_latency_ms": float(np.nansum(server_latencies)) if server_latencies else np.nan,
                    "roundtrip_latency_ms": float(np.nansum(roundtrip_latencies)) if roundtrip_latencies else np.nan,
                    **scene_metrics,
                }
            )
    finally:
        traci.close(False)
    return rows


def run_one(
    traci: Any,
    local: Dict[str, str],
    backend: Any,
    cfg_path: Path,
    map_kind: str,
    density: str,
    seed: int,
    policy: str,
    duration_s: float,
    threshold: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    cmd = [
        local["sumo"],
        "-c",
        str(cfg_path),
        "--no-step-log",
        "true",
        "--no-warnings",
        "true",
        "--collision.action",
        "warn",
    ]
    traci.start(cmd)
    dt = 0.1
    history: deque = deque(maxlen=30)
    prev: Dict[str, float] = {}
    timeline: List[Dict[str, Any]] = []
    min_gap = 999.0
    min_ttc = 99.0
    max_drac = 0.0
    unsafe_steps = 0
    near_miss_steps = 0
    hard_brakes = 0
    interventions = 0
    first_warning_t: Optional[float] = None
    first_unsafe_t: Optional[float] = None
    speeds: List[float] = []
    server_latencies: List[float] = []
    roundtrip_latencies: List[float] = []
    collisions = 0
    arrived = 0
    try:
        steps = int(round(duration_s / dt))
        for step in range(steps):
            traci.simulationStep()
            sim_t = step * dt
            collisions += len(traci.simulation.getCollidingVehiclesIDList())
            arrived += int(traci.simulation.getArrivedNumber())
            if "ego" not in traci.vehicle.getIDList():
                break
            features, state = extract_features(traci, "ego", history, prev, map_kind, dt)
            prev = {"speed": state.get("speed", 0.0), "accel": state.get("accel", 0.0), "angle": state.get("angle", 0.0)}
            pred = None
            if policy == "mirc_hil":
                pred = backend.request({"type": "predict", "features": features, "standardized": False, "request_id": f"{map_kind}-{density}-{seed}-{step}"})
                server_latencies.append(float(pred.get("server_latency_ms", np.nan)))
                roundtrip_latencies.append(float(pred.get("client_roundtrip_ms", np.nan)))
            active = policy_active(policy, features, state, pred, threshold)
            if active:
                risk_score = float(pred.get("risk_score", 0.6)) if pred else rule_score(features)
                decel = 1.0 + 1.5 * min(max(risk_score, 0.0), 1.0)
                min_target = ego_advisory_speed_floor(map_kind, density)
                target = max(min_target, state["speed"] - decel * 0.4) if state["speed"] > min_target else state["speed"]
                traci.vehicle.slowDown("ego", target, 0.6)
                interventions += 1
                if first_warning_t is None:
                    first_warning_t = sim_t
            if state["unsafe"]:
                unsafe_steps += 1
                if first_unsafe_t is None:
                    first_unsafe_t = sim_t
            if state["min_gap_m"] <= 2.5:
                near_miss_steps += 1
            if features[FEATURE_NAMES.index("hard_decel")] > 0:
                hard_brakes += 1
            speeds.append(state["speed"])
            min_gap = min(min_gap, state["min_gap_m"])
            min_ttc = min(min_ttc, state["ttc_s"])
            max_drac = max(max_drac, state["drac_mps2"])
            timeline.append(
                {
                    "time_s": sim_t,
                    "map": map_kind,
                    "density": density,
                    "seed": seed,
                    "policy": policy,
                    "speed_mps": state["speed"],
                    "min_gap_m": state["min_gap_m"],
                    "ttc_s": state["ttc_s"],
                    "drac_mps2": state["drac_mps2"],
                    "unsafe": state["unsafe"],
                    "warning_active": int(active),
                    "risk_score": float(pred.get("risk_score", np.nan)) if pred else rule_score(features),
                    "warning_2s": float(pred.get("warning_prob", [np.nan])[0]) if pred else np.nan,
                    "server_latency_ms": server_latencies[-1] if server_latencies else np.nan,
                    "roundtrip_latency_ms": roundtrip_latencies[-1] if roundtrip_latencies else np.nan,
                }
            )
    finally:
        traci.close(False)
    duration_done = len(speeds) * dt
    lead_time = np.nan
    if first_warning_t is not None and first_unsafe_t is not None:
        lead_time = max(first_unsafe_t - first_warning_t, 0.0)
    row = {
        "map": map_kind,
        "density": density,
        "seed": seed,
        "policy": policy,
        "duration_s": duration_done,
        "collision_count": int(collisions),
        "near_miss_event": int(near_miss_steps > 0),
        "near_miss_step_rate": float(near_miss_steps / max(len(speeds), 1)),
        "unsafe_step_rate": float(unsafe_steps / max(len(speeds), 1)),
        "min_gap_m": float(min_gap),
        "min_ttc_s": float(min_ttc),
        "max_drac_mps2": float(max_drac),
        "hard_braking_count": int(hard_brakes),
        "intervention_rate": float(interventions / max(len(speeds), 1)),
        "warning_lead_time_s": float(lead_time) if np.isfinite(lead_time) else np.nan,
        "mean_speed_mps": float(np.mean(speeds)) if speeds else 0.0,
        "arrived_vehicles": int(arrived),
        "server_latency_mean_ms": float(np.mean(server_latencies)) if server_latencies else np.nan,
        "server_latency_p95_ms": _percentile(server_latencies, 95),
        "roundtrip_latency_mean_ms": float(np.mean(roundtrip_latencies)) if roundtrip_latencies else np.nan,
        "roundtrip_latency_p95_ms": _percentile(roundtrip_latencies, 95),
        "realtime_success_rate_10hz": float(np.mean(np.asarray(roundtrip_latencies) < 100.0)) if roundtrip_latencies else np.nan,
    }
    return row, timeline


def summarize(runs: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metrics = [
        "collision_count",
        "near_miss_event",
        "near_miss_step_rate",
        "unsafe_step_rate",
        "min_gap_m",
        "min_ttc_s",
        "max_drac_mps2",
        "hard_braking_count",
        "intervention_rate",
        "warning_lead_time_s",
        "mean_speed_mps",
        "arrived_vehicles",
    ]
    summary = (
        runs.groupby(["map", "density", "policy"], dropna=False)[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [" ".join([str(x) for x in col if x]).strip().replace(" ", "_") for col in summary.columns]
    latency_rows = runs[runs["policy"].eq("mirc_hil")].copy()
    latency = (
        latency_rows.groupby(["map", "density"], dropna=False)
        .agg(
            runs=("policy", "count"),
            server_latency_mean_ms=("server_latency_mean_ms", "mean"),
            server_latency_p95_ms=("server_latency_p95_ms", "mean"),
            roundtrip_latency_mean_ms=("roundtrip_latency_mean_ms", "mean"),
            roundtrip_latency_p95_ms=("roundtrip_latency_p95_ms", "mean"),
            realtime_success_rate_10hz=("realtime_success_rate_10hz", "mean"),
        )
        .reset_index()
        if not latency_rows.empty
        else pd.DataFrame()
    )
    return summary, latency


def fleet_run_table(timeline: pd.DataFrame) -> pd.DataFrame:
    if timeline.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    group_cols = ["map", "density", "seed", "policy", "penetration_pct"]
    for (map_kind, density, seed, policy, penetration), sub in timeline.groupby(group_cols, dropna=False):
        controlled_steps = float(sub["controlled_vehicle_count"].sum())
        active_steps = float(sub["active_vehicle_count"].sum())
        latency = pd.to_numeric(sub["roundtrip_latency_ms"], errors="coerce").dropna()
        server = pd.to_numeric(sub["server_latency_ms"], errors="coerce").dropna()
        rows.append(
            {
                "map": map_kind,
                "density": density,
                "seed": int(seed),
                "policy": policy,
                "penetration_pct": int(penetration),
                "duration_s": float(len(sub) * 0.1),
                "mean_scene_risk": float(sub["scene_risk_index"].mean()),
                "peak_scene_risk": float(sub["scene_risk_index"].max()),
                "scene_unsafe_step_rate": float(sub["scene_unsafe"].mean()),
                "mean_conflict_pairs": float(sub["scene_conflict_pair_count"].mean()),
                "peak_conflict_pairs": float(sub["scene_conflict_pair_count"].max()),
                "scene_min_ttc_s": float(sub["scene_min_ttc_s"].min()),
                "scene_min_gap_m": float(sub["scene_min_gap_m"].min()),
                "mean_vehicle_count": float(sub["vehicle_count"].mean()),
                "mean_controlled_vehicle_count": float(sub["controlled_vehicle_count"].mean()),
                "mean_queried_vehicle_count": float(sub["queried_vehicle_count"].mean()),
                "advisory_rate_per_controlled_vehicle": float(active_steps / max(controlled_steps, 1.0)),
                "active_vehicle_fraction": float(sub["active_vehicle_fraction"].mean()),
                "server_latency_mean_ms": float(server.mean()) if not server.empty else np.nan,
                "server_latency_p95_ms": _percentile(server, 95),
                "roundtrip_latency_mean_ms": float(latency.mean()) if not latency.empty else np.nan,
                "roundtrip_latency_p95_ms": _percentile(latency, 95),
                "realtime_success_rate_10hz": float(np.mean(latency < 100.0)) if not latency.empty else np.nan,
            }
        )
    return pd.DataFrame(rows)


def summarize_fleet(runs: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metrics = [
        "mean_scene_risk",
        "peak_scene_risk",
        "scene_unsafe_step_rate",
        "mean_conflict_pairs",
        "peak_conflict_pairs",
        "scene_min_ttc_s",
        "scene_min_gap_m",
        "mean_vehicle_count",
        "mean_controlled_vehicle_count",
        "mean_queried_vehicle_count",
        "advisory_rate_per_controlled_vehicle",
        "active_vehicle_fraction",
    ]
    if runs.empty:
        return pd.DataFrame(), pd.DataFrame()
    summary = (
        runs.groupby(["map", "density", "policy", "penetration_pct"], dropna=False)[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [" ".join([str(x) for x in col if x]).strip().replace(" ", "_") for col in summary.columns]
    latency_rows = runs[runs["penetration_pct"].astype(int) > 0].copy()
    latency = (
        latency_rows.groupby(["map", "density", "policy", "penetration_pct"], dropna=False)
        .agg(
            runs=("policy", "count"),
            server_latency_mean_ms=("server_latency_mean_ms", "mean"),
            server_latency_p95_ms=("server_latency_p95_ms", "mean"),
            roundtrip_latency_mean_ms=("roundtrip_latency_mean_ms", "mean"),
            roundtrip_latency_p95_ms=("roundtrip_latency_p95_ms", "mean"),
            realtime_success_rate_10hz=("realtime_success_rate_10hz", "mean"),
        )
        .reset_index()
        if not latency_rows.empty
        else pd.DataFrame()
    )
    return summary, latency


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SUMO hardware-in-the-loop experiments with a Jetson MIRC TCP server.")
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=5055)
    parser.add_argument("--local-inference", action="store_true", help="Use the local TorchScript package instead of TCP; useful for smoke testing only.")
    parser.add_argument("--runtime-package", default=str(ROOT / "deployment" / "jetson_mirc_runtime"))
    parser.add_argument("--mode", default="paper")
    parser.add_argument("--maps", nargs="+", default=["roundabout", "merge", "intersection"])
    parser.add_argument("--densities", nargs="+", default=["low", "medium", "high"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    parser.add_argument("--policies", nargs="+", default=["no_warning", "ttc_rule", "drac_rule", "weighted_surrogate", "mirc_hil"])
    parser.add_argument("--fleet", action="store_true", help="Run multi-vehicle fleet HIL instead of single-target policy comparison.")
    parser.add_argument("--penetrations", nargs="+", type=int, default=[0, 25, 50, 100])
    parser.add_argument("--fleet-query-cap", type=int, default=4)
    parser.add_argument("--duration-s", type=float, default=60.0)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--output-tag", default="")
    args = parser.parse_args()

    cfg = load_config([ROOT / "configs" / f"{args.mode}.yaml"])
    local = load_local_sumo(cfg)
    if local.get("sumo_home"):
        import os

        os.environ["SUMO_HOME"] = local["sumo_home"]
    tools = local.get("tools")
    if tools and tools not in sys.path:
        sys.path.insert(0, tools)
    import traci

    package = Path(args.runtime_package).resolve()
    if args.local_inference:
        backend = LocalMircBackend(package)
        backend_mode = "local_loopback"
    else:
        backend = HilClient(args.server_host, args.server_port)
        info = backend.request({"type": "info", "request_id": "startup-info"})
        print(json.dumps({"connected_server": info}, indent=2)[:2000])
        backend_mode = "jetson_tcp"

    tag = args.output_tag or args.mode
    out_dir = ROOT / "results" / "hil" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    runs: List[Dict[str, Any]] = []
    timeline_rows: List[Dict[str, Any]] = []
    try:
        if args.fleet:
            for map_kind in args.maps:
                for density in args.densities:
                    for seed in args.seeds:
                        scenario_dir = out_dir / "scenarios" / f"{map_kind}_{density}_{seed}"
                        sumocfg = build_sumo_scenario(local, scenario_dir, map_kind, density, seed, args.duration_s)
                        for penetration in args.penetrations:
                            timeline = run_fleet_one(
                                traci,
                                local,
                                backend,
                                sumocfg,
                                map_kind,
                                density,
                                seed,
                                int(penetration),
                                args.duration_s,
                                args.threshold,
                                args.fleet_query_cap,
                            )
                            timeline_rows.extend(timeline)
                            tmp_run = fleet_run_table(pd.DataFrame(timeline))
                            if not tmp_run.empty:
                                row = tmp_run.iloc[0].to_dict()
                                print(
                                    f"{map_kind}/{density}/seed={seed}/fleet={penetration}%: "
                                    f"scene_risk={row['mean_scene_risk']:.3f}, conflicts={row['mean_conflict_pairs']:.2f}, "
                                    f"rt_p95={row['roundtrip_latency_p95_ms'] if np.isfinite(row['roundtrip_latency_p95_ms']) else np.nan:.2f} ms"
                                )
        else:
            for map_kind in args.maps:
                for density in args.densities:
                    for seed in args.seeds:
                        scenario_dir = out_dir / "scenarios" / f"{map_kind}_{density}_{seed}"
                        sumocfg = build_sumo_scenario(local, scenario_dir, map_kind, density, seed, args.duration_s)
                        for policy in args.policies:
                            row, timeline = run_one(
                                traci,
                                local,
                                backend,
                                sumocfg,
                                map_kind,
                                density,
                                seed,
                                policy,
                                args.duration_s,
                                args.threshold,
                            )
                            row["backend_mode"] = backend_mode
                            row["server_host"] = args.server_host if not args.local_inference else "local"
                            row["server_port"] = args.server_port if not args.local_inference else ""
                            runs.append(row)
                            timeline_rows.extend(timeline)
                            print(
                                f"{map_kind}/{density}/seed={seed}/{policy}: "
                                f"unsafe={row['unsafe_step_rate']:.3f}, min_ttc={row['min_ttc_s']:.2f}, "
                                f"rt_p95={row['roundtrip_latency_p95_ms'] if np.isfinite(row['roundtrip_latency_p95_ms']) else np.nan:.2f} ms"
                            )
    finally:
        backend.close()

    timeline_df = pd.DataFrame(timeline_rows)
    if args.fleet:
        runs_df = fleet_run_table(timeline_df)
        if not runs_df.empty:
            runs_df["backend_mode"] = backend_mode
            runs_df["server_host"] = args.server_host if not args.local_inference else "local"
            runs_df["server_port"] = args.server_port if not args.local_inference else ""
        summary, latency = summarize_fleet(runs_df)
    else:
        runs_df = pd.DataFrame(runs)
        summary, latency = summarize(runs_df)
    suffix = f"_{tag}" if tag else ""
    runs_df.to_csv(out_dir / "sumo_hil_runs.csv", index=False)
    timeline_df.to_csv(out_dir / "sumo_hil_timeline.csv", index=False)
    summary.to_csv(ROOT / "results" / "tables" / f"sumo_hil_summary{suffix}.csv", index=False)
    latency.to_csv(ROOT / "results" / "tables" / f"sumo_hil_latency{suffix}.csv", index=False)
    metadata = {
        "backend_mode": backend_mode,
        "server_host": args.server_host,
        "server_port": args.server_port,
        "maps": args.maps,
        "densities": args.densities,
        "seeds": args.seeds,
        "policies": args.policies,
        "fleet": bool(args.fleet),
        "penetrations": args.penetrations if args.fleet else [],
        "fleet_query_cap": args.fleet_query_cap if args.fleet else None,
        "duration_s": args.duration_s,
        "threshold": args.threshold,
        "runs": len(runs_df),
        "outputs": {
            "runs": str(out_dir / "sumo_hil_runs.csv"),
            "timeline": str(out_dir / "sumo_hil_timeline.csv"),
            "summary": str(ROOT / "results" / "tables" / f"sumo_hil_summary{suffix}.csv"),
            "latency": str(ROOT / "results" / "tables" / f"sumo_hil_latency{suffix}.csv"),
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
