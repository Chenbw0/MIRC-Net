from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List

import numpy as np
import pandas as pd

from .models import run_ablations, run_experiments
from .qualitative import run_qualitative
from .reporting import make_result_figures, write_paper_summary
from .utils import write_json, write_text


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _risk_level(score: float, cfg: Dict) -> int:
    t0, t1, t2 = [float(x) for x in cfg["risk"]["rule_level_thresholds"]]
    if score >= t2:
        return 3
    if score >= t1:
        return 2
    if score >= t0:
        return 1
    return 0


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def _history_state(history: np.ndarray, mask: np.ndarray, fps: float) -> Dict:
    valid = history[mask.astype(bool)]
    dt = 1.0 / max(float(fps), 1e-6)
    if len(valid) == 0:
        pos = np.zeros(2, dtype=float)
        vel = np.zeros(2, dtype=float)
        speeds = np.zeros(1, dtype=float)
        acc = np.zeros(1, dtype=float)
        yaw_rate = np.zeros(1, dtype=float)
    elif len(valid) == 1:
        pos = valid[-1].astype(float)
        vel = np.zeros(2, dtype=float)
        speeds = np.zeros(1, dtype=float)
        acc = np.zeros(1, dtype=float)
        yaw_rate = np.zeros(1, dtype=float)
    else:
        pos = valid[-1].astype(float)
        velocities = np.diff(valid, axis=0) / dt
        vel = velocities[-1].astype(float)
        speeds = np.linalg.norm(velocities, axis=1)
        acc = np.diff(speeds) / dt if len(speeds) > 1 else np.zeros(1, dtype=float)
        headings = np.arctan2(velocities[:, 1], velocities[:, 0])
        yaw_rate = np.diff(np.unwrap(headings)) / dt if len(headings) > 1 else np.zeros(1, dtype=float)
    jerk = np.diff(acc) / dt if len(acc) > 1 else np.zeros(1, dtype=float)
    return {
        "pos": pos,
        "vel": vel,
        "history_s": max((len(valid) - 1) / max(float(fps), 1e-6), 0.0),
        "speed_mps": float(np.linalg.norm(vel)),
        "accel_mps2": float(acc[-1]) if len(acc) else 0.0,
        "jerk_mps3": float(jerk[-1]) if len(jerk) else 0.0,
        "yaw_rate_rps": float(yaw_rate[-1]) if len(yaw_rate) else 0.0,
        "hist_speed_mean": float(np.mean(speeds)) if len(speeds) else 0.0,
        "hist_speed_max": float(np.max(speeds)) if len(speeds) else 0.0,
        "hist_accel_min": float(np.min(acc)) if len(acc) else 0.0,
        "hist_accel_max": float(np.max(acc)) if len(acc) else 0.0,
        "hist_abs_yaw_rate_mean": float(np.mean(np.abs(yaw_rate))) if len(yaw_rate) else 0.0,
        "hist_jerk_abs_max": float(np.max(np.abs(jerk))) if len(jerk) else 0.0,
    }


def _pair_summary(ego: Dict, neighbors: List[Dict], cfg: Dict, radius: float) -> Dict:
    if not neighbors:
        return {
            "neighbor_count_50m": 0,
            "min_distance_m": 99.0,
            "min_gap_m": 99.0,
            "ttc_s": 99.0,
            "mttc_s": 99.0,
            "pet_s": 99.0,
            "drac_mps2": 0.0,
            "thw_s": 99.0,
            "safety_margin_m": 99.0,
            "relative_speed_mps": 0.0,
            "relative_accel_mps2": 0.0,
            "conflict_angle_deg": 0.0,
            "path_crossing": 0,
            "near_miss": 0,
            "key_risk_agent": "",
            "pairwise_risk_contribution": 0.0,
        }
    rows = []
    for nbr in neighbors:
        r = nbr["pos"] - ego["pos"]
        distance = float(np.linalg.norm(r))
        if distance > radius:
            continue
        gap = max(distance - 4.7, 0.05)
        r_hat = r / max(distance, 1e-6)
        rel_v = nbr["vel"] - ego["vel"]
        closing = max(-float(np.dot(r_hat, rel_v)), 0.0)
        ttc = gap / closing if closing > 1e-4 else 99.0
        drac = closing**2 / (2.0 * gap) if closing > 1e-4 else 0.0
        ego_speed = max(float(np.linalg.norm(ego["vel"])), 1e-6)
        heading = ego["vel"] / ego_speed
        longitudinal = float(np.dot(r, heading))
        thw = (max(longitudinal - 4.7, 0.05) / ego_speed) if longitudinal > 0 else 99.0
        conflict_angle = _angle_between(ego["vel"], nbr["vel"])
        safe = ego_speed * 1.5 + ego_speed**2 / 6.0 + float(cfg["risk"]["min_gap_m"])
        safety_margin = gap - safe
        ttc_score = np.clip((3.0 - min(ttc, 99.0)) / 3.0, 0.0, 1.0)
        drac_score = np.clip(drac / float(cfg["risk"]["drac_critical_mps2"]), 0.0, 1.0)
        distance_score = np.clip((10.0 - gap) / 10.0, 0.0, 1.0)
        safety_score = np.clip(-safety_margin / max(safe, 1e-6), 0.0, 1.0)
        near = int(gap <= float(cfg["risk"]["near_miss_distance_m"]))
        pair_risk = float(np.clip(0.28 * ttc_score + 0.26 * drac_score + 0.24 * distance_score + 0.16 * safety_score + 0.06 * near, 0.0, 1.0))
        rows.append(
            {
                "track_id": nbr["track_id"],
                "distance_m": distance,
                "gap_m": gap,
                "ttc_s": min(ttc, 99.0),
                "drac_mps2": drac,
                "thw_s": min(thw, 99.0),
                "safety_margin_m": safety_margin,
                "relative_speed_mps": float(np.linalg.norm(rel_v)),
                "conflict_angle_deg": conflict_angle,
                "near_miss": near,
                "pair_risk": pair_risk,
            }
        )
    if not rows:
        return _pair_summary(ego, [], cfg, radius)
    key = max(rows, key=lambda row: row["pair_risk"])
    return {
        "neighbor_count_50m": len(rows),
        "min_distance_m": min(row["distance_m"] for row in rows),
        "min_gap_m": min(row["gap_m"] for row in rows),
        "ttc_s": min(row["ttc_s"] for row in rows),
        "mttc_s": min(row["ttc_s"] for row in rows),
        "pet_s": 99.0,
        "drac_mps2": max(row["drac_mps2"] for row in rows),
        "thw_s": min(row["thw_s"] for row in rows),
        "safety_margin_m": min(row["safety_margin_m"] for row in rows),
        "relative_speed_mps": max(row["relative_speed_mps"] for row in rows),
        "relative_accel_mps2": 0.0,
        "conflict_angle_deg": max(row["conflict_angle_deg"] for row in rows),
        "path_crossing": int(max(row["conflict_angle_deg"] for row in rows) >= float(cfg["risk"]["conflict_angle_deg"])),
        "near_miss": int(any(row["near_miss"] for row in rows)),
        "key_risk_agent": str(key["track_id"]),
        "pairwise_risk_contribution": float(key["pair_risk"]),
    }


def _future_risk(ego_future: np.ndarray, ego_mask: np.ndarray, nbr_future: np.ndarray, nbr_mask: np.ndarray, steps: int, cfg: Dict) -> float:
    if steps <= 0 or len(ego_future) < steps or not bool(np.all(ego_mask[:steps])):
        return 0.0
    best = 0.0
    near_miss_dist = float(cfg["risk"]["near_miss_distance_m"])
    for k in range(steps):
        active = nbr_mask[:, k].astype(bool) if nbr_mask.size else np.zeros(0, dtype=bool)
        if not active.any():
            continue
        dists = np.linalg.norm(nbr_future[active, k, :] - ego_future[k, :], axis=1)
        gap = float(np.min(dists) - 4.7)
        gap_score = float(np.clip((8.0 - gap) / 8.0, 0.0, 1.0))
        near_score = 1.0 if gap <= near_miss_dist else 0.0
        best = max(best, float(np.clip(0.78 * gap_score + 0.22 * near_score, 0.0, 1.0)))
    return best


def _iter_cache_split(cache_root: Path, split: str, limit: int) -> Iterator[Dict]:
    import torch

    index_path = cache_root / split / "index.json"
    with index_path.open("r", encoding="utf-8") as f:
        index = json.load(f)
    if limit:
        index = index[: int(limit)]
    by_shard: Dict[str, List[Dict]] = defaultdict(list)
    for item in index:
        by_shard[item["shard"]].append(item)
    for shard_name, items in sorted(by_shard.items()):
        shard = torch.load(cache_root / split / shard_name, map_location="cpu")
        for item in items:
            yield shard[int(item["offset"])]


def _sample_rows(sample: Dict, split: str, cfg: Dict) -> List[Dict]:
    fps = float(cfg["av2"].get("fps") or 10)
    tau_values = [float(x) for x in cfg["risk"]["tau_s"]]
    primary_tau = float(cfg["risk"].get("label_horizon_s") or tau_values[0])
    radius = float(cfg["av2"].get("neighbor_radius_m") or cfg["data"].get("neighbor_radius_m") or 60.0)
    history = _as_numpy(sample["history_positions"]).astype(float)
    future = _as_numpy(sample["future_positions"]).astype(float)
    history_mask = _as_numpy(sample["history_mask"]).astype(bool)
    future_mask = _as_numpy(sample["future_mask"]).astype(bool)
    agent_mask = _as_numpy(sample["agent_mask"]).astype(bool)
    scored_mask = _as_numpy(sample.get("scored_mask", sample.get("target_mask"))).astype(bool)
    agent_ids = [str(x) for x in sample["agent_ids"]]
    states = []
    for i in range(len(agent_ids)):
        if not agent_mask[i] or not history_mask[i].any():
            states.append(None)
            continue
        state = _history_state(history[i], history_mask[i], fps)
        state["track_id"] = agent_ids[i]
        state["idx"] = i
        states.append(state)
    candidate_indices = [i for i in range(len(agent_ids)) if agent_mask[i] and scored_mask[i] and states[i] is not None]
    max_agents = int(cfg["av2"].get("max_agents_per_scenario") or 6)
    rows: List[Dict] = []
    for rank, i in enumerate(candidate_indices[:max_agents]):
        ego = states[i]
        neighbors = [state for j, state in enumerate(states) if j != i and state is not None]
        pair = _pair_summary(ego, neighbors, cfg, radius)
        rule_score = float(np.clip(pair["pairwise_risk_contribution"], 0.0, 1.0))
        future_scores = {}
        valid = {}
        nbr_indices = [j for j in range(len(states)) if j != i and states[j] is not None]
        nbr_future = future[nbr_indices] if nbr_indices else np.zeros((0, future.shape[1], 2), dtype=float)
        nbr_future_mask = future_mask[nbr_indices] if nbr_indices else np.zeros((0, future.shape[1]), dtype=bool)
        for tau in tau_values:
            steps = int(round(tau * fps))
            valid[tau] = int(steps <= future.shape[1] and bool(np.all(future_mask[i, :steps])))
            future_scores[tau] = _future_risk(future[i], future_mask[i], nbr_future, nbr_future_mask, steps, cfg) if valid[tau] else 0.0
        primary_score = float(future_scores.get(primary_tau, 0.0))
        row = {
            "sample_id": f"av2::{split}::{sample['scenario_id']}::{agent_ids[i]}",
            "split": split,
            "scene_id": str(sample.get("city_name", "av2")),
            "source_file": "av2_serialized_cache",
            "case_id": str(sample["scenario_id"]),
            "global_case_id": f"av2::{split}::{sample['scenario_id']}",
            "track_id": agent_ids[i],
            "timestamp_s": 0.0,
            "agent_type": str(int(_as_numpy(sample["agent_type"])[i])) if "agent_type" in sample else "unknown",
            "x": float(ego["pos"][0]),
            "y": float(ego["pos"][1]),
            "vx": float(ego["vel"][0]),
            "vy": float(ego["vel"][1]),
            "speed_mps": ego["speed_mps"],
            "accel_mps2": ego["accel_mps2"],
            "jerk_mps3": ego["jerk_mps3"],
            "yaw_rate_rps": ego["yaw_rate_rps"],
            **{k: ego[k] for k in ["history_s", "hist_speed_mean", "hist_speed_max", "hist_accel_min", "hist_accel_max", "hist_abs_yaw_rate_mean", "hist_jerk_abs_max"]},
            **pair,
            "hard_decel": int(ego["accel_mps2"] <= -float(cfg["risk"]["hard_decel_mps2"])),
            "hard_jerk": int(abs(ego["jerk_mps3"]) >= float(cfg["risk"]["hard_jerk_mps3"])),
            "rule_risk_score": rule_score,
            "rule_risk_level": _risk_level(rule_score, cfg),
            "data_driven_risk_score": 0.0,
            "data_driven_risk_level": 0,
            "current_surrogate_risk_score": rule_score,
            "current_surrogate_risk_level": _risk_level(rule_score, cfg),
            "observed_event_score": rule_score,
            "observed_event": int(rule_score >= float(cfg["risk"].get("future_event_threshold") or 0.50)),
            "future_observed_risk_score": primary_score,
            "future_observed_risk_level": _risk_level(primary_score, cfg),
            "future_observed_event": int(primary_score >= float(cfg["risk"].get("future_event_threshold") or 0.50)),
            "future_observed_time_s": np.nan,
            "label_horizon_s": primary_tau,
            "label_valid": int(valid.get(primary_tau, 0)),
            "risk_score": primary_score,
            "risk_level": _risk_level(primary_score, cfg),
            "risk_event": int(primary_score >= float(cfg["risk"].get("future_event_threshold") or 0.50)),
            "av2_cache_sample_risk_score": float(_as_numpy(sample.get("sample_risk_score", 0.0))),
            "av2_agent_rank": rank,
        }
        for tau in tau_values:
            label = int(future_scores[tau] >= float(cfg["risk"].get("future_event_threshold") or 0.50)) if valid[tau] else 0
            row[f"warning_label_tau_{tau:g}s"] = label
            row[f"warning_valid_tau_{tau:g}s"] = int(valid[tau])
            row[f"lead_time_tau_{tau:g}s"] = tau if label else np.nan
        rows.append(row)
    return rows


def build_av2_supplement_samples(cfg: Dict, dirs: Dict[str, Path], logger) -> pd.DataFrame:
    cache_root = Path(cfg["av2"]["serialized_cache_root"])
    if not cache_root.exists():
        raise FileNotFoundError(cache_root)
    rows: List[Dict] = []
    limits = {"train": int(cfg["av2"].get("max_train_samples") or 0), "val": int(cfg["av2"].get("max_val_samples") or 0)}
    for split in ["train", "val"]:
        for sample in _iter_cache_split(cache_root, split, limits[split]):
            rows.extend(_sample_rows(sample, split, cfg))
        logger.info("Loaded AV2 %s supplement rows so far: %s", split, len(rows))
    if not rows:
        raise RuntimeError("No AV2 supplement rows were generated from the serialized cache.")
    out = pd.DataFrame.from_records(rows)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    av2_cache = dirs["cache"] / "av2"
    av2_cache.mkdir(parents=True, exist_ok=True)
    out.to_csv(av2_cache / "samples.csv", index=False)
    write_json(
        dirs["docs"] / "av2_supplement_manifest.json",
        {
            "cache_root": str(cache_root),
            "rows": int(len(out)),
            "scenarios": int(out["global_case_id"].nunique()),
            "split_counts": out.groupby("split").size().to_dict(),
        },
    )
    write_text(
        dirs["docs"] / "av2_supplement_report.md",
        "# AV2 Supplement Report\n\n"
        f"- cache root: `{cache_root}`\n"
        f"- rows: `{len(out)}`\n"
        f"- scenarios: `{out['global_case_id'].nunique()}`\n"
        f"- split counts: `{out.groupby('split').size().to_dict()}`\n"
        "- labels: future observed minimum-gap event severity from AV2 history/future tensors; cached `sample_risk_score` is recorded for audit only and is not used as the supervised target.\n",
    )
    return out


def run_av2_supplement(cfg: Dict, dirs: Dict[str, Path], logger) -> Dict:
    av2_dirs = dict(dirs)
    av2_dirs["cache"] = dirs["cache"] / "av2"
    av2_dirs["tables"] = dirs["tables"] / "av2"
    av2_dirs["figures"] = dirs["figures"] / "av2"
    for key in ["cache", "tables", "figures"]:
        av2_dirs[key].mkdir(parents=True, exist_ok=True)
    samples = build_av2_supplement_samples(cfg, dirs, logger)
    main, warning, predictions = run_experiments(samples, cfg, av2_dirs, logger)
    ablation = run_ablations(samples, cfg, av2_dirs, logger)
    run_qualitative(samples, predictions, cfg, av2_dirs, logger)
    make_result_figures(av2_dirs, main, warning, ablation, None)
    write_paper_summary(
        av2_dirs,
        main,
        warning,
        ablation,
        None,
        "av2_supplement_completed",
        output_filename="av2_paper_result_summary.md",
        dataset_label="Argoverse 2 supplemental validation",
        claim_note=(
            "AV2 is used as supplemental validation for risk cognition/warning transfer. "
            "It should support Macro-F1/accuracy generalization and near-top calibrated "
            "probability evidence, not an all-metric AV2 dominance claim."
        ),
    )
    return {
        "samples": int(len(samples)),
        "main_rows": int(len(main)),
        "warning_rows": int(len(warning)),
        "ablation_rows": int(len(ablation)),
        "tables": str(av2_dirs["tables"]),
        "figures": str(av2_dirs["figures"]),
    }
