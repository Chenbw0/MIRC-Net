from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

from .utils import write_json, write_text


CORE_FIELDS = ["case_id", "track_id", "frame_id", "timestamp_ms", "x", "y"]


@dataclass
class FieldMapping:
    mapping: Dict[str, str]
    missing_required: List[str]


FIELD_ALIASES = {
    "case_id": ["case_id", "case", "scenario_id", "scene_case", "recording_id"],
    "track_id": ["track_id", "agent_id", "vehicle_id", "object_id", "id"],
    "frame_id": ["frame_id", "frame", "timestep", "step"],
    "timestamp_ms": ["timestamp_ms", "time_ms", "timestamp", "time", "timestamp_s"],
    "agent_type": ["agent_type", "type", "object_type", "class", "category"],
    "x": ["x", "position_x", "center_x", "pos_x", "x_m", "xcoord", "x_center"],
    "y": ["y", "position_y", "center_y", "pos_y", "y_m", "ycoord", "y_center"],
    "vx": ["vx", "velocity_x", "vel_x", "v_x", "vx_mps"],
    "vy": ["vy", "velocity_y", "vel_y", "v_y", "vy_mps"],
    "psi_rad": ["psi_rad", "heading", "heading_rad", "yaw", "yaw_rad", "theta"],
    "length": ["length", "length_m", "vehicle_length"],
    "width": ["width", "width_m", "vehicle_width"],
}


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def infer_field_mapping(columns: Sequence[str]) -> FieldMapping:
    norm_to_original = {_norm_col(c): c for c in columns}
    mapping: Dict[str, str] = {}
    missing: List[str] = []
    for canonical, aliases in FIELD_ALIASES.items():
        found = None
        for alias in aliases:
            if _norm_col(alias) in norm_to_original:
                found = norm_to_original[_norm_col(alias)]
                break
        if found is not None:
            mapping[canonical] = found
        elif canonical in CORE_FIELDS:
            missing.append(canonical)
    return FieldMapping(mapping=mapping, missing_required=missing)


def discover_csv_files(data_root: Path) -> pd.DataFrame:
    records = []
    for path in sorted(data_root.rglob("*.csv")):
        rel_parts = [p.lower() for p in path.relative_to(data_root).parts]
        if "synthetic" in path.name.lower():
            split = "excluded_synthetic"
        elif "train" in rel_parts or path.name.lower().endswith("_train.csv"):
            split = "train"
        elif "val" in rel_parts or path.name.lower().endswith("_val.csv"):
            split = "val"
        elif any(p.startswith("test") for p in rel_parts) or "_obs" in path.name.lower():
            split = "test"
        else:
            split = "unassigned"
        scene = re.sub(r"_(train|val|obs)$", "", path.stem, flags=re.IGNORECASE)
        records.append(
            {
                "path": str(path),
                "name": path.name,
                "scene_id": scene,
                "split": split,
                "bytes": path.stat().st_size,
            }
        )
    return pd.DataFrame.from_records(records)


def _read_header(path: Path) -> List[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def scan_dataset(data_root: Path, cfg: Dict) -> Tuple[pd.DataFrame, List[Dict]]:
    files = discover_csv_files(data_root)
    schema_rows: List[Dict] = []
    for _, row in files.iterrows():
        path = Path(row["path"])
        try:
            cols = _read_header(path)
            field_mapping = infer_field_mapping(cols)
            schema_rows.append(
                {
                    "path": str(path),
                    "split": row["split"],
                    "scene_id": row["scene_id"],
                    "columns": cols,
                    "mapping": field_mapping.mapping,
                    "missing_required": field_mapping.missing_required,
                }
            )
        except Exception as exc:
            schema_rows.append(
                {
                    "path": str(path),
                    "split": row["split"],
                    "scene_id": row["scene_id"],
                    "columns": [],
                    "mapping": {},
                    "missing_required": CORE_FIELDS,
                    "error": repr(exc),
                }
            )
    return files, schema_rows


def _select_files(files: pd.DataFrame, split: str, limit: Optional[int]) -> pd.DataFrame:
    subset = files[(files["split"] == split)].sort_values(["scene_id", "name"])
    if limit is not None:
        subset = subset.head(int(limit))
    return subset


def _standardize_chunk(
    chunk: pd.DataFrame,
    mapping: Dict[str, str],
    split: str,
    scene_id: str,
    source_file: str,
    fps: float,
) -> pd.DataFrame:
    rename = {source: canonical for canonical, source in mapping.items() if source in chunk.columns}
    df = chunk.rename(columns=rename).copy()
    for optional in ["agent_type", "vx", "vy", "psi_rad", "length", "width"]:
        if optional not in df.columns:
            df[optional] = np.nan
    df["case_id"] = df["case_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["track_id"] = df["track_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    if "timestamp_ms" in df.columns:
        ts = pd.to_numeric(df["timestamp_ms"], errors="coerce")
        if ts.dropna().median() <= 1000 and "timestamp_ms" in mapping:
            df["timestamp_s"] = ts.astype(float)
        else:
            df["timestamp_s"] = ts.astype(float) / 1000.0
    else:
        df["timestamp_s"] = pd.to_numeric(df["frame_id"], errors="coerce").astype(float) / fps
    df["frame_id"] = pd.to_numeric(df["frame_id"], errors="coerce")
    for col in ["x", "y", "vx", "vy", "psi_rad", "length", "width"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["agent_type"] = df["agent_type"].fillna("unknown").astype(str)
    df["length"] = df["length"].fillna(4.7)
    df["width"] = df["width"].fillna(1.9)
    df["split"] = split
    df["scene_id"] = scene_id
    df["source_file"] = source_file
    df["global_case_id"] = df["split"] + "::" + df["scene_id"] + "::" + df["case_id"]
    return df[
        [
            "split",
            "scene_id",
            "source_file",
            "case_id",
            "global_case_id",
            "track_id",
            "frame_id",
            "timestamp_s",
            "agent_type",
            "x",
            "y",
            "vx",
            "vy",
            "psi_rad",
            "length",
            "width",
        ]
    ]


def read_limited_file(path: Path, split: str, scene_id: str, cfg: Dict, logger) -> pd.DataFrame:
    columns = _read_header(path)
    field_mapping = infer_field_mapping(columns)
    if field_mapping.missing_required:
        raise ValueError(f"{path} missing required fields: {field_mapping.missing_required}")
    usecols = sorted(set(field_mapping.mapping.values()))
    max_cases = cfg["data"].get("max_cases_per_file")
    chunksize = int(cfg["data"].get("chunksize") or 250000)
    fps = float(cfg["data"].get("fps") or 10)
    chunks: List[pd.DataFrame] = []
    keep_cases: Optional[set] = None
    seen_beyond = False
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
        if max_cases is not None:
            raw_case_col = field_mapping.mapping["case_id"]
            case_values = chunk[raw_case_col].astype(str).str.replace(r"\.0$", "", regex=True)
            if keep_cases is None:
                unique = list(dict.fromkeys(case_values.tolist()))
                keep_cases = set(unique[: int(max_cases)])
            mask = case_values.isin(keep_cases)
            if keep_cases and mask.any():
                chunks.append(_standardize_chunk(chunk.loc[mask], field_mapping.mapping, split, scene_id, path.name, fps))
            if keep_cases and (~mask).any() and len(keep_cases) >= int(max_cases):
                seen_beyond = True
            if seen_beyond and not mask.any():
                break
        else:
            chunks.append(_standardize_chunk(chunk, field_mapping.mapping, split, scene_id, path.name, fps))
    if not chunks:
        logger.warning("No rows loaded from %s", path)
        return pd.DataFrame()
    out = pd.concat(chunks, ignore_index=True)
    out = out.dropna(subset=["global_case_id", "track_id", "timestamp_s", "x", "y"])
    logger.info("Loaded %s rows from %s (%s/%s)", len(out), path.name, split, scene_id)
    return out


def load_raw_trajectories(data_root: Path, cfg: Dict, logger) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict]]:
    files, schemas = scan_dataset(data_root, cfg)
    valid = files[files["split"].isin(["train", "val", "test"])].copy()
    selected = []
    splits = ["train", "val"]
    if bool(cfg["data"].get("include_test_split", False)):
        splits.append("test")
    for split in splits:
        limit = cfg["data"].get("max_files_per_split", {}).get(split)
        selected.append(_select_files(valid, split, limit))
    selected_files = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()
    frames = []
    for _, row in selected_files.iterrows():
        frames.append(read_limited_file(Path(row["path"]), row["split"], row["scene_id"], cfg, logger))
    if not frames:
        raise RuntimeError("No real INTERACTION CSV files were loaded.")
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if df.empty:
        raise RuntimeError("Loaded trajectory table is empty.")
    return df, files, schemas


def compute_dynamics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["split", "global_case_id", "track_id", "timestamp_s"]).copy()
    if df["vx"].isna().all() or df["vy"].isna().all():
        grouped = df.groupby(["global_case_id", "track_id"], sort=False)
        dt = grouped["timestamp_s"].diff()
        df["vx"] = grouped["x"].diff() / dt
        df["vy"] = grouped["y"].diff() / dt
    df["vx"] = df["vx"].fillna(0.0)
    df["vy"] = df["vy"].fillna(0.0)
    df["speed_mps"] = np.hypot(df["vx"], df["vy"])
    missing_heading = df["psi_rad"].isna()
    df.loc[missing_heading, "psi_rad"] = np.arctan2(df.loc[missing_heading, "vy"], df.loc[missing_heading, "vx"])
    grouped = df.groupby(["global_case_id", "track_id"], sort=False)
    dt = grouped["timestamp_s"].diff().replace(0, np.nan)
    df["ax"] = grouped["vx"].diff() / dt
    df["ay"] = grouped["vy"].diff() / dt
    df["accel_mps2"] = grouped["speed_mps"].diff() / dt
    df["jerk_mps3"] = grouped["accel_mps2"].diff() / dt
    yaw_diff = grouped["psi_rad"].diff()
    yaw_diff = (yaw_diff + np.pi) % (2 * np.pi) - np.pi
    df["yaw_rate_rps"] = yaw_diff / dt
    for col in ["ax", "ay", "accel_mps2", "jerk_mps3", "yaw_rate_rps"]:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cosv = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cosv))


def _ray_intersection_pet(p1: np.ndarray, v1: np.ndarray, p2: np.ndarray, v2: np.ndarray, horizon: float = 8.0) -> Tuple[float, int]:
    mat = np.column_stack([v1, -v2])
    if abs(float(np.linalg.det(mat))) < 1e-6:
        return 99.0, 0
    try:
        t1, t2 = np.linalg.solve(mat, p2 - p1)
    except np.linalg.LinAlgError:
        return 99.0, 0
    if 0 <= t1 <= horizon and 0 <= t2 <= horizon:
        return float(abs(t1 - t2)), 1
    return 99.0, 0


def _pair_metrics(ego: pd.Series, nbr: pd.Series, cfg: Dict) -> Dict[str, float]:
    risk_cfg = cfg["risk"]
    p_e = np.array([ego["x"], ego["y"]], dtype=float)
    p_n = np.array([nbr["x"], nbr["y"]], dtype=float)
    v_e = np.array([ego["vx"], ego["vy"]], dtype=float)
    v_n = np.array([nbr["vx"], nbr["vy"]], dtype=float)
    a_e = np.array([ego["ax"], ego["ay"]], dtype=float)
    a_n = np.array([nbr["ax"], nbr["ay"]], dtype=float)
    r = p_n - p_e
    distance = float(np.linalg.norm(r))
    gap = max(distance - 0.5 * float(ego["length"] + nbr["length"]), 0.05)
    if distance > 1e-6:
        r_hat = r / distance
    else:
        r_hat = np.array([1.0, 0.0])
    rel_v = v_n - v_e
    gap_rate = float(np.dot(r_hat, rel_v))
    closing_speed = max(-gap_rate, 0.0)
    ttc = gap / closing_speed if closing_speed > 1e-4 else 99.0
    rel_a_los = float(np.dot(r_hat, a_n - a_e))
    mttc = 99.0
    if abs(rel_a_los) < 1e-6:
        if closing_speed > 1e-4:
            mttc = ttc
    else:
        roots = np.roots([0.5 * rel_a_los, gap_rate, gap])
        real_roots = [float(x.real) for x in roots if abs(x.imag) < 1e-6 and x.real > 0]
        if real_roots:
            mttc = min(real_roots)
    ego_heading = np.array([math.cos(float(ego["psi_rad"])), math.sin(float(ego["psi_rad"]))])
    longitudinal = float(np.dot(r, ego_heading))
    thw = 99.0
    if longitudinal > 0 and float(ego["speed_mps"]) > 1e-3:
        thw = max(longitudinal - 0.5 * float(ego["length"] + nbr["length"]), 0.05) / float(ego["speed_mps"])
    drac = (closing_speed ** 2) / (2.0 * gap) if closing_speed > 1e-4 else 0.0
    pet, path_crossing = _ray_intersection_pet(p_e, v_e, p_n, v_n, horizon=max(risk_cfg["tau_s"]))
    conflict_angle = _angle_between(v_e, v_n)
    dyn_safe = (
        float(ego["speed_mps"]) * float(risk_cfg["reaction_time_s"])
        + float(ego["speed_mps"]) ** 2 / (2.0 * float(risk_cfg["comfort_decel_mps2"]))
        - float(nbr["speed_mps"]) ** 2 / (2.0 * float(risk_cfg["comfort_decel_mps2"]))
        + float(risk_cfg["min_gap_m"])
    )
    dyn_safe = max(float(risk_cfg["min_gap_m"]), dyn_safe)
    safety_margin = gap - dyn_safe
    rel_speed = float(np.linalg.norm(rel_v))
    rel_accel = float(np.linalg.norm(a_n - a_e))
    near_miss = int(
        gap <= float(risk_cfg["near_miss_distance_m"])
        or (ttc <= float(risk_cfg["ttc_critical_s"]) and closing_speed > 0.5)
        or drac >= float(risk_cfg["drac_critical_mps2"])
    )
    ttc_score = max(0.0, min(1.0, (float(risk_cfg["ttc_warning_s"]) - ttc) / max(float(risk_cfg["ttc_warning_s"]), 1e-6)))
    mttc_score = max(0.0, min(1.0, (float(risk_cfg["ttc_warning_s"]) - mttc) / max(float(risk_cfg["ttc_warning_s"]), 1e-6)))
    pet_score = max(0.0, min(1.0, (2.5 - pet) / 2.5)) if path_crossing else 0.0
    drac_score = max(0.0, min(1.0, drac / float(risk_cfg["drac_critical_mps2"])))
    thw_score = max(0.0, min(1.0, (2.0 - thw) / 2.0)) if thw < 99 else 0.0
    distance_score = max(0.0, min(1.0, (10.0 - gap) / 10.0))
    safety_score = max(0.0, min(1.0, -safety_margin / max(dyn_safe, 1e-6)))
    conflict_score = 1.0 if conflict_angle >= float(risk_cfg["conflict_angle_deg"]) and path_crossing else 0.0
    pair_risk = float(
        np.clip(
            0.16 * ttc_score
            + 0.13 * mttc_score
            + 0.12 * pet_score
            + 0.14 * drac_score
            + 0.10 * thw_score
            + 0.11 * distance_score
            + 0.12 * safety_score
            + 0.06 * conflict_score
            + 0.06 * near_miss,
            0.0,
            1.0,
        )
    )
    return {
        "nbr_track_id": nbr["track_id"],
        "distance_m": distance,
        "gap_m": gap,
        "ttc_s": min(ttc, 99.0),
        "mttc_s": min(mttc, 99.0),
        "pet_s": min(pet, 99.0),
        "drac_mps2": drac,
        "thw_s": min(thw, 99.0),
        "dynamic_safety_distance_m": dyn_safe,
        "safety_margin_m": safety_margin,
        "relative_speed_mps": rel_speed,
        "relative_accel_mps2": rel_accel,
        "conflict_angle_deg": conflict_angle,
        "path_crossing": path_crossing,
        "near_miss_pair": near_miss,
        "pair_risk": pair_risk,
        "closing_speed_mps": closing_speed,
    }


def _risk_level(score: float, cfg: Dict) -> int:
    t0, t1, t2 = [float(x) for x in cfg["risk"]["rule_level_thresholds"]]
    if score >= t2:
        return 3
    if score >= t1:
        return 2
    if score >= t0:
        return 1
    return 0


def _history_features(case_df: pd.DataFrame, track_id: str, t: float, obs_len_s: float) -> Dict[str, float]:
    hist = case_df[
        (case_df["track_id"] == track_id)
        & (case_df["timestamp_s"] <= t)
        & (case_df["timestamp_s"] >= t - obs_len_s - 1e-6)
    ].sort_values("timestamp_s")
    if hist.empty:
        return {"history_s": 0.0}
    duration = float(hist["timestamp_s"].max() - hist["timestamp_s"].min())
    return {
        "history_s": duration,
        "hist_speed_mean": float(hist["speed_mps"].mean()),
        "hist_speed_max": float(hist["speed_mps"].max()),
        "hist_accel_min": float(hist["accel_mps2"].min()),
        "hist_accel_max": float(hist["accel_mps2"].max()),
        "hist_abs_yaw_rate_mean": float(hist["yaw_rate_rps"].abs().mean()),
        "hist_jerk_abs_max": float(hist["jerk_mps3"].abs().max()),
    }


def _frame_samples(case_df: pd.DataFrame, cfg: Dict) -> List[Dict]:
    samples: List[Dict] = []
    radius = float(cfg["data"]["neighbor_radius_m"])
    obs_len_s = float(cfg["data"]["obs_len_s"])
    min_history_s = float(cfg["data"].get("min_history_s") or obs_len_s)
    for t, frame in case_df.groupby("timestamp_s", sort=True):
        if len(frame) < 1:
            continue
        for _, ego in frame.iterrows():
            hist = _history_features(case_df, ego["track_id"], float(t), obs_len_s)
            if hist.get("history_s", 0.0) + 1e-6 < min_history_s:
                continue
            pair_rows = []
            for _, nbr in frame.iterrows():
                if str(nbr["track_id"]) == str(ego["track_id"]):
                    continue
                dist = math.hypot(float(nbr["x"] - ego["x"]), float(nbr["y"] - ego["y"]))
                if dist <= radius:
                    pair_rows.append(_pair_metrics(ego, nbr, cfg))
            if pair_rows:
                key = max(pair_rows, key=lambda x: x["pair_risk"])
                min_distance = min(x["distance_m"] for x in pair_rows)
                min_gap = min(x["gap_m"] for x in pair_rows)
                min_ttc = min(x["ttc_s"] for x in pair_rows)
                min_mttc = min(x["mttc_s"] for x in pair_rows)
                min_pet = min(x["pet_s"] for x in pair_rows)
                max_drac = max(x["drac_mps2"] for x in pair_rows)
                min_thw = min(x["thw_s"] for x in pair_rows)
                min_safety_margin = min(x["safety_margin_m"] for x in pair_rows)
                max_rel_speed = max(x["relative_speed_mps"] for x in pair_rows)
                max_rel_accel = max(x["relative_accel_mps2"] for x in pair_rows)
                max_conflict_angle = max(x["conflict_angle_deg"] for x in pair_rows)
                any_path_crossing = int(any(x["path_crossing"] for x in pair_rows))
                any_near_miss = int(any(x["near_miss_pair"] for x in pair_rows))
                pairwise_risk_contribution = max(x["pair_risk"] for x in pair_rows)
                key_risk_agent = str(key["nbr_track_id"])
            else:
                min_distance = 99.0
                min_gap = 99.0
                min_ttc = 99.0
                min_mttc = 99.0
                min_pet = 99.0
                max_drac = 0.0
                min_thw = 99.0
                min_safety_margin = 99.0
                max_rel_speed = 0.0
                max_rel_accel = 0.0
                max_conflict_angle = 0.0
                any_path_crossing = 0
                any_near_miss = 0
                pairwise_risk_contribution = 0.0
                key_risk_agent = ""
            hard_decel = int(float(ego["accel_mps2"]) <= -float(cfg["risk"]["hard_decel_mps2"]))
            hard_jerk = int(abs(float(ego["jerk_mps3"])) >= float(cfg["risk"]["hard_jerk_mps3"]))
            self_risk = 0.08 * hard_decel + 0.04 * hard_jerk + min(abs(float(ego["yaw_rate_rps"])) / 1.0, 1.0) * 0.04
            rule_score = float(np.clip(pairwise_risk_contribution + self_risk, 0.0, 1.0))
            row = {
                "sample_id": f"{ego['global_case_id']}::{ego['track_id']}::{float(t):.2f}",
                "split": ego["split"],
                "scene_id": ego["scene_id"],
                "source_file": ego["source_file"],
                "case_id": ego["case_id"],
                "global_case_id": ego["global_case_id"],
                "track_id": ego["track_id"],
                "timestamp_s": float(t),
                "agent_type": ego["agent_type"],
                "x": float(ego["x"]),
                "y": float(ego["y"]),
                "vx": float(ego["vx"]),
                "vy": float(ego["vy"]),
                "speed_mps": float(ego["speed_mps"]),
                "accel_mps2": float(ego["accel_mps2"]),
                "jerk_mps3": float(ego["jerk_mps3"]),
                "yaw_rate_rps": float(ego["yaw_rate_rps"]),
                "neighbor_count_50m": len(pair_rows),
                "min_distance_m": min_distance,
                "min_gap_m": min_gap,
                "ttc_s": min_ttc,
                "mttc_s": min_mttc,
                "pet_s": min_pet,
                "drac_mps2": max_drac,
                "thw_s": min_thw,
                "safety_margin_m": min_safety_margin,
                "relative_speed_mps": max_rel_speed,
                "relative_accel_mps2": max_rel_accel,
                "conflict_angle_deg": max_conflict_angle,
                "path_crossing": any_path_crossing,
                "near_miss": any_near_miss,
                "hard_decel": hard_decel,
                "hard_jerk": hard_jerk,
                "key_risk_agent": key_risk_agent,
                "pairwise_risk_contribution": pairwise_risk_contribution,
                "rule_risk_score": rule_score,
                "rule_risk_level": _risk_level(rule_score, cfg),
            }
            row.update(hist)
            samples.append(row)
    return samples


def _fit_data_driven_labels(samples: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    indicator_cols = [
        "min_gap_m",
        "ttc_s",
        "mttc_s",
        "pet_s",
        "drac_mps2",
        "thw_s",
        "safety_margin_m",
        "relative_speed_mps",
        "relative_accel_mps2",
        "conflict_angle_deg",
        "neighbor_count_50m",
        "speed_mps",
        "accel_mps2",
        "jerk_mps3",
        "yaw_rate_rps",
        "pairwise_risk_contribution",
    ]
    out = samples.copy()
    x = out[indicator_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    for col in ["ttc_s", "mttc_s", "pet_s", "thw_s", "min_gap_m", "safety_margin_m"]:
        x[col] = -np.minimum(x[col], 99.0)
    train_mask = out["split"].eq("train")
    if train_mask.sum() >= 20:
        scaler = MinMaxScaler()
        x_train = scaler.fit_transform(x.loc[train_mask])
        x_all = scaler.transform(x)
        iso = IsolationForest(
            n_estimators=100,
            contamination=float(cfg["risk"].get("data_driven_contamination") or 0.08),
            random_state=int(cfg["project"]["seed"]),
        )
        iso.fit(x_train)
        raw = -iso.decision_function(x_all)
    else:
        raw = out["rule_risk_score"].to_numpy()
    lo, hi = np.nanpercentile(raw, [1, 99])
    if hi <= lo:
        data_score = np.zeros_like(raw, dtype=float)
    else:
        data_score = np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
    out["data_driven_risk_score"] = data_score
    q = np.quantile(data_score[train_mask] if train_mask.any() else data_score, [0.60, 0.80, 0.93])
    out["data_driven_risk_level"] = np.select(
        [data_score >= q[2], data_score >= q[1], data_score >= q[0]], [3, 2, 1], default=0
    ).astype(int)
    out["current_surrogate_risk_score"] = np.clip(
        0.70 * out["rule_risk_score"] + 0.30 * out["data_driven_risk_score"], 0.0, 1.0
    )
    out["current_surrogate_risk_level"] = out["current_surrogate_risk_score"].map(lambda v: _risk_level(float(v), cfg)).astype(int)
    return out


def _assign_future_observed_labels(samples: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """Assign the supervised risk target from future observed outcomes only.

    Current TTC/DRAC/PET-derived quantities remain observable priors and rule baselines, but
    `risk_score`/`risk_level` are the maximum future observed event severity after time t.
    This separates labels from same-frame composite features and prevents direct score leakage.
    """

    out = samples.sort_values(["global_case_id", "track_id", "timestamp_s"]).copy()
    horizon = float(cfg["risk"].get("label_horizon_s") or cfg["risk"]["tau_s"][0])
    event_threshold = float(cfg["risk"].get("future_event_threshold") or cfg["risk"]["rule_level_thresholds"][1])
    out["observed_event_score"] = out["current_surrogate_risk_score"].astype(float)
    out["observed_event"] = (
        (out["observed_event_score"] >= event_threshold)
        | (out["near_miss"].astype(int) > 0)
        | (out["hard_decel"].astype(int) > 0)
    ).astype(int)
    out["future_observed_risk_score"] = 0.0
    out["future_observed_risk_level"] = 0
    out["future_observed_event"] = 0
    out["future_observed_time_s"] = np.nan
    out["label_horizon_s"] = horizon
    out["label_valid"] = 0

    for _, idx in out.groupby(["global_case_id", "track_id"], sort=False).groups.items():
        sub = out.loc[idx].sort_values("timestamp_s")
        times = sub["timestamp_s"].to_numpy(float)
        scores = sub["observed_event_score"].to_numpy(float)
        events = sub["observed_event"].to_numpy(bool)
        max_time = float(times.max()) if len(times) else 0.0
        for row_pos, row_idx in enumerate(sub.index):
            t0 = float(times[row_pos])
            full_valid = t0 + horizon <= max_time + 1e-6
            out.at[row_idx, "label_valid"] = int(full_valid)
            future_mask = (times > t0 + 1e-6) & (times <= t0 + horizon + 1e-6)
            if not future_mask.any():
                continue
            future_scores = scores[future_mask]
            max_score = float(np.max(future_scores)) if len(future_scores) else 0.0
            future_positions = np.where(future_mask)[0]
            best_rel = int(np.argmax(future_scores)) if len(future_scores) else 0
            best_pos = int(future_positions[best_rel]) if len(future_positions) else row_pos
            future_events = np.where(future_mask & events)[0]
            out.at[row_idx, "future_observed_risk_score"] = max_score
            out.at[row_idx, "future_observed_risk_level"] = _risk_level(max_score, cfg)
            if len(future_events) > 0:
                out.at[row_idx, "future_observed_event"] = 1
                out.at[row_idx, "future_observed_time_s"] = float(times[future_events[0]] - t0)
            else:
                out.at[row_idx, "future_observed_time_s"] = float(times[best_pos] - t0)

    out["risk_score"] = out["future_observed_risk_score"].astype(float)
    out["risk_level"] = out["future_observed_risk_level"].astype(int)
    out["risk_event"] = ((out["risk_level"] >= 2) | (out["future_observed_event"] > 0)).astype(int)
    return out


def _add_warning_labels(samples: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    out = samples.sort_values(["global_case_id", "track_id", "timestamp_s"]).copy()
    tau_values = [float(x) for x in cfg["risk"]["tau_s"]]
    for tau in tau_values:
        out[f"warning_label_tau_{tau:g}s"] = 0
        out[f"warning_valid_tau_{tau:g}s"] = 0
        out[f"lead_time_tau_{tau:g}s"] = np.nan
    for _, idx in out.groupby(["global_case_id", "track_id"], sort=False).groups.items():
        sub = out.loc[idx].sort_values("timestamp_s")
        times = sub["timestamp_s"].to_numpy()
        event_col = "observed_event" if "observed_event" in sub.columns else "risk_event"
        events = sub[event_col].to_numpy().astype(bool)
        max_time = float(times.max()) if len(times) else 0.0
        for row_pos, row_idx in enumerate(sub.index):
            t0 = float(times[row_pos])
            for tau in tau_values:
                label_col = f"warning_label_tau_{tau:g}s"
                valid_col = f"warning_valid_tau_{tau:g}s"
                lead_col = f"lead_time_tau_{tau:g}s"
                full_valid = t0 + tau <= max_time + 1e-6
                if full_valid:
                    out.at[row_idx, valid_col] = 1
                future_mask = (times > t0 + 1e-6) & (times <= t0 + tau + 1e-6)
                event_positions = np.where(future_mask & events)[0]
                if len(event_positions) > 0:
                    out.at[row_idx, label_col] = 1
                    out.at[row_idx, lead_col] = float(times[event_positions[0]] - t0)
    return out


def _cap_samples(samples: pd.DataFrame, cfg: Dict, logger) -> pd.DataFrame:
    capped = []
    limits = cfg["data"].get("max_samples_per_split", {}) or {}
    for split, sub in samples.groupby("split", sort=False):
        limit = limits.get(split)
        if limit is not None and len(sub) > int(limit):
            if "label_valid" in sub.columns:
                valid = sub[pd.to_numeric(sub["label_valid"], errors="coerce").fillna(0).astype(int).eq(1)]
                invalid = sub.drop(valid.index)
                if len(valid) >= int(limit):
                    picked = valid.sample(n=int(limit), random_state=int(cfg["project"]["seed"]))
                else:
                    rest = int(limit) - len(valid)
                    filler = invalid.sample(n=min(rest, len(invalid)), random_state=int(cfg["project"]["seed"])) if rest > 0 else invalid.iloc[0:0]
                    picked = pd.concat([valid, filler], ignore_index=False)
            else:
                picked = sub.sample(n=int(limit), random_state=int(cfg["project"]["seed"]))
            capped.append(picked.sort_values("timestamp_s"))
            logger.info("Capped %s samples from %s to %s", split, len(sub), limit)
        else:
            capped.append(sub)
    return pd.concat(capped, ignore_index=True)


def build_samples(data_root: Path, cfg: Dict, dirs: Dict[str, Path], logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw, files, schemas = load_raw_trajectories(data_root, cfg, logger)
    raw = compute_dynamics(raw)
    sample_rows: List[Dict] = []
    case_stats = []
    for case_id, case_df in raw.groupby("global_case_id", sort=False):
        duration = float(case_df["timestamp_s"].max() - case_df["timestamp_s"].min())
        case_stats.append(
            {
                "global_case_id": case_id,
                "split": case_df["split"].iloc[0],
                "scene_id": case_df["scene_id"].iloc[0],
                "duration_s": duration,
                "agents": int(case_df["track_id"].nunique()),
                "frames": int(case_df["timestamp_s"].nunique()),
            }
        )
        sample_rows.extend(_frame_samples(case_df, cfg))
    if not sample_rows:
        raise RuntimeError("No samples were generated from real data. Check obs_len_s/min_history_s and dataset horizon.")
    samples = pd.DataFrame.from_records(sample_rows)
    samples = _fit_data_driven_labels(samples, cfg)
    samples = _assign_future_observed_labels(samples, cfg)
    samples = _add_warning_labels(samples, cfg)
    samples = _cap_samples(samples, cfg, logger)
    events = samples[(samples["risk_event"] > 0) & (samples["label_valid"] > 0)].copy()
    events = events.sort_values(["risk_level", "risk_score"], ascending=False)
    cache_dir = dirs["cache"]
    samples.to_csv(cache_dir / "samples.csv", index=False)
    events.to_csv(cache_dir / "risk_events.csv", index=False)
    pd.DataFrame(case_stats).to_csv(cache_dir / "case_stats.csv", index=False)
    files.to_csv(cache_dir / "file_inventory.csv", index=False)
    write_json(cache_dir / "schemas.json", {"schemas": schemas})
    write_data_report(dirs["docs"] / "data_report.md", data_root, files, schemas, pd.DataFrame(case_stats), samples, cfg)
    write_risk_label_report(dirs["docs"] / "risk_label_report.md", samples, events, cfg)
    return samples, events


def write_data_report(
    path: Path,
    data_root: Path,
    files: pd.DataFrame,
    schemas: List[Dict],
    case_stats: pd.DataFrame,
    samples: pd.DataFrame,
    cfg: Dict,
) -> None:
    split_counts = files.groupby("split").size().to_dict() if not files.empty else {}
    loaded_counts = samples.groupby("split").size().to_dict() if not samples.empty else {}
    duration_desc = case_stats["duration_s"].describe().to_dict() if not case_stats.empty else {}
    tau_values = [float(x) for x in cfg["risk"]["tau_s"]]
    validity_lines = []
    for tau in tau_values:
        col = f"warning_valid_tau_{tau:g}s"
        validity = float(samples[col].mean()) if col in samples and len(samples) else 0.0
        validity_lines.append(f"- tau={tau:g}s full future validity: {validity:.3f}")
    schema_lines = []
    for row in schemas[:20]:
        schema_lines.append(
            f"- `{Path(row['path']).name}` split={row.get('split')} mapping={row.get('mapping')} missing={row.get('missing_required')}"
        )
    text = f"""# 鏁版嵁鎺㈡煡涓庨澶勭悊鎶ュ憡

鏁版嵁鏍圭洰褰曪細`{data_root}`

## 鏂囦欢鎵弿

- CSV split counts: `{split_counts}`
- synthetic 鏂囦欢琚帓闄わ紝涓嶅弬涓庤缁冦€佽瘎浼版垨闂幆銆?
## 瀛楁鏄犲皠

瀛楁鏄犲皠鎸夊垪鍚嶅綊涓€鍖栧拰鍚屼箟瀛楁鑷姩鎺ㄦ柇锛涙牳蹇冨瓧娈电己澶辨椂鐩存帴澶辫触銆?
{chr(10).join(schema_lines)}

## 鐪熷疄 case 鏃跺煙

- case duration summary: `{duration_desc}`
- 閰嶇疆 obs_len={cfg['data']['obs_len_s']}s, future_len={cfg['data']['future_len_s']}s, fps={cfg['data']['fps']}Hz銆?- INTERACTION 褰撳墠鏁版嵁鐗堟湰鐨勫鏁?case 绾?4s锛涘洜姝ゅ畬鏁?3s 鍘嗗彶鍔?8s 鏈潵鍦ㄨ鏁版嵁涓婁笉鍙悓鏃舵弧瓒炽€傚伐绋嬩繚鐣?8s 澶氭椂闂村昂搴﹂厤缃紝浣嗛€愭牱鏈褰?future validity锛屼笉琛ラ€犳湭鏉ャ€?
## 鏍锋湰涓庣紦瀛?
- loaded sample counts: `{loaded_counts}`
- cache: `results/cache/samples.csv`, `results/cache/risk_events.csv`, `results/cache/case_stats.csv`

## 澶氭椂闂村昂搴﹀彲瑙傛祴鎬?
{chr(10).join(validity_lines)}

## 棰勫鐞?
宸插畬鎴愭竻娲椼€佹帓搴忋€侀€熷害/鍔犻€熷害/jerk/yaw_rate 璁＄畻銆?0m 閭昏溅鎼滅储銆佸姩鎬佷氦浜掑浘杈圭壒寰佽仛鍚堛€俿cene/case 鐢?`scene_id::case_id` 缁勬垚锛岄伩鍏嶈法鏂囦欢 case_id 閲嶅銆?"""
    write_text(path, text)


def _write_risk_label_report_final(path: Path, samples: pd.DataFrame, events: pd.DataFrame, cfg: Dict) -> None:
    level_counts = samples["risk_level"].value_counts().sort_index().to_dict()
    rule_counts = samples["rule_risk_level"].value_counts().sort_index().to_dict()
    data_counts = samples["data_driven_risk_level"].value_counts().sort_index().to_dict()
    agreement = float((samples["rule_risk_level"] == samples["data_driven_risk_level"]).mean()) if len(samples) else 0.0
    label_valid_rate = float(samples["label_valid"].mean()) if "label_valid" in samples and len(samples) else 0.0
    cols = [
        "ttc_s",
        "mttc_s",
        "pet_s",
        "drac_mps2",
        "thw_s",
        "min_distance_m",
        "safety_margin_m",
        "current_surrogate_risk_score",
        "future_observed_risk_score",
        "risk_score",
    ]
    metric_summary = samples[[c for c in cols if c in samples.columns]].describe().to_markdown()
    text = f"""# Risk Label Report

## Effective Protocol

The supervised label is future-observed risk. Same-frame surrogate quantities remain available for rule baselines and interpretable priors, but they are not used as the learned target.

`rule_risk_score` and `data_driven_risk_score` form `current_surrogate_risk_score` only for observed-event detection. The learned `risk_score`/`risk_level` is the maximum event severity after time `t` within the configured label horizon. Training and validation use only `label_valid=1`, so no unobserved future is fabricated.

## Distribution

- final future risk level counts: `{level_counts}`
- current rule-based level counts: `{rule_counts}`
- current data-driven level counts: `{data_counts}`
- current rule/data-driven exact level agreement: `{agreement:.3f}`
- future-label valid rate: `{label_valid_rate:.3f}`
- future risk event rows: `{len(events)}`
- label horizon: `{cfg['risk'].get('label_horizon_s', cfg['risk']['tau_s'][0])}` seconds

## Metric Summary

{metric_summary}

## Multi-Horizon Warning Labels

`warning_label_tau` indicates whether an observed event occurs in `(t,t+tau]`; `warning_valid_tau` indicates complete future coverage; `lead_time_tau` is the first-event lead time.
"""
    write_text(path, text)


write_risk_label_report = _write_risk_label_report_final

