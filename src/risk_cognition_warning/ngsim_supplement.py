from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from .data import _add_warning_labels, _assign_future_observed_labels, _cap_samples, _fit_data_driven_labels, _frame_samples, compute_dynamics
from .models import run_experiments
from .reporting import write_paper_summary
from .utils import write_json, write_text


FT_TO_M = 0.3048


def _ngsim_cfg(cfg: Dict) -> Dict:
    defaults = {
        "root": "E:/dataset/NGSIM",
        "window_s": 20.0,
        "frame_stride": 5,
        "max_windows_per_file": 18,
        "val_every": 5,
        "chunksize": 250000,
        "run_ablations": False,
    }
    merged = dict(defaults)
    merged.update(cfg.get("ngsim", {}) or {})
    return merged


def _source_members(root: Path) -> List[Tuple[str, str, bytes | Path]]:
    """Return (location, member_name, payload) for the downloaded NGSIM CSVs."""

    sources: List[Tuple[str, str, bytes | Path]] = []
    lank = root / "lankershim" / "Lankershim-Boulevard-LosAngeles-CA.zip"
    if lank.exists():
        sources.append(("lankershim", "NGSIM__Lankershim_Vehicle_Trajectories.csv", lank))

    us101 = root / "us101" / "US-101-LosAngeles-CA.zip"
    if us101.exists():
        with zipfile.ZipFile(us101) as outer:
            nested = outer.read("us-101-vehicle-trajectory-data.zip")
        with zipfile.ZipFile(io.BytesIO(nested)) as inner:
            for name in inner.namelist():
                if name.lower().endswith(".csv"):
                    sources.append(("us101", name, nested))
    return sources


def _open_member(payload: bytes | Path, member: str):
    if isinstance(payload, Path):
        zf = zipfile.ZipFile(payload)
        return zf, zf.open(member)
    zf = zipfile.ZipFile(io.BytesIO(payload))
    return zf, zf.open(member)


def _normalise_columns(columns: Iterable[str]) -> Dict[str, str]:
    lookup = {str(c).strip().lower(): c for c in columns}
    mapping = {
        "vehicle_id": lookup.get("vehicle_id"),
        "frame_id": lookup.get("frame_id"),
        "global_time": lookup.get("global_time"),
        "local_x": lookup.get("local_x"),
        "local_y": lookup.get("local_y"),
        "v_length": lookup.get("v_length"),
        "v_width": lookup.get("v_width"),
        "v_class": lookup.get("v_class"),
    }
    missing = [k for k, v in mapping.items() if v is None]
    if missing:
        raise ValueError(f"NGSIM member is missing required columns: {missing}")
    return mapping


def _standardize_ngsim_chunk(
    chunk: pd.DataFrame,
    mapping: Dict[str, str],
    location: str,
    member: str,
    cfg: Dict,
) -> pd.DataFrame:
    ncfg = _ngsim_cfg(cfg)
    fps = float(cfg["data"].get("fps") or 10)
    window_frames = max(int(round(float(ncfg["window_s"]) * fps)), 1)
    frame_stride = max(int(ncfg["frame_stride"]), 1)
    max_windows = int(ncfg["max_windows_per_file"])
    val_every = max(int(ncfg["val_every"]), 2)

    frame = pd.to_numeric(chunk[mapping["frame_id"]], errors="coerce")
    vehicle = pd.to_numeric(chunk[mapping["vehicle_id"]], errors="coerce")
    keep = frame.notna() & vehicle.notna() & (frame.astype("int64") % frame_stride == 0)
    window_idx = (frame // window_frames).astype("Int64")
    keep &= window_idx.notna() & (window_idx.astype("int64") < max_windows)
    if not keep.any():
        return pd.DataFrame()

    sub = chunk.loc[keep].copy()
    frame = pd.to_numeric(sub[mapping["frame_id"]], errors="coerce").astype("int64")
    vehicle = pd.to_numeric(sub[mapping["vehicle_id"]], errors="coerce").astype("int64")
    window_idx = (frame // window_frames).astype("int64")
    split = np.where((window_idx + 1) % val_every == 0, "val", "train")

    source_stem = Path(member).stem.lower().replace("trajectories-", "")
    case = [f"{location}_{source_stem}_w{int(w):03d}" for w in window_idx]
    global_case = [f"{s}::ngsim_{location}::{c}" for s, c in zip(split, case)]

    timestamp_ms = pd.to_numeric(sub[mapping["global_time"]], errors="coerce")
    if timestamp_ms.isna().all():
        timestamp_s = frame.astype(float) / fps
    else:
        timestamp_s = timestamp_ms.astype(float) / 1000.0
    x = pd.to_numeric(sub[mapping["local_x"]], errors="coerce").astype(float) * FT_TO_M
    y = pd.to_numeric(sub[mapping["local_y"]], errors="coerce").astype(float) * FT_TO_M
    length = pd.to_numeric(sub[mapping["v_length"]], errors="coerce").astype(float).fillna(15.0) * FT_TO_M
    width = pd.to_numeric(sub[mapping["v_width"]], errors="coerce").astype(float).fillna(6.0) * FT_TO_M
    agent_type = pd.to_numeric(sub[mapping["v_class"]], errors="coerce").fillna(0).astype("int64").astype(str)

    out = pd.DataFrame(
        {
            "split": split,
            "scene_id": f"ngsim_{location}",
            "source_file": member,
            "case_id": case,
            "global_case_id": global_case,
            "track_id": vehicle.astype(str),
            "frame_id": frame,
            "timestamp_s": timestamp_s,
            "agent_type": agent_type,
            "x": x,
            "y": y,
            "vx": np.nan,
            "vy": np.nan,
            "psi_rad": np.nan,
            "length": length,
            "width": width,
        }
    )
    return out.dropna(subset=["timestamp_s", "x", "y"])


def _read_ngsim_raw(root: Path, cfg: Dict, logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ncfg = _ngsim_cfg(cfg)
    rows: List[pd.DataFrame] = []
    inventory = []
    sources = _source_members(root)
    if not sources:
        raise FileNotFoundError(f"No NGSIM trajectory CSVs found under {root}")

    for location, member, payload in sources:
        zf, fh = _open_member(payload, member)
        try:
            header = pd.read_csv(fh, nrows=0)
            mapping = _normalise_columns(header.columns)
        finally:
            fh.close()
            zf.close()

        zf, fh = _open_member(payload, member)
        loaded = 0
        try:
            for chunk in pd.read_csv(fh, chunksize=int(ncfg["chunksize"])):
                part = _standardize_ngsim_chunk(chunk, mapping, location, member, cfg)
                if not part.empty:
                    loaded += len(part)
                    rows.append(part)
        finally:
            fh.close()
            zf.close()

        inventory.append(
            {
                "location": location,
                "member": member,
                "rows_loaded_after_filter": loaded,
                "window_s": float(ncfg["window_s"]),
                "frame_stride": int(ncfg["frame_stride"]),
                "max_windows_per_file": int(ncfg["max_windows_per_file"]),
            }
        )
        logger.info("Loaded %s filtered NGSIM rows from %s/%s", loaded, location, member)

    if not rows:
        raise RuntimeError("NGSIM files were found, but no rows survived filtering.")
    raw = pd.concat(rows, ignore_index=True)
    raw = raw.sort_values(["global_case_id", "track_id", "timestamp_s"]).reset_index(drop=True)
    return raw, pd.DataFrame(inventory)


def build_ngsim_supplement_samples(cfg: Dict, dirs: Dict[str, Path], logger) -> pd.DataFrame:
    root = Path(_ngsim_cfg(cfg)["root"])
    raw, inventory = _read_ngsim_raw(root, cfg, logger)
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
        raise RuntimeError("No NGSIM samples were generated. Check window_s, frame_stride, and min_history_s.")

    samples = pd.DataFrame.from_records(sample_rows)
    samples = _fit_data_driven_labels(samples, cfg)
    samples = _assign_future_observed_labels(samples, cfg)
    samples = _add_warning_labels(samples, cfg)
    samples = _cap_samples(samples, cfg, logger)
    samples = samples.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    ngsim_cache = dirs["cache"] / "ngsim"
    ngsim_cache.mkdir(parents=True, exist_ok=True)
    samples.to_csv(ngsim_cache / "samples.csv", index=False)
    pd.DataFrame(case_stats).to_csv(ngsim_cache / "case_stats.csv", index=False)
    inventory.to_csv(ngsim_cache / "file_inventory.csv", index=False)
    event_rows = samples[(samples["risk_event"] > 0) & (samples["label_valid"] > 0)].copy()
    event_rows.to_csv(ngsim_cache / "risk_events.csv", index=False)

    manifest = {
        "root": str(root),
        "rows": int(len(samples)),
        "cases": int(samples["global_case_id"].nunique()),
        "split_counts": samples.groupby("split").size().to_dict(),
        "valid_label_counts": samples.groupby("split")["label_valid"].sum().astype(int).to_dict(),
        "risk_level_counts": samples["risk_level"].value_counts().sort_index().astype(int).to_dict(),
        "inventory": inventory.to_dict(orient="records"),
        "unit_conversion": "NGSIM Local_X/Local_Y/v_Length/v_Width in feet converted to meters; velocities are recomputed from positions.",
    }
    write_json(ngsim_cache / "manifest.json", manifest)
    write_json(dirs["docs"] / "ngsim_supplement_manifest.json", manifest)
    write_text(
        dirs["docs"] / "ngsim_supplement_report.md",
        "# NGSIM Supplement Report\n\n"
        f"- root: `{root}`\n"
        f"- rows: `{len(samples)}`\n"
        f"- cases: `{samples['global_case_id'].nunique()}`\n"
        f"- split counts: `{samples.groupby('split').size().to_dict()}`\n"
        f"- risk level counts: `{samples['risk_level'].value_counts().sort_index().to_dict()}`\n"
        "- labels: same future surrogate-event protocol as the main experiments; current surrogate indicators are used only as priors/rule baselines.\n"
        "- source files: US-101 and Lankershim NGSIM trajectory CSVs supplied under `E:/dataset/NGSIM`.\n",
    )
    return samples


def run_ngsim_supplement(cfg: Dict, dirs: Dict[str, Path], logger) -> Dict:
    ngsim_dirs = dict(dirs)
    ngsim_dirs["cache"] = dirs["cache"] / "ngsim"
    ngsim_dirs["tables"] = dirs["tables"] / "ngsim"
    ngsim_dirs["figures"] = dirs["figures"] / "ngsim"
    for key in ["cache", "tables", "figures"]:
        ngsim_dirs[key].mkdir(parents=True, exist_ok=True)

    samples = build_ngsim_supplement_samples(cfg, dirs, logger)
    main, warning, predictions = run_experiments(samples, cfg, ngsim_dirs, logger)
    write_paper_summary(
        ngsim_dirs,
        main,
        warning,
        pd.DataFrame(),
        None,
        "ngsim_supplement_completed",
        output_filename="ngsim_paper_result_summary.md",
        dataset_label="NGSIM supplemental validation",
        claim_note=(
            "NGSIM is used as a third open trajectory validation source. "
            "The target remains the future surrogate-event protocol, not independent crash ground truth."
        ),
    )
    return {
        "samples": int(len(samples)),
        "main_rows": int(len(main)),
        "warning_rows": int(len(warning)),
        "tables": str(ngsim_dirs["tables"]),
        "figures": str(ngsim_dirs["figures"]),
    }
