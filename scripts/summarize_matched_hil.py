from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def _read_metadata(tag: str) -> dict[str, Any]:
    path = ROOT / "results" / "hil" / tag / "metadata.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_runs(tag: str) -> pd.DataFrame:
    path = ROOT / "results" / "hil" / tag / "sumo_hil_runs.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing HIL run file: {path}")
    out = pd.read_csv(path)
    out["result_tag"] = tag
    return out


def _protocol_summary(meta: dict[str, Any]) -> dict[str, Any]:
    keys = ["maps", "densities", "seeds", "policies", "duration_s", "threshold", "fleet", "penetrations"]
    return {key: meta.get(key) for key in keys if key in meta}


def _format_pct(value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    return f"{value:.2f}%"


def compare_target(local_tag: str, jetson_tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    local = _read_runs(local_tag)
    jetson = _read_runs(jetson_tag)
    keep = [
        "map",
        "density",
        "seed",
        "policy",
        "unsafe_step_rate",
        "min_ttc_s",
        "intervention_rate",
        "roundtrip_latency_p95_ms",
    ]
    local = local[local["policy"].isin(["no_warning", "mirc_hil"])][keep].copy()
    jetson = jetson[jetson["policy"].isin(["no_warning", "mirc_hil"])][keep].copy()

    key_cols = ["map", "density", "seed", "policy"]
    matched = local.merge(jetson, on=key_cols, suffixes=("_local", "_jetson"), how="inner")
    if matched.empty:
        raise ValueError("No matched target-HIL rows were found. Check maps, densities, seeds, and policies.")
    common = matched[key_cols].drop_duplicates()
    local = local.merge(common, on=key_cols, how="inner")
    jetson = jetson.merge(common, on=key_cols, how="inner")

    frames: list[pd.DataFrame] = []
    for backend, df in [("local", local), ("jetson", jetson)]:
        piv = df.pivot_table(index=["map", "density", "seed"], columns="policy", values="unsafe_step_rate", aggfunc="mean")
        if {"no_warning", "mirc_hil"}.issubset(piv.columns):
            piv = piv.reset_index()
            piv["backend"] = backend
            piv["unsafe_no_warning"] = piv["no_warning"]
            piv["unsafe_mirc_hil"] = piv["mirc_hil"]
            piv["absolute_delta"] = piv["mirc_hil"] - piv["no_warning"]
            piv["relative_change_pct"] = np.where(
                piv["no_warning"] > 1e-9,
                (piv["mirc_hil"] / piv["no_warning"] - 1.0) * 100.0,
                np.nan,
            )
            frames.append(
                piv[
                    [
                        "backend",
                        "map",
                        "density",
                        "seed",
                        "unsafe_no_warning",
                        "unsafe_mirc_hil",
                        "absolute_delta",
                        "relative_change_pct",
                    ]
                ]
            )

    per_seed = pd.concat(frames, ignore_index=True)
    summary = (
        per_seed.groupby(["backend", "map", "density"], dropna=False)[
            ["unsafe_no_warning", "unsafe_mirc_hil", "absolute_delta", "relative_change_pct"]
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.columns = ["_".join([str(x) for x in col if x]) for col in summary.columns.to_flat_index()]
    return matched, summary


def write_report(local_tag: str, jetson_tag: str, matched: pd.DataFrame, summary: pd.DataFrame, out_dir: Path) -> Path:
    local_meta = _protocol_summary(_read_metadata(local_tag))
    jetson_meta = _protocol_summary(_read_metadata(jetson_tag))
    protocol_match = local_meta == jetson_meta

    report = out_dir / f"matched_hil_report_{jetson_tag}.md"
    lines = [
        "# Matched HIL Comparison",
        "",
        f"- local tag: `{local_tag}`",
        f"- Jetson tag: `{jetson_tag}`",
        f"- matched rows: `{len(matched)}`",
        f"- protocol identical: `{protocol_match}`",
        "",
        "## Local Protocol",
        "",
        "```json",
        json.dumps(local_meta, indent=2),
        "```",
        "",
        "## Jetson Protocol",
        "",
        "```json",
        json.dumps(jetson_meta, indent=2),
        "```",
        "",
        "## Jetson Unsafe-Step Reduction",
        "",
    ]
    for _, row in summary[summary["backend"].eq("jetson")].iterrows():
        lines.append(
            f"- `{row['map']}/{row['density']}`: "
            f"{row['unsafe_no_warning_mean']:.4f} -> {row['unsafe_mirc_hil_mean']:.4f}, "
            f"change `{_format_pct(row['relative_change_pct_mean'])}`."
        )
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare local loopback and Jetson target-HIL results under an identical protocol.")
    parser.add_argument("--local-tag", default="local_target_matched_30")
    parser.add_argument("--jetson-tag", default="jetson_target_matched_30")
    args = parser.parse_args()

    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    matched, summary = compare_target(args.local_tag, args.jetson_tag)
    matched_path = out_dir / f"matched_hil_rows_{args.jetson_tag}.csv"
    summary_path = out_dir / f"matched_hil_summary_{args.jetson_tag}.csv"
    matched.to_csv(matched_path, index=False)
    summary.to_csv(summary_path, index=False)
    report_path = write_report(args.local_tag, args.jetson_tag, matched, summary, out_dir)

    print(f"matched rows: {len(matched)}")
    print(f"matched rows CSV: {matched_path}")
    print(f"summary CSV: {summary_path}")
    print(f"report: {report_path}")
    jetson = summary[summary["backend"].eq("jetson")].copy()
    if not jetson.empty:
        cols = ["map", "density", "unsafe_no_warning_mean", "unsafe_mirc_hil_mean", "relative_change_pct_mean"]
        print(jetson[cols].to_string(index=False))


if __name__ == "__main__":
    main()
