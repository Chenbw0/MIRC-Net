from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config, prepare_project_dirs
from risk_cognition_warning.utils import write_text


def _round(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in [
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "throughput_samples_s",
        "fps_equivalent",
        "peak_memory_mb",
    ]:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(3)
    return out


def _write_compact(df: pd.DataFrame, csv_path: Path, tex_path: Path) -> None:
    compact_cols = [
        "platform_label",
        "model",
        "batch_size",
        "latency_mean_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "throughput_samples_s",
        "peak_memory_mb",
        "p95_meets_10hz",
    ]
    compact = _round(df[compact_cols].copy())
    compact.to_csv(csv_path, index=False)
    try:
        compact.to_latex(tex_path, index=False, float_format="%.3f")
    except Exception:
        tex_path.write_text(compact.to_csv(index=False), encoding="utf-8")


def import_results(mode: str, jetson_csv: Path, local_csv: Path | None) -> dict[str, str]:
    cfg = load_config([ROOT / "configs" / f"{mode}.yaml"])
    dirs = prepare_project_dirs(cfg)
    tables = dirs["tables"]
    figures = dirs["figures"]
    docs = dirs["docs"]

    jetson = pd.read_csv(jetson_csv)
    jetson["platform_label"] = "Jetson AGX Orin"
    jetson_out = tables / "eaai_runtime_jetson.csv"
    jetson.to_csv(jetson_out, index=False)
    batch1 = jetson[jetson["batch_size"].astype(int).eq(1)].copy()
    _write_compact(
        batch1,
        tables / "eaai_runtime_jetson_compact.csv",
        tables / "eaai_runtime_jetson_compact.tex",
    )

    combined_frames = []
    if local_csv and local_csv.exists():
        local = pd.read_csv(local_csv)
        local["platform_label"] = "RTX 4070 local"
        combined_frames.append(local)
    combined_frames.append(jetson)
    combined = pd.concat(combined_frames, ignore_index=True)
    combined_out = tables / "eaai_runtime_platform_comparison.csv"
    combined.to_csv(combined_out, index=False)
    combined_batch1 = combined[combined["batch_size"].astype(int).eq(1)].copy()
    _write_compact(
        combined_batch1,
        tables / "eaai_runtime_platform_comparison_compact.csv",
        tables / "eaai_runtime_platform_comparison_compact.tex",
    )

    plot = combined_batch1.copy()
    plot["label"] = plot["platform_label"].astype(str) + "\n" + plot["model"].astype(str)
    plot["latency_p95_ms"] = pd.to_numeric(plot["latency_p95_ms"], errors="coerce")
    plt.figure(figsize=(7.0, 3.4))
    colors = ["#2F6B9A" if "single" in model else "#C44E52" for model in plot["model"]]
    bars = plt.bar(plot["label"], plot["latency_p95_ms"], color=colors)
    plt.axhline(100.0, color="0.25", linestyle="--", linewidth=1.0, label="10 Hz budget")
    plt.ylabel("p95 latency (ms)")
    plt.xticks(rotation=15, ha="right")
    plt.legend(frameon=False)
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + max(0.4, 0.02 * height), f"{height:.2f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig_path = figures / "eaai_runtime_platform_p95_latency.png"
    plt.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close()

    lines = [
        "# Jetson Runtime Import",
        "",
        f"- source CSV: `{jetson_csv}`",
        f"- Jetson rows imported: `{len(jetson)}`",
        f"- Jetson compact table: `{(tables / 'eaai_runtime_jetson_compact.csv').relative_to(ROOT)}`",
        f"- platform comparison table: `{(tables / 'eaai_runtime_platform_comparison_compact.csv').relative_to(ROOT)}`",
        f"- platform latency figure: `{fig_path.relative_to(ROOT)}`",
        "",
        "## Batch-1 Jetson Results",
        "",
    ]
    for _, row in batch1.iterrows():
        lines.append(
            f"- `{row['model']}`: mean `{row['latency_mean_ms']:.3f}` ms, "
            f"p95 `{row['latency_p95_ms']:.3f}` ms, p99 `{row['latency_p99_ms']:.3f}` ms, "
            f"throughput `{row['throughput_samples_s']:.1f}` samples/s, peak memory `{row['peak_memory_mb']:.2f}` MB, "
            f"meets 10 Hz: `{row['p95_meets_10hz']}`."
        )
    write_text(docs / "jetson_runtime_import.md", "\n".join(lines) + "\n")
    return {
        "jetson": str(jetson_out),
        "jetson_compact": str(tables / "eaai_runtime_jetson_compact.csv"),
        "combined_compact": str(tables / "eaai_runtime_platform_comparison_compact.csv"),
        "figure": str(fig_path),
        "report": str(docs / "jetson_runtime_import.md"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Jetson runtime benchmark results into EAAI paper tables.")
    parser.add_argument("--mode", choices=["quick", "paper", "full"], default="paper")
    parser.add_argument(
        "--jetson-csv",
        type=Path,
        default=ROOT / "deployment" / "jetson_mirc_runtime" / "results" / "jetson_runtime_results.csv",
    )
    parser.add_argument("--local-csv", type=Path, default=ROOT / "results" / "tables" / "eaai_runtime_local.csv")
    args = parser.parse_args()
    print(import_results(args.mode, args.jetson_csv, args.local_csv))


if __name__ == "__main__":
    main()
