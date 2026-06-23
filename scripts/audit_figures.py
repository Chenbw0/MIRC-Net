from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config, prepare_project_dirs
from risk_cognition_warning.utils import write_text


def _rgb(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=float)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _edge_mean(rgb: np.ndarray) -> float:
    h, w, _ = rgb.shape
    band = max(1, min(h, w) // 30)
    edge = np.concatenate(
        [
            rgb[:band, :, :].reshape(-1, 3),
            rgb[-band:, :, :].reshape(-1, 3),
            rgb[:, :band, :].reshape(-1, 3),
            rgb[:, -band:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return float(edge.mean())


def audit_figures(mode: str) -> dict[str, str]:
    cfg = load_config([ROOT / "configs" / f"{mode}.yaml"])
    dirs = prepare_project_dirs(cfg)
    figures = sorted(dirs["figures"].rglob("*.png"))
    rows = []
    for path in figures:
        try:
            rgb = _rgb(mpimg.imread(path))
            h, w, _ = rgb.shape
            contrast = float(rgb.std())
            edge_mean = _edge_mean(rgb)
            nonblank = contrast >= 0.01
            readable_size = w >= 600 and h >= 300
            light_background = edge_mean >= 0.70
            rows.append(
                {
                    "figure": str(path.relative_to(ROOT)),
                    "width_px": int(w),
                    "height_px": int(h),
                    "contrast_std": round(contrast, 4),
                    "edge_mean": round(edge_mean, 4),
                    "nonblank": bool(nonblank),
                    "readable_size": bool(readable_size),
                    "light_background": bool(light_background),
                    "aesthetic_pass": bool(nonblank and readable_size and light_background),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "figure": str(path.relative_to(ROOT)),
                    "width_px": 0,
                    "height_px": 0,
                    "contrast_std": 0.0,
                    "edge_mean": 0.0,
                    "nonblank": False,
                    "readable_size": False,
                    "light_background": False,
                    "aesthetic_pass": False,
                    "error": str(exc),
                }
            )
    out = pd.DataFrame(rows)
    csv_path = dirs["docs"] / "figure_audit.csv"
    out.to_csv(csv_path, index=False)
    total = len(out)
    passed = int(out["aesthetic_pass"].sum()) if total else 0
    failed = out[~out["aesthetic_pass"]].copy() if total else out
    lines = [
        "# Figure Audit",
        "",
        f"- figures scanned: `{total}`",
        f"- aesthetic pass: `{passed}`",
        f"- audit CSV: `{csv_path.relative_to(ROOT)}`",
        "",
        "Checks require a nonblank raster, at least 600x300 px, and a light outer background. These checks do not replace visual review, but they catch blank, tiny, or dark-background exports.",
        "",
    ]
    if failed.empty:
        lines.append("All scanned figures pass the automated figure audit.")
    else:
        lines.extend(["## Figures Needing Visual Review", ""])
        for _, row in failed.iterrows():
            lines.append(
                f"- `{row['figure']}`: size={row['width_px']}x{row['height_px']}, "
                f"contrast={row['contrast_std']}, edge_mean={row['edge_mean']}."
            )
    md_path = dirs["docs"] / "figure_audit.md"
    write_text(md_path, "\n".join(lines) + "\n")
    return {"csv": str(csv_path), "markdown": str(md_path), "figures": str(total), "passed": str(passed)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit exported PNG figures for basic paper-readiness.")
    parser.add_argument("--mode", choices=["quick", "paper", "full"], default="paper")
    args = parser.parse_args()
    print(audit_figures(args.mode))


if __name__ == "__main__":
    main()
