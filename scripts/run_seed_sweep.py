import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config, prepare_project_dirs
from risk_cognition_warning.logging_utils import setup_logging
from risk_cognition_warning.models import run_experiments
from risk_cognition_warning.utils import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cached multi-seed robustness experiments.")
    parser.add_argument("--mode", choices=["quick", "paper", "full"], default="paper")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026])
    args = parser.parse_args()
    base_cfg = load_config([ROOT / "configs" / f"{args.mode}.yaml"])
    base_dirs = prepare_project_dirs(base_cfg)
    samples_path = base_dirs["cache"] / "samples.csv"
    if not samples_path.exists():
        raise FileNotFoundError(samples_path)
    samples = pd.read_csv(samples_path)
    all_rows = []
    for seed in args.seeds:
        cfg = load_config([ROOT / "configs" / f"{args.mode}.yaml"])
        cfg["project"]["seed"] = int(seed)
        dirs = dict(base_dirs)
        dirs["tables"] = base_dirs["tables"] / f"seed_{seed}"
        dirs["cache"] = base_dirs["cache"] / f"seed_{seed}"
        dirs["figures"] = base_dirs["figures"] / f"seed_{seed}"
        for key in ["tables", "cache", "figures"]:
            dirs[key].mkdir(parents=True, exist_ok=True)
        logger = setup_logging(base_dirs["logs"], f"run_seed_sweep_{args.mode}_{seed}")
        set_seed(seed)
        main_results, _, _ = run_experiments(samples, cfg, dirs, logger)
        main_results["seed"] = seed
        all_rows.append(main_results)
    out = pd.concat(all_rows, ignore_index=True)
    sweep_path = base_dirs["tables"] / "seed_sweep_main.csv"
    out.to_csv(sweep_path, index=False)
    metric_cols = ["Accuracy", "Balanced Accuracy", "Macro-F1", "AUROC", "AUPRC", "Brier", "ECE"]
    summary_rows = []
    for method, sub in out.groupby("method", sort=False):
        row = {"method": method, "seeds": int(sub["seed"].nunique())}
        for metric in metric_cols:
            values = pd.to_numeric(sub[metric], errors="coerce")
            row[f"{metric} mean"] = float(values.mean())
            row[f"{metric} std"] = float(values.std(ddof=0))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values("Macro-F1 mean", ascending=False)
    summary_path = base_dirs["tables"] / "seed_sweep_summary.csv"
    summary.to_csv(summary_path, index=False)
    print({"rows": len(out), "summary": str(summary_path), "raw": str(sweep_path)})


if __name__ == "__main__":
    main()
