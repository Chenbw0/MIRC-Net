import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config, prepare_project_dirs
from risk_cognition_warning.logging_utils import setup_logging
from risk_cognition_warning.models import run_ablations, run_experiments
from risk_cognition_warning.qualitative import run_qualitative
from risk_cognition_warning.reporting import make_result_figures, write_paper_summary
from risk_cognition_warning.sumo_tools import run_closed_loop
from risk_cognition_warning.utils import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerun model tables from cached real-data samples.")
    parser.add_argument("--mode", choices=["quick", "full", "paper"], default="quick")
    parser.add_argument("--with-sumo", action="store_true")
    args = parser.parse_args()
    cfg = load_config([ROOT / "configs" / f"{args.mode}.yaml"])
    dirs = prepare_project_dirs(cfg)
    logger = setup_logging(dirs["logs"], f"run_cached_{args.mode}")
    set_seed(int(cfg["project"]["seed"]))
    samples_path = dirs["cache"] / "samples.csv"
    if not samples_path.exists():
        raise FileNotFoundError(samples_path)
    samples = pd.read_csv(samples_path)
    main_results, warning, predictions = run_experiments(samples, cfg, dirs, logger)
    ablation = run_ablations(samples, cfg, dirs, logger)
    run_qualitative(samples, predictions, cfg, dirs, logger)
    sumo_summary = run_closed_loop(samples, predictions, cfg, dirs, logger, mode=args.mode) if args.with_sumo else None
    make_result_figures(dirs, main_results, warning, ablation, sumo_summary)
    write_paper_summary(dirs, main_results, warning, ablation, sumo_summary, "cached_completed")
    print({"samples": len(samples), "main_rows": len(main_results), "warning_rows": len(warning), "ablation_rows": len(ablation)})


if __name__ == "__main__":
    main()
