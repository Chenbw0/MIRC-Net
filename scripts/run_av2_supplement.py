import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.av2_supplement import run_av2_supplement
from risk_cognition_warning.config import load_config, prepare_project_dirs
from risk_cognition_warning.logging_utils import setup_logging
from risk_cognition_warning.utils import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Argoverse 2 supplemental validation with decoupled future-event labels.")
    parser.add_argument("--mode", choices=["quick", "paper", "full"], default="quick")
    args = parser.parse_args()
    cfg = load_config([ROOT / "configs" / f"{args.mode}.yaml"])
    dirs = prepare_project_dirs(cfg)
    logger = setup_logging(dirs["logs"], f"run_av2_supplement_{args.mode}")
    set_seed(int(cfg["project"]["seed"]))
    print(run_av2_supplement(cfg, dirs, logger))


if __name__ == "__main__":
    main()
