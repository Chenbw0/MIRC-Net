from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config, prepare_project_dirs
from risk_cognition_warning.logging_utils import setup_logging
from risk_cognition_warning.sumo_tools import install_and_verify_sumo


def main() -> None:
    cfg = load_config([])
    dirs = prepare_project_dirs(cfg)
    logger = setup_logging(dirs["logs"], "install_and_verify_sumo")
    report = install_and_verify_sumo(cfg, dirs, logger)
    print(report)


if __name__ == "__main__":
    main()

