from __future__ import annotations

import argparse
import traceback
from pathlib import Path
from typing import Dict, Optional

from .config import PROJECT_ROOT, load_config, prepare_project_dirs, resolve_data_root
from .data import build_samples
from .logging_utils import setup_logging
from .models import run_ablations, run_experiments
from .qualitative import run_qualitative
from .reporting import make_result_figures, write_blocker_report, write_environment_report, write_experiment_design, write_paper_summary
from .sumo_tools import install_and_verify_sumo, run_closed_loop
from .utils import set_seed


def run_pipeline(
    data_root_arg: str,
    mode: str,
    verify_sumo: bool = True,
    run_sumo_loop: bool = True,
    strict_sumo: bool = False,
) -> Dict:
    config_path = PROJECT_ROOT / "configs" / f"{mode}.yaml"
    cfg = load_config([config_path])
    dirs = prepare_project_dirs(cfg)
    logger = setup_logging(dirs["logs"], f"run_all_{mode}")
    set_seed(int(cfg["project"]["seed"]))
    data_root, alias_msg = resolve_data_root(data_root_arg, cfg)
    if alias_msg:
        logger.warning(alias_msg)
    write_experiment_design(dirs, cfg)
    sumo_status: Optional[Dict] = None
    status = "started"
    sumo_ok = False
    if verify_sumo:
        try:
            sumo_status = install_and_verify_sumo(cfg, dirs, logger)
            sumo_ok = True
        except Exception as exc:
            sumo_status = {"verified": False, "error": repr(exc), "traceback": traceback.format_exc()}
            write_blocker_report(dirs, "SUMO installation or TraCI verification failed", sumo_status)
            logger.exception("SUMO verification failed; closed-loop will not run.")
            if strict_sumo:
                write_environment_report(dirs, cfg, data_root, sumo_status)
                raise
    write_environment_report(dirs, cfg, data_root, sumo_status)
    samples, events = build_samples(data_root, cfg, dirs, logger)
    main, warning, predictions = run_experiments(samples, cfg, dirs, logger)
    ablation = run_ablations(samples, cfg, dirs, logger)
    run_qualitative(samples, predictions, cfg, dirs, logger)
    sumo_summary = None
    if run_sumo_loop:
        if not sumo_ok:
            logger.error("SUMO closed-loop skipped because smoke verification did not pass. No fallback is used.")
            status = "blocked_sumo_closed_loop"
        else:
            sumo_summary = run_closed_loop(samples, predictions, cfg, dirs, logger, mode=mode)
            status = "completed"
    else:
        status = "completed_without_sumo_loop"
    make_result_figures(dirs, main, warning, ablation, sumo_summary)
    write_paper_summary(dirs, main, warning, ablation, sumo_summary, status)
    return {
        "status": status,
        "mode": mode,
        "samples": len(samples),
        "events": len(events),
        "sumo_ok": sumo_ok,
        "main_rows": len(main),
        "warning_rows": len(warning),
        "ablation_rows": len(ablation),
    }


def build_arg_parser(mode: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Run {mode} risk cognition warning pipeline.")
    parser.add_argument("--data-root", required=True, help="INTERACTION dataset root, e.g. E:/interaction or E:/dataset/interaction")
    parser.add_argument("--no-sumo-install", action="store_true", help="Do not attempt SUMO install/verification; closed loop will be blocked.")
    parser.add_argument("--no-sumo-loop", action="store_true", help="Skip SUMO closed-loop execution after verification.")
    parser.add_argument("--strict-sumo", action="store_true", help="Fail immediately if SUMO verification fails.")
    return parser


def main(mode: str) -> None:
    args = build_arg_parser(mode).parse_args()
    result = run_pipeline(
        data_root_arg=args.data_root,
        mode=mode,
        verify_sumo=not args.no_sumo_install,
        run_sumo_loop=not args.no_sumo_loop,
        strict_sumo=args.strict_sumo,
    )
    print(result)
