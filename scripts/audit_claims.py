from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Literal

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config, prepare_project_dirs
from risk_cognition_warning.utils import write_text


PROPOSED_METHODS = {"mirc_net", "mirc_net_calibrated"}


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _rank_metric(
    df: pd.DataFrame,
    dataset: str,
    metric_name: str,
    value_col: str,
    direction: Literal["max", "min"],
    primary: bool,
    note: str = "",
) -> dict:
    work = df.copy()
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=[value_col])
    if work.empty:
        return {
            "dataset": dataset,
            "metric": metric_name,
            "direction": direction,
            "primary": primary,
            "top_method": "",
            "top_value": "",
            "proposed_best_method": "",
            "proposed_best_value": "",
            "proposed_rank": "",
            "claim_supported": False,
            "note": note or "No valid rows.",
        }
    ascending = direction == "min"
    work = work.sort_values(value_col, ascending=ascending).reset_index(drop=True)
    work["rank"] = range(1, len(work) + 1)
    top = work.iloc[0]
    proposed = work[work["method"].astype(str).isin(PROPOSED_METHODS)]
    if proposed.empty:
        proposed_method = ""
        proposed_value = ""
        proposed_rank = ""
        supported = False
    else:
        proposed_top = proposed.iloc[0]
        proposed_method = str(proposed_top["method"])
        proposed_value = float(proposed_top[value_col])
        proposed_rank = int(proposed_top["rank"])
        supported = proposed_rank == 1
    return {
        "dataset": dataset,
        "metric": metric_name,
        "direction": direction,
        "primary": primary,
        "top_method": str(top["method"]),
        "top_value": float(top[value_col]),
        "proposed_best_method": proposed_method,
        "proposed_best_value": proposed_value,
        "proposed_rank": proposed_rank,
        "claim_supported": bool(supported),
        "note": note,
    }


def _warning_2s(path: Path) -> pd.DataFrame:
    df = _read(path)
    df["tau_s"] = pd.to_numeric(df["tau_s"], errors="coerce")
    df["N"] = pd.to_numeric(df["N"], errors="coerce")
    return df[(df["tau_s"].round(6) == 2.0) & (df["N"].fillna(0) > 0)].copy()


def audit_claims(mode: str) -> dict[str, str]:
    cfg = load_config([ROOT / "configs" / f"{mode}.yaml"])
    dirs = prepare_project_dirs(cfg)
    tables = dirs["tables"]
    rows = []

    main = _read(tables / "main_results.csv")
    rows.append(_rank_metric(main, "INTERACTION", "risk-level Macro-F1", "Macro-F1", "max", True))
    rows.append(_rank_metric(main, "INTERACTION", "risk-level Accuracy", "Accuracy", "max", True))
    rows.append(_rank_metric(main, "INTERACTION", "risk probability AUPRC", "AUPRC", "max", True))
    rows.append(_rank_metric(main, "INTERACTION", "risk probability Brier", "Brier", "min", True))
    rows.append(_rank_metric(main, "INTERACTION", "calibration ECE", "ECE", "min", False, "Limitation metric."))

    warning = _warning_2s(tables / "warning_results_by_tau.csv")
    rows.append(_rank_metric(warning, "INTERACTION", "2.0s warning F1", "F1", "max", True))

    seed_path = tables / "seed_sweep_summary.csv"
    if seed_path.exists():
        seeds = _read(seed_path)
        rows.append(_rank_metric(seeds, "INTERACTION", "3-seed Macro-F1 mean", "Macro-F1 mean", "max", True))
        rows.append(_rank_metric(seeds, "INTERACTION", "3-seed AUPRC mean", "AUPRC mean", "max", True))

    av2_tables = tables / "av2"
    av2_main = _read(av2_tables / "main_results.csv")
    rows.append(_rank_metric(av2_main, "AV2 supplement", "risk-level Macro-F1", "Macro-F1", "max", True))
    rows.append(_rank_metric(av2_main, "AV2 supplement", "risk-level Accuracy", "Accuracy", "max", True))
    rows.append(_rank_metric(av2_main, "AV2 supplement", "risk probability AUPRC", "AUPRC", "max", False, "Limitation metric."))
    rows.append(_rank_metric(av2_main, "AV2 supplement", "risk probability Brier", "Brier", "min", False, "Limitation metric."))

    av2_warning = _warning_2s(av2_tables / "warning_results_by_tau.csv")
    rows.append(_rank_metric(av2_warning, "AV2 supplement", "2.0s warning F1", "F1", "max", False, "Limitation metric."))

    out = pd.DataFrame(rows)
    csv_path = dirs["docs"] / "claim_audit.csv"
    out.to_csv(csv_path, index=False)
    primary = out[out["primary"].astype(bool)]
    primary_supported = int(primary["claim_supported"].sum())
    primary_total = int(len(primary))
    unsupported = out[~out["claim_supported"].astype(bool)]

    lines = [
        "# Claim Audit",
        "",
        f"- primary metrics supported at rank 1 by MIRC-Net/MIRC-Cal: `{primary_supported}/{primary_total}`",
        f"- audit CSV: `{csv_path.relative_to(ROOT)}`",
        "",
        "This audit checks whether the proposed family (`mirc_net`, `mirc_net_calibrated`) is rank 1 for each claim-relevant metric in the current result tables.",
        "",
        "## Supported Primary Claims",
        "",
    ]
    supported = primary[primary["claim_supported"].astype(bool)]
    for _, row in supported.iterrows():
        lines.append(
            f"- {row['dataset']} {row['metric']}: `{row['proposed_best_method']}` rank 1 "
            f"({row['proposed_best_value']})."
        )
    lines.extend(["", "## Claim Boundaries", ""])
    for _, row in unsupported.iterrows():
        lines.append(
            f"- {row['dataset']} {row['metric']}: top is `{row['top_method']}` "
            f"({row['top_value']}); proposed best is `{row['proposed_best_method']}` "
            f"rank {row['proposed_rank']} ({row['proposed_best_value']}). {row['note']}"
        )
    lines.extend(
        [
            "",
            "## Recommended Wording",
            "",
            "Use validation-set SOTA-level language for the supported primary metrics. Do not claim all-metric, official test-set, or external leaderboard SOTA.",
        ]
    )
    md_path = dirs["docs"] / "claim_audit.md"
    write_text(md_path, "\n".join(lines) + "\n")
    return {
        "csv": str(csv_path),
        "markdown": str(md_path),
        "primary_supported": str(primary_supported),
        "primary_total": str(primary_total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit current result tables against defensible SOTA-level claims.")
    parser.add_argument("--mode", choices=["quick", "paper", "full"], default="paper")
    args = parser.parse_args()
    print(audit_claims(args.mode))


if __name__ == "__main__":
    main()
