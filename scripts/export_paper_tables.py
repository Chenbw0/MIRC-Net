from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config, prepare_project_dirs
from risk_cognition_warning.metrics import write_table


MAIN_COLUMNS = ["method", "Accuracy", "Balanced Accuracy", "Macro-F1", "AUROC", "AUPRC", "Brier", "ECE"]
WARNING_COLUMNS = ["method", "precision", "recall", "F1", "AUROC", "AUPRC", "false_alarm_rate", "miss_rate"]
SEED_COLUMNS = ["method", "seeds", "Accuracy mean", "Accuracy std", "Macro-F1 mean", "Macro-F1 std", "AUROC mean", "AUPRC mean"]


def _round_numeric(df: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        vals = pd.to_numeric(out[col], errors="ignore")
        if pd.api.types.is_numeric_dtype(vals):
            out[col] = vals.round(digits)
    return out


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _select(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    keep = [col for col in cols if col in df.columns]
    return df[keep].copy()


def _method_row(df: pd.DataFrame, method: str) -> pd.Series:
    sub = df[df["method"].astype(str).eq(method)]
    if sub.empty:
        return pd.Series(dtype=object)
    return sub.iloc[0]


def _best_non_mirc(df: pd.DataFrame) -> pd.Series:
    sub = df[~df["method"].astype(str).str.contains("mirc", case=False, na=False)].copy()
    sub["Macro-F1"] = pd.to_numeric(sub["Macro-F1"], errors="coerce")
    sub = sub.dropna(subset=["Macro-F1"])
    if sub.empty:
        return pd.Series(dtype=object)
    return sub.sort_values(["Macro-F1", "AUPRC"], ascending=[False, False]).iloc[0]


def _warning_row(path: Path, method: str = "mirc_net_calibrated", tau: float = 2.0) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=object)
    warning = _read(path)
    warning["tau_s"] = pd.to_numeric(warning["tau_s"], errors="coerce")
    warning["N"] = pd.to_numeric(warning["N"], errors="coerce")
    sub = warning[
        warning["method"].astype(str).eq(method)
        & warning["tau_s"].round(6).eq(float(tau))
        & warning["N"].fillna(0).gt(0)
    ]
    if sub.empty:
        return pd.Series(dtype=object)
    return sub.iloc[0]


def _three_dataset_summary(tables: Path) -> pd.DataFrame:
    specs = [
        ("INTERACTION", tables / "main_results.csv", tables / "warning_results_by_tau.csv"),
        ("Argoverse 2", tables / "av2" / "main_results.csv", tables / "av2" / "warning_results_by_tau.csv"),
        ("NGSIM", tables / "ngsim" / "main_results.csv", tables / "ngsim" / "warning_results_by_tau.csv"),
    ]
    rows = []
    for dataset, main_path, warning_path in specs:
        if not main_path.exists():
            continue
        main = _read(main_path)
        for col in ["N", "Macro-F1", "AUPRC", "Brier", "ECE"]:
            if col in main:
                main[col] = pd.to_numeric(main[col], errors="coerce")
        mirc = _method_row(main, "mirc_net")
        cal = _method_row(main, "mirc_net_calibrated")
        if cal.empty:
            cal = mirc
        best = _best_non_mirc(main)
        warn = _warning_row(warning_path, "mirc_net_calibrated", 2.0)
        if warn.empty:
            warn = _warning_row(warning_path, "mirc_net", 2.0)
        rows.append(
            {
                "dataset": dataset,
                "eval_N": int(cal.get("N", mirc.get("N", 0)) or 0),
                "best_non_mirc": best.get("method", ""),
                "best_non_mirc_Macro-F1": best.get("Macro-F1", float("nan")),
                "MIRC_Macro-F1": mirc.get("Macro-F1", float("nan")),
                "MIRC-Cal_Macro-F1": cal.get("Macro-F1", float("nan")),
                "MIRC-Cal_AUPRC": cal.get("AUPRC", float("nan")),
                "MIRC-Cal_Brier": cal.get("Brier", float("nan")),
                "MIRC-Cal_ECE": cal.get("ECE", float("nan")),
                "MIRC-Cal_warning_F1_2s": warn.get("F1", float("nan")),
                "MIRC-Cal_warning_FAR_2s": warn.get("false_alarm_rate", float("nan")),
            }
        )
    return _round_numeric(pd.DataFrame.from_records(rows))


def _best_transfer_baseline(df: pd.DataFrame) -> pd.Series:
    exclude = {"mirc_net", "mirc_net_calibrated", "current_surrogate"}
    sub = df[~df["method"].astype(str).isin(exclude)].copy()
    sub["Macro-F1"] = pd.to_numeric(sub["Macro-F1"], errors="coerce")
    sub = sub.dropna(subset=["Macro-F1"])
    if sub.empty:
        return pd.Series(dtype=object)
    return sub.sort_values(["Macro-F1", "AUPRC"], ascending=[False, False]).iloc[0]


def _zero_shot_transfer_summary(tables: Path) -> pd.DataFrame:
    specs = [
        (
            "INTERACTION -> Argoverse 2",
            tables / "zero_shot_interaction_to_av2_raw_single_8k_main.csv",
            tables / "zero_shot_interaction_to_av2_bounded_residual_gate_main.csv",
            tables / "zero_shot_interaction_to_av2_bounded_residual_gate_warning.csv",
        ),
        (
            "INTERACTION -> NGSIM",
            tables / "zero_shot_interaction_to_ngsim_raw_single_8k_main.csv",
            tables / "zero_shot_interaction_to_ngsim_bounded_residual_gate_main.csv",
            tables / "zero_shot_interaction_to_ngsim_bounded_residual_gate_warning.csv",
        ),
        (
            "Argoverse 2 -> NGSIM",
            None,
            tables / "zero_shot_av2_to_ngsim_bounded_residual_gate_main.csv",
            tables / "zero_shot_av2_to_ngsim_bounded_residual_gate_warning.csv",
        ),
    ]
    rows = []
    for transfer, raw_path, robust_path, warning_path in specs:
        if not robust_path or not robust_path.exists():
            continue
        robust = _read(robust_path)
        for col in ["N", "Macro-F1", "AUPRC", "Brier", "ECE"]:
            if col in robust:
                robust[col] = pd.to_numeric(robust[col], errors="coerce")
        raw_mirc = pd.Series(dtype=object)
        if raw_path and raw_path.exists():
            raw = _read(raw_path)
            raw_mirc = _method_row(raw, "mirc_net")
        current = _method_row(robust, "current_surrogate")
        best = _best_transfer_baseline(robust)
        mirc = _method_row(robust, "mirc_net")
        cal = _method_row(robust, "mirc_net_calibrated")
        warn = _warning_row(warning_path, "mirc_net_calibrated", 2.0)
        if warn.empty:
            warn = _warning_row(warning_path, "mirc_net", 2.0)
        rows.append(
            {
                "transfer": transfer,
                "eval_N": int(mirc.get("N", 0) or 0),
                "current_prior_Macro-F1": current.get("Macro-F1", float("nan")),
                "raw_MIRC_Macro-F1": raw_mirc.get("Macro-F1", float("nan")),
                "residual_MIRC_Macro-F1": mirc.get("Macro-F1", float("nan")),
                "residual_MIRC-Cal_AUPRC": cal.get("AUPRC", float("nan")),
                "best_other_baseline": best.get("method", ""),
                "best_other_Macro-F1": best.get("Macro-F1", float("nan")),
                "MIRC_warning_F1_2s": warn.get("F1", float("nan")),
                "MIRC_warning_FAR_2s": warn.get("false_alarm_rate", float("nan")),
            }
        )
    return _round_numeric(pd.DataFrame.from_records(rows))


def export_tables(mode: str) -> dict[str, str]:
    cfg = load_config([ROOT / "configs" / f"{mode}.yaml"])
    dirs = prepare_project_dirs(cfg)
    tables = dirs["tables"]
    exported: dict[str, str] = {}

    main = _select(_read(tables / "main_results.csv"), MAIN_COLUMNS)
    main = main.sort_values(["Macro-F1", "AUPRC", "Brier"], ascending=[False, False, True])
    main.insert(0, "rank", range(1, len(main) + 1))
    out = _round_numeric(main)
    write_table(out, tables / "paper_main_compact.csv", tables / "paper_main_compact.tex")
    exported["main"] = str(tables / "paper_main_compact.csv")

    warning = _read(tables / "warning_results_by_tau.csv")
    warning["tau_s"] = pd.to_numeric(warning["tau_s"], errors="coerce")
    warning["N"] = pd.to_numeric(warning["N"], errors="coerce")
    warning_2s = warning[(warning["tau_s"] == 2.0) & (warning["N"].fillna(0) > 0)]
    warning_2s = _select(warning_2s, ["method", "N"] + WARNING_COLUMNS[1:]).sort_values("F1", ascending=False)
    warning_2s.insert(0, "rank", range(1, len(warning_2s) + 1))
    out = _round_numeric(warning_2s)
    write_table(out, tables / "paper_warning_2s_compact.csv", tables / "paper_warning_2s_compact.tex")
    exported["warning_2s"] = str(tables / "paper_warning_2s_compact.csv")

    seed_path = tables / "seed_sweep_summary.csv"
    if seed_path.exists():
        seeds = _select(_read(seed_path), SEED_COLUMNS).sort_values(
            ["Macro-F1 mean", "AUPRC mean"], ascending=[False, False]
        )
        seeds.insert(0, "rank", range(1, len(seeds) + 1))
        out = _round_numeric(seeds)
        write_table(out, tables / "paper_seed_sweep_compact.csv", tables / "paper_seed_sweep_compact.tex")
        exported["seed_sweep"] = str(tables / "paper_seed_sweep_compact.csv")

    av2_tables = tables / "av2"
    av2_path = av2_tables / "main_results.csv"
    if av2_path.exists():
        av2 = _select(_read(av2_path), MAIN_COLUMNS).sort_values(["Macro-F1", "AUPRC"], ascending=[False, False])
        av2.insert(0, "rank", range(1, len(av2) + 1))
        out = _round_numeric(av2)
        write_table(out, av2_tables / "paper_av2_main_compact.csv", av2_tables / "paper_av2_main_compact.tex")
        exported["av2_main"] = str(av2_tables / "paper_av2_main_compact.csv")
    av2_warning_path = av2_tables / "warning_results_by_tau.csv"
    if av2_warning_path.exists():
        av2_warning = _read(av2_warning_path)
        av2_warning["tau_s"] = pd.to_numeric(av2_warning["tau_s"], errors="coerce")
        av2_warning["N"] = pd.to_numeric(av2_warning["N"], errors="coerce")
        av2_warning_2s = av2_warning[(av2_warning["tau_s"] == 2.0) & (av2_warning["N"].fillna(0) > 0)]
        av2_warning_2s = _select(av2_warning_2s, ["method", "N"] + WARNING_COLUMNS[1:]).sort_values(
            "F1", ascending=False
        )
        av2_warning_2s.insert(0, "rank", range(1, len(av2_warning_2s) + 1))
        out = _round_numeric(av2_warning_2s)
        write_table(
            out,
            av2_tables / "paper_av2_warning_2s_compact.csv",
            av2_tables / "paper_av2_warning_2s_compact.tex",
        )
        exported["av2_warning_2s"] = str(av2_tables / "paper_av2_warning_2s_compact.csv")
    av2_ablation_path = av2_tables / "ablation.csv"
    if av2_ablation_path.exists():
        av2_ablation = _select(
            _read(av2_ablation_path), ["ablation", "Accuracy", "Macro-F1", "AUROC", "AUPRC", "Brier", "ECE"]
        )
        av2_ablation = av2_ablation.sort_values("Macro-F1", ascending=False)
        out = _round_numeric(av2_ablation)
        write_table(out, av2_tables / "paper_av2_ablation_compact.csv", av2_tables / "paper_av2_ablation_compact.tex")
        exported["av2_ablation"] = str(av2_tables / "paper_av2_ablation_compact.csv")

    ngsim_tables = tables / "ngsim"
    ngsim_path = ngsim_tables / "main_results.csv"
    if ngsim_path.exists():
        ngsim = _select(_read(ngsim_path), MAIN_COLUMNS).sort_values(["Macro-F1", "AUPRC"], ascending=[False, False])
        ngsim.insert(0, "rank", range(1, len(ngsim) + 1))
        out = _round_numeric(ngsim)
        write_table(out, ngsim_tables / "paper_ngsim_main_compact.csv", ngsim_tables / "paper_ngsim_main_compact.tex")
        exported["ngsim_main"] = str(ngsim_tables / "paper_ngsim_main_compact.csv")
    ngsim_warning_path = ngsim_tables / "warning_results_by_tau.csv"
    if ngsim_warning_path.exists():
        ngsim_warning = _read(ngsim_warning_path)
        ngsim_warning["tau_s"] = pd.to_numeric(ngsim_warning["tau_s"], errors="coerce")
        ngsim_warning["N"] = pd.to_numeric(ngsim_warning["N"], errors="coerce")
        ngsim_warning_2s = ngsim_warning[(ngsim_warning["tau_s"] == 2.0) & (ngsim_warning["N"].fillna(0) > 0)]
        ngsim_warning_2s = _select(ngsim_warning_2s, ["method", "N"] + WARNING_COLUMNS[1:]).sort_values(
            "F1", ascending=False
        )
        ngsim_warning_2s.insert(0, "rank", range(1, len(ngsim_warning_2s) + 1))
        out = _round_numeric(ngsim_warning_2s)
        write_table(
            out,
            ngsim_tables / "paper_ngsim_warning_2s_compact.csv",
            ngsim_tables / "paper_ngsim_warning_2s_compact.tex",
        )
        exported["ngsim_warning_2s"] = str(ngsim_tables / "paper_ngsim_warning_2s_compact.csv")

    three = _three_dataset_summary(tables)
    if not three.empty:
        write_table(three, tables / "paper_three_dataset_summary.csv", tables / "paper_three_dataset_summary.tex")
        exported["three_dataset_summary"] = str(tables / "paper_three_dataset_summary.csv")

    zero_shot = _zero_shot_transfer_summary(tables)
    if not zero_shot.empty:
        write_table(zero_shot, tables / "paper_zero_shot_transfer_compact.csv", tables / "paper_zero_shot_transfer_compact.tex")
        exported["zero_shot_transfer"] = str(tables / "paper_zero_shot_transfer_compact.csv")

    ablation_path = tables / "ablation.csv"
    if ablation_path.exists():
        ablation = _select(_read(ablation_path), ["ablation", "Accuracy", "Macro-F1", "AUROC", "AUPRC", "Brier", "ECE"])
        ablation = ablation.sort_values("Macro-F1", ascending=False)
        out = _round_numeric(ablation)
        write_table(out, tables / "paper_ablation_compact.csv", tables / "paper_ablation_compact.tex")
        exported["ablation"] = str(tables / "paper_ablation_compact.csv")

    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact paper-ready CSV/LaTeX result tables.")
    parser.add_argument("--mode", choices=["quick", "paper", "full"], default="paper")
    args = parser.parse_args()
    print(export_tables(args.mode))


if __name__ == "__main__":
    main()
