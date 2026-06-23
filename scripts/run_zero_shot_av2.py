from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config  # noqa: E402
from risk_cognition_warning.metrics import bootstrap_ci, warning_metrics  # noqa: E402
from risk_cognition_warning.models import (  # noqa: E402
    _fit_calibration_score,
    _fit_sklearn,
    _level_from_score,
    _torch_predict,
    _traditional_score,
    add_model_features,
    feature_columns,
)


DEFAULT_METHODS = [
    "ttc_rule",
    "random_forest",
    "xgboost",
    "graph_transformer",
    "hivt_risk",
    "wayformer_risk",
    "mirc_net",
    "mirc_net_calibrated",
]


def _valid(df: pd.DataFrame, split: str) -> pd.DataFrame:
    out = df[df["split"].eq(split)].copy()
    if "label_valid" in out.columns:
        out = out[pd.to_numeric(out["label_valid"], errors="coerce").fillna(0).astype(int).eq(1)].copy()
    return out


def run(args: argparse.Namespace) -> Dict[str, int]:
    cfg = load_config([ROOT / "configs" / f"{args.mode}.yaml"])
    cfg["project"]["seed"] = args.seed
    if args.epochs is not None:
        cfg["model"]["epochs"] = args.epochs
        cfg["model"]["mirc_member_epochs"] = args.epochs
    interaction = add_model_features(pd.read_csv(args.interaction_samples))
    av2 = add_model_features(pd.read_csv(args.av2_samples))
    train = _valid(interaction, "train")
    test = _valid(av2, "val")
    if args.max_train and len(train) > args.max_train:
        train = train.sample(args.max_train, random_state=args.seed).sort_index()
    if args.max_val and len(test) > args.max_val:
        test = test.sample(args.max_val, random_state=args.seed).sort_index()
    cols = feature_columns("full")
    tau_values = [float(x) for x in cfg["risk"]["tau_s"]]
    methods: List[str] = args.methods or DEFAULT_METHODS
    main_rows = []
    warning_frames = []
    prediction_frames = [
        test[["sample_id", "split", "global_case_id", "track_id", "timestamp_s", "risk_score", "risk_level"]]
        .copy()
        .reset_index(drop=True)
    ]
    cached = {}
    for method in methods:
        print(f"zero-shot method: {method}")
        try:
            if method in {"ttc_rule", "mttc_rule", "pet_rule", "drac_rule", "weighted_surrogate"}:
                prob = _traditional_score(method, test)
                pred_level = _level_from_score(prob)
                extra = pd.DataFrame(index=test.index)
            elif method in {"logistic_regression", "random_forest", "svm", "xgboost", "lightgbm"}:
                prob, pred_level = _fit_sklearn(method, train, test, cols, args.seed)
                extra = pd.DataFrame(index=test.index)
            elif method == "mirc_net_calibrated":
                if "mirc_net" in cached:
                    base_prob, base_level, base_extra = cached["mirc_net"]
                else:
                    base_prob, base_level, base_extra = _torch_predict("mirc_net", train, test, cols, cfg, tau_values, "mirc_net")
                    cached["mirc_net"] = (base_prob, base_level, base_extra)
                calibrator_prob, selected = _fit_calibration_score(train, test, cols, args.seed, str(cfg["model"].get("mirc_calibrator_method") or "auto"))
                weight = float(np.clip(cfg["model"].get("mirc_calibrator_weight") or 0.80, 0.0, 1.0))
                prob = np.clip((1.0 - weight) * base_prob + weight * calibrator_prob, 0.0, 1.0)
                pred_level = base_level
                extra = pd.DataFrame(index=test.index)
                for tau in tau_values:
                    src = f"mirc_net_warning_prob_tau_{tau:g}s"
                    if src in base_extra:
                        extra[f"{method}_warning_prob_tau_{tau:g}s"] = base_extra[src]
                extra[f"{method}_calibrator_method"] = selected
            else:
                prob, pred_level, extra = _torch_predict(method, train, test, cols, cfg, tau_values, method)
            cached[method] = (np.asarray(prob), np.asarray(pred_level), extra)
            pred_df = pd.DataFrame(index=test.index)
            pred_df[f"{method}_pred_score"] = prob
            pred_df[f"{method}_pred_level"] = pred_level
            for tau in tau_values:
                col = f"{method}_warning_prob_tau_{tau:g}s"
                pred_df[col] = extra[col] if col in extra else prob
            prediction_frames.append(pred_df.reset_index(drop=True))
            metrics = bootstrap_ci(
                test["risk_level"].to_numpy(int),
                test["risk_score"].to_numpy(float),
                np.asarray(pred_level).astype(int),
                np.asarray(prob).astype(float),
                int(cfg["model"].get("bootstrap_iters") or 0),
                args.seed,
            )
            metrics.update({"method": method, "train_dataset": "INTERACTION", "eval_dataset": "Argoverse 2", "eval_split": "val"})
            main_rows.append(metrics)
            warn_source = pd.concat([test.reset_index(drop=True), pred_df.reset_index(drop=True)], axis=1)
            prob_cols = {tau: f"{method}_warning_prob_tau_{tau:g}s" for tau in tau_values}
            warning_frames.append(warning_metrics(warn_source, tau_values, prob_cols, method))
        except Exception as exc:
            print(f"failed {method}: {exc!r}")
            main_rows.append({"method": method, "error": repr(exc), "N": len(test), "train_dataset": "INTERACTION", "eval_dataset": "Argoverse 2"})
    main = pd.DataFrame(main_rows)
    warning = pd.concat(warning_frames, ignore_index=True) if warning_frames else pd.DataFrame()
    predictions = pd.concat(prediction_frames, axis=1)
    out_dir = ROOT / "results" / "tables"
    cache_dir = ROOT / "results" / "cache"
    main.to_csv(out_dir / "zero_shot_av2_main.csv", index=False)
    warning.to_csv(out_dir / "zero_shot_av2_warning.csv", index=False)
    predictions.to_csv(cache_dir / "zero_shot_av2_predictions.csv", index=False)
    print(main[["method", "Macro-F1", "AUPRC", "Brier", "ECE"]].to_string(index=False))
    return {"main_rows": len(main), "warning_rows": len(warning), "eval_rows": len(test)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train on INTERACTION and evaluate on AV2 without AV2 fine tuning.")
    parser.add_argument("--mode", default="paper")
    parser.add_argument("--interaction-samples", default=str(ROOT / "results" / "cache" / "samples.csv"))
    parser.add_argument("--av2-samples", default=str(ROOT / "results" / "cache" / "av2" / "samples.csv"))
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=2042)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max-train", type=int, default=12000)
    parser.add_argument("--max-val", type=int, default=8192)
    args = parser.parse_args()
    print(run(args))


if __name__ == "__main__":
    main()
