from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config
from risk_cognition_warning.data import _assign_future_observed_labels, compute_dynamics, infer_field_mapping
from risk_cognition_warning.metrics import classification_metrics, warning_metrics
from risk_cognition_warning.models import feature_columns


def test_field_mapping_case_insensitive_aliases():
    cols = ["CASE_ID", "Vehicle_ID", "Frame", "TimeStamp_ms", "XCoord", "YCoord", "Vel_X", "Vel_Y"]
    mapping = infer_field_mapping(cols)
    assert not mapping.missing_required
    assert mapping.mapping["case_id"] == "CASE_ID"
    assert mapping.mapping["track_id"] == "Vehicle_ID"
    assert mapping.mapping["x"] == "XCoord"


def test_compute_dynamics_from_positions():
    df = pd.DataFrame(
        {
            "split": ["train"] * 3,
            "global_case_id": ["s::1"] * 3,
            "track_id": ["1"] * 3,
            "timestamp_s": [0.0, 0.1, 0.2],
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 0.0, 0.0],
            "vx": [np.nan, np.nan, np.nan],
            "vy": [np.nan, np.nan, np.nan],
            "psi_rad": [np.nan, np.nan, np.nan],
        }
    )
    out = compute_dynamics(df)
    assert "speed_mps" in out
    assert out["speed_mps"].iloc[-1] > 0


def test_classification_metrics_and_warning_metrics():
    metrics = classification_metrics([0, 1, 2, 3], [0.1, 0.3, 0.7, 0.9], [0, 1, 2, 3], [0.1, 0.3, 0.7, 0.9])
    assert metrics["Accuracy"] == 1.0
    samples = pd.DataFrame(
        {
            "warning_label_tau_2s": [0, 1, 1, 0],
            "warning_valid_tau_2s": [1, 1, 1, 1],
            "lead_time_tau_2s": [np.nan, 1.0, 0.5, np.nan],
            "p": [0.1, 0.8, 0.7, 0.2],
        }
    )
    out = warning_metrics(samples, [2.0], {2.0: "p"}, "unit")
    assert int(out["N"].iloc[0]) == 4
    assert out["F1"].iloc[0] == 1.0


def test_model_features_exclude_same_frame_composite_label_scores():
    cols = feature_columns("full")
    assert "rule_risk_score" not in cols
    assert "data_driven_risk_score" not in cols
    assert "current_surrogate_risk_score" not in cols
    assert "risk_score" not in cols
    assert "risk_level" not in cols
    assert "observed_event_score" not in cols
    assert not any(c.startswith("warning_label_tau_") for c in cols)


def test_future_observed_labels_exclude_current_timestamp():
    cfg = {
        "risk": {
            "label_horizon_s": 1.0,
            "future_event_threshold": 0.5,
            "rule_level_thresholds": [0.25, 0.50, 0.75],
        }
    }
    samples = pd.DataFrame(
        {
            "global_case_id": ["case-a", "case-a", "case-a"],
            "track_id": ["ego", "ego", "ego"],
            "timestamp_s": [0.0, 1.0, 2.0],
            "current_surrogate_risk_score": [0.95, 0.10, 0.80],
            "near_miss": [1, 0, 0],
            "hard_decel": [0, 0, 0],
        }
    )
    out = _assign_future_observed_labels(samples, cfg).sort_values("timestamp_s").reset_index(drop=True)

    assert out.loc[0, "label_valid"] == 1
    assert out.loc[0, "risk_score"] == 0.10
    assert out.loc[0, "risk_level"] == 0
    assert out.loc[0, "future_observed_event"] == 0

    assert out.loc[1, "label_valid"] == 1
    assert out.loc[1, "risk_score"] == 0.80
    assert out.loc[1, "risk_level"] == 3
    assert out.loc[1, "future_observed_event"] == 1
