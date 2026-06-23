from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .metrics import bootstrap_ci, warning_metrics, write_table


EGO_FEATURES = ["speed_mps", "accel_mps2", "jerk_mps3", "yaw_rate_rps"]
TEMPORAL_FEATURES = [
    "history_s",
    "hist_speed_mean",
    "hist_speed_max",
    "hist_accel_min",
    "hist_accel_max",
    "hist_abs_yaw_rate_mean",
    "hist_jerk_abs_max",
]
GRAPH_FEATURES = [
    "neighbor_count_50m",
    "min_distance_m",
    "min_gap_m",
    "relative_speed_mps",
    "relative_accel_mps2",
    "conflict_angle_deg",
    "path_crossing",
    "key_agent_present",
]
RISK_PRIOR_FEATURES = [
    "ttc_s_inv",
    "mttc_s_inv",
    "pet_s_inv",
    "drac_mps2",
    "thw_s_inv",
    "safety_margin_neg",
    "near_miss",
    "hard_decel",
    "hard_jerk",
]
CURRENT_PRIOR_FEATURE = "current_surrogate_risk_score"


def add_model_features(samples: pd.DataFrame) -> pd.DataFrame:
    out = samples.copy()
    out["ttc_s_inv"] = 1.0 / np.clip(out["ttc_s"].astype(float), 0.1, 99.0)
    out["mttc_s_inv"] = 1.0 / np.clip(out["mttc_s"].astype(float), 0.1, 99.0)
    out["pet_s_inv"] = 1.0 / np.clip(out["pet_s"].astype(float), 0.1, 99.0)
    out["thw_s_inv"] = 1.0 / np.clip(out["thw_s"].astype(float), 0.1, 99.0)
    out["safety_margin_neg"] = np.maximum(-out["safety_margin_m"].astype(float), 0.0)
    out["key_agent_present"] = out["key_risk_agent"].fillna("").astype(str).ne("").astype(int)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def feature_columns(variant: str = "full") -> List[str]:
    cols = list(dict.fromkeys(EGO_FEATURES + TEMPORAL_FEATURES + GRAPH_FEATURES + RISK_PRIOR_FEATURES))
    if variant == "no_risk_prior_edge":
        cols = [c for c in cols if c not in RISK_PRIOR_FEATURES]
    elif variant == "no_graph":
        cols = [c for c in cols if c not in GRAPH_FEATURES and c not in ["pairwise_risk_contribution"]]
    elif variant == "no_temporal_encoder":
        cols = [c for c in cols if c not in TEMPORAL_FEATURES]
    elif variant == "no_key_risk_agent":
        cols = [c for c in cols if c != "key_agent_present"]
    elif variant == "no_data_driven_label":
        cols = cols
    elif variant == "distance_only_edge":
        cols = EGO_FEATURES + TEMPORAL_FEATURES + ["neighbor_count_50m", "min_distance_m", "min_gap_m"]
    elif variant == "obs_len_1s":
        cols = [c for c in cols if c not in ["hist_speed_max", "hist_accel_min", "hist_accel_max", "hist_jerk_abs_max"]]
    return cols


def _split(samples: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    if "label_valid" in samples.columns:
        samples = samples[pd.to_numeric(samples["label_valid"], errors="coerce").fillna(0).astype(int).eq(1)].copy()
    train = samples[samples["split"].eq("train")].copy()
    preferred_eval = "val"
    test = samples[samples["split"].eq(preferred_eval)].copy()
    valid_cols = [c for c in test.columns if c.startswith("warning_valid_tau_")]
    has_warning_future = bool(valid_cols) and any(pd.to_numeric(test[c], errors="coerce").fillna(0).sum() > 0 for c in valid_cols)
    if len(test) < 30 or test["risk_level"].nunique() < 2 or not has_warning_future:
        fallback = samples[samples["split"].eq("test")].copy()
        test = fallback if not fallback.empty else test
        eval_split = "test" if not fallback.empty else preferred_eval
    else:
        eval_split = preferred_eval
    if train.empty:
        raise RuntimeError("No train samples available.")
    if test.empty:
        raise RuntimeError("No evaluation samples available.")
    return train, test, eval_split


def _level_from_score(score: np.ndarray) -> np.ndarray:
    return np.digitize(np.clip(score, 0.0, 1.0), [0.25, 0.50, 0.75]).astype(int)


def _traditional_score(method: str, df: pd.DataFrame) -> np.ndarray:
    if method == "ttc_rule":
        return np.clip((3.0 - np.minimum(df["ttc_s"].to_numpy(float), 99.0)) / 3.0, 0.0, 1.0)
    if method == "mttc_rule":
        return np.clip((3.0 - np.minimum(df["mttc_s"].to_numpy(float), 99.0)) / 3.0, 0.0, 1.0)
    if method == "pet_rule":
        return np.clip((2.5 - np.minimum(df["pet_s"].to_numpy(float), 99.0)) / 2.5, 0.0, 1.0)
    if method == "drac_rule":
        return np.clip(df["drac_mps2"].to_numpy(float) / 3.5, 0.0, 1.0)
    if method == "weighted_surrogate":
        return np.clip(df["rule_risk_score"].to_numpy(float), 0.0, 1.0)
    if method == "current_surrogate":
        return np.clip(df["current_surrogate_risk_score"].to_numpy(float), 0.0, 1.0)
    raise ValueError(method)


def _fit_sklearn(method: str, train: pd.DataFrame, test: pd.DataFrame, cols: List[str], seed: int) -> Tuple[np.ndarray, np.ndarray]:
    x_train = train[cols].to_numpy(float)
    y_train = (train["risk_level"].to_numpy(int) >= 2).astype(int)
    x_test = test[cols].to_numpy(float)
    if len(np.unique(y_train)) < 2:
        prob = np.full(len(test), float(np.mean(y_train)))
        return prob, _level_from_score(prob)
    if method == "logistic_regression":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed))
    elif method == "random_forest":
        model = RandomForestClassifier(n_estimators=120, max_depth=8, class_weight="balanced", random_state=seed, n_jobs=1)
    elif method == "svm":
        model = make_pipeline(
            StandardScaler(),
            SVC(C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=seed),
        )
    elif method == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
    elif method == "lightgbm":
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            n_estimators=100,
            max_depth=-1,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
    else:
        raise ValueError(method)
    model.fit(x_train, y_train)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(x_test)[:, 1]
    else:
        prob = model.decision_function(x_test)
        prob = 1.0 / (1.0 + np.exp(-prob))
    return np.clip(prob, 0.0, 1.0), _level_from_score(prob)


def _fit_calibration_score(
    train: pd.DataFrame,
    test: pd.DataFrame,
    cols: List[str],
    seed: int,
    method: str,
) -> Tuple[np.ndarray, str]:
    candidates = ["lightgbm", "xgboost", "random_forest"] if method == "auto" else [method]
    y = (train["risk_level"].to_numpy(int) >= 2).astype(int)
    if len(np.unique(y)) < 2 or len(train) < 50:
        return np.full(len(test), float(np.mean(y))), "constant"
    try:
        fit_idx, cal_idx = train_test_split(
            np.arange(len(train)),
            test_size=0.2,
            random_state=seed,
            stratify=y,
        )
    except ValueError:
        fit_idx, cal_idx = train_test_split(np.arange(len(train)), test_size=0.2, random_state=seed)
    fit_train = train.iloc[fit_idx].copy()
    cal_train = train.iloc[cal_idx].copy()
    y_cal = (cal_train["risk_level"].to_numpy(int) >= 2).astype(int)
    best_method = candidates[0]
    best_score = -np.inf
    for candidate in candidates:
        try:
            prob_cal, _ = _fit_sklearn(candidate, fit_train, cal_train, cols, seed)
            score = average_precision_score(y_cal, prob_cal)
        except Exception:
            score = -np.inf
        if score > best_score:
            best_score = score
            best_method = candidate
    prob, _ = _fit_sklearn(best_method, train, test, cols, seed)
    return np.clip(prob, 0.0, 1.0), best_method


def _group_indices(cols: List[str]) -> Dict[str, List[int]]:
    groups = {
        "ego": EGO_FEATURES,
        "temporal": TEMPORAL_FEATURES,
        "graph": GRAPH_FEATURES,
        "risk": RISK_PRIOR_FEATURES + [CURRENT_PRIOR_FEATURE],
    }
    return {name: [i for i, col in enumerate(cols) if col in members] for name, members in groups.items()}


def _is_mirc_variant(variant: str) -> bool:
    return variant in {"mirc_net", "mirc_net_member"}


def _effective_torch_cols(cols: List[str], train: pd.DataFrame, cfg: Dict, variant: str) -> List[str]:
    out = list(cols)
    if (
        _is_mirc_variant(variant)
        and bool(cfg["model"].get("mirc_use_current_prior_anchor", False))
        and CURRENT_PRIOR_FEATURE in train.columns
        and CURRENT_PRIOR_FEATURE not in out
    ):
        out.append(CURRENT_PRIOR_FEATURE)
    return out


def _apply_mirc_input_transform(x_np: np.ndarray, cols: List[str], raw: pd.DataFrame, cfg: Dict, variant: str) -> np.ndarray:
    if not _is_mirc_variant(variant):
        return x_np
    out = np.asarray(x_np, dtype=np.float32).copy()
    if bool(cfg["model"].get("mirc_bounded_tokenization", False)):
        bound = float(cfg["model"].get("mirc_feature_bound") or 3.0)
        bound = max(bound, 0.5)
        out = bound * np.tanh(out / bound)
    if bool(cfg["model"].get("mirc_use_current_prior_anchor", False)) and CURRENT_PRIOR_FEATURE in cols and CURRENT_PRIOR_FEATURE in raw.columns:
        anchor_idx = cols.index(CURRENT_PRIOR_FEATURE)
        out[:, anchor_idx] = np.clip(raw[CURRENT_PRIOR_FEATURE].to_numpy(float), 0.0, 1.0)
    return out


class TorchRiskNet:
    """MIRC-Net/MST-RCN: multi-scale temporal, risk-prior graph attention, and multi-horizon decoding."""

    def __init__(self, input_dim: int, tau_count: int, cfg: Dict, variant: str, cols: List[str]):
        import torch
        import torch.nn as nn

        self.torch = torch
        self.nn = nn
        self.variant = variant
        self.hidden = int(cfg["model"].get("hidden_dim") or 64)
        self.group_indices = _group_indices(cols)
        dropout = float(cfg["model"].get("dropout") or 0.1)
        self.current_prior_idx = cols.index(CURRENT_PRIOR_FEATURE) if CURRENT_PRIOR_FEATURE in cols else None
        anchor_weight = float(cfg["model"].get("mirc_prior_anchor_weight") or 0.0)
        self.prior_anchor_weight = float(np.clip(anchor_weight, 0.0, 0.8)) if _is_mirc_variant(variant) else 0.0
        level_prior_weight = float(cfg["model"].get("mirc_level_prior_weight") or 0.0)
        self.level_prior_weight = float(np.clip(level_prior_weight, 0.0, 5.0)) if _is_mirc_variant(variant) else 0.0
        self.level_prior_temp = max(float(cfg["model"].get("mirc_level_prior_temp") or 0.08), 1e-3)
        self.domain_shift_prior_gate = bool(cfg["model"].get("mirc_domain_shift_prior_gate", False)) and _is_mirc_variant(variant)
        self.domain_shift_prior_strength = max(float(cfg["model"].get("mirc_domain_shift_prior_strength") or 0.0), 0.0)
        self.feature_bound = max(float(cfg["model"].get("mirc_feature_bound") or 3.0), 0.5)

        def mlp(in_dim: int, out_dim: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(dropout))

        self.encoders = nn.ModuleDict()
        for name, idx in self.group_indices.items():
            if idx:
                self.encoders[name] = mlp(len(idx), self.hidden)

        # Multi-scale temporal branches approximate short/medium/long temporal reasoning over engineered history features.
        self.temporal_scales = nn.ModuleList([mlp(self.hidden, self.hidden) for _ in range(3)])
        self.temporal_gate = nn.Sequential(nn.Linear(self.hidden * 3, self.hidden), nn.Sigmoid())

        # Risk-prior graph attention lets TTC/MTTC/PET/DRAC/THW priors bias the learned interaction token.
        self.token_type = nn.Parameter(torch.randn(4, self.hidden) * 0.02)
        self.attn = nn.MultiheadAttention(self.hidden, num_heads=4, dropout=dropout, batch_first=True)
        self.graph_prior_gate = nn.Sequential(nn.Linear(self.hidden * 2, self.hidden), nn.Sigmoid())
        self.module_gate = nn.Sequential(nn.Linear(self.hidden * 4, self.hidden), nn.GELU(), nn.Linear(self.hidden, 4), nn.Softmax(dim=1))
        self.single_fusion = nn.Sequential(nn.Linear(self.hidden, self.hidden), nn.LayerNorm(self.hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru_encoder = nn.GRU(self.hidden, self.hidden, batch_first=True)
        self.lstm_encoder = nn.LSTM(self.hidden, self.hidden, batch_first=True)
        self.tcn_encoder = nn.Sequential(
            nn.Conv1d(self.hidden, self.hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.hidden, self.hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden,
            nhead=4,
            dim_feedforward=self.hidden * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.baseline_attn = nn.MultiheadAttention(self.hidden, num_heads=4, dropout=dropout, batch_first=True)
        self.hivt_local = nn.MultiheadAttention(self.hidden, num_heads=4, dropout=dropout, batch_first=True)
        self.hivt_global = nn.MultiheadAttention(self.hidden, num_heads=4, dropout=dropout, batch_first=True)
        self.qc_query = nn.Parameter(torch.randn(1, 1, self.hidden) * 0.02)
        self.qc_cross_attn = nn.MultiheadAttention(self.hidden, num_heads=4, dropout=dropout, batch_first=True)

        self.fusion = nn.Sequential(
            nn.Linear(self.hidden * 4, self.hidden * 2),
            nn.LayerNorm(self.hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden * 2, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
        )
        self.residual_score = nn.Sequential(nn.Linear(input_dim, self.hidden), nn.GELU())
        self.score_head = nn.Sequential(nn.Linear(self.hidden, self.hidden // 2), nn.GELU(), nn.Linear(self.hidden // 2, 1))
        self.level_head = nn.Sequential(nn.Linear(self.hidden, self.hidden // 2), nn.GELU(), nn.Linear(self.hidden // 2, 4))
        self.tau_embedding = nn.Parameter(torch.randn(tau_count, self.hidden) * 0.02)
        self.warning_decoder = nn.Sequential(nn.Linear(self.hidden, self.hidden // 2), nn.GELU(), nn.Linear(self.hidden // 2, 1))
        self.contribution_head = nn.Sequential(nn.Linear(self.hidden * 2, self.hidden // 2), nn.GELU(), nn.Linear(self.hidden // 2, 1))

    def _state_modules(self):
        return [
            self.encoders,
            self.temporal_scales,
            self.temporal_gate,
            self.attn,
            self.graph_prior_gate,
            self.module_gate,
            self.single_fusion,
            self.gru_encoder,
            self.lstm_encoder,
            self.tcn_encoder,
            self.transformer_encoder,
            self.baseline_attn,
            self.hivt_local,
            self.hivt_global,
            self.qc_cross_attn,
            self.fusion,
            self.residual_score,
            self.score_head,
            self.level_head,
            self.warning_decoder,
            self.contribution_head,
        ]

    def parameters(self):
        params = []
        for module in self._state_modules():
            params.extend(list(module.parameters()))
        params.append(self.token_type)
        params.append(self.tau_embedding)
        params.append(self.qc_query)
        return params

    def to(self, device):
        for module in self._state_modules():
            module.to(device)
        self.token_type.data = self.token_type.data.to(device)
        self.tau_embedding.data = self.tau_embedding.data.to(device)
        self.qc_query.data = self.qc_query.data.to(device)
        return self

    def train_mode(self):
        for module in self._state_modules():
            module.train()

    def eval_mode(self):
        for module in self._state_modules():
            module.eval()

    def _encode_group(self, x, name: str):
        idx = self.group_indices.get(name, [])
        if not idx:
            return x.new_zeros((x.shape[0], self.hidden))
        return self.encoders[name](x[:, idx])

    def __call__(self, x):
        ego = self._encode_group(x, "ego")
        temporal = self._encode_group(x, "temporal")
        graph = self._encode_group(x, "graph")
        risk = self._encode_group(x, "risk")

        tokens = self.torch.stack([ego, temporal, graph, risk], dim=1) + self.token_type.unsqueeze(0)
        attn_weights = None
        contribution_context = self.torch.cat([graph, risk], dim=1)

        if self.variant in {"gru", "lstm", "tcn", "transformer"}:
            seq = tokens[:, :3, :]
            if self.variant == "gru":
                out, _ = self.gru_encoder(seq)
                context = out[:, -1, :]
            elif self.variant == "lstm":
                out, _ = self.lstm_encoder(seq)
                context = out[:, -1, :]
            elif self.variant == "tcn":
                context = self.tcn_encoder(seq.transpose(1, 2)).transpose(1, 2).mean(dim=1)
            else:
                context = self.transformer_encoder(seq).mean(dim=1)
            fused = self.single_fusion(context) + self.residual_score(x)
        elif self.variant in {"st_gcn", "gat", "graph_transformer"}:
            graph_tokens = tokens[:, [0, 2, 3], :]
            if self.variant == "st_gcn":
                context = self.single_fusion(graph_tokens.mean(dim=1))
            elif self.variant == "gat":
                attended, attn_weights = self.baseline_attn(graph_tokens, graph_tokens, graph_tokens)
                context = attended.mean(dim=1)
            else:
                context = self.transformer_encoder(graph_tokens).mean(dim=1)
            fused = self.single_fusion(context) + self.residual_score(x)
        elif self.variant == "hivt_risk":
            local_tokens = tokens[:, [0, 2], :]
            local, _ = self.hivt_local(local_tokens, local_tokens, local_tokens)
            global_tokens = self.torch.stack([local.mean(dim=1), temporal, risk], dim=1)
            global_out, attn_weights = self.hivt_global(global_tokens, global_tokens, global_tokens)
            fused = self.single_fusion(global_out.mean(dim=1)) + self.residual_score(x)
        elif self.variant in {"qcnet_risk", "wayformer_risk"}:
            query = self.qc_query.expand(x.shape[0], -1, -1)
            query_out, attn_weights = self.qc_cross_attn(query, tokens, tokens)
            if self.variant == "wayformer_risk":
                dense = self.transformer_encoder(tokens).mean(dim=1)
                context = 0.5 * query_out.squeeze(1) + 0.5 * dense
            else:
                context = query_out.squeeze(1)
            fused = self.single_fusion(context) + self.residual_score(x)
        else:
            scales = self.torch.cat([branch(temporal) for branch in self.temporal_scales], dim=1)
            temporal = temporal + self.temporal_gate(scales) * scales.view(x.shape[0], 3, self.hidden).mean(dim=1)
            prior = self.graph_prior_gate(self.torch.cat([graph, risk], dim=1))
            graph = graph + prior * risk
            tokens = self.torch.stack([ego, temporal, graph, risk], dim=1) + self.token_type.unsqueeze(0)
            attended, attn_weights = self.attn(tokens, tokens, tokens)
            gate = self.module_gate(self.torch.cat([ego, temporal, graph, risk], dim=1)).unsqueeze(-1)
            adaptive_context = (tokens * gate).sum(dim=1)
            fused = self.fusion(attended.reshape(x.shape[0], -1)) + self.single_fusion(adaptive_context) + self.residual_score(x)
            contribution_context = self.torch.cat([attended[:, 2, :], attended[:, 3, :]], dim=1)

        score = self.torch.sigmoid(self.score_head(fused)).squeeze(-1)
        current_prior = None
        saturation = None
        if self.current_prior_idx is not None and (self.prior_anchor_weight > 0.0 or self.level_prior_weight > 0.0):
            current_prior = self.torch.clamp(x[:, self.current_prior_idx], 0.0, 1.0)
            if self.domain_shift_prior_gate:
                feature_abs = self.torch.abs(x)
                feature_abs = feature_abs.clone()
                feature_abs[:, self.current_prior_idx] = 0.0
                saturation = self.torch.clamp((feature_abs / self.feature_bound - 0.75) / 0.25, 0.0, 1.0).mean(dim=1)
        if current_prior is not None and self.prior_anchor_weight > 0.0:
            score_weight = x.new_full((x.shape[0],), self.prior_anchor_weight)
            if saturation is not None:
                score_weight = self.torch.clamp(
                    score_weight * (1.0 + self.domain_shift_prior_strength * saturation),
                    0.0,
                    0.90,
                )
            score = self.torch.clamp(
                (1.0 - score_weight) * score + score_weight * current_prior,
                0.0,
                1.0,
            )
        level = self.level_head(fused)
        if current_prior is not None and self.level_prior_weight > 0.0:
            centers = x.new_tensor([0.125, 0.375, 0.625, 0.875])
            prior_logits = -((current_prior.unsqueeze(1) - centers.unsqueeze(0)) ** 2) / self.level_prior_temp
            level_weight = x.new_full((x.shape[0], 1), self.level_prior_weight)
            if saturation is not None:
                level_weight = level_weight * (1.0 + self.domain_shift_prior_strength * saturation.unsqueeze(1))
            level = level + level_weight * prior_logits
        horizon_tokens = fused.unsqueeze(1) + self.tau_embedding.unsqueeze(0)
        warning = self.warning_decoder(horizon_tokens).squeeze(-1)
        contribution = self.torch.sigmoid(self.contribution_head(contribution_context)).squeeze(-1)
        return score, level, warning, contribution, attn_weights


def _torch_predict(
    method: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    cols: List[str],
    cfg: Dict,
    tau_values: List[float],
    variant: str,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    import torch
    import torch.nn.functional as F

    ensemble_size = int(cfg["model"].get("mirc_ensemble_size") or 1)
    if variant == "mirc_net" and ensemble_size > 1:
        prob_members = []
        level_prob_members = []
        level_members = []
        warn_members = {tau: [] for tau in tau_values}
        contribution_members = []
        base_seed = int(cfg["project"]["seed"])
        for member in range(ensemble_size):
            member_cfg = copy.deepcopy(cfg)
            member_cfg["project"]["seed"] = base_seed + 1009 * member
            member_cfg["model"]["mirc_ensemble_size"] = 1
            prob_i, pred_level_i, extra_i = _torch_predict(method, train, test, cols, member_cfg, tau_values, "mirc_net_member")
            prob_members.append(prob_i)
            level_members.append(pred_level_i)
            level_cols = [f"{method}_level_prob_{level}" for level in range(4)]
            if all(col in extra_i.columns for col in level_cols):
                level_prob_members.append(extra_i[level_cols].to_numpy(float))
            for tau in tau_values:
                col = f"{method}_warning_prob_tau_{tau:g}s"
                if col in extra_i.columns:
                    warn_members[tau].append(extra_i[col].to_numpy(float))
            contrib_col = f"{method}_key_risk_contribution_prob"
            if contrib_col in extra_i.columns:
                contribution_members.append(extra_i[contrib_col].to_numpy(float))
        stabilizer_weight = float(cfg["model"].get("mirc_graph_stabilizer_weight") or 0.0)
        stabilizer_prob = None
        if stabilizer_weight > 0.0:
            stabilizer_cfg = copy.deepcopy(cfg)
            stabilizer_cfg["project"]["seed"] = base_seed + 9973
            stabilizer_cfg["model"]["mirc_ensemble_size"] = 1
            stabilizer_prob, _, _ = _torch_predict(method, train, test, cols, stabilizer_cfg, tau_values, "gat")
        mean_prob = np.mean(np.vstack(prob_members), axis=0)
        anchor_weight = float(cfg["model"].get("mirc_ensemble_anchor_weight", 0.80))
        anchor_weight = float(np.clip(anchor_weight, 0.0, 1.0))
        prob = anchor_weight * prob_members[0] + (1.0 - anchor_weight) * mean_prob
        if stabilizer_prob is not None:
            stabilizer_weight = float(np.clip(stabilizer_weight, 0.0, 0.5))
            prob = (1.0 - stabilizer_weight) * prob + stabilizer_weight * stabilizer_prob
        prob = np.clip(prob, 0.0, 1.0)
        use_level_head = bool(cfg["model"].get("mirc_use_level_head", False))
        if use_level_head and level_prob_members:
            level_prob = np.mean(np.stack(level_prob_members, axis=0), axis=0)
            pred_level = np.argmax(level_prob, axis=1).astype(int)
        elif use_level_head and level_members:
            votes = np.zeros((len(test), 4), dtype=float)
            for levels in level_members:
                votes[np.arange(len(test)), np.asarray(levels).astype(int)] += 1.0
            level_prob = votes / max(len(level_members), 1)
            pred_level = np.argmax(votes, axis=1).astype(int)
        else:
            level_prob = None
            pred_level = _level_from_score(prob)
        extra = pd.DataFrame(index=test.index)
        if level_prob is not None:
            for level in range(level_prob.shape[1]):
                extra[f"{method}_level_prob_{level}"] = level_prob[:, level]
        for tau in tau_values:
            if warn_members[tau]:
                extra[f"{method}_warning_prob_tau_{tau:g}s"] = np.clip(np.mean(np.vstack(warn_members[tau]), axis=0), 0.0, 1.0)
        extra[f"{method}_risk_evolution_curve"] = prob
        if contribution_members:
            extra[f"{method}_key_risk_contribution_prob"] = np.clip(np.mean(np.vstack(contribution_members), axis=0), 0.0, 1.0)
        else:
            extra[f"{method}_key_risk_contribution_prob"] = prob
        return prob, pred_level, extra

    device_cfg = cfg["model"].get("device", "auto")
    if device_cfg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_cfg
    cols = _effective_torch_cols(cols, train, cfg, variant)
    scaler = StandardScaler()
    x_train_np = scaler.fit_transform(train[cols].to_numpy(float))
    x_test_np = scaler.transform(test[cols].to_numpy(float))
    x_train_np = _apply_mirc_input_transform(x_train_np, cols, train, cfg, variant)
    x_test_np = _apply_mirc_input_transform(x_test_np, cols, test, cfg, variant)
    y_score_np = train["risk_score"].to_numpy(float)
    y_level_np = train["risk_level"].to_numpy(int)
    warn_cols = [f"warning_label_tau_{tau:g}s" for tau in tau_values]
    valid_cols = [f"warning_valid_tau_{tau:g}s" for tau in tau_values]
    y_warn_np = train[warn_cols].to_numpy(float) if all(c in train for c in warn_cols) else np.zeros((len(train), len(tau_values)))
    m_warn_np = train[valid_cols].to_numpy(float) if all(c in train for c in valid_cols) else np.zeros_like(y_warn_np)
    x_train = torch.tensor(x_train_np, dtype=torch.float32, device=device)
    y_score = torch.tensor(y_score_np, dtype=torch.float32, device=device)
    y_level = torch.tensor(y_level_np, dtype=torch.long, device=device)
    y_warn = torch.tensor(y_warn_np, dtype=torch.float32, device=device)
    m_warn = torch.tensor(m_warn_np, dtype=torch.float32, device=device)
    x_test = torch.tensor(x_test_np, dtype=torch.float32, device=device)
    net = TorchRiskNet(input_dim=x_train.shape[1], tau_count=len(tau_values), cfg=cfg, variant=variant, cols=cols).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg["model"].get("lr") or 1e-3), weight_decay=1e-4)
    counts = np.bincount(y_level_np, minlength=4).astype(float)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    mirc_like = variant in {"mirc_net", "mirc_net_member"}
    plain_ce = variant == "no_focal_class_balanced" or (mirc_like and bool(cfg["model"].get("mirc_use_plain_ce", False)))
    use_balanced = not plain_ce and bool(cfg["model"].get("class_balanced", True))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device) if use_balanced else None
    batch = int(cfg["model"].get("batch_size") or 128)
    epochs = int(cfg["model"].get("epochs") or 3)
    if variant in {"mirc_net", "mirc_net_member"} and cfg["model"].get("mirc_member_epochs") is not None:
        epochs = int(cfg["model"].get("mirc_member_epochs"))
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    n = len(train)
    for _ in range(epochs):
        net.train_mode()
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = torch.tensor(order[start : start + batch], dtype=torch.long, device=device)
            ps, logits, wlogits, contribution, _ = net(x_train[idx])
            loss_reg = F.mse_loss(ps, y_score[idx])
            ce_each = F.cross_entropy(logits, y_level[idx], weight=class_weights, reduction="none")
            if not plain_ce:
                pt = torch.exp(-ce_each)
                ce = ((1.0 - pt) ** float(cfg["model"].get("focal_gamma") or 2.0) * ce_each).mean()
            else:
                ce = ce_each.mean()
            if variant == "no_multi_task":
                ce = ce * 0.0
            if variant == "no_multi_horizon_warning":
                valid_mask = m_warn[idx, :1]
                bce_all = F.binary_cross_entropy_with_logits(wlogits[:, :1], y_warn[idx, :1], reduction="none")
            else:
                valid_mask = m_warn[idx]
                bce_all = F.binary_cross_entropy_with_logits(wlogits, y_warn[idx], reduction="none")
            loss_warn = (bce_all * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
            if variant == "no_multi_horizon_warning" or valid_mask.sum() <= 0:
                loss_warn = loss_warn * (1.0 if valid_mask.sum() > 0 else 0.0)
            y_bin = (y_level[idx] >= 2).float()
            pos = ps[y_bin > 0.5]
            neg = ps[y_bin <= 0.5]
            ranking = torch.tensor(0.0, device=device)
            if len(pos) and len(neg):
                if mirc_like:
                    ranking = F.softplus(-(pos[:, None] - neg[None, :])).mean()
                else:
                    ranking = torch.relu(torch.tensor(0.10, device=device) - pos.mean() + neg.mean())
            binary_score_loss = torch.tensor(0.0, device=device)
            if mirc_like:
                pos_count = y_bin.sum().clamp_min(1.0)
                neg_count = (1.0 - y_bin).sum().clamp_min(1.0)
                pos_weight = torch.clamp(neg_count / pos_count, 0.5, 8.0)
                sample_weight = torch.where(y_bin > 0.5, pos_weight, torch.ones_like(y_bin))
                binary_score_loss = F.binary_cross_entropy(ps.clamp(1e-4, 1.0 - 1e-4), y_bin, weight=sample_weight)
            smooth = torch.mean(torch.abs(ps[1:] - ps[:-1])) if len(ps) > 1 else torch.tensor(0.0, device=device)
            contribution_target = torch.clamp(y_score[idx] * (x_train[idx, cols.index("key_agent_present")] if "key_agent_present" in cols else 1.0), 0.0, 1.0)
            loss_contrib = F.mse_loss(contribution, contribution_target)
            if variant == "no_key_risk_agent":
                loss_contrib = loss_contrib * 0.0
            rank_weight = float(cfg["model"].get("mirc_pairwise_rank_weight") or 0.10) if mirc_like else 0.10
            binary_weight = float(cfg["model"].get("mirc_binary_loss_weight") or 0.0) if mirc_like else 0.0
            warning_weight = float(cfg["model"].get("mirc_warning_loss_weight") or 0.35) if mirc_like else 0.35
            loss = (
                loss_reg
                + 0.45 * ce
                + warning_weight * loss_warn
                + rank_weight * ranking
                + binary_weight * binary_score_loss
                + 0.01 * smooth
                + 0.08 * loss_contrib
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval_mode()
    with torch.no_grad():
        ps, logits, wlogits, contribution, attn_weights = net(x_test)
        prob = ps.detach().cpu().numpy()
        level_prob = F.softmax(logits, dim=1).detach().cpu().numpy()
        if mirc_like and bool(cfg["model"].get("mirc_use_level_head", False)):
            pred_level = np.argmax(level_prob, axis=1)
        elif variant == "no_multi_task":
            pred_level = _level_from_score(prob)
        else:
            pred_level = _level_from_score(prob)
        warning_prob = torch.sigmoid(wlogits).detach().cpu().numpy()
        contribution_prob = contribution.detach().cpu().numpy()
    extra = pd.DataFrame(index=test.index)
    for level in range(level_prob.shape[1]):
        extra[f"{method}_level_prob_{level}"] = level_prob[:, level]
    for i, tau in enumerate(tau_values):
        extra[f"{method}_warning_prob_tau_{tau:g}s"] = warning_prob[:, i]
    extra[f"{method}_risk_evolution_curve"] = prob
    extra[f"{method}_key_risk_contribution_prob"] = contribution_prob
    return np.clip(prob, 0.0, 1.0), pred_level.astype(int), extra


def run_experiments(samples: pd.DataFrame, cfg: Dict, dirs: Dict[str, object], logger) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    samples = add_model_features(samples)
    train, test, eval_split = _split(samples)
    logger.info("Model evaluation split: %s (%s samples)", eval_split, len(test))
    tau_values = [float(x) for x in cfg["risk"]["tau_s"]]
    methods = cfg["model"].get("run_baselines", [])
    main_rows = []
    warning_frames = []
    prediction_frames = [
        test[["sample_id", "split", "global_case_id", "track_id", "timestamp_s", "risk_score", "risk_level"]]
        .copy()
        .reset_index(drop=True)
    ]
    base_cols = feature_columns("full")
    cached_method_outputs: Dict[str, Tuple[np.ndarray, np.ndarray, pd.DataFrame]] = {}
    for method in methods:
        logger.info("Running method: %s", method)
        try:
            if method in {"ttc_rule", "mttc_rule", "pet_rule", "drac_rule", "weighted_surrogate", "current_surrogate"}:
                prob = _traditional_score(method, test)
                pred_level = _level_from_score(prob)
                extra = pd.DataFrame(index=test.index)
            elif method in {"logistic_regression", "random_forest", "svm", "xgboost", "lightgbm"}:
                prob, pred_level = _fit_sklearn(method, train, test, base_cols, int(cfg["project"]["seed"]))
                extra = pd.DataFrame(index=test.index)
            elif method == "mirc_net_calibrated":
                if "mirc_net" not in cached_method_outputs:
                    base_prob, base_level, base_extra = _torch_predict(
                        "mirc_net", train, test, base_cols, cfg, tau_values, "mirc_net"
                    )
                else:
                    base_prob, base_level, base_extra = cached_method_outputs["mirc_net"]
                calibrator_method = str(cfg["model"].get("mirc_calibrator_method") or "auto")
                calibrator_weight = float(cfg["model"].get("mirc_calibrator_weight") or 0.80)
                calibrator_weight = float(np.clip(calibrator_weight, 0.0, 1.0))
                calibrator_prob, selected = _fit_calibration_score(
                    train, test, base_cols, int(cfg["project"]["seed"]), calibrator_method
                )
                prob = np.clip((1.0 - calibrator_weight) * base_prob + calibrator_weight * calibrator_prob, 0.0, 1.0)
                pred_level = base_level
                extra = pd.DataFrame(index=test.index)
                for tau in tau_values:
                    src = f"mirc_net_warning_prob_tau_{tau:g}s"
                    if src in base_extra.columns:
                        extra[f"{method}_warning_prob_tau_{tau:g}s"] = base_extra[src]
                if "mirc_net_key_risk_contribution_prob" in base_extra.columns:
                    extra[f"{method}_key_risk_contribution_prob"] = base_extra["mirc_net_key_risk_contribution_prob"]
                extra[f"{method}_risk_evolution_curve"] = prob
                extra[f"{method}_calibrator_score"] = calibrator_prob
                extra[f"{method}_calibrator_method"] = selected
            else:
                variant = "mirc_net" if method == "mirc_net" else method
                prob, pred_level, extra = _torch_predict(method, train, test, base_cols, cfg, tau_values, variant)
            cached_method_outputs[method] = (np.asarray(prob).astype(float), np.asarray(pred_level).astype(int), extra.copy())
            pred_df = pd.DataFrame(index=test.index)
            pred_df[f"{method}_pred_score"] = prob
            pred_df[f"{method}_pred_level"] = pred_level
            for tau in tau_values:
                if f"{method}_warning_prob_tau_{tau:g}s" not in extra.columns:
                    pred_df[f"{method}_warning_prob_tau_{tau:g}s"] = prob
                else:
                    pred_df[f"{method}_warning_prob_tau_{tau:g}s"] = extra[f"{method}_warning_prob_tau_{tau:g}s"]
            for col in extra.columns:
                if col not in pred_df:
                    pred_df[col] = extra[col]
            prediction_frames.append(pred_df.reset_index(drop=True))
            metrics = bootstrap_ci(
                test["risk_level"].to_numpy(int),
                test["risk_score"].to_numpy(float),
                np.asarray(pred_level).astype(int),
                np.asarray(prob).astype(float),
                int(cfg["model"].get("bootstrap_iters") or 0),
                int(cfg["project"]["seed"]),
            )
            metrics.update({"method": method, "eval_split": eval_split})
            main_rows.append(metrics)
            warn_source = pd.concat([test.reset_index(drop=True), pred_df.reset_index(drop=True)], axis=1)
            prob_cols = {tau: f"{method}_warning_prob_tau_{tau:g}s" for tau in tau_values}
            warning_frames.append(warning_metrics(warn_source, tau_values, prob_cols, method))
        except Exception as exc:
            logger.exception("Method failed: %s", method)
            main_rows.append({"method": method, "eval_split": eval_split, "error": repr(exc), "N": len(test)})
    main = pd.DataFrame(main_rows)
    warning = pd.concat(warning_frames, ignore_index=True) if warning_frames else pd.DataFrame()
    predictions = pd.concat(prediction_frames, axis=1)
    write_table(main, dirs["tables"] / "main_results.csv", dirs["tables"] / "main_results.tex")
    write_table(warning, dirs["tables"] / "warning_results_by_tau.csv", dirs["tables"] / "warning_results_by_tau.tex")
    predictions.to_csv(dirs["cache"] / "predictions_eval.csv", index=False)
    return main, warning, predictions


def run_ablations(samples: pd.DataFrame, cfg: Dict, dirs: Dict[str, object], logger) -> pd.DataFrame:
    samples = add_model_features(samples)
    train, test, eval_split = _split(samples)
    tau_values = [float(x) for x in cfg["risk"]["tau_s"]]
    rows = []
    for variant in cfg["model"].get("ablations", []):
        logger.info("Running ablation: %s", variant)
        try:
            cols = feature_columns(variant)
            torch_variant = variant
            if variant in {"gru_temporal", "transformer_temporal"}:
                torch_variant = "gru" if variant == "gru_temporal" else "transformer"
            prob, pred_level, _ = _torch_predict(f"ablation_{variant}", train, test, cols, cfg, tau_values, torch_variant)
            metrics = bootstrap_ci(
                test["risk_level"].to_numpy(int),
                test["risk_score"].to_numpy(float),
                np.asarray(pred_level).astype(int),
                np.asarray(prob).astype(float),
                int(cfg["model"].get("bootstrap_iters") or 0),
                int(cfg["project"]["seed"]),
            )
            metrics.update({"ablation": variant, "eval_split": eval_split, "features": len(cols)})
            rows.append(metrics)
        except Exception as exc:
            logger.exception("Ablation failed: %s", variant)
            rows.append({"ablation": variant, "eval_split": eval_split, "error": repr(exc), "N": len(test)})
    out = pd.DataFrame(rows)
    write_table(out, dirs["tables"] / "ablation.csv", dirs["tables"] / "ablation.tex")
    return out
