"""Hybrid LightGBM + XGBoost scalping ensemble with Purged Walk-Forward Time-Series CV."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss
from sklearn.utils.class_weight import compute_sample_weight

from scalping_ai.config import ModelConfig

# Map semantic trading labels {-1, 0, +1} <-> contiguous class indices {0, 1, 2}
LABEL_TO_IDX = {-1: 0, 0: 1, 1: 2}
IDX_TO_LABEL = {0: -1, 1: 0, 2: 1}


@dataclass(frozen=True)
class CVFoldMetrics:
    fold: int
    train_size: int
    val_size: int
    log_loss: float
    fired_signals: int
    signal_coverage: float
    directional_precision: float


@dataclass(frozen=True)
class TrainingSummary:
    n_samples: int
    n_features: int
    class_distribution: dict[str, int]
    oof_log_loss: float
    oof_fired_signals: int
    oof_signal_coverage: float
    oof_directional_precision: float
    folds: list[CVFoldMetrics]
    top_features: list[tuple[str, float]]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["top_features"] = [{"feature": f, "importance": float(v)} for f, v in self.top_features]
        return d


def purged_walk_forward_splits(
    n_samples: int,
    n_splits: int = 5,
    embargo_bars: int = 24,
    min_train_ratio: float = 0.35,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Generate expanding chronological train/val splits with an explicit embargo gap (no leakage)."""
    if n_samples < 200:
        raise ValueError(f"Need at least 200 valid samples for purged walk-forward CV, got {n_samples}")

    min_train = max(100, int(n_samples * min_train_ratio))
    remaining = n_samples - min_train - embargo_bars
    if remaining < n_splits * 20:
        raise ValueError(
            f"Not enough samples ({n_samples}) for {n_splits} folds with embargo={embargo_bars}"
        )

    val_size = remaining // n_splits
    for fold in range(n_splits):
        val_start = min_train + embargo_bars + fold * val_size
        val_end = n_samples if fold == n_splits - 1 else val_start + val_size
        train_end = val_start - embargo_bars
        if train_end <= 0 or val_end <= val_start:
            continue
        yield np.arange(0, train_end, dtype=np.int64), np.arange(val_start, val_end, dtype=np.int64)


class HybridScalpingEnsemble:
    """Weighted soft-voting ensemble of LightGBM and XGBoost tuned for high-precision scalping."""

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self.feature_names: list[str] = []
        self.lgbm_model: lgb.LGBMClassifier | None = None
        self.xgb_model: xgb.XGBClassifier | None = None
        self.training_summary: TrainingSummary | None = None

    def _build_lgbm(self) -> lgb.LGBMClassifier:
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "n_estimators": 300,
            "learning_rate": 0.03,
            "num_leaves": 23,
            "max_depth": 5,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 1.0,
            "reg_lambda": 2.0,
            "class_weight": "balanced",
            "random_state": self.cfg.random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        params.update(self.cfg.lgbm_params)
        return lgb.LGBMClassifier(**params)

    def _build_xgb(self) -> xgb.XGBClassifier:
        params = {
            "objective": "multi:softprob",
            "num_class": 3,
            "eval_metric": "mlogloss",
            "n_estimators": 300,
            "learning_rate": 0.03,
            "max_depth": 4,
            "min_child_weight": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.75,
            "reg_alpha": 1.0,
            "reg_lambda": 2.0,
            "tree_method": "hist",
            "random_state": self.cfg.random_state,
            "n_jobs": -1,
            "verbosity": 0,
        }
        params.update(self.cfg.xgb_params)
        return xgb.XGBClassifier(**params)

    @staticmethod
    def _encode_labels(y: np.ndarray) -> np.ndarray:
        return np.vectorize(LABEL_TO_IDX.get)(y).astype(np.int32)

    @staticmethod
    def _ensure_3col_proba(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
        if proba.shape[1] == 3 and np.array_equal(classes, np.array([0, 1, 2])):
            return proba
        full = np.zeros((proba.shape[0], 3), dtype=np.float64)
        for col_i, cls_idx in enumerate(classes):
            full[:, int(cls_idx)] = proba[:, col_i]
        row_sums = full.sum(axis=1, keepdims=True)
        return np.where(row_sums > 0, full / row_sums, 1.0 / 3.0)

    def _blend_proba(self, p_lgb: np.ndarray, p_xgb: np.ndarray) -> np.ndarray:
        w_l = self.cfg.lgbm_weight
        w_x = self.cfg.xgb_weight
        total = max(w_l + w_x, 1e-9)
        return (w_l * p_lgb + w_x * p_xgb) / total

    def decide_signals(self, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert 3-class probabilities [P(SELL), P(FLAT), P(BUY)] into actions {-1, 0, +1} & confidence."""
        p_sell = proba[:, 0]
        p_buy = proba[:, 2]
        thresh = self.cfg.probability_threshold
        edge = self.cfg.min_prob_edge_over_opposite

        actions = np.zeros(len(proba), dtype=np.int8)
        conf = np.zeros(len(proba), dtype=np.float64)

        buy_mask = (p_buy >= thresh) & ((p_buy - p_sell) >= edge) & (p_buy >= proba[:, 1])
        sell_mask = (p_sell >= thresh) & ((p_sell - p_buy) >= edge) & (p_sell >= proba[:, 1])

        actions[buy_mask] = 1
        conf[buy_mask] = p_buy[buy_mask]
        actions[sell_mask] = -1
        conf[sell_mask] = p_sell[sell_mask]
        return actions, conf

    def fit(self, X: pd.DataFrame, y: pd.Series) -> TrainingSummary:
        """Run Purged Walk-Forward CV for honest OOF metrics, then refit final production ensemble."""
        valid_mask = X.notna().all(axis=1) & y.notna()
        X_clean = X.loc[valid_mask].astype(np.float32)
        y_clean = y.loc[valid_mask].to_numpy(dtype=np.int8)
        y_enc = self._encode_labels(y_clean)

        self.feature_names = list(X_clean.columns)
        n = len(X_clean)

        oof_proba = np.full((n, 3), np.nan, dtype=np.float64)
        fold_metrics: list[CVFoldMetrics] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(
            purged_walk_forward_splits(
                n_samples=n,
                n_splits=self.cfg.n_splits,
                embargo_bars=self.cfg.embargo_bars,
            ),
            start=1,
        ):
            X_tr = X_clean.iloc[tr_idx]
            y_tr = y_enc[tr_idx]
            X_va = X_clean.iloc[va_idx]
            y_va = y_enc[va_idx]
            y_va_raw = y_clean[va_idx]

            # Ensure all 3 classes exist in fold training slice
            if len(np.unique(y_tr)) < 2:
                continue

            sw_tr = compute_sample_weight("balanced", y_tr)

            m_lgb = self._build_lgbm()
            m_lgb.fit(X_tr, y_tr)
            p_lgb = self._ensure_3col_proba(m_lgb.predict_proba(X_va), m_lgb.classes_)

            m_xgb = self._build_xgb()
            m_xgb.fit(X_tr, y_tr, sample_weight=sw_tr)
            p_xgb = self._ensure_3col_proba(m_xgb.predict_proba(X_va), m_xgb.classes_)

            p_blend = self._blend_proba(p_lgb, p_xgb)
            oof_proba[va_idx] = p_blend

            p_safe = np.clip(p_blend, 1e-6, 1.0 - 1e-6)
            p_safe = p_safe / p_safe.sum(axis=1, keepdims=True)
            f_ll = float(log_loss(y_va, p_safe, labels=[0, 1, 2]))
            actions, _ = self.decide_signals(p_blend)
            fired = actions != 0
            n_fired = int(fired.sum())
            precision = float((actions[fired] == y_va_raw[fired]).mean()) if n_fired > 0 else 0.0

            fold_metrics.append(
                CVFoldMetrics(
                    fold=fold_idx,
                    train_size=len(tr_idx),
                    val_size=len(va_idx),
                    log_loss=f_ll,
                    fired_signals=n_fired,
                    signal_coverage=float(n_fired / len(va_idx)),
                    directional_precision=precision,
                )
            )

        # Aggregate OOF performance
        oof_mask = ~np.isnan(oof_proba[:, 0])
        oof_safe = np.clip(oof_proba[oof_mask], 1e-6, 1.0 - 1e-6)
        oof_safe = oof_safe / oof_safe.sum(axis=1, keepdims=True)
        oof_ll = float(log_loss(y_enc[oof_mask], oof_safe, labels=[0, 1, 2]))
        oof_actions, _ = self.decide_signals(oof_proba[oof_mask])
        oof_fired = oof_actions != 0
        oof_n_fired = int(oof_fired.sum())
        oof_prec = (
            float((oof_actions[oof_fired] == y_clean[oof_mask][oof_fired]).mean())
            if oof_n_fired > 0
            else 0.0
        )

        # Fit final production ensemble on all valid data
        sw_all = compute_sample_weight("balanced", y_enc)
        self.lgbm_model = self._build_lgbm()
        self.lgbm_model.fit(X_clean, y_enc)

        self.xgb_model = self._build_xgb()
        self.xgb_model.fit(X_clean, y_enc, sample_weight=sw_all)

        # Normalized blended feature importance
        lgb_imp = self.lgbm_model.feature_importances_.astype(np.float64)
        lgb_imp = lgb_imp / max(lgb_imp.sum(), 1e-9)
        xgb_imp = self.xgb_model.feature_importances_.astype(np.float64)
        xgb_imp = xgb_imp / max(xgb_imp.sum(), 1e-9)
        blend_imp = self.cfg.lgbm_weight * lgb_imp + self.cfg.xgb_weight * xgb_imp
        top_idx = np.argsort(blend_imp)[::-1][:12]
        top_features = [(self.feature_names[i], float(blend_imp[i])) for i in top_idx]

        dist = {
            "SELL(-1)": int((y_clean == -1).sum()),
            "FLAT(0)": int((y_clean == 0).sum()),
            "BUY(+1)": int((y_clean == 1).sum()),
        }

        self.training_summary = TrainingSummary(
            n_samples=n,
            n_features=len(self.feature_names),
            class_distribution=dist,
            oof_log_loss=oof_ll,
            oof_fired_signals=oof_n_fired,
            oof_signal_coverage=float(oof_n_fired / max(int(oof_mask.sum()), 1)),
            oof_directional_precision=oof_prec,
            folds=fold_metrics,
            top_features=top_features,
        )
        return self.training_summary

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.lgbm_model is None or self.xgb_model is None:
            raise RuntimeError("Model has not been fitted yet.")
        X_ordered = X[self.feature_names].astype(np.float32)
        p_lgb = self._ensure_3col_proba(
            self.lgbm_model.predict_proba(X_ordered), self.lgbm_model.classes_
        )
        p_xgb = self._ensure_3col_proba(
            self.xgb_model.predict_proba(X_ordered), self.xgb_model.classes_
        )
        return self._blend_proba(p_lgb, p_xgb)

    def predict_signals(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict probabilities, trading actions {-1, 0, +1}, and confidence per row."""
        proba = self.predict_proba(X)
        actions, conf = self.decide_signals(proba)
        return pd.DataFrame(
            {
                "prob_sell": proba[:, 0],
                "prob_flat": proba[:, 1],
                "prob_buy": proba[:, 2],
                "signal": actions,
                "confidence": conf,
            },
            index=X.index,
        )
