"""Optuna hyperparameter & threshold auto-tuning using Purged Walk-Forward CV (zero OOS leakage)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from scalping_ai.config import ModelConfig
from scalping_ai.models.ensemble import HybridScalpingEnsemble

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class TuningResult:
    symbol: str
    timeframe: str
    broker_profile: str
    n_trials: int
    best_score: float
    best_oof_precision: float
    best_oof_log_loss: float
    best_oof_fired_signals: int
    best_model_config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def tune_hybrid_ensemble(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    base_cfg: ModelConfig,
    symbol: str,
    timeframe: str,
    broker_profile: str,
    n_trials: int = 20,
    min_signal_coverage: float = 0.04,
    report_path: Path | None = None,
) -> tuple[ModelConfig, TuningResult]:
    """Optimize LightGBM, XGBoost, ensemble weight & probability thresholds strictly on training data."""
    best_meta: dict[str, Any] = {
        "precision": 0.0,
        "log_loss": 2.0,
        "fired_signals": 0,
        "model_cfg": base_cfg.model_copy(deep=True),
    }

    def objective(trial: optuna.Trial) -> float:
        cand_cfg = base_cfg.model_copy(deep=True)
        lgbm_weight = trial.suggest_float("lgbm_weight", 0.30, 0.75)
        cand_cfg.lgbm_weight = lgbm_weight
        cand_cfg.xgb_weight = 1.0 - lgbm_weight
        cand_cfg.probability_threshold = trial.suggest_float("probability_threshold", 0.44, 0.66)
        cand_cfg.min_prob_edge_over_opposite = trial.suggest_float(
            "min_prob_edge_over_opposite", 0.06, 0.25
        )

        cand_cfg.lgbm_params = {
            **base_cfg.lgbm_params,
            "n_estimators": trial.suggest_int("lgbm_n_estimators", 120, 420, step=30),
            "learning_rate": trial.suggest_float("lgbm_lr", 0.015, 0.07, log=True),
            "num_leaves": trial.suggest_int("lgbm_num_leaves", 15, 47),
            "max_depth": trial.suggest_int("lgbm_max_depth", 3, 7),
            "min_child_samples": trial.suggest_int("lgbm_min_child", 25, 90),
            "colsample_bytree": trial.suggest_float("lgbm_colsample", 0.55, 0.90),
            "reg_alpha": trial.suggest_float("lgbm_alpha", 0.1, 5.0, log=True),
            "reg_lambda": trial.suggest_float("lgbm_lambda", 0.5, 8.0, log=True),
        }
        cand_cfg.xgb_params = {
            **base_cfg.xgb_params,
            "n_estimators": trial.suggest_int("xgb_n_estimators", 120, 420, step=30),
            "learning_rate": trial.suggest_float("xgb_lr", 0.015, 0.07, log=True),
            "max_depth": trial.suggest_int("xgb_max_depth", 3, 6),
            "min_child_weight": trial.suggest_int("xgb_min_child_weight", 10, 50),
            "colsample_bytree": trial.suggest_float("xgb_colsample", 0.55, 0.90),
            "reg_alpha": trial.suggest_float("xgb_alpha", 0.1, 5.0, log=True),
            "reg_lambda": trial.suggest_float("xgb_lambda", 0.5, 8.0, log=True),
        }

        ens = HybridScalpingEnsemble(cand_cfg)
        summary = ens.fit(X_train, y_train)

        # Penalize degenerate models that fire too few signals to be statistically meaningful
        if summary.oof_signal_coverage < min_signal_coverage or summary.oof_fired_signals < 15:
            score = -1.5 - summary.oof_log_loss
        else:
            # Reward high precision and well-calibrated low log-loss
            coverage_bonus = min(summary.oof_signal_coverage, 0.25) * 0.35
            score = (summary.oof_directional_precision * 2.0) + coverage_bonus - (
                0.45 * summary.oof_log_loss
            )

        if trial.number == 0 or score > best_meta.get("score", -1e9):
            best_meta["score"] = score
            best_meta["precision"] = summary.oof_directional_precision
            best_meta["log_loss"] = summary.oof_log_loss
            best_meta["fired_signals"] = summary.oof_fired_signals
            best_meta["model_cfg"] = cand_cfg

        return score

    sampler = optuna.samplers.TPESampler(seed=base_cfg.random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    tuned_cfg: ModelConfig = best_meta["model_cfg"]
    result = TuningResult(
        symbol=symbol.upper(),
        timeframe=timeframe.upper(),
        broker_profile=broker_profile,
        n_trials=n_trials,
        best_score=round(float(study.best_value), 4),
        best_oof_precision=round(float(best_meta["precision"]), 4),
        best_oof_log_loss=round(float(best_meta["log_loss"]), 4),
        best_oof_fired_signals=int(best_meta["fired_signals"]),
        best_model_config=tuned_cfg.model_dump(),
    )

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    return tuned_cfg, result
