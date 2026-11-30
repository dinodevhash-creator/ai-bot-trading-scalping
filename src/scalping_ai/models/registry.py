"""Versioned model serialization & metadata registry for live inference and backtesting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from scalping_ai.models.ensemble import HybridScalpingEnsemble


@dataclass
class ModelArtifact:
    symbol: str
    timeframe: str
    broker_profile: str
    trained_at_utc: str
    feature_names: list[str]
    metrics: dict[str, Any]
    ensemble: HybridScalpingEnsemble


def model_artifact_path(
    models_dir: Path,
    symbol: str,
    timeframe: str,
    broker_profile: str,
) -> Path:
    safe_sym = symbol.upper()
    safe_tf = timeframe.upper()
    return Path(models_dir) / f"{safe_sym}_{safe_tf}_{broker_profile}.joblib"


def save_model_artifact(
    ensemble: HybridScalpingEnsemble,
    models_dir: Path,
    symbol: str,
    timeframe: str,
    broker_profile: str,
) -> Path:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_artifact_path(models_dir, symbol, timeframe, broker_profile)
    meta_path = artifact_path.with_suffix(".json")

    trained_at = datetime.now(UTC).isoformat()
    metrics = ensemble.training_summary.to_dict() if ensemble.training_summary else {}

    artifact = ModelArtifact(
        symbol=symbol.upper(),
        timeframe=timeframe.upper(),
        broker_profile=broker_profile,
        trained_at_utc=trained_at,
        feature_names=list(ensemble.feature_names),
        metrics=metrics,
        ensemble=ensemble,
    )
    joblib.dump(artifact, artifact_path, compress=3)

    meta_payload = {
        "symbol": artifact.symbol,
        "timeframe": artifact.timeframe,
        "broker_profile": artifact.broker_profile,
        "trained_at_utc": artifact.trained_at_utc,
        "n_features": len(artifact.feature_names),
        "feature_names": artifact.feature_names,
        "metrics": artifact.metrics,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return artifact_path


def load_model_artifact(path: Path) -> ModelArtifact:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    artifact = joblib.load(path)
    if not isinstance(artifact, ModelArtifact):
        raise TypeError(f"Unexpected artifact type in {path}: {type(artifact)}")
    return artifact
