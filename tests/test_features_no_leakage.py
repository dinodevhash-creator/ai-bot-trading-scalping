"""Strict causality (zero look-ahead bias) tests for feature engineering and regime detection."""

import numpy as np
import pandas as pd

from scalping_ai.config import load_instruments, load_strategy_config
from scalping_ai.data.synthetic import generate_realistic_scalping_data
from scalping_ai.features.engineering import build_scalping_features, get_feature_columns
from scalping_ai.features.regime import detect_market_regime


def test_features_and_regime_have_zero_lookahead_bias():
    instruments = load_instruments()
    strat_cfg = load_strategy_config()
    inst = instruments["XAUUSD"]

    df_orig = generate_realistic_scalping_data(inst, timeframe="M5", n_bars=400, seed=101)
    cutoff = 280

    # Violently perturb all future bars after `cutoff`
    df_perturbed = df_orig.copy()
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("open")] *= 1.5
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("high")] *= 1.8
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("low")] *= 0.6
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("close")] *= 1.4
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("volume")] *= 5.0
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("spread")] *= 4.0

    f_orig = build_scalping_features(df_orig, strat_cfg.features, instrument=inst)
    f_pert = build_scalping_features(df_perturbed, strat_cfg.features, instrument=inst)

    feat_cols = get_feature_columns(f_orig)
    pd.testing.assert_frame_equal(
        f_orig.iloc[: cutoff + 1][feat_cols],
        f_pert.iloc[: cutoff + 1][feat_cols],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    r_orig = detect_market_regime(df_orig, strat_cfg.regime)
    r_pert = detect_market_regime(df_perturbed, strat_cfg.regime)
    pd.testing.assert_frame_equal(
        r_orig.iloc[: cutoff + 1],
        r_pert.iloc[: cutoff + 1],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.isfinite(f_orig.iloc[cutoff][feat_cols].to_numpy()).all()
