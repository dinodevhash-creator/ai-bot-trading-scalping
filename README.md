# Scalping AI — Hybrid ML Trading Environment for Exness & Headway (MT5)

Environment AI trading scalping (M1 / M5) multi-aset (**XAUUSD, EURUSD, GBPUSD, USDJPY, BTCUSD, US30, NAS100**) yang dirancang khusus untuk karakteristik eksekusi broker **Exness** dan **Headway**.

## Fitur Utama untuk Akurasi Scalping
1. **Strictly Causal Feature Engineering (Zero Look-Ahead Bias)**:
   - 35+ fitur scalping scale-invariant: EMA Ribbon (8/21/55/144), microstructure candle geometry, Kaufman Efficiency Ratio, rolling VWAP distance, Bollinger Z-score, Wilder RSI/Stoch/MACD, tick-volume imbalance, `spread_to_atr`, dan encoding sesi UTC.
   - Terverifikasi lewat unit test anti-leakage (`tests/test_features_no_leakage.py`).
2. **Cost-Aware Triple-Barrier Labeling**:
   - Label BUY (`+1`) / SELL (`-1`) / FLAT (`0`) memperhitungkan **spread, slippage 2 arah, dan komisi round-turn broker** sehingga model hanya belajar setup yang benar-benar profit bersih setelah biaya broker.
3. **Hybrid LightGBM + XGBoost Ensemble + Purged Walk-Forward CV**:
   - Validasi kronologis dengan **embargo gap** agar tidak terjadi kebocoran label antar fold.
   - Hanya menembakkan sinyal jika probabilitas & edge melebihi threshold dan market regime mendukung (`TRENDING_UP`, `TRENDING_DOWN`, atau `RANGING`; memblokir `VOLATILITY_SPIKE` dan `LOW_LIQUIDITY`).
4. **Broker Profiles Khusus Exness & Headway**:
   - Exness: `exness_raw`, `exness_zero`, `exness_standard` (termasuk proteksi **HMR**, daily rollover, dan mapping suffix `m` / `USTEC`).
   - Headway: `headway_pro` ($3/lot RT), `headway_standard`, dan `headway_cent` (`contract_multiplier: 0.01` untuk live forward-test berisiko mikro).
5. **Strict Risk Engine & Realistic Backtester**:
   - Eksekusi next-bar open dengan Bid/Ask spread, slippage, komisi, conservative SL/TP tie-breaker, Breakeven lock, ATR Trailing Stop, Daily Drawdown kill-switch, Total Drawdown circuit breaker, dan loss-streak cooldown.
6. **Low-Latency FastAPI Bridge + MQL5 EA (`mt5/ScalpingAI_Bridge.mq5`)**:
   - Siap dijalankan di MT5 Exness dan Headway secara bersamaan tanpa DLL eksternal.

## Quick Start

```bash
cd /home/antigravity/scalping-ai
source .venv/bin/activate

# 1. Cek kesehatan environment & konfigurasi broker
scalping-ai doctor

# 2. Generate dataset sampel M5 realistis (atau import CSV export MT5 asli)
scalping-ai init-sample-data --timeframe M5 --bars 4500

# 3. Latih model Hybrid ML (cost-aware untuk Exness Raw)
scalping-ai train --symbol XAUUSD --timeframe M5 --broker-profile exness_raw

# 4. Backtest Out-of-Sample pada Exness Raw & Headway Pro
scalping-ai backtest --symbol XAUUSD --timeframe M5 --broker-profile exness_raw
scalping-ai backtest --symbol XAUUSD --timeframe M5 --broker-profile headway_pro --model-broker-profile exness_raw

# 5. Bandingkan semua tipe akun Exness vs Headway sekaligus
scalping-ai compare-brokers --symbol XAUUSD --timeframe M5 --model-broker-profile exness_raw

# 6. Jalankan server Bridge untuk MT5 EA
cp .env.example .env
# Edit .env -> ganti SCALPING_BRIDGE_TOKEN dengan token kuat
scalping-ai serve
```

Lihat panduan instalasi MT5 lengkap di [mt5/MT5_SETUP_GUIDE.md](mt5/MT5_SETUP_GUIDE.md).
