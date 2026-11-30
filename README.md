# Scalping AI — Hybrid ML Trading Environment for Exness & Headway (MT5)

Environment AI trading scalping (**M1 / M5**) multi-aset (**XAUUSD, EURUSD, GBPUSD, USDJPY, BTCUSD, US30, NAS100**) yang dirancang khusus untuk karakteristik eksekusi broker **Exness** dan **Headway**.

## Fitur Utama & Lanjutan
1. **Strictly Causal Feature Engineering + Multi-Timeframe (MTF) Confluence**:
   - 60+ fitur scalping scale-invariant (EMA Ribbon `8/21/55/144`, struktur candle/wick, Kaufman Efficiency Ratio, rolling VWAP, Bollinger Z-score, RSI/Stoch/MACD, tick-volume imbalance, `spread_to_atr`, encoding sesi UTC) **plus konfluensi M15 & H1 kausal** (`closed="left", label="right"` resampling — terverifikasi 0% look-ahead bias lewat unit test).
2. **Cost-Aware Triple-Barrier Labeling & Optuna Auto-Tuning**:
   - Label BUY (`+1`) / SELL (`-1`) / FLAT (`0`) memperhitungkan spread, slippage 2 arah, dan komisi round-turn broker.
   - `scalping-ai tune` mengoptimasi hyperparameter LightGBM/XGBoost, bobot ensemble, dan threshold probabilitas secara ketat pada split training dengan **Purged Embargoed Walk-Forward CV**.
3. **Kalender Berita High-Impact Otomatis & Proteksi HMR Exness/Headway**:
   - `scalping-ai sync-news` menyinkronkan jadwal berita High-Impact (NFP, CPI, FOMC, dll.) dari feed ForexFactory JSON ke cache lokal + mendukung `data/custom_news_events.json` untuk memblokir entry selama jendela HMR Exness & pelebaran spread Headway.
4. **Portfolio Correlation Guard & Dynamic Equity-Curve Risk Scaling**:
   - Mencegah tumpukan risiko mata uang/indeks berkorelasi (mis. `BUY EURUSD + BUY GBPUSD + BUY XAUUSD` = triple USD-short exposure).
   - Otomatis menurunkan risiko ke `0.75x` saat drawdown >= 2% dan `0.50x` saat drawdown >= 4%, serta menaikkan bertahap (`1.15x`) saat win-streak sehat dekat equity puncak.
5. **Notifikasi Real-Time Telegram + Trade Journal SQLite**:
   - Alert async via Telegram Bot untuk sinyal approved, penutupan trade, dan pemicu risk guard (tanpa menambah latency MT5).
   - Seluruh evaluasi sinyal dan hasil trade tercatat otomatis di SQLite WAL (`data/trading_journal.db`) dengan ringkasan lewat `scalping-ai journal-stats` dan endpoint `GET /journal/stats`.
6. **Low-Latency FastAPI Bridge + MQL5 EA (`mt5/ScalpingAI_Bridge.mq5`) + GitHub Actions CI**:
   - Satu server FastAPI melayani MT5 Exness dan Headway bersamaan, termasuk pengiriman posisi aktif (`open_positions`) untuk Correlation Guard live.

## Quick Start

```bash
cd /home/antigravity/scalping-ai
source .venv/bin/activate

# 1. Cek kesehatan environment & konfigurasi broker
scalping-ai doctor

# 2. Sinkronisasi kalender berita High-Impact (HMR Exness / spread guard Headway)
scalping-ai sync-news

# 3. Generate dataset sampel M5 (atau gunakan CSV export MT5 asli Anda)
scalping-ai init-sample-data --timeframe M5 --bars 4500

# 4. Latih model (atau jalankan Optuna auto-tuning)
scalping-ai train --symbol XAUUSD --timeframe M5 --broker-profile exness_raw
scalping-ai tune --symbol XAUUSD --timeframe M5 --broker-profile exness_raw --trials 25

# 5. Backtest & bandingkan seluruh tipe akun Exness vs Headway (Out-of-Sample)
scalping-ai backtest --symbol XAUUSD --timeframe M5 --broker-profile exness_raw
scalping-ai compare-brokers --symbol XAUUSD --timeframe M5 --model-broker-profile exness_raw

# 6. Jalankan server Bridge untuk MT5 EA & pantau analitik live
cp .env.example .env   # isi SCALPING_BRIDGE_TOKEN & opsional TELEGRAM_BOT_TOKEN/CHAT_ID
scalping-ai serve
scalping-ai journal-stats
```

- Panduan instalasi MT5 Windows/VPS: [mt5/MT5_SETUP_GUIDE.md](mt5/MT5_SETUP_GUIDE.md)
- Panduan kontrol HP + VPS Windows: [deploy/HP_VPS_GUIDE.md](deploy/HP_VPS_GUIDE.md)
- **Panduan 100% HP TANPA Windows (Render / Railway + MetaApi / Sinyal Gratis)**: [deploy/HP_TANPA_WINDOWS_GUIDE.md](deploy/HP_TANPA_WINDOWS_GUIDE.md)
