# Panduan Setup MetaTrader 5 (Exness & Headway) untuk Scalping AI Bridge

## 1. Arsitektur Koneksi
```text
[MT5 Exness / Headway Terminal]  --- HTTP JSON (WebRequest) --->  [Python AI Bridge Server (FastAPI)]
  (mt5/ScalpingAI_Bridge.mq5)    <-- Signal + Lot + SL/TP ------   (LightGBM + XGBoost + Risk Engine)
```
Satu server Python (`scalping-ai serve`) dapat melayani **Exness MT5** dan **Headway MT5** secara bersamaan karena setiap EA mengirimkan parameter `InpBrokerProfile` masing-masing (`exness_raw`, `exness_zero`, `exness_standard`, `headway_pro`, `headway_standard`, atau `headway_cent`).

## 2. Langkah Instalasi di MetaTrader 5 (Windows / VPS)

1. **Copy file EA**:
   - Buka MT5 -> `File` -> `Open Data Folder` -> `MQL5/Experts/`.
   - Salin file `mt5/ScalpingAI_Bridge.mq5` ke folder tersebut.
2. **Compile di MetaEditor**:
   - Tekan `F4` di MT5 untuk membuka MetaEditor.
   - Buka `ScalpingAI_Bridge.mq5` lalu tekan `F7` (Compile). Pastikan `0 errors, 0 warnings`.
3. **Izinkan WebRequest (Wajib)**:
   - Di MT5, buka `Tools` -> `Options` -> tab `Expert Advisors`.
   - Centang **Allow Algorithmic Trading**.
   - Centang **Allow WebRequest for listed URL** lalu tambahkan URL server Python Anda, misalnya:
     - `http://127.0.0.1:8765` (jika Python berjalan di mesin/VPS yang sama dengan MT5), atau
     - `http://<IP_VPS_PYTHON>:8765` (jika terpisah — gunakan HTTPS/reverse proxy atau WireGuard/Tailscale untuk keamanan).
4. **Export Data Historis Asli dari Broker (Sangat Direkomendasikan sebelum Live)**:
   - Di MT5 Exness/Headway: tekan `Ctrl+U` -> tab `Bars` -> pilih simbol (mis. `XAUUSD`, `EURUSD`, `BTCUSD`, `USTEC`/`NAS100`) -> pilih timeframe `M1` atau `M5` -> klik `Request` -> `Export Bars` (`.csv`).
   - Loader Python (`load_market_data`) **otomatis mengenali format CSV tab-delimited bawaan MT5** beserta kolom `<SPREAD>` dalam points!
   - Latih ulang model langsung dengan data broker asli:
     ```bash
     scalping-ai train --symbol XAUUSD --timeframe M5 --broker-profile exness_raw --data-path /path/to/XAUUSD_M5_exness.csv
     ```

## 3. Pengaturan Spesifik Broker

### Exness MT5
- **Tipe Akun Rekomendasi**: **Raw Spread** atau **Zero** untuk XAUUSD & Forex Major (spread jauh lebih ketat daripada Standard).
- **Suffix Simbol**:
  - Akun Standard/Pro sering memakai akhiran `m` (`XAUUSDm`, `EURUSDm`, `USTECm`).
  - Akun Raw/Zero biasanya tanpa suffix (`XAUUSD`, `USTEC`).
  - Python `BrokerAdapter` otomatis memetakan suffix `m`, `c`, dan `USTEC -> NAS100`.
- **Proteksi HMR (Higher Margin Requirements)**:
  - Profil Exness otomatis memblokir entry baru 15 menit sebelum hingga 5 menit sesudah berita high-impact, saat daily rollover (`21:00-22:00 UTC`), dan Jumat >= `20:00 UTC`.

### Headway MT5
- **Tipe Akun Rekomendasi**:
  - **Pro**: Komisi sangat kompetitif ($3/lot round-turn) + spread tipis — optimal untuk scalping live.
  - **Cent**: Gunakan `headway_cent` (`contract_multiplier: 0.01`, suffix `c` seperti `XAUUSDc`) untuk **forward testing live dengan risiko minimal** sebelum naik ke akun Pro!
- **Pengaturan `InpMaxSpreadPoints`**:
  - XAUUSD (2 digit, 1 pip = 10 points): `18` (Raw/Pro) atau `25` (Standard/Cent).
  - EURUSD (5 digit, 1 pip = 10 points): `8` (Raw/Pro) atau `15` (Standard/Cent).
  - BTCUSD (2 digit, 1 pip = 100 points): `2800` (28 USD).
  - US30 / NAS100 (1 digit, 1 pip = 10 points): `35` / `28`.

## 4. Fitur Proteksi & Monitoring Live Lanjutan
- **Portfolio Correlation Guard**: EA `ScalpingAI_Bridge.mq5` otomatis mengirimkan daftar posisi aktif (`open_positions`) ke server Python, sehingga jika sudah ada 2 posisi dengan eksposur arah USD yang sama (mis. `BUY EURUSD` + `BUY GBPUSD`), sinyal `BUY XAUUSD` atau `SELL USDJPY` akan diblokir otomatis.
- **Kalender Berita HMR Otomatis**: Jalankan `scalping-ai sync-news` secara rutin (mis. via cron tiap pagi) untuk memperbarui jadwal berita High-Impact di `data/news_calendar.json`.
- **Notifikasi Telegram & Audit SQLite**: Isi `TELEGRAM_BOT_TOKEN` dan `TELEGRAM_CHAT_ID` di `.env` untuk alert real-time, lalu pantau statistik sinyal & performa live lewat `scalping-ai journal-stats` atau `GET /journal/stats`.

## 5. Checklist Sebelum Mematikan `InpDryRunSignalOnly`
1. Jalankan minimal 1–2 minggu di **Demo** atau **Headway Cent** dengan `InpDryRunSignalOnly = true` dulu untuk memastikan latency `< 100ms` dan tidak ada mismatch simbol/spread.
2. Pastikan `SCALPING_BRIDGE_TOKEN` di `.env` sudah diganti dengan token acak panjang.
3. Baru ubah `InpDryRunSignalOnly = false` dengan risiko awal `0.25% - 0.50%` per trade.
