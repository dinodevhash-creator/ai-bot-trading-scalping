# Panduan 100% Pakai Bot dari HP — TANPA Windows & TANPA Laptop!

Anda **tidak perlu Windows, tidak perlu laptop, dan tidak perlu compile `.mq5`**!
Seluruh bot AI, Telegram Controller, dan Mobile Web Dashboard cukup di-deploy sekali lewat **browser HP** ke **Render.com** atau **Railway.app** menggunakan repository GitHub Anda.

---

## Pilih Mode Cloud yang Anda Inginkan

| Fitur | Mode A: Auto-Trade Cloud (`metaapi`) | Mode B: Sinyal Gratis HP (`signal_only`) |
|---|---|---|
| Butuh Windows / Laptop? | **TIDAK (0%)** | **TIDAK (0%)** |
| Eksekusi Order | **Otomatis 24 jam** ke MT5 Exness/Headway lewat MetaApi.cloud | **Manual 1-tap** di MT5 HP / Exness Trade / Headway App setelah dapat notif Telegram |
| Data Pasar | Langsung dari akun MT5 Exness/Headway Anda | Gratis via Binance (`BTCUSD` tanpa key) & TwelveData (key gratis untuk Gold/Forex/Indeks) |
| Kontrol dari HP | Telegram (`/pause`, `/resume`, `/stats`, `/risk`) + Mobile Web Dashboard HTTPS | Telegram + Mobile Web Dashboard HTTPS |

---

## Langkah 1: Buat Bot Telegram di HP (2 Menit)
1. Buka Telegram → cari **`@BotFather`** → ketik `/newbot` → salin token **`TELEGRAM_BOT_TOKEN`**.
2. Cari **`@userinfobot`** → klik Start → salin angka ID Anda (**`TELEGRAM_CHAT_ID`**).

---

## Langkah 2: Pilih Integrasi Akun (Sesuai Mode)

### Jika pilih Mode A — Auto-Trade Otomatis (`CLOUD_EXECUTION_MODE=metaapi`)
1. Buka **https://app.metaapi.cloud** di browser HP → daftar akun (tersedia free tier untuk uji coba akun Demo!).
2. Klik **New Account** → pilih **MT5** → masukkan **Login, Password, dan Server MT5** akun **Exness** atau **Headway** Anda.
3. Setelah status *Connected*, salin:
   - **`METAAPI_ACCOUNT_ID`** (ID akun di MetaApi)
   - **`METAAPI_REGION`** (mis. `new-york` atau `london`, sesuai yang tampil di dashboard MetaApi)
   - **`METAAPI_TOKEN`** (menu **API Access** → buat token)

### Jika pilih Mode B — Sinyal Telegram Gratis (`CLOUD_EXECUTION_MODE=signal_only`)
- Untuk **`BTCUSD`**: langsung jalan gratis **tanpa API key apa pun**!
- Untuk **`XAUUSD`, `EURUSD`, `GBPUSD`, `USDJPY`, `US30`, `NAS100`**: daftar gratis di **https://twelvedata.com** lewat browser HP → salin **`TWELVEDATA_API_KEY`** (gratis 800 request/hari).

---

## Langkah 3: Jalankan di Cloud Langsung dari HP (TANPA Visa / Mastercard!)

### Opsi 0 (Paling Mudah — 100% Gratis, 0% Visa/Mastercard, Pakai GitHub Anda Sendiri!)
Tidak perlu daftar Render/Railway sama sekali — bot berjalan otomatis tiap 5 menit di server **GitHub Actions** (100% gratis selamanya di repo public Anda!):
1. Buka repo Anda di browser HP: **https://github.com/dinodevhash-creator/ai-bot-trading-scalping**
2. Ketuk **Settings → Secrets and variables → Actions**:
   - Di tab **Secrets**, ketuk **New repository secret** dan tambahkan:
     - `TELEGRAM_BOT_TOKEN` *(token dari `@BotFather`)*
     - `TELEGRAM_CHAT_ID` *(angka ID dari `@userinfobot`)*
     - `TWELVEDATA_API_KEY` *(opsional, gratis dari twelvedata.com untuk XAUUSD/EURUSD; `BTCUSD` jalan tanpa key!)*
   - Di tab **Variables**, ketuk **New repository variable** dan tambahkan:
     - `ENABLE_CLOUD_SIGNALS` = `true`
     - *(Opsional)* `CLOUD_SYMBOLS` = `BTCUSD,XAUUSD,EURUSD`
     - *(Opsional)* `SCALPING_BROKER_PROFILE` = `exness_raw` (atau `headway_pro` / `headway_cent`)
     - *(Opsional)* `CLOUD_SIGNAL_EQUITY_USD` = `1000` (sesuai saldo akun Anda)
3. Ketuk tab **Actions → Free Telegram Scalping Signals (No Credit Card) → Run workflow** (centang *heartbeat* untuk tes pertama) → dalam ~30 detik pesan langsung masuk ke **Telegram HP** Anda! Setelah itu bot otomatis scan tiap 5 menit 24 jam penuh tanpa Visa/Mastercard!

### Opsi 1: Render.com Free Web Service (Tanpa Blueprint, Tanpa Kartu)
> **Catatan**: Menu *Blueprint* di Render sering meminta kartu Visa/Mastercard. Agar **tidak diminta kartu**, gunakan menu **New + → Web Service** (pilih plan **Free**), pilih repo `dinodevhash-creator/ai-bot-trading-scalping`, runtime **Docker**, lalu masukkan Environment Variables secara manual di tab **Environment**:
   - `SCALPING_BROKER_PROFILE`: `exness_raw` (atau `headway_pro` / `headway_cent`)
   - `CLOUD_EXECUTION_MODE`: `metaapi` *(untuk auto-trade)* atau `signal_only` *(untuk sinyal Telegram gratis)*
   - `CLOUD_SYMBOLS`: mis. `XAUUSD,EURUSD,BTCUSD`
   - `CLOUD_DRY_RUN`: **`true`** dulu saat uji coba awal! (Ubah ke `false` hanya setelah tes di akun Demo / Headway Cent)
   - `TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID`
   - Isi `METAAPI_TOKEN`, `METAAPI_ACCOUNT_ID`, `METAAPI_REGION` (jika Mode A) **atau** `TWELVEDATA_API_KEY` (jika Mode B).
4. Ketuk **Apply / Deploy**. Tunggu 2–4 menit sampai status **Live**!
5. **Agar Render Free Tier Tidak Tidur (Gratis, 1 Menit dari HP)**:
   - Render Free Tier otomatis *sleep* jika tidak ada traffic selama 15 menit.
   - Buka **https://cron-job.org** (atau **https://uptimerobot.com**) gratis di browser HP → buat monitor baru yang mengakses URL `https://<nama-app-render-anda>.onrender.com/health` setiap **10 menit**.
   - Dengan begitu bot sinyal + Telegram controller tetap bangun 24 jam penuh tanpa biaya!

> **Hemat Kuota TwelveData Free (800 req/hari)**: Secara default `render.yaml` sudah diset `CLOUD_POLL_INTERVAL_SECONDS=300` (tiap 5 menit, pas penutupan candle M5) dan otomatis melewati jam pasar tutup/weekend, sehingga 3 pair (`BTCUSD,XAUUSD,EURUSD`) hanya memakai ~300 req/hari (jauh di bawah batas 800/hari!).

### Opsi 2: Railway.app (Stabil 24/7, Tidak Sleep)
1. Buka **https://railway.app** di browser HP → login dengan **GitHub**.
2. Ketuk **New Project → Deploy from GitHub Repo** → pilih **`dinodevhash-creator/ai-bot-trading-scalping`**.
3. Railway otomatis memakai `railway.toml` + `Dockerfile`. Tambahkan Environment Variables yang sama seperti di atas di tab **Variables**, lalu aktifkan **Generate Domain** di tab **Settings → Networking**.

---

## Langkah 4: Pakai & Kontrol 100% dari HP!
1. **Buka Mobile Web Dashboard HTTPS di Browser HP**:
   `https://<domain-render-atau-railway-anda>/dashboard`
   Masukkan `SCALPING_BRIDGE_TOKEN` (lihat di menu Environment Variables Render/Railway) → ketuk **Add to Home Screen**!
2. **Kontrol via Telegram HP**:
   Kirim `/status`, `/pause`, `/resume`, `/stats`, `/signals`, `/news`, atau `/risk 0.5`.
3. **Pantau di MT5 HP**:
   Buka aplikasi **MetaTrader 5** di HP Anda dengan login akun Exness/Headway yang sama — semua order dari Mode A muncul otomatis, atau Anda tinggal tap order sesuai kartu Entry/SL/TP/Lot dari Mode B!
