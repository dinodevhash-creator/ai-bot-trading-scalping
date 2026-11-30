# Panduan Pakai Bot Trading Scalping 100% dari HP (Exness & Headway)

Karena aplikasi **MT5 di Android/iPhone tidak bisa menjalankan EA (`.mq5`) secara langsung**, cara paling stabil untuk trading otomatis 24 jam dan mengontrol semuanya dari HP adalah:

```text
[HP Anda]
 ├── Telegram App        -> Kontrol penuh (/status, /pause, /resume, /stats, /signals, /news, /risk) + Alert Real-time
 ├── Browser HP          -> Mobile Web Dashboard (http://<IP_TAILSCALE_VPS>:8765/dashboard)
 ├── Aplikasi MT5 HP     -> Pantau chart, equity, & posisi live akun Exness / Headway Anda
 └── Windows App (RDP)   -> (Sekali saja saat setup awal) Remote layar VPS Windows langsung dari HP
        │
        ▼ (24 Jam Nonstop, HP mati/tidur tetap jalan)
[VPS Windows]
 ├── MT5 Exness / Headway + EA ScalpingAI_Bridge.mq5
 └── Python AI Bridge (`deploy\start_vps_windows.bat`)
```

---

## Langkah 1: Siapkan VPS Windows (Bisa Gratis dari Exness!)
1. **Exness Free VPS**: Jika akun Exness Anda memenuhi syarat saldo/volume, aktifkan VPS gratis langsung di Personal Area Exness → **Settings → Virtual Private Server**.
2. Atau sewa VPS Windows murah (minimal RAM 2 GB – 4 GB, lokasi server dekat Singapura/Amsterdam agar ping ke Exness & Headway rendah).
3. Di HP Anda (Android/iOS), install aplikasi **Windows App** (dulu *Microsoft Remote Desktop / RD Client*) untuk login ke layar VPS Windows langsung dari HP tanpa butuh laptop.

---

## Langkah 2: Buat Telegram Bot untuk Kontrol dari HP (2 Menit)
1. Buka Telegram di HP → cari **`@BotFather`** → ketik `/newbot`.
2. Beri nama bot (mis. `My Scalping AI`) dan username (harus berakhiran `bot`, mis. `myscalping_ai_bot`).
3. Salin **HTTP API Token** yang diberikan (`TELEGRAM_BOT_TOKEN`).
4. Cari **`@userinfobot`** di Telegram → klik Start → salin angka **Id** Anda (`TELEGRAM_CHAT_ID`).
   > **Keamanan**: Bot ini **hanya merespons `TELEGRAM_CHAT_ID` milik Anda**. Orang lain yang menemukan username bot Anda tidak bisa mengontrol atau melihat data trading Anda.

---

## Langkah 3: Setup Bot di VPS Windows (1-Klik)
Di dalam layar VPS Windows (bisa lewat HP pakai Windows App):
1. Install **Python 3.12** (centang *Add Python to PATH*) dan **Git** (atau download ZIP dari GitHub).
2. Clone repository:
   ```cmd
   git clone https://github.com/dinodevhash-creator/ai-bot-trading-scalping.git
   cd ai-bot-trading-scalping
   ```
3. Klik dua kali **`deploy\install_vps_windows.bat`**.
4. Buka file **`.env`** lalu isi:
   ```env
   SCALPING_BROKER_PROFILE=exness_raw
   SCALPING_BRIDGE_HOST=0.0.0.0
   SCALPING_BRIDGE_PORT=8765
   SCALPING_BRIDGE_TOKEN=ganti_dengan_password_acak_panjang_anda
   TELEGRAM_BOT_TOKEN=123456789:ABCdef...
   TELEGRAM_CHAT_ID=987654321
   ```
5. Export data historis MT5 & latih model (atau coba cepat dengan data sampel):
   ```cmd
   .venv\Scripts\activate
   scalping-ai train --symbol XAUUSD --timeframe M5 --broker-profile exness_raw --data-path data\XAUUSD_M5_exness.csv
   ```
6. Pasang EA `mt5\ScalpingAI_Bridge.mq5` di MT5 Exness/Headway (ikuti [mt5/MT5_SETUP_GUIDE.md](../mt5/MT5_SETUP_GUIDE.md)).
7. Klik dua kali **`deploy\start_vps_windows.bat`** → Server AI + Telegram Controller + Mobile Dashboard langsung aktif 24/7!

---

## Langkah 4: Kontrol Sehari-hari 100% dari HP

### A. Lewat Chat Telegram di HP
Buka bot Telegram Anda lalu kirim perintah kapan saja:
- `/status` — Cek apakah bot **ACTIVE** atau **PAUSED**, broker aktif, & risk %
- `/pause` — **Tombol darurat!** Hentikan entry baru seketika (posisi terbuka tetap dijaga SL/TP & Trailing Stop)
- `/resume` — Aktifkan kembali auto-trading
- `/stats` — Lihat Win Rate, Profit Factor, Net PnL, & rata-rata latency
- `/signals` — Lihat 5 sinyal AI terakhir beserta alasan approved/blocked
- `/news` — Cek jadwal berita High-Impact (HMR Exness) 24 jam ke depan
- `/risk 0.5` — Ubah risiko per trade langsung dari HP (batas aman otomatis `0.10% – 2.00%`)

### B. Lewat Mobile Web Dashboard di Browser HP (Aman via Tailscale)
Agar aman (tanpa membuka port publik ke internet):
1. Install **Tailscale** gratis di VPS Windows dan di HP Anda, login dengan akun yang sama.
2. Lihat alamat IP Tailscale VPS Anda (mis. `100.88.12.34`).
3. Di browser HP (Chrome/Safari), buka:
   `http://100.88.12.34:8765/dashboard`
4. Masukkan `SCALPING_BRIDGE_TOKEN` Anda → klik **Add to Home Screen** agar tampil seperti aplikasi native di HP!

### C. Pantau Posisi di Aplikasi MT5 HP
Login akun Exness / Headway yang sama di aplikasi **MetaTrader 5 Android/iOS** di HP Anda. Semua transaksi yang dibuka oleh EA di VPS otomatis terlihat real-time di MT5 HP Anda.
