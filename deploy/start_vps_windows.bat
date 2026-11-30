@echo off
setlocal
title Scalping AI Bridge Server 24/7 (Exness & Headway)

cd /d "%~dp0.."

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment belum ada. Jalankan deploy\install_vps_windows.bat dulu!
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"

:LOOP
echo.
echo [%date% %time%] Sinkronisasi Kalender Berita High-Impact (HMR)...
scalping-ai sync-news

echo.
echo [%date% %time%] Menjalankan Scalping AI Bridge + Telegram Bot + Mobile Dashboard...
echo Buka Dashboard HP: http://^<IP_TAILSCALE_VPS^>:8765/dashboard
scalping-ai serve

echo.
echo [PERINGATAN] Server berhenti. Memulai ulang otomatis dalam 5 detik...
timeout /t 5 /nobreak >nul
goto LOOP
