@echo off
setlocal
title Scalping AI - Windows VPS 1-Click Installer

echo ============================================================
echo   Scalping AI Installer (Exness & Headway MT5 + HP Control)
echo ============================================================
echo.

cd /d "%~dp0.."

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.11/3.12 tidak ditemukan!
    echo Silakan install Python 3.12 dari https://www.python.org/downloads/
    echo Pastikan centang "Add Python to PATH" saat instalasi.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Membuat Python virtual environment...
    python -m venv .venv
)

echo [2/4] Menginstall Scalping AI dan library ML...
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -e ".[dev]"

if not exist ".env" (
    echo [3/4] Menyalin template .env...
    copy ".env.example" ".env" >nul
    echo.
    echo [PENTING] Silakan edit file .env lalu isi:
    echo   - SCALPING_BRIDGE_TOKEN (buat token acak rahasia)
    echo   - TELEGRAM_BOT_TOKEN dan TELEGRAM_CHAT_ID (untuk kontrol dari HP)
)

echo [4/4] Mengecek kesehatan environment...
scalping-ai doctor

echo.
echo ============================================================
echo   INSTALASI SELESAI!
echo   Langkah berikutnya:
echo   1. Edit file .env
echo   2. Export data MT5 & latih model (scalping-ai train / tune)
echo   3. Jalankan deploy\start_vps_windows.bat
echo ============================================================
pause
