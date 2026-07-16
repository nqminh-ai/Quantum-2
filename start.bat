@echo off
title QRW Market Microstructure Dashboard
echo ========================================================
echo   Starting QRW Market Microstructure Dashboard...
echo ========================================================

REM Check and activate virtual environment if it exists
IF EXIST "venv\Scripts\activate.bat" (
    echo [Info] Activating virtual environment - venv
    call venv\Scripts\activate.bat
) ELSE IF EXIST ".venv\Scripts\activate.bat" (
    echo [Info] Activating virtual environment - .venv
    call .venv\Scripts\activate.bat
) ELSE (
    echo [Info] No local virtual environment found, using global Python.
)

echo [Info] Launching Streamlit App...
REM Dashboard crisis/EWS cu da archive vao archive/crisis/dashboard/crisis_monitor.py.
REM Xem docs/superpowers/specs/2026-07-15-distributional-forecasting-design.md muc 1.
python -m streamlit run src/dashboard/app.py --server.headless true

pause
