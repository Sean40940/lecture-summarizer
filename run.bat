@echo off
cd /d %~dp0

REM ---- 0) 檢查 Python ----
python --version >nul 2>&1
if errorlevel 1 (
  echo [ERROR] This app needs Python 3.10+ installed.
  echo Install from https://www.python.org/downloads/  (tick "Add python to PATH")
  pause
  exit /b 1
)

REM ---- 1) 建立 venv（若不存在）----
if not exist ".venv\Scripts\python.exe" (
  echo [INFO] Creating venv...
  python -m venv .venv
)

REM ---- 2) 安裝依賴 ----
echo [INFO] Installing dependencies...
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

REM ---- 3) 強制 CPU（避免 cudnn/GPU 雷）----
set CUDA_VISIBLE_DEVICES=
set CT2_USE_CUDA=0

REM ---- 4) 啟動 ----
echo [INFO] Starting Streamlit...
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501

pause
