Set-Location -Path $PSScriptRoot

# 1) 啟用 venv
& .\.venv\Scripts\python.exe -m pip install -q -r requirements.txt

# 2) 強制 CPU（避免 cudnn / GPU 問題）
$env:CUDA_VISIBLE_DEVICES=""
$env:CT2_USE_CUDA="0"

# 3) 啟動 Streamlit（用 venv 的 python）
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
