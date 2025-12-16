# 課堂錄音＋AI 總結器（Starter）

> 把 60 分鐘課濃縮成 5 分鐘重點：錄音 → 語音轉文字（ASR） → LLM 結構化摘要 → 匯出 Markdown/PDF。

## 快速開始
```bash
# 建立虛擬環境
python -m venv .venv
source .venv/bin/activate   # Windows 用 .venv\Scripts\activate

# 安裝套件
pip install -r requirements.txt

# 設定 API Key（若要用 LLM 摘要）
cp .env.example .env

# 跑一條示範管線
python scripts/demo_pipeline.py --out-dir outputs
