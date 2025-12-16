from __future__ import annotations
import os, argparse, json, datetime, sys
from typing import List, Dict, Iterable
from dotenv import load_dotenv

PROMPT_TEMPLATE = """你是「課堂筆記整理助理」。請將輸入的逐字稿轉為結構化摘要（繁體中文），輸出 Markdown，包含四節：

A. 重點條列：5–10 點，每點 ≤ 25 字。
B. 名詞解釋與公式：列出專有名詞、符號或定義（若無則省略）。
C. 問答與待釐清：可能的考題、需補充的地方（以條列表示）。
D. 時間軸摘要：以 mm:ss 標示 6–12 個關鍵轉折句。

原則：
- 忠實於內容，不臆測；若不確定請標註「(待確認)」。
- 保留重要數字、步驟、定理名稱；合併重複段落。
- 若偵測到多講者，請以 [講者]/[學生] 標示。
"""

def load_segments(jsonl_path: str) -> List[Dict]:
    segs: List[Dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                segs.append(json.loads(line))
    return segs

def join_segments_for_llm(segments: Iterable[Dict], max_chars: int = 12000) -> str:
    # 把段落壓成文字，並限制長度避免超時或超 token
    lines, total = [], 0
    for s in segments:
        chunk = f"[{int(s['start'])}-{int(s['end'])}] {s['text']}\n"
        if total + len(chunk) > max_chars:
            break
        lines.append(chunk); total += len(chunk)
    return "".join(lines)

def render_markdown(summary_text: str, lesson_id: str = "demo") -> str:
    fm = f"""---
lesson_id: {lesson_id}
created_at: {datetime.datetime.now().isoformat(timespec='seconds')}
---
"""
    return fm + summary_text.strip() + "\n"

def _summarize_with_openai(prompt: str, content: str, model: str, timeout: int = 60) -> str:
    # 先用新版 Responses API，帶 timeout；失敗再退回舊版 ChatCompletion
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 未設定（.env 或環境變數）")

    print(f"[summarizer] Using model={model}, content_len={len(content)}, timeout={timeout}s")
    sys.stdout.flush()

    try:
        from openai import OpenAI
        client = OpenAI()
        client = client.with_options(timeout=timeout)
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": content},
            ],
            temperature=0.3,
        )
        return resp.output_text
    except Exception as e1:
        print(f"[summarizer] Responses API failed: {e1} -> fallback ChatCompletion", flush=True)
        try:
            import openai
            openai.api_key = api_key
            resp = openai.ChatCompletion.create(
                model=model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": content},
                ],
                temperature=0.3,
                request_timeout=timeout,
            )
            return resp["choices"][0]["message"]["content"]
        except Exception as e2:
            raise RuntimeError(f"OpenAI 調用失敗：{e1} / {e2}")

def _summarize_offline(segments: List[Dict]) -> str:
    head = segments[:8]
    bullet = "\n".join(f"- {s['text'][:28]}..." for s in head)
    timeline_items = []
    for s in head:
        mm = int(s["start"] // 60); ss = int(s["start"] % 60)
        timeline_items.append(f"- {mm:02d}:{ss:02d} {s['text'][:24]}...")
    md = (
        "# A. 重點條列\n" + bullet +
        "\n\n# B. 名詞解釋與公式\n- (待確認)\n"
        "\n# C. 問答與待釐清\n- (待確認)\n"
        "\n# D. 時間軸摘要\n" + "\n".join(timeline_items) + "\n"
    )
    return md

def summarize_segments(segments: List[Dict], provider: str = "offline", model: str = "gpt-4o-mini") -> str:
    text = join_segments_for_llm(segments)  # 限長處理
    if provider == "openai":
        return _summarize_with_openai(PROMPT_TEMPLATE, text, model=model, timeout=60)
    elif provider == "offline":
        return _summarize_offline(segments)
    else:
        raise ValueError("未知 provider，請用 'offline' 或 'openai'")

def main():
    load_dotenv()
    ap = argparse.ArgumentParser(description="逐字稿 JSONL → 結構化 Markdown 摘要")
    ap.add_argument("--jsonl", required=True, help="asr 輸出的 JSONL 路徑")
    ap.add_argument("--out", required=True, help="輸出 Markdown 路徑")
    ap.add_argument("--provider", default="offline", choices=["offline", "openai"])
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    ap.add_argument("--lesson-id", default="demo")
    args = ap.parse_args()

    segs = load_segments(args.jsonl)
    print(f"[summarizer] segments={len(segs)}; out={args.out}")
    md_body = summarize_segments(segs, provider=args.provider, model=args.model)
    md_full = render_markdown(md_body, lesson_id=args.lesson_id)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(md_full)
    print(f"[summarizer] Saved -> {args.out}")

if __name__ == "__main__":
    main()
