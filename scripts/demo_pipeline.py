from __future__ import annotations
import argparse, os, shutil
from rich import print
from asr.transcribe import transcribe_to_jsonl
from summarizer.summarize import (
    load_segments,
    summarize_segments,
    render_markdown,
)

def main():
    ap = argparse.ArgumentParser(
        description="Demo pipeline: 音檔 → 逐字稿(JSONL) → 摘要(Markdown)"
    )
    ap.add_argument("--audio", help="音檔路徑；若省略則用 sample.jsonl 測試", default=None)
    ap.add_argument("--out-dir", default="outputs", help="輸出資料夾")
    ap.add_argument("--model", default="small", help="Whisper 模型大小")
    ap.add_argument("--provider", default="offline", choices=["offline", "openai"])
    ap.add_argument("--lesson-id", default="demo")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jsonl_path = os.path.join(args.out_dir, "transcript.jsonl")

    # Step 1: 語音轉逐字稿
    if args.audio:
        print(f"[cyan]轉寫音檔 → JSONL ...[/] {args.audio}")
        transcribe_to_jsonl(
            audio_path=args.audio,
            out_jsonl=jsonl_path,
            model_size=args.model,
            vad_filter=True,
        )
    else:
        # 沒給音檔 → 用 sample.jsonl
        src = os.path.join("data", "stt", "sample.jsonl")
        shutil.copy(src, jsonl_path)
        print(f"[yellow]未提供音檔，改用 sample:[/] {src}")

    # Step 2: 逐字稿 → 摘要
    print("[cyan]生成摘要 (Markdown)...[/]")
    segs = load_segments(jsonl_path)
    md_body = summarize_segments(segs, provider=args.provider)
    md_full = render_markdown(md_body, lesson_id=args.lesson_id)

    md_path = os.path.join(args.out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_full)
    print(f"[green]完成！[/] 摘要已存檔 → {md_path}")

if __name__ == "__main__":
    main()
