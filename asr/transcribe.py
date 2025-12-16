from __future__ import annotations

import argparse
import os
import time
from typing import List, Dict

import torch
from faster_whisper import WhisperModel
from .utils import write_jsonl


def _resolve_device(requested: str | None) -> str:
    d = (requested or "auto").lower()
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d in ("cuda", "gpu"):
        return "cuda"
    return "cpu"


def _compute_type_for(resolved_device: str) -> str:
    # CPU：int8 最穩
    # CUDA：float16 最快（若顯存小可改 int8_float16）
    return "float16" if resolved_device == "cuda" else "int8"


def transcribe_to_jsonl(
    audio_path: str,
    out_jsonl: str,
    model_size: str = "small",
    language: str | None = None,
    beam_size: int = 5,
    vad_filter: bool = True,
    device: str | None = None,  # cpu/cuda/auto
) -> None:
    t0 = time.time()

    resolved_device = _resolve_device(device)
    compute_type = _compute_type_for(resolved_device)

    # 建立模型（cuda 失敗就退回 cpu）
    try:
        model = WhisperModel(
            model_size,
            device=resolved_device,
            compute_type=compute_type,
        )
    except Exception as e:
        if resolved_device == "cuda":
            print(f"[WARN] CUDA load failed: {e}")
            print("[WARN] Falling back to CPU (int8).")
            resolved_device = "cpu"
            compute_type = "int8"
            model = WhisperModel(
                model_size,
                device=resolved_device,
                compute_type=compute_type,
            )
        else:
            raise

    segments, info = model.transcribe(
        audio_path,
        beam_size=beam_size,
        language=language,
        vad_filter=vad_filter,
    )

    records: List[Dict] = []
    for seg in segments:
        records.append(
            {
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "text": seg.text.strip(),
            }
        )

    out_dir = os.path.dirname(out_jsonl)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    write_jsonl(out_jsonl, records)

    print(f"Device used: {resolved_device} ({compute_type})")
    print(f"Detected language: {info.language} (prob={info.language_probability:.2f})")
    print(f"Saved {len(records)} segments -> {out_jsonl} in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser(description="音檔 → JSONL 逐字稿")
    ap.add_argument("--audio", required=True, help="音檔路徑 (.wav/.m4a/...)")
    ap.add_argument("--out", required=True, help="輸出 JSONL 路徑")
    ap.add_argument("--model", default="small", help="Whisper 模型大小：tiny/base/small/medium/large")
    ap.add_argument("--lang", default=None, help="預設 None 自動偵測；或指定 'zh','en' 等")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--no-vad", action="store_true", help="關閉 VAD 過濾")
    ap.add_argument("--device", default="auto", help="auto / cpu / cuda")
    args = ap.parse_args()

    transcribe_to_jsonl(
        audio_path=args.audio,
        out_jsonl=args.out,
        model_size=args.model,
        language=args.lang,
        beam_size=args.beam,
        vad_filter=not args.no_vad,
        device=args.device,
    )


if __name__ == "__main__":
    main()
