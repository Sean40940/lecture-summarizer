import argparse
import os
import json

import torch
import whisperx
from whisperx.diarize import DiarizationPipeline
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

def resolve_device(requested: str) -> str:
    d = (requested or "auto").lower()
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d in ("cuda", "gpu"):
        return "cuda"
    return "cpu"


def compute_type_for(device: str) -> str:
    # CPU: int8 最穩（避免 float16 問題）
    # CUDA: float16 最快（顯存太小可改成 "int8_float16"）
    return "float16" if device == "cuda" else "int8"


def diarize_audio(audio_path, out_jsonl, model_size="small", device="auto"):
    # 0) resolve device
    resolved_device = resolve_device(device)
    compute_type = compute_type_for(resolved_device)

    print(f"[WhisperX] Loading ASR model ({model_size}) on {resolved_device} ({compute_type}) ...")

    # 1) Load ASR model with safe fallback
    try:
        model = whisperx.load_model(
            model_size,
            device=resolved_device,
            compute_type=compute_type,
        )
    except Exception as e:
        # 使用者選 cuda 但環境不完整（cudnn / cuda / driver）時，自動退回 CPU
        if resolved_device == "cuda":
            print(f"[WARN] CUDA load failed: {e}")
            print("[WARN] Falling back to CPU (int8).")
            resolved_device = "cpu"
            compute_type = "int8"
            model = whisperx.load_model(
                model_size,
                device=resolved_device,
                compute_type=compute_type,
            )
        else:
            raise

    # 2) Transcribe
    print("[WhisperX] Transcribing ...")
    result = model.transcribe(audio_path)
    language = result["language"]
    print(f"[WhisperX] Detected language: {language}")

    # 3) Alignment model (新版不能加 compute_type)
    print("[WhisperX] Loading alignment model ...")
    align_model, metadata = whisperx.load_align_model(
        language_code=language,
        device=resolved_device,
    )
    aligned_result = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio_path,
        device=resolved_device,
    )

    # 4) Speaker diarization
    print("[WhisperX] Running speaker diarization ...")
    hf_token = os.getenv("HUGGINGFACE_TOKEN")
    if not hf_token:
        raise ValueError("請先設定環境變數 HUGGINGFACE_TOKEN（或寫在 .env）")

    diarize = DiarizationPipeline(
        use_auth_token=hf_token,
        device=resolved_device,
    )
    speaker_segments = diarize(audio_path)

    # 5) Merge diarization into aligned segments
    merged = whisperx.assign_word_speakers(speaker_segments, aligned_result)

    # 6) Output JSONL
    print(f"[WhisperX] Saving to {out_jsonl} ...")
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True) if os.path.dirname(out_jsonl) else None

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for seg in merged["segments"]:
            entry = {
                "start": seg["start"],
                "end": seg["end"],
                "speaker": seg.get("speaker", "Unknown"),
                "text": seg["text"],
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("[OK] Diarization completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WhisperX Speaker Diarization (New API)")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="small")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda")
    args = parser.parse_args()

    diarize_audio(
        audio_path=args.audio,
        out_jsonl=args.out,
        model_size=args.model,
        device=args.device,
    )
