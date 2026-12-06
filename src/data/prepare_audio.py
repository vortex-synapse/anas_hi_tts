"""Audio preprocessing pipeline for Hindi/Hinglish TTS datasets.

Scans `data/raw/` for audio + transcript pairs (.wav/.mp3/.flac paired with
.txt/.lab, CSV, or JSONL manifests supporting SYSPIN, SPICOR, IndicTTS, RASA,
and custom recordings), standardizes audio to 24kHz 16-bit Mono PCM WAV with
silence trimming and loudness normalization, filters duration (1.5s - 15.0s),
and normalizes transcripts via `src.frontend.normalizer`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.frontend.normalizer import HinglishNormalizer

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
TARGET_SR = 24_000
MIN_DURATION_SEC = 1.5
MAX_DURATION_SEC = 15.0
TOP_DB_TRIM = 30


def _ensure_ffmpeg_on_path() -> str | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    winget_links = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links"
    candidate = winget_links / "ffmpeg.exe"
    if candidate.exists():
        os.environ["PATH"] = f"{winget_links}{os.pathsep}{os.environ.get('PATH', '')}"
        return str(candidate)
    return None


def _load_audio_mono(path: Path) -> tuple[np.ndarray, int]:
    """Load audio file as float32 mono numpy array, using FFmpeg fallback if needed."""
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        return audio.astype(np.float32), int(sr)
    except Exception:
        ffmpeg = _ensure_ffmpeg_on_path()
        if not ffmpeg:
            audio, sr = librosa.load(str(path), sr=None, mono=True)
            return audio.astype(np.float32), int(sr)
        # Decode compressed formats via ffmpeg into float32 raw PCM pipe.
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SR),
            "pipe:1",
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True)
        audio = np.frombuffer(proc.stdout, dtype=np.float32)
        return audio, TARGET_SR


def _normalize_loudness(audio: np.ndarray, target_dbfs: float = -20.0, peak_limit: float = 0.95) -> np.ndarray:
    """RMS-normalize audio with peak clipping guard."""
    if audio.size == 0:
        return audio
    rms = float(np.sqrt(np.mean(np.square(audio))))
    if rms > 1e-8:
        target_rms = 10.0 ** (target_dbfs / 20.0)
        audio = audio * (target_rms / rms)
    peak = float(np.max(np.abs(audio)))
    if peak > peak_limit:
        audio = audio * (peak_limit / peak)
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def _infer_dataset_name(audio_path: Path, raw_dir: Path) -> str:
    try:
        rel = audio_path.relative_to(raw_dir)
        return rel.parts[0] if len(rel.parts) > 1 else "custom"
    except ValueError:
        return "custom"


def _resolve_audio_ref(ref: str, base_dir: Path, raw_dir: Path) -> Path | None:
    candidate = Path(ref)
    if candidate.is_file():
        return candidate
    for root in (base_dir, raw_dir):
        p = root / ref
        if p.is_file():
            return p
        # Check common audio subdirs (wavs/, audio/, clips/) for stem-only refs.
        for sub in ("", "wavs", "audio", "clips"):
            for ext in AUDIO_EXTS:
                alt = (root / sub / f"{ref}{ext}") if sub else (root / f"{ref}{ext}")
                if alt.is_file():
                    return alt
    return None


def _extract_record_fields(row: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    lowered = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
    audio_keys = ("audio_filepath", "audio_path", "wav_path", "filepath", "file_name", "filename", "audio", "path", "wav", "id", "utt_id")
    text_keys = ("text", "transcript", "transcription", "sentence", "normalized_text", "raw_text", "caption", "utterance")
    audio_ref = next((str(lowered[k]).strip() for k in audio_keys if k in lowered and str(lowered[k]).strip()), None)
    text_val = next((str(lowered[k]).strip() for k in text_keys if k in lowered and str(lowered[k]).strip()), None)
    bucket_hint = str(lowered["bucket"]).strip() if "bucket" in lowered and lowered["bucket"] else None
    return audio_ref, text_val, bucket_hint


def discover_pairs(raw_dir: Path) -> list[dict[str, Any]]:
    """Discover (audio_path, raw_text, source_dataset, bucket_hint) pairs under raw_dir."""
    pairs: list[dict[str, Any]] = []
    seen_audio: set[Path] = set()

    # 1. JSONL / JSON manifests (SYSPIN, RASA, custom).
    for manifest in sorted(raw_dir.rglob("*.jsonl")):
        with manifest.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                audio_ref, text_val, bucket_hint = _extract_record_fields(obj)
                if not audio_ref or not text_val:
                    continue
                audio_path = _resolve_audio_ref(audio_ref, manifest.parent, raw_dir)
                if audio_path and audio_path.resolve() not in seen_audio:
                    seen_audio.add(audio_path.resolve())
                    pairs.append({
                        "audio_path": audio_path,
                        "raw_text": text_val,
                        "source_dataset": _infer_dataset_name(audio_path, raw_dir),
                        "bucket_hint": bucket_hint,
                    })

    # 2. CSV / TSV manifests (IndicTTS, SPICOR, SYSPIN, LJSpeech-style).
    for csv_path in sorted(list(raw_dir.rglob("*.csv")) + list(raw_dir.rglob("*.tsv"))):
        delim = "\t" if csv_path.suffix.lower() == ".tsv" else ","
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            sample = fh.read(2048)
            fh.seek(0)
            if "|" in sample and delim not in sample.splitlines()[0]:
                for raw_line in fh:
                    parts = [p.strip() for p in raw_line.strip().split("|")]
                    if len(parts) >= 2:
                        audio_path = _resolve_audio_ref(parts[0], csv_path.parent, raw_dir)
                        if audio_path and audio_path.resolve() not in seen_audio:
                            seen_audio.add(audio_path.resolve())
                            pairs.append({
                                "audio_path": audio_path,
                                "raw_text": parts[1],
                                "source_dataset": _infer_dataset_name(audio_path, raw_dir),
                                "bucket_hint": None,
                            })
            else:
                reader = csv.DictReader(fh, delimiter=delim)
                for row in reader:
                    audio_ref, text_val, bucket_hint = _extract_record_fields(row)
                    if not audio_ref or not text_val:
                        continue
                    audio_path = _resolve_audio_ref(audio_ref, csv_path.parent, raw_dir)
                    if audio_path and audio_path.resolve() not in seen_audio:
                        seen_audio.add(audio_path.resolve())
                        pairs.append({
                            "audio_path": audio_path,
                            "raw_text": text_val,
                            "source_dataset": _infer_dataset_name(audio_path, raw_dir),
                            "bucket_hint": bucket_hint,
                        })

    # 3. Sidecar .txt / .lab files matching audio filenames.
    for audio_path in sorted(raw_dir.rglob("*")):
        if not audio_path.is_file() or audio_path.suffix.lower() not in AUDIO_EXTS:
            continue
        if audio_path.resolve() in seen_audio:
            continue
        txt_candidates = [
            audio_path.with_suffix(".txt"),
            audio_path.with_suffix(".lab"),
            audio_path.parent.parent / "txt" / f"{audio_path.stem}.txt",
            audio_path.parent.parent / "transcripts" / f"{audio_path.stem}.txt",
        ]
        txt_path = next((p for p in txt_candidates if p.is_file()), None)
        if txt_path is None:
            continue
        raw_text = txt_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            continue
        seen_audio.add(audio_path.resolve())
        pairs.append({
            "audio_path": audio_path,
            "raw_text": raw_text,
            "source_dataset": _infer_dataset_name(audio_path, raw_dir),
            "bucket_hint": None,
        })

    return pairs


def process_dataset(
    raw_dir: Path,
    processed_dir: Path,
    min_duration: float = MIN_DURATION_SEC,
    max_duration: float = MAX_DURATION_SEC,
    top_db: int = TOP_DB_TRIM,
) -> dict[str, Any]:
    """Process discovered audio-text pairs into 24kHz Mono 16-bit PCM WAVs + metadata.jsonl."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir = processed_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    normalizer = HinglishNormalizer()
    pairs = discover_pairs(raw_dir)
    records: list[dict[str, Any]] = []
    skipped = {"duration": 0, "empty_text": 0, "error": 0}

    for idx, item in enumerate(pairs):
        src_audio: Path = item["audio_path"]
        raw_text: str = item["raw_text"]
        try:
            audio, sr = _load_audio_mono(src_audio)
            if sr != TARGET_SR:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
            trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
            duration = float(len(trimmed)) / TARGET_SR
            if duration < min_duration or duration > max_duration:
                skipped["duration"] += 1
                continue

            norm_audio = _normalize_loudness(trimmed)
            norm_text = normalizer.normalize(raw_text)
            if not norm_text:
                skipped["empty_text"] += 1
                continue

            utt_id = f"{item['source_dataset']}_{idx:06d}_{src_audio.stem}"
            out_wav = wavs_dir / f"{utt_id}.wav"
            sf.write(str(out_wav), norm_audio, TARGET_SR, subtype="PCM_16")

            records.append({
                "id": utt_id,
                "audio_filepath": str(out_wav.resolve()),
                "raw_text": raw_text,
                "text": norm_text,
                "duration": round(duration, 4),
                "sample_rate": TARGET_SR,
                "char_len": len(norm_text),
                "utf8_byte_len": len(norm_text.encode("utf-8")),
                "source_dataset": item["source_dataset"],
                "bucket_hint": item["bucket_hint"],
            })
        except Exception as exc:
            skipped["error"] += 1
            print(f"[WARN] Failed processing {src_audio}: {exc}", file=sys.stderr)

    metadata_path = processed_dir / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "discovered": len(pairs),
        "processed": len(records),
        "skipped": skipped,
        "metadata_path": str(metadata_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Hindi/Hinglish TTS audio to 24kHz PCM WAV.")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=ROOT_DIR / "data" / "processed")
    parser.add_argument("--min-duration", type=float, default=MIN_DURATION_SEC)
    parser.add_argument("--max-duration", type=float, default=MAX_DURATION_SEC)
    parser.add_argument("--top-db", type=int, default=TOP_DB_TRIM)
    args = parser.parse_args()

    summary = process_dataset(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        top_db=args.top_db,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
