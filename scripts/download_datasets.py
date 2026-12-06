"""Automated, resumable dataset downloader and converter for Hindi/Hinglish TTS.

Primary corpus:
  - OpenSLR-104 (MUCS 2021 Hindi-English code-switched corpus from IIT-B Spoken Tutorial)
Optional dataset hooks:
  - SYSPIN, SPICOR, and custom local recordings in `data/raw/custom/`.

Converts downloaded/staged audio + transcripts into unified `metadata.jsonl`
manifests compatible with `src/data/prepare_audio.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

OPENSLR104_ARCHIVES: dict[str, list[str]] = {
    "test": [
        "https://www.openslr.org/resources/104/Hindi-English_test.tar.gz",
        "https://openslr.elda.org/resources/104/Hindi-English_test.tar.gz",
        "https://openslr.magicdatatech.com/resources/104/Hindi-English_test.tar.gz",
    ],
    "train": [
        "https://www.openslr.org/resources/104/Hindi-English_train.tar.gz",
        "https://openslr.elda.org/resources/104/Hindi-English_train.tar.gz",
        "https://openslr.magicdatatech.com/resources/104/Hindi-English_train.tar.gz",
    ],
}

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def download_resumable(
    urls: list[str],
    dest_path: Path,
    chunk_size: int = 1024 * 1024,
    max_retries: int = 5,
) -> Path:
    """Download a file with HTTP Range resume and mirror fallback."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    if dest_path.is_file() and dest_path.stat().st_size > 0:
        print(f"[SKIP] Already downloaded: {dest_path}")
        return dest_path

    last_err: Exception | None = None
    for url in urls:
        for attempt in range(1, max_retries + 1):
            existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
            headers = {"User-Agent": "HinglishTTS-Downloader/1.0"}
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (existing_bytes > 0 and status == 206) else "wb"
                    if mode == "wb" and existing_bytes > 0:
                        existing_bytes = 0
                    total_header = resp.headers.get("Content-Length")
                    total_bytes = (
                        existing_bytes + int(total_header) if total_header and total_header.isdigit() else None
                    )
                    downloaded = existing_bytes
                    with part_path.open(mode) as fh:
                        while True:
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            fh.write(chunk)
                            downloaded += len(chunk)
                            if total_bytes:
                                pct = (downloaded / total_bytes) * 100.0
                                print(
                                    f"\r[DL] {dest_path.name}: {downloaded / (1024**2):.1f} / "
                                    f"{total_bytes / (1024**2):.1f} MB ({pct:.1f}%)",
                                    end="",
                                    flush=True,
                                )
                    print()
                part_path.replace(dest_path)
                return dest_path
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and part_path.is_file():
                    part_path.replace(dest_path)
                    return dest_path
                last_err = exc
            except Exception as exc:
                last_err = exc
            wait_s = min(30, 2 ** attempt)
            print(f"\n[WARN] Attempt {attempt}/{max_retries} failed for {url}: {last_err}. Retrying in {wait_s}s...")
            time.sleep(wait_s)

    raise RuntimeError(f"Failed downloading {dest_path.name} from all mirrors. Last error: {last_err}")


def _extract_archive(archive_path: Path, extract_dir: Path) -> Path:
    marker = extract_dir / ".extracted_ok"
    if marker.is_file():
        print(f"[SKIP] Already extracted: {extract_dir}")
        return extract_dir

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] Extracting {archive_path} -> {extract_dir}")
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = (extract_dir / member.name).resolve()
            if not str(member_path).startswith(str(extract_dir.resolve())):
                raise ValueError(f"Unsafe tar path detected: {member.name}")
        tf.extractall(extract_dir)
    marker.write_text("ok\n", encoding="utf-8")
    return extract_dir


def _parse_kaldi_key_value(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                mapping[parts[0]] = parts[1].strip()
    return mapping


def _find_audio_by_stem(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            index[p.stem] = p
            index[p.name] = p
    return index


def _slice_wav_segment(
    src_wav: Path,
    start_sec: float,
    end_sec: float,
    dst_wav: Path,
) -> bool:
    info = sf.info(str(src_wav))
    sr = info.samplerate
    start_frame = max(0, int(round(start_sec * sr)))
    end_frame = min(info.frames, int(round(end_sec * sr)))
    if end_frame <= start_frame:
        return False
    dur = (end_frame - start_frame) / float(sr)
    if dur < 1.0 or dur > 20.0:
        return False
    data, _ = sf.read(str(src_wav), start=start_frame, stop=end_frame, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), data, sr, subtype="PCM_16")
    return True


def convert_openslr104(
    extracted_dir: Path,
    dataset_out_dir: Path,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Convert OpenSLR-104 Kaldi/file metadata into unified metadata.jsonl for prepare_audio.py."""
    dataset_out_dir.mkdir(parents=True, exist_ok=True)
    wavs_out = dataset_out_dir / "wavs"
    wavs_out.mkdir(parents=True, exist_ok=True)

    text_files = sorted(extracted_dir.rglob("text"))
    wav_scp_files = sorted(extracted_dir.rglob("wav.scp"))
    segments_files = sorted(extracted_dir.rglob("segments"))
    audio_index = _find_audio_by_stem(extracted_dir)

    records: list[dict[str, Any]] = []

    if text_files and wav_scp_files:
        texts = _parse_kaldi_key_value(text_files[0])
        wav_scp = _parse_kaldi_key_value(wav_scp_files[0])

        # Resolve wav.scp references against extracted_dir or indexed audio files.
        resolved_recs: dict[str, Path] = {}
        for rec_id, ref in wav_scp.items():
            # Strip trailing pipe commands if any; OpenSLR 104 uses plain wav paths.
            tok = ref.strip().split()[-1] if ref.strip().endswith("|") else ref.strip()
            cand = extracted_dir / tok
            if cand.is_file():
                resolved_recs[rec_id] = cand
            elif Path(tok).name in audio_index:
                resolved_recs[rec_id] = audio_index[Path(tok).name]
            elif Path(tok).stem in audio_index:
                resolved_recs[rec_id] = audio_index[Path(tok).stem]

        if segments_files:
            with segments_files[0].open("r", encoding="utf-8") as fh:
                for line in fh:
                    if max_samples is not None and len(records) >= max_samples:
                        break
                    parts = line.strip().split()
                    if len(parts) < 4:
                        continue
                    utt_id, rec_id, start_s, end_s = parts[0], parts[1], float(parts[2]), float(parts[3])
                    transcript = texts.get(utt_id, "").strip()
                    src_wav = resolved_recs.get(rec_id)
                    if not transcript or not src_wav:
                        continue
                    dst_wav = wavs_out / f"{utt_id}.wav"
                    if dst_wav.is_file() or _slice_wav_segment(src_wav, start_s, end_s, dst_wav):
                        records.append({
                            "id": utt_id,
                            "audio_filepath": str(dst_wav.resolve()),
                            "text": transcript,
                            "bucket": "mixed_script_hinglish",
                        })
        else:
            for utt_id, transcript in texts.items():
                if max_samples is not None and len(records) >= max_samples:
                    break
                src_wav = resolved_recs.get(utt_id) or audio_index.get(utt_id)
                if not src_wav or not transcript:
                    continue
                records.append({
                    "id": utt_id,
                    "audio_filepath": str(src_wav.resolve()),
                    "text": transcript,
                    "bucket": "mixed_script_hinglish",
                })
    else:
        # Fallback for TSV/CSV/sidecar txt layout.
        for txt_path in sorted(extracted_dir.rglob("*.txt")):
            if max_samples is not None and len(records) >= max_samples:
                break
            wav_path = audio_index.get(txt_path.stem)
            if not wav_path:
                continue
            transcript = txt_path.read_text(encoding="utf-8").strip()
            if transcript:
                records.append({
                    "id": txt_path.stem,
                    "audio_filepath": str(wav_path.resolve()),
                    "text": transcript,
                    "bucket": "mixed_script_hinglish",
                })

    manifest_path = dataset_out_dir / "metadata.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "dataset": "openslr104",
        "converted_samples": len(records),
        "manifest_path": str(manifest_path),
    }


def _convert_hf_or_local_dataset(
    name: str,
    local_dir: Path | None,
    hf_repo: str | None,
    hf_config: str | None,
    hf_split: str,
    dataset_out_dir: Path,
    max_samples: int | None,
    bucket_hint: str,
) -> dict[str, Any]:
    """Hook for SYSPIN / SPICOR from local directory or HuggingFace datasets."""
    dataset_out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    if local_dir and local_dir.is_dir():
        from src.data.prepare_audio import discover_pairs

        for idx, pair in enumerate(discover_pairs(local_dir)):
            if max_samples is not None and idx >= max_samples:
                break
            records.append({
                "id": f"{name}_{idx:06d}",
                "audio_filepath": str(Path(pair["audio_path"]).resolve()),
                "text": pair["raw_text"],
                "bucket": pair.get("bucket_hint") or bucket_hint,
            })
    elif hf_repo:
        from datasets import load_dataset

        ds = load_dataset(hf_repo, hf_config, split=hf_split, streaming=True)
        wavs_out = dataset_out_dir / "wavs"
        wavs_out.mkdir(parents=True, exist_ok=True)
        for idx, row in enumerate(ds):
            if max_samples is not None and idx >= max_samples:
                break
            text_val = row.get("text") or row.get("transcript") or row.get("sentence") or ""
            audio_obj = row.get("audio")
            if not text_val or not audio_obj:
                continue
            wav_path = wavs_out / f"{name}_{idx:06d}.wav"
            sf.write(
                str(wav_path),
                np.asarray(audio_obj["array"], dtype=np.float32),
                int(audio_obj["sampling_rate"]),
                subtype="PCM_16",
            )
            records.append({
                "id": f"{name}_{idx:06d}",
                "audio_filepath": str(wav_path.resolve()),
                "text": str(text_val).strip(),
                "bucket": bucket_hint,
            })
    else:
        return {
            "dataset": name,
            "status": "skipped",
            "reason": f"Provide --{name}-dir or --{name}-hf-repo to ingest {name.upper()}.",
        }

    manifest_path = dataset_out_dir / "metadata.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {
        "dataset": name,
        "converted_samples": len(records),
        "manifest_path": str(manifest_path),
    }


def index_custom_recordings(custom_dir: Path, max_samples: int | None = None) -> dict[str, Any]:
    """Discover custom recordings in `data/raw/custom/` and emit unified metadata.jsonl."""
    custom_dir.mkdir(parents=True, exist_ok=True)
    from src.data.prepare_audio import discover_pairs

    pairs = discover_pairs(custom_dir)
    if max_samples is not None:
        pairs = pairs[:max_samples]
    records = [
        {
            "id": f"custom_{idx:06d}_{Path(p['audio_path']).stem}",
            "audio_filepath": str(Path(p["audio_path"]).resolve()),
            "text": p["raw_text"],
            "bucket": p.get("bucket_hint"),
        }
        for idx, p in enumerate(pairs)
    ]
    manifest_path = custom_dir / "metadata.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {
        "dataset": "custom",
        "converted_samples": len(records),
        "manifest_path": str(manifest_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and standardize Hindi/Hinglish TTS datasets (OpenSLR-104, SYSPIN, SPICOR, custom)."
    )
    parser.add_argument(
        "--dataset",
        choices=["openslr104", "syspin", "spicor", "custom", "all"],
        default="openslr104",
        help="Dataset source to download/prepare.",
    )
    parser.add_argument(
        "--split",
        choices=["auto", "test", "train"],
        default="auto",
        help="OpenSLR-104 archive split ('auto' uses 443MB test set when max-samples <= 2000, else train).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum utterances to extract/convert per dataset (e.g., 500 for Kaggle sanity runs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "data" / "raw",
        help="Base raw dataset output directory.",
    )
    parser.add_argument("--cache-dir", type=Path, default=ROOT_DIR / "data" / ".downloads")
    parser.add_argument("--syspin-dir", type=Path, default=None)
    parser.add_argument("--syspin-hf-repo", type=str, default=None)
    parser.add_argument("--spicor-dir", type=Path, default=None)
    parser.add_argument("--spicor-hf-repo", type=str, default=None)
    parser.add_argument("--hf-split", type=str, default="train")
    args = parser.parse_args()

    results: list[dict[str, Any]] = []
    targets = (
        ["openslr104", "syspin", "spicor", "custom"]
        if args.dataset == "all"
        else [args.dataset]
    )

    if "openslr104" in targets:
        chosen_split = args.split
        if chosen_split == "auto":
            chosen_split = "test" if (args.max_samples is not None and args.max_samples <= 2000) else "train"
        archive_name = f"Hindi-English_{chosen_split}.tar.gz"
        archive_path = download_resumable(
            OPENSLR104_ARCHIVES[chosen_split],
            args.cache_dir / "openslr104" / archive_name,
        )
        extracted_dir = _extract_archive(
            archive_path,
            args.cache_dir / "openslr104" / f"extracted_{chosen_split}",
        )
        results.append(
            convert_openslr104(
                extracted_dir=extracted_dir,
                dataset_out_dir=args.output_dir / "openslr104",
                max_samples=args.max_samples,
            )
        )

    if "syspin" in targets:
        results.append(
            _convert_hf_or_local_dataset(
                name="syspin",
                local_dir=args.syspin_dir,
                hf_repo=args.syspin_hf_repo,
                hf_config="hi",
                hf_split=args.hf_split,
                dataset_out_dir=args.output_dir / "syspin",
                max_samples=args.max_samples,
                bucket_hint="pure_devanagari_hindi",
            )
        )

    if "spicor" in targets:
        results.append(
            _convert_hf_or_local_dataset(
                name="spicor",
                local_dir=args.spicor_dir,
                hf_repo=args.spicor_hf_repo,
                hf_config=None,
                hf_split=args.hf_split,
                dataset_out_dir=args.output_dir / "spicor",
                max_samples=args.max_samples,
                bucket_hint="pure_devanagari_hindi",
            )
        )

    if "custom" in targets:
        results.append(
            index_custom_recordings(
                custom_dir=args.output_dir / "custom",
                max_samples=args.max_samples,
            )
        )

    print(json.dumps({"results": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
