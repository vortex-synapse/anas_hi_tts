"""Non-English-biased Hinglish CER/WER evaluation harness.

Normalizes BOTH ground-truth test prompts and ASR transcripts through
`src.frontend.normalizer` into canonical NFC Devanagari before computing
CER/WER with `jiwer`, preventing false penalties when ASR outputs mixed-script
Roman English words for correctly pronounced Hinglish audio.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import jiwer

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.frontend.normalizer import HinglishNormalizer


class ASRBackend(Protocol):
    name: str

    def transcribe(self, audio_path: Path, prompt_item: dict[str, Any]) -> str:
        ...


class MockASRBackend:
    """Deterministic local ASR simulator for CPU verification without multi-GB weights."""

    name = "mock-hinglish-asr"

    def transcribe(self, audio_path: Path, prompt_item: dict[str, Any]) -> str:
        # Simulate an English-biased ASR returning mixed Romanized/Devanagari forms
        # plus occasional realistic Devanagari phonetic drift on stress categories.
        text = prompt_item["text"]
        cat = prompt_item["category"]
        idx = int(prompt_item["id"].split("_")[-1])
        if cat == "nukta" and idx % 3 == 0:
            # Simulate dropped nukta on one word to test sensitivity.
            return text.replace("ज़", "ज", 1).replace("z", "j", 1)
        if cat == "vowel_length" and idx % 4 == 0:
            return text.replace("ी", "ि", 1)
        if cat == "code_switching" and idx % 2 == 0:
            return text.replace("₹1,250", "Rs 1250")
        return text


class WhisperASRBackend:
    """HuggingFace Transformers Whisper / Indic-ASR pluggable scoring backend."""

    def __init__(self, model_id: str = "openai/whisper-small", language: str = "hi") -> None:
        import torch
        from transformers import pipeline

        self.name = model_id
        device = 0 if torch.cuda.is_available() else -1
        self.pipe = pipeline("automatic-speech-recognition", model=model_id, device=device)
        self.language = language

    def transcribe(self, audio_path: Path, prompt_item: dict[str, Any]) -> str:
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file missing for {prompt_item['id']}: {audio_path}")
        res = self.pipe(str(audio_path), generate_kwargs={"language": self.language})
        return str(res.get("text", "")).strip()


def _normalize_for_scoring(text: str, normalizer: HinglishNormalizer) -> str:
    """Normalize text to canonical Devanagari and strip trailing punctuation for ASR scoring."""
    canon = normalizer.normalize(text)
    for ch in (",", ".", "!", "?", "।", "..."):
        canon = canon.replace(ch, " ")
    return " ".join(canon.split())


def synthesize_stress_suite(
    suite_path: Path,
    audio_dir: Path,
    base_model: str = "ai4bharat/IndicF5",
    adapter_dir: Path | None = None,
    ref_audio_path: Path | None = None,
    ref_text: str | None = None,
) -> Path:
    """Synthesize all prompts in stress_suite.json using IndicF5 + optional LoRA adapter."""
    import numpy as np
    import soundfile as sf

    from src.infer.server import TTSService

    chosen_adapter = adapter_dir
    if chosen_adapter and (chosen_adapter / "best_adapter" / "adapter_config.json").is_file():
        chosen_adapter = chosen_adapter / "best_adapter"

    # Auto-pick reference clip + transcript from val.jsonl if omitted.
    if ref_audio_path is None:
        val_manifest = ROOT_DIR / "data" / "manifests" / "val.jsonl"
        if val_manifest.is_file():
            first_line = next((l for l in val_manifest.read_text(encoding="utf-8").splitlines() if l.strip()), None)
            if first_line:
                rec = json.loads(first_line)
                cand = Path(rec["audio_filepath"])
                if cand.is_file():
                    ref_audio_path = cand
                    ref_text = ref_text or rec.get("text", "")

    svc = TTSService(base_model=base_model, adapter_dir=chosen_adapter, mock_tts=False)
    suite: list[dict[str, Any]] = json.loads(suite_path.read_text(encoding="utf-8"))
    audio_dir.mkdir(parents=True, exist_ok=True)

    for item in suite:
        out_wav = audio_dir / f"{item['id']}.wav"
        wav_bytes, _ = svc.synthesize(
            text=item["text"],
            ref_audio_path=str(ref_audio_path) if ref_audio_path else None,
            ref_text=ref_text,
        )
        out_wav.write_bytes(wav_bytes)
    return audio_dir


def run_evaluation(
    suite_path: Path,
    output_dir: Path,
    audio_dir: Path | None = None,
    mock: bool = False,
    asr_model: str = "openai/whisper-small",
) -> dict[str, Any]:
    suite: list[dict[str, Any]] = json.loads(suite_path.read_text(encoding="utf-8"))
    normalizer = HinglishNormalizer()
    backend: ASRBackend = MockASRBackend() if mock else WhisperASRBackend(model_id=asr_model)

    per_item: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)

    refs_all: list[str] = []
    hyps_all: list[str] = []

    for item in suite:
        item_id = item["id"]
        audio_path = (audio_dir / f"{item_id}.wav") if audio_dir else Path(f"{item_id}.wav")
        raw_hyp = backend.transcribe(audio_path, item)

        norm_ref = _normalize_for_scoring(item["text"], normalizer)
        norm_hyp = _normalize_for_scoring(raw_hyp, normalizer)

        if not norm_ref:
            norm_ref = " "
        if not norm_hyp:
            norm_hyp = " "

        cer_val = float(jiwer.cer(norm_ref, norm_hyp))
        wer_val = float(jiwer.wer(norm_ref, norm_hyp))

        refs_all.append(norm_ref)
        hyps_all.append(norm_hyp)

        entry = {
            "id": item_id,
            "category": item["category"],
            "focus": item.get("focus", ""),
            "raw_reference": item["text"],
            "raw_hypothesis": raw_hyp,
            "normalized_reference": norm_ref,
            "normalized_hypothesis": norm_hyp,
            "cer": round(cer_val, 4),
            "wer": round(wer_val, 4),
        }
        per_item.append(entry)
        by_category[item["category"]].append(entry)

    overall_cer = float(jiwer.cer(refs_all, hyps_all))
    overall_wer = float(jiwer.wer(refs_all, hyps_all))

    category_summary: dict[str, dict[str, Any]] = {}
    for cat, entries in by_category.items():
        c_refs = [e["normalized_reference"] for e in entries]
        c_hyps = [e["normalized_hypothesis"] for e in entries]
        category_summary[cat] = {
            "count": len(entries),
            "cer": round(float(jiwer.cer(c_refs, c_hyps)), 4),
            "wer": round(float(jiwer.wer(c_refs, c_hyps)), 4),
        }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "mock" if mock else "asr",
        "asr_backend": backend.name,
        "suite_size": len(suite),
        "overall": {
            "cer": round(overall_cer, 4),
            "wer": round(overall_wer, 4),
        },
        "by_category": category_summary,
        "items": per_item,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    md_path = output_dir / "report.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_format_markdown_report(report), encoding="utf-8")
    return report


def _format_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Hinglish TTS Evaluation Report",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Mode:** `{report['mode']}` (`{report['asr_backend']}`)",
        f"- **Suite Size:** {report['suite_size']} sentences",
        f"- **Overall CER:** `{report['overall']['cer']:.4f}`",
        f"- **Overall WER:** `{report['overall']['wer']:.4f}`",
        "",
        "## Per-Category Breakdown",
        "",
        "| Category | Count | CER | WER |",
        "|---|---:|---:|---:|",
    ]
    for cat, stats in report["by_category"].items():
        lines.append(f"| `{cat}` | {stats['count']} | {stats['cer']:.4f} | {stats['wer']:.4f} |")

    lines.extend(["", "## Sample Details", ""])
    for item in report["items"]:
        lines.append(
            f"- **{item['id']}** (`{item['category']}`) — CER: `{item['cer']:.4f}`, WER: `{item['wer']:.4f}`  \n"
            f"  Ref: `{item['normalized_reference']}`  \n"
            f"  Hyp: `{item['normalized_hypothesis']}`"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hinglish TTS intelligibility (CER/WER).")
    parser.add_argument(
        "--suite",
        type=Path,
        default=ROOT_DIR / "src" / "eval" / "stress_suite.json",
    )
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "eval_results")
    parser.add_argument("--asr-model", type=str, default="openai/whisper-small")
    parser.add_argument("--synthesize", action="store_true", help="Synthesize suite WAVs via IndicF5 + LoRA first.")
    parser.add_argument("--base-model", type=str, default="ai4bharat/IndicF5")
    parser.add_argument("--adapter-dir", type=Path, default=ROOT_DIR / "checkpoints" / "indicf5_hinglish_lora")
    parser.add_argument("--ref-audio", type=Path, default=None)
    parser.add_argument("--ref-text", type=str, default=None)
    parser.add_argument("--mock", action="store_true", help="Run local mock ASR evaluation.")
    args = parser.parse_args()

    audio_dir = args.audio_dir
    if args.synthesize and not args.mock:
        audio_dir = audio_dir or (ROOT_DIR / "eval_audio")
        synthesize_stress_suite(
            suite_path=args.suite,
            audio_dir=audio_dir,
            base_model=args.base_model,
            adapter_dir=args.adapter_dir,
            ref_audio_path=args.ref_audio,
            ref_text=args.ref_text,
        )

    report = run_evaluation(
        suite_path=args.suite,
        output_dir=args.output_dir,
        audio_dir=audio_dir,
        mock=args.mock,
        asr_model=args.asr_model,
    )
    print(
        json.dumps(
            {
                "mode": report["mode"],
                "suite_size": report["suite_size"],
                "overall": report["overall"],
                "by_category": report["by_category"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
