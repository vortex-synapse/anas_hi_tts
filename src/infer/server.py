"""FastAPI TTS inference server for Hindi/Hinglish IndicF5 + LoRA.

Routes input text through `HinglishNormalizer` -> `chunk_text` -> model
synthesis -> 50ms crossfade `stitch_audio`, returning 24kHz 16-bit Mono PCM WAV.
Supports `--mock-tts` or `MOCK_TTS=1` (with automatic local CPU mock fallback
when GPU/base model weights are unavailable) for zero-download verification.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.frontend.normalizer import HinglishNormalizer
from src.infer.chunker import chunk_text, stitch_audio

TARGET_SR = 24_000
DEFAULT_INFER_CONFIG = ROOT_DIR / "configs" / "inference.yaml"
DEFAULT_ADAPTER_DIR = ROOT_DIR / "checkpoints" / "indicf5_hinglish_lora"
LEGACY_ADAPTER_DIR = ROOT_DIR / "checkpoints" / "lora_adapter"


def _resolve_default_inference_settings() -> tuple[str, Path]:
    if DEFAULT_INFER_CONFIG.is_file():
        cfg = yaml.safe_load(DEFAULT_INFER_CONFIG.read_text(encoding="utf-8")) or {}
        base_model = str(cfg.get("base_model", "ai4bharat/IndicF5"))
        raw_adapter = cfg.get("adapter_dir")
        if raw_adapter:
            cand = Path(raw_adapter)
            if not cand.is_absolute():
                cand = ROOT_DIR / cand
            return base_model, cand
    if DEFAULT_ADAPTER_DIR.is_dir():
        return "ai4bharat/IndicF5", DEFAULT_ADAPTER_DIR
    return "ai4bharat/IndicF5", LEGACY_ADAPTER_DIR


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Hindi or Hinglish input text.")
    ref_audio_path: str | None = Field(
        default=None,
        description="Optional path to reference speaker audio WAV.",
    )
    ref_text: str | None = Field(
        default=None,
        description="Optional transcript for reference speaker audio.",
    )
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="Speech speed multiplier.")
    paragraph_pause_ms: float = Field(
        default=350.0,
        ge=0.0,
        le=3000.0,
        description="Silence gap between paragraphs in milliseconds.",
    )


class TTSService:
    """Manages text normalization, chunked synthesis, and model/mock backend."""

    def __init__(
        self,
        base_model: str = "ai4bharat/IndicF5",
        adapter_dir: Path | str | None = DEFAULT_ADAPTER_DIR,
        mock_tts: bool | None = None,
    ) -> None:
        self.base_model = base_model
        self.adapter_dir = Path(adapter_dir) if adapter_dir else None
        self.normalizer = HinglishNormalizer()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model: Any = None
        self.adapter_loaded = False

        env_mock = os.environ.get("MOCK_TTS", os.environ.get("HINGLISH_TTS_MOCK", "")).strip().lower()
        if mock_tts is True or env_mock in {"1", "true", "yes"}:
            self.mock_mode = True
        elif env_mock in {"0", "false", "no"}:
            self.mock_mode = False
        else:
            # Default to safe CPU mock mode when no CUDA GPU is present locally.
            self.mock_mode = self.device == "cpu"

        if not self.mock_mode:
            self._load_real_model()
        else:
            self.adapter_loaded = bool(
                self.adapter_dir and (self.adapter_dir / "adapter_config.json").is_file()
            )

    def _load_real_model(self) -> None:
        from peft import PeftModel
        from transformers import AutoModel

        model = AutoModel.from_pretrained(self.base_model, trust_remote_code=True)
        if self.adapter_dir and (self.adapter_dir / "adapter_config.json").is_file():
            target = (
                model.ema_model.transformer
                if hasattr(model, "ema_model") and hasattr(model.ema_model, "transformer")
                else model
            )
            peft_wrapped = PeftModel.from_pretrained(target, str(self.adapter_dir))
            if hasattr(model, "ema_model") and hasattr(model.ema_model, "transformer"):
                model.ema_model.transformer = peft_wrapped
            else:
                model = peft_wrapped
            self.adapter_loaded = True
        model.to(self.device)
        model.eval()
        self.model = model

    def _synthesize_mock_chunk(self, chunk_text_str: str, speed: float) -> np.ndarray:
        # Duration proportional to normalized character length (never UTF-8 byte length).
        char_count = max(8, len(chunk_text_str))
        duration = max(0.35, min(6.0, (char_count * 0.055) / speed))
        num_samples = int(round(duration * TARGET_SR))
        t = np.linspace(0.0, duration, num_samples, endpoint=False, dtype=np.float32)
        envelope = (
            np.clip(np.sin(np.pi * np.linspace(0.0, 1.0, num_samples, dtype=np.float32)), 0.0, 1.0)
            ** 0.4
        )
        f0 = 175.0 + 25.0 * np.sin(2.0 * np.pi * 1.8 * t)
        wav = 0.25 * envelope * (
            0.7 * np.sin(2.0 * np.pi * f0 * t) + 0.3 * np.sin(4.0 * np.pi * f0 * t)
        )
        return wav.astype(np.float32)

    def _synthesize_real_chunk(
        self,
        chunk_text_str: str,
        ref_audio_path: str | None,
        ref_text: str | None,
        speed: float,
    ) -> np.ndarray:
        assert self.model is not None
        with torch.no_grad():
            try:
                audio = self.model(
                    chunk_text_str,
                    ref_audio_path=ref_audio_path,
                    ref_text=ref_text or "",
                )
            except TypeError:
                audio = self.model(
                    chunk_text_str,
                    ref_audio_path=ref_audio_path,
                    speed=speed,
                )
        if isinstance(audio, torch.Tensor):
            audio = audio.detach().cpu().numpy()
        arr = np.asarray(audio)
        if arr.dtype == np.int16:
            arr = arr.astype(np.float32) / 32768.0
        return arr.astype(np.float32).reshape(-1)

    def synthesize(
        self,
        text: str,
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
        speed: float = 1.0,
        paragraph_pause_ms: float = 350.0,
    ) -> tuple[bytes, dict[str, Any]]:
        # Preserve paragraph breaks while normalizing each paragraph line-by-line.
        raw_paragraphs = text.splitlines()
        norm_paragraphs = [self.normalizer.normalize(p) for p in raw_paragraphs if p.strip()]
        normalized = "\n\n".join(p for p in norm_paragraphs if p)
        if not normalized:
            raise ValueError("Input text produced empty normalized transcript.")

        chunks = chunk_text(normalized, max_chars=220)
        wav_chunks: list[np.ndarray] = []
        para_flags: list[bool] = []
        for ch in chunks:
            if self.mock_mode:
                audio = self._synthesize_mock_chunk(ch.text, speed=speed)
            else:
                audio = self._synthesize_real_chunk(
                    ch.text,
                    ref_audio_path=ref_audio_path,
                    ref_text=ref_text,
                    speed=speed,
                )
            wav_chunks.append(audio)
            para_flags.append(ch.is_paragraph_end)

        stitched = stitch_audio(
            wav_chunks,
            is_paragraph_end=para_flags,
            sample_rate=TARGET_SR,
            crossfade_ms=50.0,
            paragraph_pause_ms=paragraph_pause_ms,
        )

        buf = io.BytesIO()
        sf.write(buf, stitched, TARGET_SR, format="WAV", subtype="PCM_16")
        meta = {
            "mode": "mock" if self.mock_mode else ("indicf5-lora" if self.adapter_loaded else "indicf5-base"),
            "chunks": len(chunks),
            "duration_sec": round(len(stitched) / TARGET_SR, 3),
            "sample_rate": TARGET_SR,
        }
        return buf.getvalue(), meta

    def health_info(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": "mock" if self.mock_mode else ("indicf5-lora" if self.adapter_loaded else "indicf5-base"),
            "device": self.device,
            "base_model": self.base_model,
            "adapter_loaded": self.adapter_loaded,
            "adapter_path": str(self.adapter_dir) if self.adapter_dir else None,
            "sample_rate": TARGET_SR,
        }


def create_app(
    base_model: str | None = None,
    adapter_dir: Path | str | None = None,
    mock_tts: bool | None = None,
) -> FastAPI:
    """Create configured FastAPI application."""
    default_base, default_adapter = _resolve_default_inference_settings()
    resolved_base = base_model or default_base
    resolved_adapter = adapter_dir if adapter_dir is not None else default_adapter
    state: dict[str, TTSService] = {}

    def _get_service() -> TTSService:
        if "service" not in state:
            state["service"] = TTSService(
                base_model=resolved_base,
                adapter_dir=resolved_adapter,
                mock_tts=mock_tts,
            )
        return state["service"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _get_service()
        yield

    application = FastAPI(
        title="Hinglish Production TTS API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health() -> dict[str, Any]:
        return _get_service().health_info()

    @application.post("/tts")
    def tts(req: TTSRequest) -> Response:
        if not req.text.strip():
            raise HTTPException(status_code=422, detail="text must not be empty")
        if req.ref_audio_path is not None and not Path(req.ref_audio_path).is_file():
            raise HTTPException(
                status_code=400,
                detail=f"ref_audio_path does not exist: {req.ref_audio_path}",
            )
        try:
            wav_bytes, meta = _get_service().synthesize(
                text=req.text,
                ref_audio_path=req.ref_audio_path,
                ref_text=req.ref_text,
                speed=req.speed,
                paragraph_pause_ms=req.paragraph_pause_ms,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-TTS-Mode": str(meta["mode"]),
                "X-Chunk-Count": str(meta["chunks"]),
                "X-Sample-Rate": str(meta["sample_rate"]),
                "X-Duration-Sec": str(meta["duration_sec"]),
            },
        )

    return application


app = create_app()


def main() -> None:
    default_base, default_adapter = _resolve_default_inference_settings()
    parser = argparse.ArgumentParser(description="Launch Hinglish TTS FastAPI server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--base-model", type=str, default=default_base)
    parser.add_argument("--adapter-dir", type=Path, default=default_adapter)
    parser.add_argument("--mock-tts", action="store_true", help="Run with mock WAV synthesis.")
    args = parser.parse_args()

    if args.mock_tts:
        os.environ["MOCK_TTS"] = "1"
    srv_app = create_app(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        mock_tts=True if args.mock_tts else None,
    )
    uvicorn.run(srv_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
