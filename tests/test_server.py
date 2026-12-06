"""Tests for long-form text chunking, 50ms crossfade stitching, and FastAPI TTS server."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from src.infer.chunker import chunk_text, stitch_audio
from src.infer.server import create_app


def test_chunk_text_respects_max_chars_and_paragraphs() -> None:
    para1 = (
        "आज सुबह ऑफिस में बहुत ज़रूरी मीटिंग है। बॉस को बोल देना कि मैं दस बजे तक पहुंच जाऊंगा। "
        "सभी रिपोर्ट्स और डेटा तैयार रखिए ताकि क्लाइंट के सामने कोई दिक्कत न हो।"
    )
    para2 = "शाम को हम लोग नई स्कीम और बजट प्लान पर विस्तार से चर्चा करेंगे।"
    chunks = chunk_text(f"{para1}\n\n{para2}", max_chars=120)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 120 for c in chunks)
    assert any(c.is_paragraph_end for c in chunks[:-1])
    assert chunks[-1].is_paragraph_end is False


def test_stitch_audio_50ms_crossfade_and_paragraph_pause() -> None:
    sr = 24_000
    c1 = np.ones(sr // 2, dtype=np.float32) * 0.5  # 0.5s
    c2 = np.ones(sr // 2, dtype=np.float32) * 0.5  # 0.5s
    c3 = np.ones(sr // 2, dtype=np.float32) * 0.5  # 0.5s

    stitched = stitch_audio(
        [c1, c2, c3],
        is_paragraph_end=[False, True, False],
        sample_rate=sr,
        crossfade_ms=50.0,
        paragraph_pause_ms=300.0,
    )
    # 0.5 + 0.5 - 0.05 (crossfade) + 0.3 (pause) + 0.5 = 1.75s = 42000 samples
    expected_samples = int(round((1.5 - 0.05 + 0.30) * sr))
    assert abs(len(stitched) - expected_samples) <= 2


def test_health_and_tts_endpoints_mock_mode() -> None:
    app = create_app(mock_tts=True)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["mode"] == "mock"
        assert body["sample_rate"] == 24000

        payload = {
            "text": "Boss को बता देना kal मैं leave पर रहूँगा!\n\n₹1,250 का UPI payment confirm कर देना.",
            "ref_audio_path": None,
            "speed": 1.0,
        }
        resp = client.post("/tts", json=payload)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("audio/wav")
        assert int(resp.headers["x-chunk-count"]) >= 2

        wav_bytes = resp.content
        assert wav_bytes[:4] == b"RIFF"
        assert wav_bytes[8:12] == b"WAVE"

        audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        info = sf.info(io.BytesIO(wav_bytes))
        assert sr == 24000
        assert info.channels == 1
        assert info.subtype == "PCM_16"
        assert len(audio) > 24000 * 0.5
        assert not np.isnan(audio).any()

        bad_ref = client.post("/tts", json={"text": "hello", "ref_audio_path": "nonexistent.wav"})
        assert bad_ref.status_code == 400
