"""Local CPU unit tests for OpenSLR-104 dataset conversion and adapter import."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.download_datasets import convert_openslr104
from scripts.import_adapter import import_adapter_archive


def test_convert_openslr104_segmented_kaldi_layout(tmp_path: Path) -> None:
    ext = tmp_path / "extracted"
    audio_dir = ext / "audio"
    audio_dir.mkdir(parents=True)

    sr = 16000
    sig = 0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 3.0, sr * 3, endpoint=False)).astype(np.float32)
    wav_file = audio_dir / "rec_001.wav"
    sf.write(wav_file, sig, sr, subtype="PCM_16")

    (ext / "wav.scp").write_text("rec_001 audio/rec_001.wav\n", encoding="utf-8")
    (ext / "segments").write_text("utt_001 rec_001 0.1 1.7\n", encoding="utf-8")
    (ext / "text").write_text("utt_001 Boss को बता देना kal leave है\n", encoding="utf-8")

    out_dir = tmp_path / "openslr104"
    res = convert_openslr104(extracted_dir=ext, dataset_out_dir=out_dir, max_samples=5)
    assert res["converted_samples"] == 1

    manifest = Path(res["manifest_path"]).read_text(encoding="utf-8").splitlines()
    assert len(manifest) == 1
    rec = json.loads(manifest[0])
    assert rec["id"] == "utt_001"
    assert Path(rec["audio_filepath"]).is_file()


def test_import_adapter_archive_extracts_and_writes_infer_config(tmp_path: Path) -> None:
    zip_path = tmp_path / "indicf5_hinglish_adapter.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("checkpoints/indicf5_hinglish_lora/adapter_config.json", '{"r": 16}')
        zf.writestr("checkpoints/indicf5_hinglish_lora/adapter_model.safetensors", b"dummy")
        zf.writestr("eval_results/report.json", '{"overall": {"cer": 0.05}}')

    dest_dir = tmp_path / "checkpoints" / "indicf5_hinglish_lora"
    infer_cfg = tmp_path / "configs" / "inference.yaml"
    eval_dir = tmp_path / "eval_results"

    summary = import_adapter_archive(
        zip_path=zip_path,
        dest_dir=dest_dir,
        infer_config_path=infer_cfg,
        eval_dir=eval_dir,
    )
    assert summary["status"] == "ok"
    assert (dest_dir / "adapter_config.json").is_file()
    assert (dest_dir / "adapter_model.safetensors").is_file()
    assert infer_cfg.is_file()
    assert "indicf5_hinglish_lora" in infer_cfg.read_text(encoding="utf-8")
    assert (eval_dir / "kaggle_report.json").is_file()
