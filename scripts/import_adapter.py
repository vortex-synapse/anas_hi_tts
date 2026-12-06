"""Safely import a downloaded Kaggle/Colab LoRA adapter zip into local checkpoints.

Extracts `indicf5_hinglish_adapter.zip` into `checkpoints/indicf5_hinglish_lora/`,
validates required PEFT adapter files, optionally imports eval reports, and
writes `configs/inference.yaml` so the local FastAPI server automatically uses it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_ADAPTER_DEST = ROOT_DIR / "checkpoints" / "indicf5_hinglish_lora"
DEFAULT_INFER_CONFIG = ROOT_DIR / "configs" / "inference.yaml"
DEFAULT_EVAL_DIR = ROOT_DIR / "eval_results"


def _safe_extract_zip(zip_path: Path, tmp_dir: Path) -> None:
    tmp_root = tmp_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (tmp_root / member.filename).resolve()
            if not str(member_path).startswith(str(tmp_root)):
                raise ValueError(f"Unsafe zip entry blocked (path traversal): {member.filename}")
        zf.extractall(tmp_root)


def _locate_adapter_dir(extracted_root: Path) -> Path:
    cfg_matches = sorted(extracted_root.rglob("adapter_config.json"))
    if not cfg_matches:
        raise FileNotFoundError(
            "Invalid adapter archive: 'adapter_config.json' not found inside zip."
        )
    # Prefer best_adapter if present alongside root adapter, otherwise top-most match.
    for cand in cfg_matches:
        if cand.parent.name == "best_adapter":
            return cand.parent
    return cfg_matches[0].parent


def import_adapter_archive(
    zip_path: Path,
    dest_dir: Path = DEFAULT_ADAPTER_DEST,
    infer_config_path: Path = DEFAULT_INFER_CONFIG,
    eval_dir: Path = DEFAULT_EVAL_DIR,
    base_model: str = "ai4bharat/IndicF5",
) -> dict[str, Any]:
    """Extract, verify, and activate downloaded LoRA adapter zip."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Adapter zip not found: {zip_path}")

    with tempfile.TemporaryDirectory(prefix="indicf5_import_") as tmp_str:
        tmp_dir = Path(tmp_str)
        _safe_extract_zip(zip_path, tmp_dir)
        source_adapter_dir = _locate_adapter_dir(tmp_dir)

        weights_candidates = [
            source_adapter_dir / "adapter_model.safetensors",
            source_adapter_dir / "adapter_model.bin",
        ]
        weight_file = next((p for p in weights_candidates if p.is_file()), None)
        if weight_file is None:
            raise FileNotFoundError(
                f"Adapter weights missing in {source_adapter_dir}: expected "
                "adapter_model.safetensors or adapter_model.bin"
            )

        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.copytree(source_adapter_dir, dest_dir)

        imported_reports: list[str] = []
        eval_dir.mkdir(parents=True, exist_ok=True)
        for report_name in ("report.json", "report.md"):
            matches = list(tmp_dir.rglob(report_name))
            if matches:
                target_report = eval_dir / f"kaggle_{report_name}"
                shutil.copy2(matches[0], target_report)
                imported_reports.append(str(target_report))

    try:
        rel_adapter = dest_dir.relative_to(ROOT_DIR).as_posix()
    except ValueError:
        rel_adapter = str(dest_dir)

    infer_cfg = {
        "base_model": base_model,
        "adapter_dir": rel_adapter,
        "sample_rate": 24000,
        "crossfade_ms": 50.0,
        "paragraph_pause_ms": 350.0,
    }
    infer_config_path.parent.mkdir(parents=True, exist_ok=True)
    infer_config_path.write_text(yaml.safe_dump(infer_cfg, sort_keys=False), encoding="utf-8")

    return {
        "status": "ok",
        "adapter_dir": str(dest_dir.resolve()),
        "weights_file": weight_file.name,
        "inference_config": str(infer_config_path.resolve()),
        "imported_eval_reports": imported_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import downloaded IndicF5 Hinglish LoRA adapter zip for local inference."
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        required=True,
        help="Path to downloaded indicf5_hinglish_adapter.zip",
    )
    parser.add_argument("--dest-dir", type=Path, default=DEFAULT_ADAPTER_DEST)
    parser.add_argument("--infer-config", type=Path, default=DEFAULT_INFER_CONFIG)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--base-model", type=str, default="ai4bharat/IndicF5")
    args = parser.parse_args()

    summary = import_adapter_archive(
        zip_path=args.zip_path,
        dest_dir=args.dest_dir,
        infer_config_path=args.infer_config,
        eval_dir=args.eval_dir,
        base_model=args.base_model,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
