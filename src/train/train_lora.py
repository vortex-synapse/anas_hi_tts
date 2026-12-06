"""LoRA/QLoRA fine-tuning script for ai4bharat/IndicF5 on Hindi/Hinglish curriculum.

Supports the `kaggle_t4_p100` cloud-GPU profile (frozen backbone, fp16 precision,
gradient checkpointing, cosine schedule, epoch validation, best-checkpoint saving,
early stopping, and automatic checkpoint resumption) plus `--dry-run --mock-model`
for local CPU verification without downloading multi-GB weights.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class HinglishTTSDataset(Dataset):
    """Loads preprocessed 24kHz audio and canonical Devanagari transcripts."""

    def __init__(
        self,
        manifest_path: Path,
        sample_rate: int = 24_000,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 100,
    ) -> None:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        self.records: list[dict[str, Any]] = []
        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))
        if not self.records:
            raise ValueError(f"Empty manifest: {manifest_path}")

        self.sample_rate = sample_rate
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        audio, sr = sf.read(rec["audio_filepath"], dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        wav = torch.from_numpy(audio).unsqueeze(0)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=self.sample_rate)

        mel = self.mel_transform(wav).squeeze(0).transpose(0, 1)  # (T, n_mels)
        mel = torch.log(torch.clamp(mel, min=1e-5))

        text = rec["text"]
        # Use Unicode codepoint length (not UTF-8 byte count) to prevent 3x Devanagari duration inflation.
        token_ids = torch.tensor([ord(ch) % 4096 for ch in text], dtype=torch.long)
        if token_ids.numel() == 0:
            token_ids = torch.tensor([0], dtype=torch.long)

        return {
            "id": rec.get("id", str(idx)),
            "mel": mel,
            "mel_len": mel.shape[0],
            "text_ids": token_ids,
            "text_len": len(text),
            "utf8_byte_len": len(text.encode("utf-8")),
        }


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad mel spectrograms and character token sequences in a batch."""
    max_mel = max(item["mel_len"] for item in batch)
    n_mels = batch[0]["mel"].shape[1]
    max_txt = max(item["text_ids"].shape[0] for item in batch)

    bs = len(batch)
    mels = torch.zeros(bs, max_mel, n_mels, dtype=torch.float32)
    mel_lens = torch.zeros(bs, dtype=torch.long)
    text_ids = torch.zeros(bs, max_txt, dtype=torch.long)
    text_lens = torch.zeros(bs, dtype=torch.long)

    for i, item in enumerate(batch):
        ml = item["mel_len"]
        tl = item["text_ids"].shape[0]
        mels[i, :ml] = item["mel"]
        mel_lens[i] = ml
        text_ids[i, :tl] = item["text_ids"]
        text_lens[i] = item["text_len"]

    return {
        "mels": mels,
        "mel_lens": mel_lens,
        "text_ids": text_ids,
        "text_lens": text_lens,
    }


class MockFlowMatchingDiT(nn.Module):
    """Lightweight CPU-friendly flow-matching proxy model for local dry-runs."""

    def __init__(self, n_mels: int = 100, hidden_dim: int = 64, vocab_size: int = 4096) -> None:
        super().__init__()
        self.text_emb = nn.Embedding(vocab_size, hidden_dim)
        self.time_mlp = nn.Sequential(nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.in_proj = nn.Linear(n_mels, hidden_dim)
        self.to_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_out = nn.Linear(hidden_dim, hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, n_mels)

    def forward(
        self,
        x_t: torch.Tensor,
        text_ids: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        h = self.in_proj(x_t) + self.time_mlp(t.view(-1, 1)).unsqueeze(1)
        txt_ctx = self.text_emb(text_ids).mean(dim=1, keepdim=True)
        h = h + txt_ctx
        q = self.to_q(h)
        k = self.to_k(h)
        v = self.to_v(h)
        scale = math.sqrt(q.shape[-1])
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / scale, dim=-1)
        out = self.to_out(torch.bmm(attn, v))
        return self.proj_out(h + out)


def apply_profile(cfg: dict[str, Any], profile_name: str | None) -> dict[str, Any]:
    """Merge selected profile (e.g., `kaggle_t4_p100`) into top-level config sections."""
    chosen = profile_name or cfg.get("active_profile")
    profiles = cfg.get("profiles", {})
    if not chosen or chosen not in profiles:
        return cfg

    prof = profiles[chosen]
    model_cfg = cfg.setdefault("model", {})
    lora_cfg = cfg.setdefault("lora", {})
    train_cfg = cfg.setdefault("training", {})

    if "base_model" in prof:
        model_cfg["base_model"] = prof["base_model"]
    if "method" in prof:
        model_cfg["method"] = prof["method"]
    if "lora_r" in prof:
        lora_cfg["r"] = prof["lora_r"]
    if "lora_alpha" in prof:
        lora_cfg["lora_alpha"] = prof["lora_alpha"]
    if "lora_dropout" in prof:
        lora_cfg["lora_dropout"] = prof["lora_dropout"]

    for key in (
        "learning_rate",
        "epochs",
        "precision",
        "gradient_checkpointing",
        "batch_size",
        "grad_accum",
        "save_dir",
        "early_stopping_patience",
        "early_stopping_min_delta",
        "save_best_only",
    ):
        if key in prof:
            train_cfg[key] = prof[key]
    if "learning_rate" in prof:
        train_cfg["lr"] = prof["learning_rate"]
    if "epochs" in prof:
        train_cfg["num_epochs"] = prof["epochs"]
    if "save_dir" in prof:
        train_cfg["output_dir"] = prof["save_dir"]
    return cfg


def _resolve_target_modules(model: nn.Module, requested: list[str]) -> list[str]:
    """Match configured target_modules against actual nn.Linear leaf names in the model."""
    linear_full_names = [
        name for name, mod in model.named_modules() if isinstance(mod, nn.Linear)
    ]
    linear_leaf_names = {name.split(".")[-1] for name in linear_full_names}

    matched: list[str] = []
    for target in requested:
        if any(name.endswith(target) or name.split(".")[-1] == target for name in linear_full_names):
            matched.append(target)
        elif target in linear_leaf_names:
            matched.append(target)

    if not matched:
        matched = sorted({n.split(".")[-1] for n in linear_full_names})
    return matched


def _select_precision(cfg: dict[str, Any]) -> tuple[torch.device, torch.dtype, bool]:
    train_cfg = cfg["training"]
    if not torch.cuda.is_available():
        return torch.device("cpu"), torch.float32, False

    device = torch.device("cuda")
    req_precision = str(train_cfg.get("precision", "bf16" if train_cfg.get("bf16", True) else "fp16")).lower()
    if req_precision == "bf16" and torch.cuda.is_bf16_supported():
        return device, torch.bfloat16, False
    if req_precision in {"fp16", "bf16"} and train_cfg.get("fp16_fallback_on_legacy_gpu", True):
        return device, torch.float16, True
    if req_precision == "fp16":
        return device, torch.float16, True
    return device, torch.float32, False


def _load_backbone_and_lora(
    cfg: dict[str, Any],
    mock_model: bool,
    resume_checkpoint: Path | None,
) -> tuple[nn.Module, bool]:
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    method = str(model_cfg.get("method", "lora")).lower()

    if mock_model:
        base_model: nn.Module = MockFlowMatchingDiT(n_mels=int(model_cfg["n_mels"]))
        is_mock = True
    else:
        from transformers import AutoModel

        base_id = model_cfg["base_model"]
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": bool(model_cfg.get("trust_remote_code", True)),
        }
        if method == "qlora" and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
            except ImportError:
                print("[WARN] bitsandbytes unavailable; falling back to fp16 LoRA.", file=sys.stderr)

        loaded = AutoModel.from_pretrained(base_id, **load_kwargs)
        if hasattr(loaded, "ema_model") and hasattr(loaded.ema_model, "transformer"):
            base_model = loaded.ema_model.transformer
        elif hasattr(loaded, "transformer"):
            base_model = loaded.transformer
        else:
            base_model = loaded
        is_mock = False

    # Freeze entire base backbone explicitly before attaching LoRA adapters.
    for param in base_model.parameters():
        param.requires_grad = False

    if cfg["training"].get("gradient_checkpointing", True) and hasattr(
        base_model, "gradient_checkpointing_enable"
    ):
        base_model.gradient_checkpointing_enable()

    if resume_checkpoint is not None and (resume_checkpoint / "adapter_config.json").is_file():
        peft_model = PeftModel.from_pretrained(base_model, str(resume_checkpoint), is_trainable=True)
    else:
        targets = _resolve_target_modules(base_model, lora_cfg["target_modules"])
        peft_cfg = LoraConfig(
            r=int(lora_cfg["r"]),
            lora_alpha=int(lora_cfg["lora_alpha"]),
            lora_dropout=float(lora_cfg["lora_dropout"]),
            bias=str(lora_cfg.get("bias", "none")),
            target_modules=targets,
        )
        peft_model = get_peft_model(base_model, peft_cfg)

    return peft_model, is_mock


def _compute_cfm_loss(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    is_mock: bool,
) -> torch.Tensor:
    """Conditional flow-matching MSE loss over valid non-padded mel frames."""
    mels = batch["mels"].to(device)
    mel_lens = batch["mel_lens"].to(device)
    text_ids = batch["text_ids"].to(device)

    bs, max_t, _ = mels.shape
    noise = torch.randn_like(mels)
    t = torch.rand(bs, device=device)
    t_expand = t.view(bs, 1, 1)
    x_t = (1.0 - t_expand) * noise + t_expand * mels
    target_v = mels - noise

    frame_idx = torch.arange(max_t, device=device).unsqueeze(0)
    mask = (frame_idx < mel_lens.unsqueeze(1)).unsqueeze(-1).to(mels.dtype)

    use_amp = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        if is_mock:
            pred_v = model(x_t=x_t, text_ids=text_ids, t=t)
        else:
            try:
                pred_v = model(
                    x=x_t,
                    cond=torch.zeros_like(mels),
                    text=text_ids,
                    time=t,
                    drop_audio_cond=False,
                    drop_text=False,
                )
            except TypeError:
                pred_v = model(x_t, text_ids, t)

        sq_err = F.mse_loss(pred_v, target_v, reduction="none") * mask
        denom = mask.sum() * mels.shape[-1]
        return sq_err.sum() / torch.clamp(denom, min=1.0)


def _save_checkpoint(
    model: PeftModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    epoch: int,
    best_val_loss: float,
    ckpt_dir: Path,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    torch.save(
        {
            "step": step,
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        ckpt_dir / "trainer_state.pt",
    )


def _cosine_with_warmup_lambda(total_steps: int, warmup_steps: int):
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return lr_lambda


def _find_latest_checkpoint(output_dir: Path) -> Path | None:
    ckpts = list(output_dir.glob("checkpoint-*"))
    if not ckpts:
        return None
    ckpts.sort(key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0)
    return ckpts[-1]


def train(args: argparse.Namespace) -> dict[str, Any]:
    with Path(args.config).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg = apply_profile(cfg, args.profile)

    train_cfg = cfg["training"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    seed = int(train_cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device, amp_dtype, use_scaler = _select_precision(cfg)
    output_dir = Path(args.output_dir or train_cfg.get("save_dir") or train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    resume_ckpt: Path | None = None
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint == "auto":
            resume_ckpt = _find_latest_checkpoint(output_dir)
        else:
            resume_ckpt = Path(args.resume_from_checkpoint)

    num_workers = 0 if args.dry_run or device.type == "cpu" else int(data_cfg.get("num_workers", 0))
    train_ds = HinglishTTSDataset(
        manifest_path=Path(data_cfg["train_manifest"]),
        sample_rate=int(model_cfg["sample_rate"]),
        n_fft=int(model_cfg["n_fft"]),
        hop_length=int(model_cfg["hop_length"]),
        n_mels=int(model_cfg["n_mels"]),
    )
    val_manifest = Path(data_cfg["val_manifest"])
    val_ds = (
        HinglishTTSDataset(
            manifest_path=val_manifest,
            sample_rate=int(model_cfg["sample_rate"]),
            n_fft=int(model_cfg["n_fft"]),
            hop_length=int(model_cfg["hop_length"]),
            n_mels=int(model_cfg["n_mels"]),
        )
        if val_manifest.is_file()
        else None
    )

    batch_size = min(int(train_cfg["batch_size"]), len(train_ds))
    train_loader = DataLoader(
        train_ds,
        batch_size=max(1, batch_size),
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_batch,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=max(1, min(batch_size, len(val_ds))),
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_batch,
        )
        if val_ds
        else None
    )

    model, is_mock = _load_backbone_and_lora(cfg, mock_model=args.mock_model, resume_checkpoint=resume_ckpt)
    model.to(device)
    model.print_trainable_parameters()

    grad_accum = 1 if args.dry_run else int(train_cfg.get("grad_accum", 8))
    num_epochs = 1 if args.dry_run else int(train_cfg.get("epochs", train_cfg.get("num_epochs", 20)))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    max_steps = 1 if args.dry_run else int(train_cfg.get("max_steps", -1))
    total_steps = max_steps if max_steps > 0 else steps_per_epoch * num_epochs
    warmup_steps = int(round(total_steps * float(train_cfg.get("warmup_ratio", 0.05))))
    lr_val = float(train_cfg.get("learning_rate", train_cfg.get("lr", 5e-5)))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr_val,
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=_cosine_with_warmup_lambda(total_steps, warmup_steps)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    start_epoch = 0
    best_val_loss = float("inf")
    if resume_ckpt and (resume_ckpt / "trainer_state.pt").is_file():
        state = torch.load(resume_ckpt / "trainer_state.pt", map_location="cpu")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_step = int(state.get("step", 0))
        start_epoch = int(state.get("epoch", 0))
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        print(f"[RESUME] Resumed from {resume_ckpt} (step={start_step}, epoch={start_epoch})")

    global_step = start_step
    last_loss = 0.0
    save_steps = int(train_cfg.get("save_steps", 500))
    eval_steps = int(train_cfg.get("eval_steps", 250))
    patience = int(train_cfg.get("early_stopping_patience", 4))
    min_delta = float(train_cfg.get("early_stopping_min_delta", 0.001))
    no_improve_epochs = 0
    stopped_early = False

    model.train()
    for epoch in range(start_epoch, num_epochs):
        optimizer.zero_grad(set_to_none=True)
        for micro_step, batch in enumerate(train_loader):
            loss = _compute_cfm_loss(model, batch, device, amp_dtype, is_mock)
            scaled_loss = loss / grad_accum
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            last_loss = float(loss.detach().cpu().item())

            if (micro_step + 1) % grad_accum == 0 or (micro_step + 1) == len(train_loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    float(train_cfg.get("max_grad_norm", 1.0)),
                )
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % int(train_cfg.get("logging_steps", 10)) == 0 or args.dry_run:
                    print(
                        f"step={global_step}/{total_steps} epoch={epoch + 1}/{num_epochs} "
                        f"loss={last_loss:.5f} lr={scheduler.get_last_lr()[0]:.6e}"
                    )

                if not args.dry_run and save_steps > 0 and global_step % save_steps == 0:
                    _save_checkpoint(
                        model,
                        optimizer,
                        scheduler,
                        global_step,
                        epoch,
                        best_val_loss,
                        output_dir / f"checkpoint-{global_step}",
                    )

                if not args.dry_run and val_loader and eval_steps > 0 and global_step % eval_steps == 0:
                    val_loss = evaluate(model, val_loader, device, amp_dtype, is_mock)
                    print(f"[VAL] step={global_step} val_loss={val_loss:.5f}")
                    if val_loss < best_val_loss - min_delta:
                        best_val_loss = val_loss
                        model.save_pretrained(str(output_dir / "best_adapter"))
                    model.train()

                if global_step >= total_steps:
                    break

        if not args.dry_run and val_loader:
            epoch_val = evaluate(model, val_loader, device, amp_dtype, is_mock)
            print(f"[EPOCH {epoch + 1}] val_loss={epoch_val:.5f} best={best_val_loss:.5f}")
            if epoch_val < best_val_loss - min_delta:
                best_val_loss = epoch_val
                no_improve_epochs = 0
                model.save_pretrained(str(output_dir / "best_adapter"))
                model.save_pretrained(str(output_dir))
            else:
                no_improve_epochs += 1
                if patience > 0 and no_improve_epochs >= patience:
                    print(f"[EARLY STOP] No val_loss improvement for {patience} epochs.")
                    stopped_early = True
                    break
            _save_checkpoint(
                model,
                optimizer,
                scheduler,
                global_step,
                epoch + 1,
                best_val_loss,
                output_dir / f"checkpoint-{global_step}",
            )
            model.train()

        if global_step >= total_steps:
            break

    final_val = evaluate(model, val_loader, device, amp_dtype, is_mock) if val_loader else None
    if final_val is not None and final_val < best_val_loss:
        best_val_loss = final_val
    model.save_pretrained(str(output_dir))

    summary = {
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "profile": args.profile or cfg.get("active_profile"),
        "mock_model": bool(args.mock_model),
        "dry_run": bool(args.dry_run),
        "global_step": global_step,
        "stopped_early": stopped_early,
        "final_train_loss": round(last_loss, 6),
        "final_val_loss": round(final_val, 6) if final_val is not None else None,
        "best_val_loss": round(best_val_loss, 6) if math.isfinite(best_val_loss) else None,
        "adapter_dir": str(output_dir.resolve()),
    }
    print(json.dumps(summary, indent=2))
    return summary


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    is_mock: bool,
) -> float:
    model.eval()
    losses: list[float] = []
    for batch in val_loader:
        loss = _compute_cfm_loss(model, batch, device, amp_dtype, is_mock)
        losses.append(float(loss.detach().cpu().item()))
    return sum(losses) / max(1, len(losses))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for ai4bharat/IndicF5")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "train_lora.yaml")
    parser.add_argument("--profile", type=str, default=None, help="YAML profile name (e.g. kaggle_t4_p100).")
    parser.add_argument("--dry-run", action="store_true", help="Run 1 optimizer step and exit.")
    parser.add_argument(
        "--mock-model",
        action="store_true",
        help="Use tiny CPU proxy model instead of downloading IndicF5.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Checkpoint directory path or 'auto' to resume from latest checkpoint.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
