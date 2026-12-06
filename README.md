# Production Hindi / Hinglish TTS Pipeline (`ai4bharat/IndicF5` + LoRA)

Modular training, evaluation, and inference pipeline for high-accuracy **Hindi and Hinglish (code-switched) Text-to-Speech** targeting **24kHz, 16-bit PCM, Mono WAV** output.

## Key Design Highlights
- **Canonical Hinglish Frontend (`src/frontend/`)**: Unifies Romanized Hindi, Indian English loanwords (`configs/hinglish_overrides.json`), numerals (`0-9` & `०-९`), currencies (`₹`, `Rs.`), percentages, and Indian abbreviations into NFC Devanagari before tokenization.
- **Duration Bug Prevention**: Computes token length strictly in Unicode characters (`len(text)`), eliminating the 3x UTF-8 byte-length inflation bug common with Devanagari strings.
- **4-Bucket Curriculum (`src/data/build_curriculum.py`)**: Balances manifests across Pure Devanagari Hindi (35%), Normalized Romanized Hinglish (25%), Mixed-Script Hinglish (25%), and Indian English with Local Named Entities (15%).
- **Cloud-GPU LoRA Training + Local CPU Dry-Run (`src/train/train_lora.py`)**: Uses `peft` (`r=16`, `lora_alpha=32`, `bf16` with automatic `fp16` fallback on T4/P100 GPUs).

---

## 1. Dropping In Real Datasets (SYSPIN, SPICOR, IndicTTS, RASA, Custom)

Place raw audio (`.wav`, `.mp3`, `.flac`) and transcripts under `data/raw/` using any supported layout:
- **SYSPIN / RASA (JSONL)**: `data/raw/syspin/metadata.jsonl` with `audio_filepath` and `text` keys.
- **IndicTTS / SPICOR (CSV / Pipe-delimited)**: `data/raw/spicor/metadata.csv` (`audio_filepath,text` or `utt_id|text`).
- **Custom Recordings (Sidecar `.txt`)**: `data/raw/custom/clip_001.wav` + `data/raw/custom/clip_001.txt`.

Standardize audio to **24kHz 16-bit Mono PCM WAV** (`1.5s–15.0s`, `top_db=30` silence trim, loudness normalized) and build the 4-bucket training/validation manifests:

```powershell
.\.venv\Scripts\python.exe src/data/prepare_audio.py --raw-dir data/raw --processed-dir data/processed
.\.venv\Scripts\python.exe src/data/build_curriculum.py --metadata data/processed/metadata.jsonl --manifests-dir data/manifests
```

---

## 2. Kaggle Training Quickstart (Free T4 / P100 GPU)

Follow these 5 steps to train the `ai4bharat/IndicF5` Hinglish LoRA adapter remotely on Kaggle and deploy it back locally:

1. **Upload the workspace & open the notebook**: Zip/upload this project folder as a Kaggle Dataset (or push to GitHub) and open [notebooks/train_kaggle_t4.ipynb](notebooks/train_kaggle_t4.ipynb) in a Kaggle Notebook with **GPU T4 x2** or **P100** enabled (plus Internet turned On).
2. **Run Cells 1–4 (Environment & Dataset Prep)**: Verify the GPU/disk, install `IndicF5` + `peft` + `requirements.txt`, download OpenSLR-104 via `scripts/download_datasets.py --dataset openslr104 --max-samples 500`, and run `prepare_audio.py` + `build_curriculum.py`.
3. **Run Cell 5 (Resumable LoRA Training)**: Executes `src/train/train_lora.py --config configs/train_lora.yaml --profile kaggle_t4_p100 --resume-from-checkpoint auto` (`fp16`, `batch_size=2`, `grad_accum=8`, `lr=5e-5`, `20` epochs with early stopping and best-checkpoint saving to `checkpoints/indicf5_hinglish_lora/`).
4. **Run Cells 6–7 (Evaluate & Package)**: Scores the 30-sentence Hinglish stress suite with Whisper ASR and packages `checkpoints/indicf5_hinglish_lora/` + `eval_results/report.json` into `/kaggle/working/indicf5_hinglish_adapter.zip`.
5. **Import back to your local PC**: Download `indicf5_hinglish_adapter.zip` and activate it locally:

```powershell
.\.venv\Scripts\python.exe scripts/import_adapter.py --zip-path C:\Users\Downloads\indicf5_hinglish_adapter.zip
```

### Manual Cloud GPU CLI Commands

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install git+https://github.com/ai4bharat/IndicF5.git
pip install -r requirements.txt

# 1. Download OpenSLR-104 (use --max-samples 500 for sanity runs or omit for full corpus)
python scripts/download_datasets.py --dataset openslr104 --max-samples 500 --output-dir data/raw
python src/data/prepare_audio.py --raw-dir data/raw --processed-dir data/processed
python src/data/build_curriculum.py --metadata data/processed/metadata.jsonl --manifests-dir data/manifests

# 2. Train LoRA adapter on ai4bharat/IndicF5 (kaggle_t4_p100 profile)
python src/train/train_lora.py --config configs/train_lora.yaml --profile kaggle_t4_p100 --resume-from-checkpoint auto
```

For fast **local CPU smoke-testing** without downloading multi-GB weights:

```powershell
.\.venv\Scripts\python.exe src/train/train_lora.py --config configs/train_lora.yaml --dry-run --mock-model
```

Trained LoRA adapters are saved to `checkpoints/indicf5_hinglish_lora/`.

---

## 3. Running the 30-Sentence Hinglish Evaluation Harness

Evaluates vowel length, schwa/halant, nukta, aspiration, and rapid mid-sentence code-switching from `src/eval/stress_suite.json`, normalizing both references and ASR transcripts into canonical Devanagari before computing CER/WER with `jiwer`.

**Local mock verification (CPU-only):**

```powershell
.\.venv\Scripts\python.exe src/eval/evaluate_cer.py --mock
```

**Real ASR evaluation against synthesized WAVs (`<item_id>.wav` in `eval_audio/`):**

```bash
python src/eval/evaluate_cer.py --audio-dir eval_audio --asr-model openai/whisper-small --output-dir eval_results
```

Reports are written to `eval_results/report.json` and `eval_results/report.md`.

---

## 4. Launching the Local FastAPI TTS Server

**Mock mode (local CPU verification without GPU/weights):**

```powershell
.\.venv\Scripts\python.exe src/infer/server.py --mock-tts --host 127.0.0.1 --port 8000
```

**Production GPU mode (with trained LoRA adapter):**

```bash
MOCK_TTS=0 python src/infer/server.py --adapter-dir checkpoints/indicf5_hinglish_lora --host 0.0.0.0 --port 8000
```

**Endpoints:**
- `GET /health` — Returns service status, active device, mode, and loaded adapter info.
- `POST /tts` — Synthesizes long-form Hindi/Hinglish text (220-char boundary chunking + 50ms crossfade + paragraph pause) and returns 24kHz 16-bit Mono PCM WAV bytes:

```powershell
curl -X POST http://127.0.0.1:8000/tts `
  -H "Content-Type: application/json" `
  -d '{"text": "Boss को बता देना kal मैं leave पर रहूँगा!", "ref_audio_path": null, "speed": 1.0}' `
  --output output.wav
```

---

## Verification Test Suite

Run all frontend, chunker, and API server tests locally:

```powershell
.\.venv\Scripts\pytest.exe -v
```
