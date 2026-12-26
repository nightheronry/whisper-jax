# Tibetan-Chinese Dharma Speech-to-Text & Translation Pipeline

A production-grade, modular Python pipeline for transcribing Lhasa-dialect Tibetan Buddhist teachings (e.g. Geshe oral commentary on Tsongkhapa's *Lamrim Chenmo* 《菩提道次第廣論》) and generating faithful, contextually aware Traditional Chinese translations.

---

## Key Highlights

- **Dual-Acoustic ModelFusion + Binary Dharma KenLM**: Combines Dharma-specialized Whisper Large-v3-Turbo (`GarchenArchive/whisper-large-v3-turbo-tibetan-buddhist`, running natively in Apple Silicon MLX `fp16` or PyTorch `mps`/`cuda`) and 1.28GB Wav2Vec2 CTC acoustic model (`openpecha/op-wav2vec2-ft-v17`) with a Dharma-adapted binary 3-gram KenLM trie (`bokenlm_dharma_syl_3gram.bin`, interpolated with local Tibetan Dharma lecture transcripts + canonical glossary terms for sub-second loading and improved Tibetan orthography).
- **Hallucination Elimination**: Frame-synchronous CTC syllable counts dynamically truncate autoregressive Whisper hallucinations during zero-padded silence windows.
- **Smart Breath-Pause Slicing**: Automatically finds minimum RMS energy regions (80ms windows) to slice audio naturally between sentences without cutting spoken syllables in half.
- **MPS-Accelerated VAD + Two-Tier `int8` Hybrid LID**: Runs Pyannote VAD on Apple Silicon `mps` GPU + two-tier CTranslate2 `int8` language identification (`faster-whisper-base` + `Breeze-ASR-25` borderline verification) for ~17x faster speaker-turn segmentation with high Tibetan recall.
- **Local Scripture RAG & Auto-Inference**: Automatically infers scripture page spans from audio filenames (e.g. `900609a_P015.mp3`, `910928B_p081.mp3`, `修心日光--15-p10-3~p10-5.mp3`) and retrieves matching passages from all 24 Juans of Ven. Fazun's *Lamrim Chenmo* (`CBETA B0067`, pages `1..560`) and bilingual *Lojong Sunlight* sections.
- **Breeze-ASR-25 Mandarin Interpreter Anchor + Pass 2/3 Gemini Verification**: Uses MediaTek's Taiwanese-Mandarin-specialized `Breeze-ASR-25` (`phate334/Breeze-ASR-25-int8-CT2`) with dynamic Traditional Chinese Dharma prompts (`s2tw`) to transcribe on-site Mandarin interpretation (87.9% Buddhist term hit rate in empirical benchmarks), paired with audio-grounded Gemini Pass 2 translation and Pass 3 full-lecture doctrinal/polarity audit.
- **Multi-Format Export**: Generates `bilingual_transcript.csv`, `bilingual_transcript.json` (compatible with `buddhistAI-translation`), `.srt` (subtitles), `.rtf` (formatted reading documents), and `speech_lang_timeline.csv`.

---

## System Requirements

- **Operating System**: macOS (Apple Silicon M1/M2/M3/M4 with Metal Performance Shaders GPU acceleration) or Linux (NVIDIA CUDA or CPU).
- **System Tools**: `ffmpeg` (version 5.0+ recommended).
- **Python**: 3.10, 3.11, or 3.12.

---

## Quickstart & Installation

### 1. Clone Repository & Install FFmpeg

```bash
git clone https://github.com/nightheronry/whisper-jax.git
cd whisper-jax

# macOS (Homebrew)
brew install ffmpeg xz

# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y ffmpeg liblzma-dev
```

### 2. Environment Setup

Choose either **Conda** (recommended) or standard **venv**:

#### Option A: Conda / Miniforge
```bash
conda env create -f environment.yml
conda activate whisper-jax
```

#### Option B: Standard Python Virtualenv
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 3. One-Click Model Setup & Verification

Run the automated setup script. It will check your environment, verify dynamic library preloading (`liblzma` for KenLM on macOS), and automatically download and extract the compact 259MB `bokenlm_syl_v04_3gram.arpa` into `.cache/`:

```bash
python setup_models.py
```

*(Optional)* To also pre-download all HuggingFace acoustic and alignment models:
```bash
python setup_models.py --download-hf
```

---

## Google Cloud / Vertex AI Setup (For Pass 2 Translation)

Pass 2 translation uses the Google Gen AI SDK on Vertex AI. You can authenticate using either standard Google Cloud ADC or an API key:

### Method A: Application Default Credentials (Standard)
```bash
gcloud auth application-default login
gcloud auth application-default set-quota-project YOUR_GCP_PROJECT_ID

export GOOGLE_CLOUD_PROJECT="YOUR_GCP_PROJECT_ID"
export VERTEX_LOCATION="global"
```

### Method B: API Key (Express Mode)
```bash
export GOOGLE_CLOUD_API_KEY="YOUR_GEMINI_API_KEY"
```

> **Note**: If no Vertex AI credentials are provided, the pipeline will still execute Pass 1 acoustic recognition (Whisper + Wav2Vec2 CTC) and export raw Tibetan transcripts without failing.

---

## CLI Usage

### Basic Usage (Tibetan Speech Only)
Transcribes Tibetan speech and generates Traditional Chinese translations using the Lamrim page 1 preset:

```bash
python transcribe.py 900121b_P001.mp3 --mode bo_only --lamrim-page 1
```

### Bilingual Mode (Tibetan Geshe + Chinese Interpreter)
Transcribes both the Tibetan speaker and the live Chinese interpreter:

```bash
python transcribe.py 900121b_P001.mp3 --mode bilingual --device mps
```

### Custom Scripture Reference Text
Anchor technical terminology and Buddhist verses using custom scripture text:

```bash
python transcribe.py 900121b_P001.mp3 --reference-text path/to/scripture.txt
```

### All CLI Options

```text
usage: transcribe.py [-h] [-o OUTPUT_DIR] [--mode {bo_only,bilingual}]
                     [-p LAMRIM_PAGE] [-r REFERENCE_TEXT]
                     [--device {mps,cuda,cpu}]
                     [--chunk-duration CHUNK_DURATION] [--force] [--no-vertex]
                     [--vertex-model VERTEX_MODEL] [--api-key API_KEY]
                     audio

positional arguments:
  audio                 Path to input audio file (mp3, wav, m4a, flac, etc.)

options:
  -h, --help            Show this help message and exit
  -o, --output-dir      Output directory (defaults to <audio_filename_stem>/)
  --mode                'bo_only' (Geshe Tibetan + Chinese translation) or
                        'bilingual' (includes on-site interpreter speech)
  -p, --lamrim-page     Lamrim Chenmo page preset (e.g. '1') to anchor terms
  -r, --reference-text  Path to scripture reference file or raw text string
  --device              Compute device: 'mps' (Apple Silicon), 'cuda', or 'cpu'
  --chunk-duration      Slice duration in minutes for ffmpeg chunking (default: 5)
  --force               Force re-processing chunks (ignores existing checkpoints)
  --no-vertex           Skip Pass 2 Vertex AI orthography restoration & translation
  --vertex-model        Override Gemini model ID (default: gemini-3.1-pro-preview)
  --api-key             Google Cloud API key for express mode
  --thinking-level      Vertex AI thinking level ('LOW' for cost saving, 'HIGH' for deep reasoning; default: LOW)
  --audio-grounding     Attach original Tibetan MP3 audio per turn to Pass 2 Gemini ('turn' or 'none'; default: turn)
  --no-zh-anchor        Disable fast Mandarin interpreter transcription anchor for bo_only disambiguation
  --no-audit            Disable Pass 3 full-lecture doctrinal/polarity audit
  --pass2-only          Re-run Pass 2 & Pass 3 from cached Pass 1 turn_checkpoints without re-running local ASR
  --legacy-chunking     Use legacy fixed-duration ffmpeg chunking instead of turn-aware chunking
```

---

## Output Artifacts

All outputs are saved to the designated output folder (defaults to `<audio_stem>/`):

| File | Description |
| :--- | :--- |
| `bilingual_transcript.csv` | Full bilingual transcript table with paragraphs, timestamps, and language labels. |
| `bilingual_transcript.json` | Structured JSON transcript compatible with the `buddhistAI-translation` web interface. |
| `bilingual_transcript_unicode.json` | Unicode Tibetan transcription JSON. |
| `bilingual_transcript.srt` | Subtitle file formatted with timestamps for video players (e.g. VLC, YouTube). |
| `bilingual_transcript.rtf` | Rich Text Format document formatted by timestamped blocks for study and review. |
| `speech_lang_timeline.csv` | Time-coded timeline of speech activity labeled with `bo` vs `zh`. |
| `asr_blocks.json` | Coalesced speaker turns/blocks passed to acoustic recognition. |
| `diagnostic_report.json` | Token usage, estimated Vertex AI cost, and Pass 3 audit fix details. |
| `turn_checkpoints/` | Cached global timeline, Pass 1 raw ASR drafts (`pass1_turn_*.json`), and Pass 2 outputs (`pass2_turn_*.json`). |

---

## Architecture Overview

```mermaid
flowchart TD
    Audio["Long MP3 Audio"] --> VAD["MPS Pyannote VAD + Two-Tier int8 LID + Island Smoothing"]
    Audio --> RAG["Local 24-Juan Lamrim & Lojong Scripture RAG (Auto-Inferred)"]
    VAD --> Turns["Turn-Aware Pairing (BO Geshe Turn + Paired ZH Interpreter Turn)"]
    Turns --> PauseCut["Smart Pause Slicing (~7.5s, <=9.5s)"]
    PauseCut --> Whisper["Tibetan Whisper Large-v3-Turbo (MLX fp16 / MPS)"]
    PauseCut --> CTC["Wav2Vec2 CTC + Dharma Binary BoKenlm 3-gram (Beam + Greedy)"]
    Turns --> ZHAnchor["Dharma-Prompted Mandarin Anchor (MediaTek Breeze-ASR-25 int8)"]
    CTC --> Pass1["Pass 1 Raw Acoustic Checkpoints"]
    Whisper --> Pass1
    Pass1 --> Gemini["Pass 2: Audio-Grounded Turn Gemini + ZH Anchor + Scripture RAG"]
    ZHAnchor --> Gemini
    RAG --> ZHAnchor
    RAG --> Gemini
    Turns --> Gemini
    Gemini --> Audit["Pass 3: Full-Lecture Doctrinal & Polarity Audit + Targeted Audio Re-listen"]
    Audit --> Exporters["Export: CSV, JSON, SRT, RTF + diagnostic_report.json"]
```

---

## Repository Structure

```
├── transcribe.py                 # Main CLI entry point
├── setup_models.py               # Automated environment & model download script
├── scripts/
│   └── build_dharma_kenlm.py     # Interpolates Dharma corpus & compiles binary KenLM .bin
├── requirements.txt              # Python package dependencies
├── environment.yml               # Conda environment definition
├── src/
│   ├── __init__.py
│   ├── compat.py                 # macOS OpenMP & dynamic liblzma preloaders
│   ├── config.py                 # Device auto-detection, model paths & Lamrim presets
│   ├── scripture_rag.py          # 24-Juan Lamrim CBETA RAG, Lojong sections & filename inference
│   ├── audio.py                  # ffmpeg slicing, MPS VAD, two-tier int8 LID & pause chunking
│   ├── models.py                 # Whisper MPS pipeline, Wav2Vec2 CTC, binary KenLM & ZH anchor
│   ├── vertex_service.py         # Gemini Pass 2 translation & Pass 3 doctrinal/polarity audit
│   ├── exporters.py              # Exporters for CSV, JSON, SRT, and RTF
│   └── pipeline.py               # Turn-aware coordinator and checkpoint manager
├── .cache/                       # Binary KenLM (.bin), 24-Juan scripture index & tokenizers
└── vad.ipynb                     # Legacy reference notebook
```
