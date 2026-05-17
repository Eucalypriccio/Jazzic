<p align="center">
  <img src="assets/jazzic_logo.svg" alt="Jazzic Logo" width="200">
</p>

<h1 align="center">Jazzic</h1>

<p align="center">
  <strong>LLM-Driven Jazz Music Generation with LoRA Fine-Tuning and Multi-Modal Acoustic Analysis</strong>
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-project-structure">Structure</a> •
  <a href="#-setup">Setup</a> •
  <a href="#-usage">Usage</a> •
  <a href="#-ncmdump_py">ncmdump_py</a> •
  <a href="#-evaluation">Evaluation</a>
</p>

---

## Overview

Jazzic is a domain-specific jazz music generation engine built on **ACE-Step 1.5 XL** (4B parameters), fine-tuned with **LoRA** on a curated dataset of 20+ jazz songs. The project integrates traditional DSP acoustic analysis with multi-modal LLMs to automate the entire data pipeline — from raw audio to structured training data — requiring **zero manual annotation**.

### Key Features

- **Zero-Annotation Dataset Pipeline** — Combines Librosa for low-level acoustic feature extraction (BPM, key, time signature) with Qwen Omni for multi-modal caption and structured-lyric generation.
- **LoRA Parameter-Efficient Fine-Tuning** — Adapts a 4B-parameter audio generation model on consumer-grade GPUs (rank=64, alpha=128).
- **DeepSeek-Enhanced Interactive Generation** — Uses DeepSeek-V4-Pro to expand brief user prompts into rich, structured captions at inference time via Gradio Web UI.
- **Multi-Dimensional Evaluation** — Measures label adherence (BPM/key/time signature), text-audio alignment (CLAP Score), and vocal quality (SpeechMOS DNSMOS + NISQA across 8 sub-metrics).

---

## Setup

### Prerequisites

- Python **>= 3.12**
- [uv](https://docs.astral.sh/uv/) package manager
- [ffmpeg](https://ffmpeg.org/) (required by `librosa` and `demucs`)
- CUDA-compatible GPU (recommended for Demucs and model inference)

### Install

```bash
# Clone the repository
git clone https://github.com/your-username/jazzic.git
cd jazzic

# Create virtual environment and install dependencies
uv sync
```

### Environment Variables

Set the following API keys for LLM-powered caption generation:

```bash
export DASHSCOPE_API_KEY="your-qwen-api-key"              # For DeepSeek and Qwen Omni
```

See https://bailian.console.aliyun.com for help.

---

## Usage

### 1. Build the Dataset

Place raw audio files (`.mp3`) in `raw_audio/`, then run the dataset construction pipeline:

```bash
# Step 1: Extract acoustic features with Librosa
uv run python scripts/metadata_label.py

# Step 2: Generate captions and tagged lyrics with Qwen Omni
uv run python scripts/caption.py
```

This produces `dataset/` with `.json` metadata, `.lyrics.txt` tagged lyrics, and the original `.mp3` files — ready for ACE-Step training.

### 2. Fine-Tune ACE-Step with LoRA

Follow the ACE-Step training workflow using the prepared dataset:

```bash
# Navigate to the ACE-Step directory
cd ACE-Step-1.5

uv sync

# Run the official training pipeline with LoRA
uv run python train.py \
  --dataset_path ../dataset \
  --lora_rank 64 \
  --lora_alpha 128 \
  --dropout 0.1 \
  --learning_rate 1e-4 \
  --max_epochs 200 \
  --batch_size 1
```

### 3. Interactive Generation (Gradio UI)

Launch the Gradio web interface with LoRA weights and DeepSeek-V4-Pro caption assistant.

```
uv run --no-sync acestep 
```

Click **"Click Me"** in the UI to let DeepSeek expand your brief idea into a full structured caption, then generate the audio.

### 4. Audio Post-Processing

**Separate vocals with Demucs** (requires GPU):

```bash
uv run python scripts/demucs.py
```

---

## ncmdump_py

A Python utility bundled with Jazzic for converting **NCM (Netease Cloud Music)** encrypted files to standard MP3/FLAC format, restoring metadata tags and cover art.

### Quick Start

```bash
# Show help
uv run ncmdump -h

# Show version
uv run ncmdump -v

# Convert a single file
uv run ncmdump song.ncm

# Convert multiple files
uv run ncmdump song1.ncm song2.ncm

# Convert all .ncm files in a directory
uv run ncmdump -d source_dir/

# Recursively convert preserving directory structure
uv run ncmdump -d source_dir/ -r -o output_dir/

# Remove source .ncm files after successful conversion
uv run ncmdump -m song.ncm
```

Or invoke as a Python module:

```bash
uv run python -m ncmdump_py -d source_dir/ -r -o output_dir/
```

| Flag | Description |
|------|-------------|
| `-d, --directory` | Process all `.ncm` files in a folder |
| `-r, --recursive` | Recursively process subdirectories (requires `-d`) |
| `-o, --output` | Output directory (default: same as source) |
| `-m, --remove` | Delete original `.ncm` file on success |
| `-v, --version` | Print version info |

---

## Evaluation

The evaluation framework compares Jazzic against three baselines:

| Model | Description |
|-------|-------------|
| **MusicGen** (1.5B) | General-purpose music generation baseline |
| **Jazzic-NoFT** | ACE-Step 1.5 XL without LoRA (ablation) |
| **Lyria 3** | Industrial-grade upper bound |

### Metrics

- **CLAP Score** — Text-audio semantic alignment (higher is better)
- **BPM Absolute Error** — Tempo adherence (lower is better)
- **DNSMOS (SIG / BAK / OVRL)** — Vocal signal quality, background suppression, overall
- **NISQA (MOS / NOI / DIS / COL / LOUD)** — Multi-dimensional speech quality

### Run Evaluation

```bash
# Full evaluation pipeline
uv run python evaluate/overall_evaluate.py

# SpeechMOS DNSMOS evaluation
uv run python evaluate/speechmos_evaluate.py

# NISQA evaluation
chmod +x nisqa_evaluate.sh
bash evaluate/nisqa_evaluate.sh
```

---

## Key Results

| Metric | Jazzic-NoFT | **Jazzic** | Lyria 3 |
|--------|-------------|------------|---------|
| CLAP Score ↑ | 0.2062 | **0.3225** | 0.3062 |
| BPM Abs. Error ↓ | 18.98 | **18.91** | 9.32 |
| NISQA MOS ↑ | 2.41 | **3.17** | 3.67 |
| DNSMOS BAK ↑ | 2.22 | **2.77** | 3.34 |

LoRA fine-tuning improves CLAP Score by **+56.4%** and NISQA MOS by **+31.5%** over the un-fine-tuned baseline.

<p align="center">
  <img src="assets/nisqa.png" alt="baseline" width="700">
</p>

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Base Model | ACE-Step 1.5 XL (4B) |
| Fine-Tuning | LoRA |
| Acoustic Analysis | Librosa |
| Multi-Modal Captioning | Qwen3.5-Omni-Plus |
| Caption Assistant | DeepSeek-V4-Pro |
| Vocal Separation | Demucs |
| Quality Evaluation | SpeechMOS, NISQA, LAION CLAP |
| UI | Gradio |
| Environment | uv |

---

## Thanks

- ACE-Step-1.5: https://github.com/ace-step/ACE-Step-1.5
- CLAP: https://github.com/LAION-AI/CLAP
- Demucs: https://github.com/facebookresearch/demucs
- SpeechMOS: https://github.com/tarepan/SpeechMOS
- NISQA: https://github.com/gabrielmittag/NISQA