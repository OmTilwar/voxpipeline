# VoxPipeline: Speech Data Processing Pipeline

An end-to-end pipeline for acquiring, processing, and annotating speech data at scale — built for building expressive TTS training datasets.

## Key Features

- **Audio/Video Acquisition** — Automated content download via `yt-dlp` with retry logic, rate-limit handling, and batch processing
- **Format Normalization** — `FFmpeg`-powered conversion to standardized 16kHz mono WAV with duration validation
- **Speaker Diarization** — HuggingFace `pyannote/speaker-diarization-3.1` to determine "who spoke when" in multi-speaker audio
- **Emotion & Style Tagging** — `wav2vec2`-based speech emotion classification on diarized segments
- **Structured Outputs** — RTTM files, JSON annotations, and CSV files for downstream model training
- **Pipeline Engineering** — Idempotent checkpoint-resume, per-file logging, batch execution across thousands of files

---

## Architecture

```
URL / Local Files
        │
        ▼
┌─── Stage 1: Acquire ───┐
│  yt-dlp download        │
│  Rate limit handling     │
│  Retry with backoff      │
│  Local file ingestion    │
└─────────────────────────┘
        │
        ▼
┌─── Stage 2: Convert ───┐
│  FFmpeg format handling  │
│  MP3/M4A → WAV (16kHz)  │
│  Stereo → Mono           │
│  Duration validation     │
└─────────────────────────┘
        │
        ▼
┌─── Stage 3: Diarize ───┐
│  pyannote diarization    │
│  "Who spoke when"        │
│  Speaker statistics      │
│  RTTM output             │
└─────────────────────────┘
        │
        ▼
┌─── Stage 4: Emotion ───┐
│  wav2vec2 classification │
│  Per-segment tagging     │
│  Confidence scoring      │
│  Speaker-level stats     │
└─────────────────────────┘
        │
        ▼
┌─── Stage 5: Output ────┐
│  RTTM files              │
│  JSON annotations        │
│  CSV training data       │
│  Pipeline summary        │
└─────────────────────────┘
```

---

## Quick Start

### Installation

```bash
git clone https://github.com/omtilwar/voxpipeline.git
cd voxpipeline
pip install -r requirements.txt
```

### System Dependencies

```bash
# FFmpeg (required)
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows — download from https://ffmpeg.org/download.html

# yt-dlp (for URL downloads)
pip install yt-dlp
```

### Run Demo

```bash
python scripts/demo.py    # End-to-end demo with synthetic audio
```

### Process URLs

```bash
# Single URL
python -m scripts.run_pipeline --url "https://youtube.com/watch?v=..."

# Batch from file
python -m scripts.run_pipeline --urls urls.txt

# Process local directory
python -m scripts.run_pipeline --input-dir ./audio_files/
```

### Run Tests

```bash
pytest tests/ -v    # 40+ tests
```

---

## CLI Usage

```
python -m scripts.run_pipeline [-h] (--url URL | --urls FILE | --input-dir DIR)
                               [--no-diarization] [--no-emotion]
                               [--resume] [--fresh]
                               [--device {cpu,cuda}]
                               [--max-retries N] [--log-level LEVEL]
```

| Flag | Description |
|:-----|:------------|
| `--url` | Single URL to download and process |
| `--urls` | Text file with URLs (one per line) |
| `--input-dir` | Directory of local audio files |
| `--no-diarization` | Skip speaker diarization stage |
| `--no-emotion` | Skip emotion tagging stage |
| `--resume` | Resume from checkpoint (default) |
| `--fresh` | Clear checkpoints, start from scratch |
| `--device` | ML inference device: `cpu` or `cuda` |

---

## Output Formats

### RTTM (Rich Transcription Time Marked)

```
SPEAKER podcast_001 1 0.000 3.500 <NA> <NA> SPEAKER_00 <NA> <NA>
SPEAKER podcast_001 1 4.000 4.000 <NA> <NA> SPEAKER_01 <NA> <NA>
SPEAKER podcast_001 1 8.500 3.500 <NA> <NA> SPEAKER_00 <NA> <NA>
```

### JSON Annotations

```json
{
  "file_id": "podcast_001",
  "metadata": {
    "total_segments": 3,
    "num_speakers": 2,
    "total_speech_duration": 11.0
  },
  "segments": [
    {
      "speaker": "SPEAKER_00",
      "start": 0.0,
      "end": 3.5,
      "duration": 3.5,
      "emotion": "neutral",
      "emotion_confidence": 0.85,
      "emotion_scores": {"neutral": 0.85, "happy": 0.10, "sad": 0.05}
    }
  ],
  "speaker_stats": { ... },
  "emotion_summary": { ... }
}
```

### CSV

```csv
file_id,speaker,start,end,duration,emotion,emotion_confidence
podcast_001,SPEAKER_00,0.0,3.5,3.5,neutral,0.85
podcast_001,SPEAKER_01,4.0,8.0,4.0,happy,0.72
podcast_001,SPEAKER_00,8.5,12.0,3.5,calm,0.91
```

---

## Pipeline Reliability

- **Idempotent**: Checkpoint-based resume — safely restart after interruption
- **Retry Logic**: Configurable retries with exponential backoff per file
- **Rate Limiting**: Automatic detection and throttling for content sources
- **Error Isolation**: Per-file error handling — one failure doesn't stop the batch
- **Logging**: Per-file log files + pipeline-level summary JSON
- **Validation**: Duration bounds checking, format verification, output validation

---

## Project Structure

```
voxpipeline/
├── src/
│   ├── audio_acquisition.py       # yt-dlp download + local ingestion
│   ├── format_handler.py          # FFmpeg conversion + validation
│   ├── diarization.py             # pyannote speaker diarization
│   ├── emotion_tagger.py          # wav2vec2 emotion classification
│   ├── output_formatter.py        # RTTM, JSON, CSV generation
│   └── pipeline.py                # Orchestrator + checkpoint manager
├── scripts/
│   ├── run_pipeline.py            # CLI entry point
│   └── demo.py                    # End-to-end demonstration
├── tests/
│   ├── test_acquisition.py        # 10 acquisition tests
│   ├── test_format_handler.py     # 10 format handler tests
│   ├── test_diarization.py        # 13 diarization tests
│   ├── test_output_formatter.py   # 15 output formatter tests
│   ├── test_pipeline.py           # 9 pipeline/checkpoint tests
│   └── test_emotion_tagger.py     # 10 emotion tagger tests
├── config.py                      # Central configuration
├── requirements.txt               # Dependencies
├── .gitignore
└── README.md
```

---

## Tech Stack

- **yt-dlp** — Audio/video acquisition from 1000+ sites
- **FFmpeg** — Format conversion, resampling, channel mixing
- **pyannote.audio** — State-of-the-art speaker diarization
- **HuggingFace Transformers** — Emotion classification (wav2vec2)
- **librosa / soundfile** — Audio I/O and manipulation
- **torchaudio** — Audio processing utilities
- **PyTorch** — ML model inference backend

---

## Configuration

All pipeline parameters are centralized in `config.py`:

- Audio format targets (sample rate, channels, codec)
- Model names and HuggingFace tokens
- Pipeline behavior (retries, checkpoints, logging)
- Output directory structure

---

## License

MIT
