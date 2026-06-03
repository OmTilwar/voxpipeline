"""
VoxPipeline Configuration
=========================
Central configuration for the speech data processing pipeline.
All paths, model names, audio parameters, and pipeline settings.
"""

import os
from pathlib import Path

# ============================================================
# Directory Layout
# ============================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"               # Downloaded audio/video files
PROCESSED_DIR = DATA_DIR / "processed"    # Converted WAV files
OUTPUTS_DIR = DATA_DIR / "outputs"        # Pipeline outputs (RTTM, JSON, CSV)
LOGS_DIR = PROJECT_ROOT / "logs"
CHECKPOINTS_DIR = PROJECT_ROOT / ".checkpoints"  # Idempotency checkpoints

# Create directories on import
for d in [RAW_DIR, PROCESSED_DIR, OUTPUTS_DIR, LOGS_DIR, CHECKPOINTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# Audio Acquisition (yt-dlp)
# ============================================================
YTDLP_CONFIG = {
    "format": "bestaudio/best",
    "outtmpl": str(RAW_DIR / "%(id)s.%(ext)s"),
    "quiet": True,
    "no_warnings": True,
    "extract_flat": False,
    "socket_timeout": 30,
    "retries": 3,
    "fragment_retries": 3,
    # Rate limiting
    "sleep_interval": 1,
    "max_sleep_interval": 5,
    "sleep_interval_requests": 1,
    # Postprocessors — extract audio as mp3
    "postprocessors": [{
        "key": "FFmpegExtractAudio",
        "preferredcodec": "mp3",
        "preferredquality": "192",
    }],
}

# ============================================================
# Audio Format Conversion (FFmpeg)
# ============================================================
AUDIO_CONFIG = {
    "target_sample_rate": 16000,    # 16kHz — standard for speech models
    "target_channels": 1,           # Mono — required for diarization/ASR
    "target_format": "wav",         # WAV — uncompressed, model-friendly
    "target_bit_depth": 16,         # 16-bit PCM
    "max_duration_seconds": 3600,   # Skip files longer than 1 hour
    "min_duration_seconds": 5,      # Skip files shorter than 5 seconds
}

# ============================================================
# Speaker Diarization (pyannote)
# ============================================================
DIARIZATION_CONFIG = {
    "model_name": "pyannote/speaker-diarization-3.1",
    "segmentation_model": "pyannote/segmentation-3.0",
    # HuggingFace token — set via environment variable
    "hf_token": os.environ.get("HF_TOKEN", None),
    # Pipeline parameters
    "min_speakers": None,           # Auto-detect if None
    "max_speakers": None,           # Auto-detect if None
    "min_segment_duration": 0.5,    # Minimum segment length in seconds
}

# ============================================================
# Emotion Classification
# ============================================================
EMOTION_CONFIG = {
    "model_name": "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
    "labels": ["angry", "calm", "disgust", "fearful",
               "happy", "neutral", "sad", "surprised"],
    "segment_padding": 0.1,         # Pad segments by 100ms on each side
    "min_segment_for_emotion": 1.0, # Minimum 1s segment for reliable classification
    "batch_size": 8,                # Batch size for inference
    "device": "cpu",                # "cpu" or "cuda"
}

# ============================================================
# Pipeline Settings
# ============================================================
PIPELINE_CONFIG = {
    "max_retries": 3,               # Retries per file on failure
    "retry_delay": 2.0,             # Seconds between retries
    "checkpoint_enabled": True,     # Enable idempotent checkpoint-resume
    "parallel_workers": 1,          # Number of parallel workers (1 = sequential)
    "log_level": "INFO",            # Logging level
    "skip_existing": True,          # Skip already-processed files
}

# ============================================================
# Output Formats
# ============================================================
OUTPUT_CONFIG = {
    "rttm_dir": OUTPUTS_DIR / "rttm",
    "json_dir": OUTPUTS_DIR / "annotations",
    "csv_dir": OUTPUTS_DIR / "csv",
    "summary_file": OUTPUTS_DIR / "pipeline_summary.json",
}

for d in [OUTPUT_CONFIG["rttm_dir"], OUTPUT_CONFIG["json_dir"], OUTPUT_CONFIG["csv_dir"]]:
    d.mkdir(parents=True, exist_ok=True)
