"""
VoxPipeline CLI — Run Pipeline
===============================
Command-line entry point for the speech data processing pipeline.

Usage:
    # Process URLs from a file
    python -m scripts.run_pipeline --urls urls.txt

    # Process local audio files
    python -m scripts.run_pipeline --input-dir ./audio_files/

    # Process a single URL
    python -m scripts.run_pipeline --url "https://youtube.com/watch?v=..."

    # Skip emotion tagging (diarization only)
    python -m scripts.run_pipeline --input-dir ./audio/ --no-emotion

    # Resume from checkpoint
    python -m scripts.run_pipeline --input-dir ./audio/ --resume
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    RAW_DIR, PROCESSED_DIR, OUTPUTS_DIR, LOGS_DIR, CHECKPOINTS_DIR,
    DIARIZATION_CONFIG, EMOTION_CONFIG, AUDIO_CONFIG, PIPELINE_CONFIG,
)
from src.pipeline import VoxPipeline


def setup_logging(log_level: str = "INFO"):
    """Configure logging for the pipeline."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOGS_DIR / "pipeline.log"),
        ],
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="VoxPipeline: Speech Data Processing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Input sources (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--url", type=str,
        help="Single URL to download and process",
    )
    input_group.add_argument(
        "--urls", type=str,
        help="Path to text file containing URLs (one per line)",
    )
    input_group.add_argument(
        "--input-dir", type=str,
        help="Directory containing local audio files to process",
    )

    # Pipeline control
    parser.add_argument(
        "--no-diarization", action="store_true",
        help="Skip speaker diarization stage",
    )
    parser.add_argument(
        "--no-emotion", action="store_true",
        help="Skip emotion tagging stage",
    )
    parser.add_argument(
        "--resume", action="store_true", default=True,
        help="Resume from checkpoint (default: True)",
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="Clear checkpoints and start fresh",
    )

    # Configuration overrides
    parser.add_argument(
        "--device", type=str, default="cpu",
        choices=["cpu", "cuda"],
        help="Device for ML inference (default: cpu)",
    )
    parser.add_argument(
        "--max-retries", type=int, default=3,
        help="Max retries per file (default: 3)",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_level)
    logger = logging.getLogger("voxpipeline")

    logger.info("=" * 60)
    logger.info("VoxPipeline — Speech Data Processing Pipeline")
    logger.info("=" * 60)

    # Override device in configs
    diarization_config = {**DIARIZATION_CONFIG, "device": args.device}
    emotion_config = {**EMOTION_CONFIG, "device": args.device}

    # Initialize pipeline
    pipeline = VoxPipeline(
        raw_dir=RAW_DIR,
        processed_dir=PROCESSED_DIR,
        output_dir=OUTPUTS_DIR,
        checkpoint_dir=CHECKPOINTS_DIR,
        log_dir=LOGS_DIR,
        diarization_config=diarization_config,
        emotion_config=emotion_config,
        format_config=AUDIO_CONFIG,
        max_retries=args.max_retries,
        skip_existing=args.resume and not args.fresh,
    )

    # Clear checkpoints if --fresh
    if args.fresh:
        pipeline.checkpoint.reset()
        logger.info("Cleared all checkpoints (fresh start)")

    run_diarization = not args.no_diarization
    run_emotion = not args.no_emotion

    logger.info(f"Stages: diarization={'ON' if run_diarization else 'OFF'}, "
                f"emotion={'ON' if run_emotion else 'OFF'}")

    # Process based on input source
    if args.url:
        logger.info(f"Processing single URL: {args.url}")
        result = pipeline.process_url(
            args.url, run_diarization, run_emotion
        )
        logger.info(f"Result: {result.get('status')}")

    elif args.urls:
        urls_file = Path(args.urls)
        if not urls_file.exists():
            logger.error(f"URLs file not found: {urls_file}")
            sys.exit(1)

        urls = [
            line.strip() for line in urls_file.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
        logger.info(f"Loaded {len(urls)} URLs from {urls_file}")

        results = pipeline.process_batch_urls(
            urls, run_diarization, run_emotion
        )

    elif args.input_dir:
        input_dir = Path(args.input_dir)
        if not input_dir.exists():
            logger.error(f"Input directory not found: {input_dir}")
            sys.exit(1)

        audio_extensions = {".wav", ".mp3", ".m4a", ".flac", ".ogg",
                            ".opus", ".webm", ".mp4"}
        audio_files = sorted([
            f for f in input_dir.iterdir()
            if f.is_file() and f.suffix.lower() in audio_extensions
        ])

        if not audio_files:
            logger.warning(f"No audio files found in {input_dir}")
            sys.exit(0)

        logger.info(f"Found {len(audio_files)} audio files in {input_dir}")

        results = pipeline.process_batch_files(
            audio_files, run_diarization, run_emotion
        )

    # Print checkpoint stats
    stats = pipeline.checkpoint.get_stats()
    logger.info(f"\nCheckpoint stats: {stats}")
    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
