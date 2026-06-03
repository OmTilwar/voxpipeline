"""
Pipeline Orchestrator
=====================
End-to-end batch processing pipeline with:
- Idempotent checkpoint-resume
- Per-file logging and error tracking
- Configurable stages (acquire → convert → diarize → tag → format)
- Graceful failure handling
"""

import hashlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from .audio_acquisition import AudioAcquirer, AcquisitionError
from .format_handler import FormatHandler, FormatError
from .diarization import SpeakerDiarizer, DiarizationError
from .emotion_tagger import EmotionTagger, EmotionTaggingError
from .output_formatter import OutputFormatter

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """Raised when the pipeline encounters a fatal error."""
    pass


class CheckpointManager:
    """Manages idempotent processing via file-based checkpoints.
    
    Tracks which files have been successfully processed so the pipeline
    can be safely resumed after interruption without reprocessing.
    """

    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_file = self.checkpoint_dir / "checkpoint.json"
        self._state = self._load()

    def _load(self) -> dict:
        """Load checkpoint state from disk."""
        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file) as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                logger.warning("Corrupted checkpoint file, starting fresh")
        return {"processed": {}, "failed": {}}

    def _save(self):
        """Persist checkpoint state to disk."""
        with open(self.checkpoint_file, "w") as f:
            json.dump(self._state, f, indent=2, default=str)

    def is_processed(self, file_id: str) -> bool:
        """Check if a file has been successfully processed."""
        return file_id in self._state["processed"]

    def mark_processed(self, file_id: str, metadata: Optional[dict] = None):
        """Mark a file as successfully processed."""
        self._state["processed"][file_id] = {
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {},
        }
        # Remove from failed if previously failed
        self._state["failed"].pop(file_id, None)
        self._save()

    def mark_failed(self, file_id: str, error: str):
        """Mark a file as failed."""
        self._state["failed"][file_id] = {
            "timestamp": datetime.now().isoformat(),
            "error": error,
        }
        self._save()

    def get_stats(self) -> dict:
        """Get checkpoint statistics."""
        return {
            "total_processed": len(self._state["processed"]),
            "total_failed": len(self._state["failed"]),
        }

    def reset(self):
        """Reset all checkpoint state."""
        self._state = {"processed": {}, "failed": {}}
        self._save()
        logger.info("Checkpoints cleared")


class VoxPipeline:
    """End-to-end speech data processing pipeline.
    
    Pipeline stages:
    1. Acquire: Download audio/video from URLs or ingest local files
    2. Convert: Normalize to 16kHz mono WAV via FFmpeg
    3. Diarize: Run speaker diarization via pyannote
    4. Tag: Classify emotion per speech segment
    5. Format: Output RTTM + JSON + CSV structured files
    
    Features:
    - Idempotent: checkpoint-resume on thousands of files
    - Robust: per-file error handling, retries, logging
    - Configurable: enable/disable stages, set parameters
    """

    def __init__(self, raw_dir: Path, processed_dir: Path,
                 output_dir: Path, checkpoint_dir: Path,
                 log_dir: Path,
                 diarization_config: Optional[dict] = None,
                 emotion_config: Optional[dict] = None,
                 format_config: Optional[dict] = None,
                 max_retries: int = 3,
                 skip_existing: bool = True):

        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.output_dir = Path(output_dir)
        self.log_dir = Path(log_dir)

        # Initialize components
        self.acquirer = AudioAcquirer(
            output_dir=self.raw_dir,
            max_retries=max_retries,
        )

        fmt_cfg = format_config or {}
        self.formatter_handler = FormatHandler(
            output_dir=self.processed_dir,
            target_sample_rate=fmt_cfg.get("target_sample_rate", 16000),
            target_channels=fmt_cfg.get("target_channels", 1),
            min_duration=fmt_cfg.get("min_duration_seconds", 5),
            max_duration=fmt_cfg.get("max_duration_seconds", 3600),
        )

        dia_cfg = diarization_config or {}
        self.diarizer = SpeakerDiarizer(
            model_name=dia_cfg.get("model_name", "pyannote/speaker-diarization-3.1"),
            hf_token=dia_cfg.get("hf_token"),
            min_speakers=dia_cfg.get("min_speakers"),
            max_speakers=dia_cfg.get("max_speakers"),
            min_segment_duration=dia_cfg.get("min_segment_duration", 0.5),
            device=dia_cfg.get("device", "cpu"),
        )

        emo_cfg = emotion_config or {}
        self.emotion_tagger = EmotionTagger(
            model_name=emo_cfg.get("model_name",
                "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"),
            device=emo_cfg.get("device", "cpu"),
            min_segment_duration=emo_cfg.get("min_segment_for_emotion", 1.0),
            batch_size=emo_cfg.get("batch_size", 8),
        )

        # Output formatter
        rttm_dir = self.output_dir / "rttm"
        json_dir = self.output_dir / "annotations"
        csv_dir = self.output_dir / "csv"
        self.output_formatter = OutputFormatter(rttm_dir, json_dir, csv_dir)

        # Checkpoint manager
        self.checkpoint = CheckpointManager(checkpoint_dir)
        self.skip_existing = skip_existing

        # Pipeline results
        self._results = []

    @staticmethod
    def _get_file_id(path: Path) -> str:
        """Generate a unique file ID from the path."""
        return path.stem

    def _setup_file_logger(self, file_id: str) -> logging.FileHandler:
        """Set up per-file logging."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{file_id}.log"
        handler = logging.FileHandler(log_path)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s"
        ))
        logger.addHandler(handler)
        return handler

    def process_url(self, url: str,
                    run_diarization: bool = True,
                    run_emotion: bool = True) -> dict:
        """Process a single URL through the full pipeline.
        
        Args:
            url: URL to download and process.
            run_diarization: Whether to run speaker diarization.
            run_emotion: Whether to run emotion tagging.
            
        Returns:
            Dict with processing results and output paths.
        """
        # Generate file ID from URL
        url_hash = hashlib.md5(url.encode()).hexdigest()[:10]
        file_id = f"url_{url_hash}"

        # Check checkpoint
        if self.skip_existing and self.checkpoint.is_processed(file_id):
            logger.info(f"Skipping (already processed): {file_id}")
            return {"file_id": file_id, "status": "skipped"}

        handler = self._setup_file_logger(file_id)
        start_time = time.time()

        try:
            # Stage 1: Acquire
            logger.info(f"[{file_id}] Stage 1/5: Acquiring audio...")
            raw_path = self.acquirer.download(url, output_name=file_id)

            # Stage 2: Convert
            result = self._process_file(raw_path, file_id,
                                         run_diarization, run_emotion)
            result["source_url"] = url
            return result

        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"[{file_id}] Pipeline failed after {elapsed:.1f}s: {e}")
            self.checkpoint.mark_failed(file_id, str(e))
            return {
                "file_id": file_id,
                "status": "failed",
                "error": str(e),
                "elapsed_seconds": round(elapsed, 2),
            }
        finally:
            logger.removeHandler(handler)
            handler.close()

    def process_file(self, audio_path: Path,
                     run_diarization: bool = True,
                     run_emotion: bool = True) -> dict:
        """Process a single local file through the pipeline.
        
        Args:
            audio_path: Path to local audio file.
            run_diarization: Whether to run speaker diarization.
            run_emotion: Whether to run emotion tagging.
            
        Returns:
            Dict with processing results.
        """
        audio_path = Path(audio_path)
        file_id = self._get_file_id(audio_path)

        # Check checkpoint
        if self.skip_existing and self.checkpoint.is_processed(file_id):
            logger.info(f"Skipping (already processed): {file_id}")
            return {"file_id": file_id, "status": "skipped"}

        handler = self._setup_file_logger(file_id)

        try:
            # Ingest local file
            raw_path = self.acquirer.ingest_local(audio_path)
            return self._process_file(raw_path, file_id,
                                       run_diarization, run_emotion)
        except Exception as e:
            logger.error(f"[{file_id}] Pipeline failed: {e}")
            self.checkpoint.mark_failed(file_id, str(e))
            return {
                "file_id": file_id,
                "status": "failed",
                "error": str(e),
            }
        finally:
            logger.removeHandler(handler)
            handler.close()

    def _process_file(self, raw_path: Path, file_id: str,
                       run_diarization: bool,
                       run_emotion: bool) -> dict:
        """Internal: run pipeline stages 2-5 on a raw audio file."""
        start_time = time.time()
        result = {"file_id": file_id, "status": "success", "outputs": {}}

        # Stage 2: Convert to standard format
        logger.info(f"[{file_id}] Stage 2/5: Converting audio format...")
        wav_path = self.formatter_handler.convert(raw_path, output_name=file_id)
        audio_info = self.formatter_handler.get_audio_info(wav_path)
        result["audio_info"] = audio_info

        diarization_segments = []
        emotion_results = []
        speaker_stats = {}

        # Stage 3: Speaker diarization
        if run_diarization:
            logger.info(f"[{file_id}] Stage 3/5: Running speaker diarization...")
            try:
                diarization_segments = self.diarizer.diarize(wav_path)
                speaker_stats = self.diarizer.get_speaker_stats(diarization_segments)
                result["num_segments"] = len(diarization_segments)
                result["num_speakers"] = len(speaker_stats)
                result["speaker_stats"] = speaker_stats
            except DiarizationError as e:
                logger.warning(f"[{file_id}] Diarization failed: {e}")
                result["diarization_error"] = str(e)
        else:
            logger.info(f"[{file_id}] Stage 3/5: Diarization skipped")

        # Stage 4: Emotion tagging
        if run_emotion and diarization_segments:
            logger.info(f"[{file_id}] Stage 4/5: Running emotion tagging...")
            try:
                emotion_results = self.emotion_tagger.tag_segments(
                    wav_path, diarization_segments
                )
                result["num_emotion_tagged"] = len(emotion_results)
            except EmotionTaggingError as e:
                logger.warning(f"[{file_id}] Emotion tagging failed: {e}")
                result["emotion_error"] = str(e)
        else:
            logger.info(f"[{file_id}] Stage 4/5: Emotion tagging skipped")

        # Stage 5: Write structured outputs
        logger.info(f"[{file_id}] Stage 5/5: Writing structured outputs...")
        if diarization_segments:
            outputs = self.output_formatter.write_all(
                file_id, diarization_segments, emotion_results,
                audio_info, speaker_stats,
            )
            result["outputs"] = {k: str(v) for k, v in outputs.items()}
        else:
            logger.info(f"[{file_id}] No segments to write")

        elapsed = time.time() - start_time
        result["elapsed_seconds"] = round(elapsed, 2)

        # Mark checkpoint
        self.checkpoint.mark_processed(file_id, {
            "elapsed": result["elapsed_seconds"],
            "segments": result.get("num_segments", 0),
        })

        logger.info(
            f"[{file_id}] Pipeline complete in {elapsed:.1f}s — "
            f"{result.get('num_segments', 0)} segments, "
            f"{result.get('num_emotion_tagged', 0)} emotion-tagged"
        )

        return result

    def process_batch_urls(self, urls: list[str],
                           run_diarization: bool = True,
                           run_emotion: bool = True,
                           skip_errors: bool = True) -> list[dict]:
        """Process multiple URLs through the pipeline.
        
        Args:
            urls: List of URLs to process.
            run_diarization: Whether to run diarization.
            run_emotion: Whether to run emotion tagging.
            skip_errors: Continue on per-file errors.
            
        Returns:
            List of per-file result dicts.
        """
        results = []
        total = len(urls)

        logger.info(f"Starting batch processing: {total} URLs")
        batch_start = time.time()

        for i, url in enumerate(urls, 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"[{i}/{total}] Processing URL: {url}")
            logger.info(f"{'='*60}")

            try:
                result = self.process_url(url, run_diarization, run_emotion)
                results.append(result)
            except Exception as e:
                logger.error(f"[{i}/{total}] Fatal error on {url}: {e}")
                results.append({
                    "url": url,
                    "status": "failed",
                    "error": str(e),
                })
                if not skip_errors:
                    raise

        batch_elapsed = time.time() - batch_start
        succeeded = sum(1 for r in results if r.get("status") == "success")
        failed = sum(1 for r in results if r.get("status") == "failed")
        skipped = sum(1 for r in results if r.get("status") == "skipped")

        logger.info(f"\nBatch complete in {batch_elapsed:.1f}s:")
        logger.info(f"  Succeeded: {succeeded}")
        logger.info(f"  Failed:    {failed}")
        logger.info(f"  Skipped:   {skipped}")

        # Write pipeline summary
        summary_path = self.output_dir / "pipeline_summary.json"
        self.output_formatter.write_pipeline_summary(summary_path, results)

        self._results = results
        return results

    def process_batch_files(self, audio_paths: list[Path],
                             run_diarization: bool = True,
                             run_emotion: bool = True,
                             skip_errors: bool = True) -> list[dict]:
        """Process multiple local files through the pipeline."""
        results = []
        total = len(audio_paths)

        logger.info(f"Starting batch processing: {total} files")
        batch_start = time.time()

        for i, path in enumerate(audio_paths, 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"[{i}/{total}] Processing: {path.name}")
            logger.info(f"{'='*60}")

            try:
                result = self.process_file(path, run_diarization, run_emotion)
                results.append(result)
            except Exception as e:
                logger.error(f"[{i}/{total}] Fatal error on {path.name}: {e}")
                results.append({
                    "file": str(path),
                    "status": "failed",
                    "error": str(e),
                })
                if not skip_errors:
                    raise

        batch_elapsed = time.time() - batch_start
        succeeded = sum(1 for r in results if r.get("status") == "success")
        failed = sum(1 for r in results if r.get("status") == "failed")

        logger.info(f"\nBatch complete in {batch_elapsed:.1f}s: "
                     f"{succeeded} succeeded, {failed} failed")

        summary_path = self.output_dir / "pipeline_summary.json"
        self.output_formatter.write_pipeline_summary(summary_path, results)

        self._results = results
        return results
