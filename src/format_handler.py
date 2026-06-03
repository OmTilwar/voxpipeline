"""
Audio Format Handler
====================
Converts audio files to a standardized format using FFmpeg and librosa.
Handles: codec conversion, sample rate resampling, channel mixing,
duration validation, and metadata extraction.
"""

import json
import logging
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class FormatError(Exception):
    """Raised when audio format conversion fails."""
    pass


class FormatHandler:
    """Converts audio files to a standardized format for ML model consumption.
    
    Standard target: 16kHz, mono, 16-bit PCM WAV
    
    Uses FFmpeg for reliable, format-agnostic conversion and ffprobe
    for metadata extraction.
    """

    def __init__(self, output_dir: Path, target_sample_rate: int = 16000,
                 target_channels: int = 1, target_format: str = "wav",
                 min_duration: float = 5.0, max_duration: float = 3600.0):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.target_sample_rate = target_sample_rate
        self.target_channels = target_channels
        self.target_format = target_format
        self.min_duration = min_duration
        self.max_duration = max_duration

    def get_audio_info(self, audio_path: Path) -> dict:
        """Extract audio metadata using ffprobe.
        
        Returns:
            Dict with keys: duration, sample_rate, channels, codec, 
            bit_rate, format_name, file_size_mb.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(audio_path),
        ]

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30
            )
            if result.returncode != 0:
                raise RuntimeError(f"ffprobe failed: {result.stderr}")

            probe = json.loads(result.stdout)
        except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            raise FormatError(f"Failed to probe {audio_path.name}: {e}") from e

        # Extract audio stream info
        audio_stream = None
        for stream in probe.get("streams", []):
            if stream.get("codec_type") == "audio":
                audio_stream = stream
                break

        fmt = probe.get("format", {})

        info = {
            "duration": float(fmt.get("duration", 0)),
            "sample_rate": int(audio_stream["sample_rate"]) if audio_stream else 0,
            "channels": int(audio_stream.get("channels", 0)) if audio_stream else 0,
            "codec": audio_stream.get("codec_name", "unknown") if audio_stream else "unknown",
            "bit_rate": int(fmt.get("bit_rate", 0)),
            "format_name": fmt.get("format_name", "unknown"),
            "file_size_mb": round(audio_path.stat().st_size / (1024 * 1024), 2),
        }

        return info

    def validate_duration(self, audio_path: Path) -> tuple[bool, str]:
        """Check if audio duration is within acceptable bounds.
        
        Returns:
            Tuple of (is_valid, reason).
        """
        try:
            info = self.get_audio_info(audio_path)
            duration = info["duration"]

            if duration < self.min_duration:
                return False, f"Too short ({duration:.1f}s < {self.min_duration}s)"
            if duration > self.max_duration:
                return False, f"Too long ({duration:.1f}s > {self.max_duration}s)"
            return True, f"Valid ({duration:.1f}s)"
        except Exception as e:
            return False, f"Could not determine duration: {e}"

    def convert(self, audio_path: Path,
                output_name: Optional[str] = None) -> Path:
        """Convert an audio file to the target format.
        
        Performs: codec conversion, sample rate resampling, channel mixing.
        
        Args:
            audio_path: Path to input audio file.
            output_name: Custom output filename (without extension).
            
        Returns:
            Path to the converted WAV file.
            
        Raises:
            FormatError: If conversion fails.
            ValueError: If duration is outside bounds.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Validate duration first
        is_valid, reason = self.validate_duration(audio_path)
        if not is_valid:
            raise ValueError(f"Duration validation failed for {audio_path.name}: {reason}")

        # Determine output path
        stem = output_name or audio_path.stem
        output_path = self.output_dir / f"{stem}.{self.target_format}"

        # Skip if already converted
        if output_path.exists():
            logger.info(f"Already converted, skipping: {output_path.name}")
            return output_path

        # Build FFmpeg command
        cmd = [
            "ffmpeg",
            "-i", str(audio_path),
            "-ar", str(self.target_sample_rate),    # Resample
            "-ac", str(self.target_channels),        # Channel mixing
            "-sample_fmt", "s16",                    # 16-bit PCM
            "-y",                                     # Overwrite output
            "-v", "warning",                          # Reduce verbosity
            str(output_path),
        ]

        logger.info(
            f"Converting: {audio_path.name} → {output_path.name} "
            f"({self.target_sample_rate}Hz, {'mono' if self.target_channels == 1 else 'stereo'})"
        )

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120
            )
            if result.returncode != 0:
                raise RuntimeError(f"FFmpeg error: {result.stderr.strip()}")
        except subprocess.TimeoutExpired:
            # Clean up partial output
            if output_path.exists():
                output_path.unlink()
            raise FormatError(f"FFmpeg timed out converting {audio_path.name}")

        # Validate output
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise FormatError(f"Conversion produced empty output: {output_path.name}")

        output_info = self.get_audio_info(output_path)
        logger.info(
            f"Converted: {output_path.name} — "
            f"{output_info['duration']:.1f}s, {output_info['sample_rate']}Hz, "
            f"{output_info['channels']}ch, {output_info['file_size_mb']:.1f}MB"
        )

        return output_path

    def convert_batch(self, audio_paths: list[Path],
                      skip_errors: bool = True) -> dict:
        """Convert multiple audio files with error tracking.
        
        Returns:
            Dict with 'succeeded' and 'failed' lists.
        """
        results = {"succeeded": [], "failed": []}

        for i, path in enumerate(audio_paths, 1):
            logger.info(f"[{i}/{len(audio_paths)}] Converting: {path.name}")
            try:
                output = self.convert(path)
                results["succeeded"].append(output)
            except (FormatError, ValueError, Exception) as e:
                logger.error(f"Failed to convert {path.name}: {e}")
                results["failed"].append({"file": str(path), "error": str(e)})
                if not skip_errors:
                    raise

        logger.info(
            f"Batch conversion: {len(results['succeeded'])} succeeded, "
            f"{len(results['failed'])} failed"
        )
        return results

    def extract_audio_from_video(self, video_path: Path,
                                  output_name: Optional[str] = None) -> Path:
        """Extract audio track from a video file using FFmpeg.
        
        Args:
            video_path: Path to video file (mp4, mkv, avi, etc.)
            output_name: Custom output filename.
            
        Returns:
            Path to extracted audio file.
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        stem = output_name or video_path.stem
        output_path = self.output_dir / f"{stem}.{self.target_format}"

        cmd = [
            "ffmpeg",
            "-i", str(video_path),
            "-vn",                                    # No video
            "-ar", str(self.target_sample_rate),
            "-ac", str(self.target_channels),
            "-sample_fmt", "s16",
            "-y",
            "-v", "warning",
            str(output_path),
        ]

        logger.info(f"Extracting audio from video: {video_path.name}")

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            raise FormatError(
                f"Audio extraction failed for {video_path.name}: {result.stderr.strip()}"
            )

        logger.info(f"Extracted: {output_path.name}")
        return output_path
