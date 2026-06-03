"""
Speaker Diarization Module
==========================
Determines "who spoke when" in multi-speaker audio using pyannote.
Produces RTTM files and structured per-segment speaker annotations.
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class DiarizationError(Exception):
    """Raised when speaker diarization fails."""
    pass


class DiarizationSegment:
    """A single diarization segment: who spoke when."""

    def __init__(self, speaker: str, start: float, end: float):
        self.speaker = speaker
        self.start = start
        self.end = end

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return {
            "speaker": self.speaker,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
        }

    def to_rttm(self, file_id: str) -> str:
        """Convert to RTTM format line.
        
        RTTM format:
        SPEAKER <file_id> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>
        """
        return (
            f"SPEAKER {file_id} 1 {self.start:.3f} {self.duration:.3f} "
            f"<NA> <NA> {self.speaker} <NA> <NA>"
        )

    def __repr__(self):
        return f"DiarizationSegment({self.speaker}, {self.start:.2f}-{self.end:.2f})"


class SpeakerDiarizer:
    """Runs speaker diarization on audio files using pyannote.
    
    Uses pyannote/speaker-diarization-3.1 from HuggingFace.
    Outputs structured segments and RTTM files.
    """

    def __init__(self, model_name: str = "pyannote/speaker-diarization-3.1",
                 hf_token: Optional[str] = None,
                 min_speakers: Optional[int] = None,
                 max_speakers: Optional[int] = None,
                 min_segment_duration: float = 0.5,
                 device: str = "cpu"):
        self.model_name = model_name
        self.hf_token = hf_token
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        self.min_segment_duration = min_segment_duration
        self.device = device
        self._pipeline = None

    def _load_pipeline(self):
        """Lazy-load the diarization pipeline."""
        if self._pipeline is not None:
            return

        try:
            from pyannote.audio import Pipeline
        except ImportError:
            raise ImportError(
                "pyannote.audio is required for diarization. "
                "Install with: pip install pyannote.audio"
            )

        logger.info(f"Loading diarization model: {self.model_name}")

        try:
            self._pipeline = Pipeline.from_pretrained(
                self.model_name,
                use_auth_token=self.hf_token,
            )
            self._pipeline.to(self.device)
            logger.info(f"Diarization model loaded on {self.device}")
        except Exception as e:
            raise DiarizationError(
                f"Failed to load diarization model '{self.model_name}': {e}. "
                f"Ensure you have accepted the model license on HuggingFace "
                f"and set the HF_TOKEN environment variable."
            ) from e

    def diarize(self, audio_path: Path) -> list[DiarizationSegment]:
        """Run speaker diarization on an audio file.
        
        Args:
            audio_path: Path to WAV file (16kHz mono recommended).
            
        Returns:
            List of DiarizationSegment objects sorted by start time.
            
        Raises:
            DiarizationError: If diarization fails.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        self._load_pipeline()

        logger.info(f"Running diarization on: {audio_path.name}")

        try:
            # Build kwargs for speaker count hints
            kwargs = {}
            if self.min_speakers is not None:
                kwargs["min_speakers"] = self.min_speakers
            if self.max_speakers is not None:
                kwargs["max_speakers"] = self.max_speakers

            diarization = self._pipeline(str(audio_path), **kwargs)
        except Exception as e:
            raise DiarizationError(
                f"Diarization failed on {audio_path.name}: {e}"
            ) from e

        # Parse pyannote output into segments
        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            duration = turn.end - turn.start
            if duration >= self.min_segment_duration:
                segments.append(DiarizationSegment(
                    speaker=speaker,
                    start=turn.start,
                    end=turn.end,
                ))

        # Sort by start time
        segments.sort(key=lambda s: s.start)

        # Collect speaker stats
        speakers = set(s.speaker for s in segments)
        total_speech = sum(s.duration for s in segments)

        logger.info(
            f"Diarization complete: {len(segments)} segments, "
            f"{len(speakers)} speakers, {total_speech:.1f}s total speech"
        )

        return segments

    def write_rttm(self, segments: list[DiarizationSegment],
                   output_path: Path, file_id: Optional[str] = None) -> Path:
        """Write diarization segments to RTTM file.
        
        RTTM (Rich Transcription Time Marked) is the standard format
        for diarization output, used by NIST and speech research.
        
        Args:
            segments: List of diarization segments.
            output_path: Path for the output RTTM file.
            file_id: File identifier for RTTM records.
            
        Returns:
            Path to the written RTTM file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fid = file_id or output_path.stem

        with open(output_path, "w") as f:
            for segment in segments:
                f.write(segment.to_rttm(fid) + "\n")

        logger.info(f"Wrote RTTM: {output_path.name} ({len(segments)} segments)")
        return output_path

    @staticmethod
    def parse_rttm(rttm_path: Path) -> list[DiarizationSegment]:
        """Parse an existing RTTM file into DiarizationSegment objects.
        
        Args:
            rttm_path: Path to RTTM file.
            
        Returns:
            List of DiarizationSegment objects.
        """
        rttm_path = Path(rttm_path)
        segments = []

        with open(rttm_path) as f:
            for line in f:
                line = line.strip()
                if not line or not line.startswith("SPEAKER"):
                    continue

                parts = line.split()
                # SPEAKER <file_id> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>
                if len(parts) >= 8:
                    start = float(parts[3])
                    duration = float(parts[4])
                    speaker = parts[7]
                    segments.append(DiarizationSegment(
                        speaker=speaker,
                        start=start,
                        end=start + duration,
                    ))

        segments.sort(key=lambda s: s.start)
        return segments

    def get_speaker_stats(self, segments: list[DiarizationSegment]) -> dict:
        """Compute per-speaker statistics from diarization segments.
        
        Returns:
            Dict mapping speaker_id to stats (total_time, num_segments,
            avg_segment_duration, percentage).
        """
        stats = {}
        total_duration = sum(s.duration for s in segments)

        for seg in segments:
            if seg.speaker not in stats:
                stats[seg.speaker] = {
                    "total_time": 0.0,
                    "num_segments": 0,
                    "first_appearance": seg.start,
                    "last_appearance": seg.end,
                }
            stats[seg.speaker]["total_time"] += seg.duration
            stats[seg.speaker]["num_segments"] += 1
            stats[seg.speaker]["last_appearance"] = max(
                stats[seg.speaker]["last_appearance"], seg.end
            )

        # Add computed fields
        for speaker, s in stats.items():
            s["total_time"] = round(s["total_time"], 2)
            s["avg_segment_duration"] = round(
                s["total_time"] / s["num_segments"], 2
            ) if s["num_segments"] > 0 else 0
            s["percentage"] = round(
                (s["total_time"] / total_duration) * 100, 1
            ) if total_duration > 0 else 0

        return stats
