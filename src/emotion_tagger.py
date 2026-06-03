"""
Emotion & Style Tagger
======================
Classifies speech segments by emotion and speaking style using
HuggingFace wav2vec2-based models. Produces per-segment emotion
annotations for downstream expressive TTS training data.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class EmotionTaggingError(Exception):
    """Raised when emotion classification fails."""
    pass


class EmotionResult:
    """Emotion classification result for a speech segment."""

    def __init__(self, speaker: str, start: float, end: float,
                 emotion: str, confidence: float,
                 all_scores: Optional[dict] = None):
        self.speaker = speaker
        self.start = start
        self.end = end
        self.emotion = emotion
        self.confidence = confidence
        self.all_scores = all_scores or {}

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return {
            "speaker": self.speaker,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "emotion": self.emotion,
            "confidence": round(self.confidence, 4),
            "all_scores": {k: round(v, 4) for k, v in self.all_scores.items()},
        }

    def __repr__(self):
        return (
            f"EmotionResult({self.speaker}, {self.start:.2f}-{self.end:.2f}, "
            f"{self.emotion}={self.confidence:.2f})"
        )


class EmotionTagger:
    """Classifies speech segments by emotion using wav2vec2.
    
    Uses HuggingFace models fine-tuned for speech emotion recognition.
    Processes diarized segments to produce emotion annotations.
    """

    EMOTION_LABELS = [
        "angry", "calm", "disgust", "fearful",
        "happy", "neutral", "sad", "surprised",
    ]

    def __init__(self, model_name: str = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
                 device: str = "cpu",
                 min_segment_duration: float = 1.0,
                 segment_padding: float = 0.1,
                 batch_size: int = 8):
        self.model_name = model_name
        self.device = device
        self.min_segment_duration = min_segment_duration
        self.segment_padding = segment_padding
        self.batch_size = batch_size
        self._model = None
        self._processor = None

    def _load_model(self):
        """Lazy-load the emotion classification model."""
        if self._model is not None:
            return

        try:
            from transformers import (
                Wav2Vec2ForSequenceClassification,
                Wav2Vec2FeatureExtractor,
            )
            import torch
        except ImportError:
            raise ImportError(
                "transformers and torch are required for emotion tagging. "
                "Install with: pip install transformers torch torchaudio"
            )

        logger.info(f"Loading emotion model: {self.model_name}")

        try:
            self._processor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_name)
            self._model = Wav2Vec2ForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            logger.info(f"Emotion model loaded on {self.device}")
        except Exception as e:
            raise EmotionTaggingError(
                f"Failed to load emotion model '{self.model_name}': {e}"
            ) from e

    def _load_audio_segment(self, audio_path: Path,
                             start: float, end: float,
                             sample_rate: int = 16000) -> np.ndarray:
        """Load a specific time range from an audio file.
        
        Args:
            audio_path: Path to WAV file.
            start: Start time in seconds.
            end: End time in seconds.
            sample_rate: Expected sample rate.
            
        Returns:
            Numpy array of audio samples.
        """
        try:
            import soundfile as sf
        except ImportError:
            raise ImportError("soundfile is required. Install with: pip install soundfile")

        info = sf.info(str(audio_path))
        file_sr = info.samplerate

        # Apply padding
        padded_start = max(0, start - self.segment_padding)
        padded_end = min(info.duration, end + self.segment_padding)

        # Convert time to sample indices
        start_sample = int(padded_start * file_sr)
        end_sample = int(padded_end * file_sr)
        num_samples = end_sample - start_sample

        # Read the segment
        audio, sr = sf.read(
            str(audio_path),
            start=start_sample,
            frames=num_samples,
            dtype="float32",
        )

        # Resample if needed
        if sr != sample_rate:
            try:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
            except ImportError:
                logger.warning(
                    f"librosa not available for resampling. "
                    f"File SR={sr}, expected={sample_rate}."
                )

        return audio

    def classify_segment(self, audio_path: Path,
                          start: float, end: float,
                          speaker: str = "unknown") -> Optional[EmotionResult]:
        """Classify emotion for a single speech segment.
        
        Args:
            audio_path: Path to audio file.
            start: Segment start time in seconds.
            end: Segment end time in seconds.
            speaker: Speaker identifier.
            
        Returns:
            EmotionResult or None if segment is too short.
        """
        duration = end - start
        if duration < self.min_segment_duration:
            logger.debug(
                f"Segment too short for emotion ({duration:.2f}s < "
                f"{self.min_segment_duration}s), skipping"
            )
            return None

        self._load_model()

        try:
            import torch

            # Load audio segment
            audio = self._load_audio_segment(audio_path, start, end)

            # Process through model
            inputs = self._processor(
                audio,
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = outputs.logits
                probs = torch.nn.functional.softmax(logits, dim=-1)
                probs = probs.cpu().numpy()[0]

            # Map to labels
            all_scores = {}
            for i, label in enumerate(self.EMOTION_LABELS):
                if i < len(probs):
                    all_scores[label] = float(probs[i])

            # Get top prediction
            top_idx = int(np.argmax(probs))
            emotion = self.EMOTION_LABELS[top_idx] if top_idx < len(self.EMOTION_LABELS) else "unknown"
            confidence = float(probs[top_idx])

            return EmotionResult(
                speaker=speaker,
                start=start,
                end=end,
                emotion=emotion,
                confidence=confidence,
                all_scores=all_scores,
            )

        except Exception as e:
            logger.error(
                f"Emotion classification failed for segment "
                f"[{start:.2f}-{end:.2f}]: {e}"
            )
            return None

    def tag_segments(self, audio_path: Path,
                     segments: list,
                     skip_errors: bool = True) -> list[EmotionResult]:
        """Classify emotions for multiple diarization segments.
        
        Args:
            audio_path: Path to audio file.
            segments: List of DiarizationSegment objects (must have
                      speaker, start, end attributes).
            skip_errors: If True, skip failed segments.
            
        Returns:
            List of EmotionResult objects.
        """
        audio_path = Path(audio_path)
        results = []

        eligible = [s for s in segments if s.duration >= self.min_segment_duration]
        logger.info(
            f"Tagging emotions: {len(eligible)}/{len(segments)} segments "
            f"eligible (>= {self.min_segment_duration}s)"
        )

        for i, seg in enumerate(eligible, 1):
            if i % 10 == 0 or i == 1:
                logger.info(f"  Processing segment {i}/{len(eligible)}...")

            try:
                result = self.classify_segment(
                    audio_path, seg.start, seg.end, seg.speaker
                )
                if result:
                    results.append(result)
            except Exception as e:
                logger.error(f"Failed on segment {i}: {e}")
                if not skip_errors:
                    raise

        # Log emotion distribution
        if results:
            emotion_counts = {}
            for r in results:
                emotion_counts[r.emotion] = emotion_counts.get(r.emotion, 0) + 1
            logger.info(f"Emotion distribution: {emotion_counts}")

        return results

    def get_emotion_summary(self, results: list[EmotionResult]) -> dict:
        """Compute summary statistics from emotion results.
        
        Returns:
            Dict with overall stats and per-speaker breakdowns.
        """
        if not results:
            return {"total_segments": 0, "emotions": {}, "speakers": {}}

        summary = {
            "total_segments": len(results),
            "total_duration": round(sum(r.duration for r in results), 2),
            "emotions": {},
            "speakers": {},
        }

        # Overall emotion distribution
        for r in results:
            if r.emotion not in summary["emotions"]:
                summary["emotions"][r.emotion] = {
                    "count": 0, "total_duration": 0.0,
                    "avg_confidence": 0.0, "confidences": [],
                }
            e = summary["emotions"][r.emotion]
            e["count"] += 1
            e["total_duration"] += r.duration
            e["confidences"].append(r.confidence)

        # Compute averages
        for emotion, data in summary["emotions"].items():
            data["avg_confidence"] = round(
                sum(data["confidences"]) / len(data["confidences"]), 4
            )
            data["total_duration"] = round(data["total_duration"], 2)
            data["percentage"] = round(
                (data["count"] / len(results)) * 100, 1
            )
            del data["confidences"]  # Clean up

        # Per-speaker breakdown
        for r in results:
            if r.speaker not in summary["speakers"]:
                summary["speakers"][r.speaker] = {
                    "dominant_emotion": {},
                    "num_segments": 0,
                }
            sp = summary["speakers"][r.speaker]
            sp["num_segments"] += 1
            sp["dominant_emotion"][r.emotion] = (
                sp["dominant_emotion"].get(r.emotion, 0) + 1
            )

        # Find dominant emotion per speaker
        for speaker, data in summary["speakers"].items():
            emotions = data["dominant_emotion"]
            dominant = max(emotions, key=emotions.get)
            data["dominant_emotion"] = dominant

        return summary
