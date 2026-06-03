"""
Tests for Emotion Tagger
=========================
Tests emotion result data structures and summary computation.
"""

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.emotion_tagger import EmotionResult, EmotionTagger


@pytest.fixture
def sample_results():
    return [
        EmotionResult("SPEAKER_00", 0.0, 3.0, "neutral", 0.85,
                       {"neutral": 0.85, "happy": 0.10, "sad": 0.05}),
        EmotionResult("SPEAKER_01", 3.5, 7.0, "happy", 0.72,
                       {"happy": 0.72, "neutral": 0.20, "surprised": 0.08}),
        EmotionResult("SPEAKER_00", 7.5, 10.0, "neutral", 0.91,
                       {"neutral": 0.91, "calm": 0.07, "sad": 0.02}),
        EmotionResult("SPEAKER_01", 10.5, 14.0, "angry", 0.68,
                       {"angry": 0.68, "neutral": 0.22, "disgust": 0.10}),
    ]


class TestEmotionResult:
    """Test EmotionResult data class."""

    def test_duration(self):
        r = EmotionResult("SPK", 1.0, 4.5, "happy", 0.9)
        assert r.duration == 3.5

    def test_to_dict(self):
        r = EmotionResult("SPK_00", 0.0, 3.0, "neutral", 0.85,
                           {"neutral": 0.85, "happy": 0.15})
        d = r.to_dict()

        assert d["speaker"] == "SPK_00"
        assert d["emotion"] == "neutral"
        assert d["confidence"] == 0.85
        assert d["duration"] == 3.0
        assert "all_scores" in d

    def test_repr(self):
        r = EmotionResult("SPK", 1.0, 2.0, "happy", 0.9)
        s = repr(r)
        assert "SPK" in s
        assert "happy" in s
        assert "0.90" in s

    def test_default_empty_scores(self):
        r = EmotionResult("SPK", 0.0, 1.0, "neutral", 0.5)
        assert r.all_scores == {}


class TestEmotionSummary:
    """Test emotion summary computation."""

    def test_summary_total_segments(self, sample_results):
        tagger = EmotionTagger.__new__(EmotionTagger)
        summary = tagger.get_emotion_summary(sample_results)

        assert summary["total_segments"] == 4

    def test_summary_emotion_distribution(self, sample_results):
        tagger = EmotionTagger.__new__(EmotionTagger)
        summary = tagger.get_emotion_summary(sample_results)

        emotions = summary["emotions"]
        assert emotions["neutral"]["count"] == 2
        assert emotions["happy"]["count"] == 1
        assert emotions["angry"]["count"] == 1

    def test_summary_per_speaker(self, sample_results):
        tagger = EmotionTagger.__new__(EmotionTagger)
        summary = tagger.get_emotion_summary(sample_results)

        speakers = summary["speakers"]
        assert speakers["SPEAKER_00"]["dominant_emotion"] == "neutral"
        assert speakers["SPEAKER_00"]["num_segments"] == 2

    def test_summary_empty_results(self):
        tagger = EmotionTagger.__new__(EmotionTagger)
        summary = tagger.get_emotion_summary([])

        assert summary["total_segments"] == 0
        assert summary["emotions"] == {}

    def test_summary_percentages(self, sample_results):
        tagger = EmotionTagger.__new__(EmotionTagger)
        summary = tagger.get_emotion_summary(sample_results)

        total_pct = sum(e["percentage"] for e in summary["emotions"].values())
        assert abs(total_pct - 100.0) < 1.0

    def test_summary_total_duration(self, sample_results):
        tagger = EmotionTagger.__new__(EmotionTagger)
        summary = tagger.get_emotion_summary(sample_results)

        expected = sum(r.duration for r in sample_results)
        assert abs(summary["total_duration"] - expected) < 0.01
