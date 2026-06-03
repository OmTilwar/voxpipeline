"""
Tests for Output Formatter
============================
Tests RTTM, JSON, and CSV output generation.
"""

import csv
import json
import shutil
import tempfile
import pytest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.diarization import DiarizationSegment
from src.emotion_tagger import EmotionResult
from src.output_formatter import OutputFormatter


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield Path(d)
    shutil.rmtree(d)


@pytest.fixture
def formatter(temp_dir):
    return OutputFormatter(
        rttm_dir=temp_dir / "rttm",
        json_dir=temp_dir / "json",
        csv_dir=temp_dir / "csv",
    )


@pytest.fixture
def segments():
    return [
        DiarizationSegment("SPEAKER_00", 0.0, 3.0),
        DiarizationSegment("SPEAKER_01", 3.5, 7.0),
        DiarizationSegment("SPEAKER_00", 7.5, 10.0),
    ]


@pytest.fixture
def emotion_results():
    return [
        EmotionResult("SPEAKER_00", 0.0, 3.0, "neutral", 0.85,
                       {"neutral": 0.85, "happy": 0.10, "sad": 0.05}),
        EmotionResult("SPEAKER_01", 3.5, 7.0, "happy", 0.72,
                       {"happy": 0.72, "neutral": 0.20, "surprised": 0.08}),
        EmotionResult("SPEAKER_00", 7.5, 10.0, "calm", 0.91,
                       {"calm": 0.91, "neutral": 0.07, "sad": 0.02}),
    ]


class TestRTTMOutput:
    """Test RTTM file output."""

    def test_write_rttm(self, formatter, segments):
        path = formatter.write_rttm(segments, "test_file")
        assert path.exists()
        
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 3
        assert all(line.startswith("SPEAKER") for line in lines)

    def test_rttm_format(self, formatter, segments):
        path = formatter.write_rttm(segments, "test_file")
        
        lines = path.read_text().strip().split("\n")
        parts = lines[0].split()
        
        assert parts[0] == "SPEAKER"
        assert parts[1] == "test_file"
        assert parts[2] == "1"
        assert float(parts[3]) == 0.0    # start
        assert float(parts[4]) == 3.0    # duration
        assert parts[7] == "SPEAKER_00"

    def test_rttm_empty_segments(self, formatter):
        path = formatter.write_rttm([], "empty")
        assert path.exists()
        assert path.read_text().strip() == ""


class TestJSONOutput:
    """Test JSON annotation output."""

    def test_write_json_with_emotions(self, formatter, segments, emotion_results):
        path = formatter.write_json_annotations(
            "test_file", segments, emotion_results
        )
        assert path.exists()

        with open(path) as f:
            data = json.load(f)

        assert data["file_id"] == "test_file"
        assert data["metadata"]["total_segments"] == 3
        assert data["metadata"]["num_speakers"] == 2
        assert len(data["segments"]) == 3

    def test_json_segment_has_emotion(self, formatter, segments, emotion_results):
        path = formatter.write_json_annotations(
            "test", segments, emotion_results
        )

        with open(path) as f:
            data = json.load(f)

        first = data["segments"][0]
        assert first["emotion"] == "neutral"
        assert first["emotion_confidence"] == 0.85
        assert "emotion_scores" in first

    def test_json_without_emotions(self, formatter, segments):
        path = formatter.write_json_annotations("test", segments)

        with open(path) as f:
            data = json.load(f)

        first = data["segments"][0]
        assert first["emotion"] is None

    def test_json_has_metadata(self, formatter, segments):
        path = formatter.write_json_annotations(
            "test", segments,
            audio_info={"duration": 10.0, "sample_rate": 16000},
        )

        with open(path) as f:
            data = json.load(f)

        assert "generated_at" in data["metadata"]
        assert data["metadata"]["audio_info"]["duration"] == 10.0

    def test_json_emotion_summary(self, formatter, segments, emotion_results):
        path = formatter.write_json_annotations(
            "test", segments, emotion_results
        )

        with open(path) as f:
            data = json.load(f)

        assert "emotion_summary" in data
        assert data["emotion_summary"]["total_tagged"] == 3


class TestCSVOutput:
    """Test CSV output."""

    def test_write_csv(self, formatter, segments):
        path = formatter.write_csv("test", segments)
        assert path.exists()

        with open(path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 3
        assert rows[0]["file_id"] == "test"
        assert rows[0]["speaker"] == "SPEAKER_00"
        assert float(rows[0]["start"]) == 0.0

    def test_csv_with_emotions(self, formatter, segments, emotion_results):
        path = formatter.write_csv("test", segments, emotion_results)

        with open(path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert rows[0]["emotion"] == "neutral"
        assert float(rows[0]["emotion_confidence"]) == 0.85

    def test_csv_without_emotions(self, formatter, segments):
        path = formatter.write_csv("test", segments)

        with open(path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert rows[0]["emotion"] == ""

    def test_csv_headers(self, formatter, segments):
        path = formatter.write_csv("test", segments)

        with open(path) as f:
            reader = csv.reader(f)
            headers = next(reader)

        expected = ["file_id", "speaker", "start", "end", "duration",
                     "emotion", "emotion_confidence"]
        assert headers == expected


class TestWriteAll:
    """Test combined output generation."""

    def test_write_all_returns_paths(self, formatter, segments, emotion_results):
        outputs = formatter.write_all("test", segments, emotion_results)

        assert "rttm" in outputs
        assert "json" in outputs
        assert "csv" in outputs
        assert all(Path(p).exists() for p in outputs.values())

    def test_write_pipeline_summary(self, formatter, temp_dir):
        summary_path = temp_dir / "summary.json"
        processed = [
            {"file_id": "a", "status": "success"},
            {"file_id": "b", "status": "failed"},
            {"file_id": "c", "status": "skipped"},
        ]

        path = formatter.write_pipeline_summary(summary_path, processed)
        assert path.exists()

        with open(path) as f:
            data = json.load(f)

        assert data["total_files"] == 3
        assert data["succeeded"] == 1
        assert data["failed"] == 1
        assert data["skipped"] == 1
