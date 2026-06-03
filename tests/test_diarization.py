"""
Tests for Speaker Diarization Module
=====================================
Tests RTTM parsing/writing, segment data structures,
and speaker statistics computation.
"""

import shutil
import tempfile
import pytest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.diarization import DiarizationSegment, SpeakerDiarizer


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield Path(d)
    shutil.rmtree(d)


@pytest.fixture
def sample_segments():
    return [
        DiarizationSegment("SPEAKER_00", 0.0, 3.5),
        DiarizationSegment("SPEAKER_01", 4.0, 8.0),
        DiarizationSegment("SPEAKER_00", 8.5, 12.0),
        DiarizationSegment("SPEAKER_02", 12.5, 15.0),
        DiarizationSegment("SPEAKER_01", 15.5, 18.0),
    ]


class TestDiarizationSegment:
    """Test DiarizationSegment data class."""

    def test_duration(self):
        seg = DiarizationSegment("SPEAKER_00", 1.0, 4.5)
        assert seg.duration == 3.5

    def test_to_dict(self):
        seg = DiarizationSegment("SPEAKER_00", 1.234, 5.678)
        d = seg.to_dict()
        assert d["speaker"] == "SPEAKER_00"
        assert d["start"] == 1.234
        assert d["end"] == 5.678
        assert d["duration"] == 4.444

    def test_to_rttm(self):
        seg = DiarizationSegment("SPEAKER_00", 0.500, 3.200)
        rttm = seg.to_rttm("test_file")
        assert rttm.startswith("SPEAKER test_file 1")
        assert "0.500" in rttm
        assert "2.700" in rttm  # duration
        assert "SPEAKER_00" in rttm

    def test_repr(self):
        seg = DiarizationSegment("SPK", 1.0, 2.0)
        assert "SPK" in repr(seg)
        assert "1.00" in repr(seg)


class TestRTTMReadWrite:
    """Test RTTM file read/write operations."""

    def test_write_and_parse_rttm(self, temp_dir, sample_segments):
        rttm_path = temp_dir / "test.rttm"

        # Write
        diarizer = SpeakerDiarizer.__new__(SpeakerDiarizer)
        diarizer.write_rttm = SpeakerDiarizer.write_rttm.__get__(diarizer)
        
        # Write RTTM manually
        with open(rttm_path, "w") as f:
            for seg in sample_segments:
                f.write(seg.to_rttm("test") + "\n")

        assert rttm_path.exists()

        # Parse
        parsed = SpeakerDiarizer.parse_rttm(rttm_path)
        assert len(parsed) == len(sample_segments)

        # Verify first segment
        assert parsed[0].speaker == "SPEAKER_00"
        assert abs(parsed[0].start - 0.0) < 0.01
        assert abs(parsed[0].end - 3.5) < 0.01

    def test_parse_empty_rttm(self, temp_dir):
        rttm_path = temp_dir / "empty.rttm"
        rttm_path.write_text("")

        segments = SpeakerDiarizer.parse_rttm(rttm_path)
        assert segments == []

    def test_parse_rttm_with_comments(self, temp_dir):
        rttm_path = temp_dir / "commented.rttm"
        content = (
            "SPEAKER file1 1 0.000 3.500 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
            "\n"
            "SPEAKER file1 1 4.000 4.000 <NA> <NA> SPEAKER_01 <NA> <NA>\n"
        )
        rttm_path.write_text(content)

        segments = SpeakerDiarizer.parse_rttm(rttm_path)
        assert len(segments) == 2

    def test_rttm_roundtrip_preserves_data(self, temp_dir):
        original = [
            DiarizationSegment("A", 0.0, 1.5),
            DiarizationSegment("B", 2.0, 4.0),
            DiarizationSegment("A", 5.0, 7.5),
        ]

        rttm_path = temp_dir / "roundtrip.rttm"
        with open(rttm_path, "w") as f:
            for seg in original:
                f.write(seg.to_rttm("rt_test") + "\n")

        parsed = SpeakerDiarizer.parse_rttm(rttm_path)

        for orig, par in zip(original, parsed):
            assert orig.speaker == par.speaker
            assert abs(orig.start - par.start) < 0.001
            assert abs(orig.end - par.end) < 0.001


class TestSpeakerStats:
    """Test speaker statistics computation."""

    def test_speaker_stats_basic(self, sample_segments):
        diarizer = SpeakerDiarizer.__new__(SpeakerDiarizer)
        stats = diarizer.get_speaker_stats(sample_segments)

        assert len(stats) == 3
        assert "SPEAKER_00" in stats
        assert "SPEAKER_01" in stats
        assert "SPEAKER_02" in stats

    def test_speaker_stats_total_time(self, sample_segments):
        diarizer = SpeakerDiarizer.__new__(SpeakerDiarizer)
        stats = diarizer.get_speaker_stats(sample_segments)

        # SPEAKER_00: 3.5 + 3.5 = 7.0s
        assert stats["SPEAKER_00"]["total_time"] == 7.0
        assert stats["SPEAKER_00"]["num_segments"] == 2

    def test_speaker_stats_percentage(self, sample_segments):
        diarizer = SpeakerDiarizer.__new__(SpeakerDiarizer)
        stats = diarizer.get_speaker_stats(sample_segments)

        total_pct = sum(s["percentage"] for s in stats.values())
        assert abs(total_pct - 100.0) < 1.0  # Should sum to ~100%

    def test_speaker_stats_empty(self):
        diarizer = SpeakerDiarizer.__new__(SpeakerDiarizer)
        stats = diarizer.get_speaker_stats([])
        assert stats == {}

    def test_single_speaker_stats(self):
        segments = [
            DiarizationSegment("SPEAKER_00", 0.0, 5.0),
            DiarizationSegment("SPEAKER_00", 6.0, 10.0),
        ]
        diarizer = SpeakerDiarizer.__new__(SpeakerDiarizer)
        stats = diarizer.get_speaker_stats(segments)

        assert len(stats) == 1
        assert stats["SPEAKER_00"]["percentage"] == 100.0
        assert stats["SPEAKER_00"]["total_time"] == 9.0
