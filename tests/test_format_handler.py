"""
Tests for Audio Format Handler
===============================
Tests format conversion, duration validation, metadata extraction,
and batch processing.
"""

import shutil
import struct
import tempfile
import wave
import math
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.format_handler import FormatHandler, FormatError


def create_test_wav(path: Path, duration: float = 5.0,
                    sample_rate: int = 44100, channels: int = 1) -> Path:
    """Create a valid WAV file for testing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    n_samples = int(duration * sample_rate)
    with wave.open(str(path), "w") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        for i in range(n_samples):
            t = i / sample_rate
            sample = int(0.5 * math.sin(2 * math.pi * 440 * t) * 32767)
            for _ in range(channels):
                wav.writeframes(struct.pack("<h", sample))

    return path


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield Path(d)
    shutil.rmtree(d)


@pytest.fixture
def handler(temp_dir):
    return FormatHandler(
        output_dir=temp_dir / "processed",
        target_sample_rate=16000,
        target_channels=1,
        min_duration=2.0,
        max_duration=60.0,
    )


class TestFormatHandler:
    """Test suite for FormatHandler."""

    def test_init_creates_output_dir(self, temp_dir):
        output = temp_dir / "deep" / "nested" / "dir"
        FormatHandler(output_dir=output)
        assert output.exists()

    @patch("src.format_handler.subprocess.run")
    def test_get_audio_info(self, mock_run, handler, temp_dir):
        test_wav = temp_dir / "test.wav"
        test_wav.write_bytes(b"\x00" * 100)

        mock_run.return_value = MagicMock(
            returncode=0,
            stdout='{"streams": [{"codec_type": "audio", "sample_rate": "44100", '
                   '"channels": 2, "codec_name": "pcm_s16le"}], '
                   '"format": {"duration": "10.5", "bit_rate": "1411200", '
                   '"format_name": "wav"}}',
        )

        info = handler.get_audio_info(test_wav)
        assert info["duration"] == 10.5
        assert info["sample_rate"] == 44100
        assert info["channels"] == 2
        assert info["codec"] == "pcm_s16le"

    def test_get_audio_info_missing_file(self, handler):
        with pytest.raises(FileNotFoundError):
            handler.get_audio_info(Path("/nonexistent.wav"))

    @patch("src.format_handler.subprocess.run")
    def test_validate_duration_valid(self, mock_run, handler, temp_dir):
        test_wav = temp_dir / "test.wav"
        test_wav.write_bytes(b"\x00" * 100)

        mock_run.return_value = MagicMock(
            returncode=0,
            stdout='{"streams": [{"codec_type": "audio", "sample_rate": "16000", '
                   '"channels": 1}], "format": {"duration": "10.0", "bit_rate": "256000", '
                   '"format_name": "wav"}}',
        )

        is_valid, reason = handler.validate_duration(test_wav)
        assert is_valid
        assert "Valid" in reason

    @patch("src.format_handler.subprocess.run")
    def test_validate_duration_too_short(self, mock_run, handler, temp_dir):
        test_wav = temp_dir / "short.wav"
        test_wav.write_bytes(b"\x00" * 10)

        mock_run.return_value = MagicMock(
            returncode=0,
            stdout='{"streams": [{"codec_type": "audio", "sample_rate": "16000", '
                   '"channels": 1}], "format": {"duration": "1.0", "bit_rate": "256000", '
                   '"format_name": "wav"}}',
        )

        is_valid, reason = handler.validate_duration(test_wav)
        assert not is_valid
        assert "Too short" in reason

    @patch("src.format_handler.subprocess.run")
    def test_validate_duration_too_long(self, mock_run, handler, temp_dir):
        test_wav = temp_dir / "long.wav"
        test_wav.write_bytes(b"\x00" * 10)

        mock_run.return_value = MagicMock(
            returncode=0,
            stdout='{"streams": [{"codec_type": "audio", "sample_rate": "16000", '
                   '"channels": 1}], "format": {"duration": "7200.0", "bit_rate": "256000", '
                   '"format_name": "wav"}}',
        )

        is_valid, reason = handler.validate_duration(test_wav)
        assert not is_valid
        assert "Too long" in reason

    def test_convert_missing_file(self, handler):
        with pytest.raises(FileNotFoundError):
            handler.convert(Path("/nonexistent.wav"))

    @patch("src.format_handler.subprocess.run")
    def test_convert_skip_existing(self, mock_run, handler, temp_dir):
        # Create "already converted" file
        existing = temp_dir / "processed" / "already.wav"
        existing.parent.mkdir(parents=True, exist_ok=True)
        existing.write_bytes(b"\x00" * 100)

        input_file = temp_dir / "already.mp3"
        input_file.write_bytes(b"\x00" * 100)

        # Mock ffprobe for duration validation
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout='{"streams": [{"codec_type": "audio", "sample_rate": "44100", '
                   '"channels": 2}], "format": {"duration": "10.0", "bit_rate": "192000", '
                   '"format_name": "mp3"}}',
        )

        result = handler.convert(input_file, output_name="already")
        assert result == existing


class TestFormatHandlerBatch:
    """Test batch conversion functionality."""

    def test_batch_convert_skip_errors(self, temp_dir):
        handler = FormatHandler(output_dir=temp_dir / "out")

        with patch.object(handler, "convert") as mock_convert:
            mock_convert.side_effect = [
                temp_dir / "file1.wav",
                FormatError("bad format"),
                temp_dir / "file3.wav",
            ]

            results = handler.convert_batch(
                [Path("a.mp3"), Path("b.mp3"), Path("c.mp3")],
                skip_errors=True,
            )

            assert len(results["succeeded"]) == 2
            assert len(results["failed"]) == 1
