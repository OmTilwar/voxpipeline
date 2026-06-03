"""
Tests for Audio Acquisition Module
===================================
Tests download logic, retry behavior, batch processing,
and local file ingestion.
"""

import os
import shutil
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.audio_acquisition import AudioAcquirer, AcquisitionError


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield Path(d)
    shutil.rmtree(d)


@pytest.fixture
def acquirer(temp_dir):
    return AudioAcquirer(output_dir=temp_dir, max_retries=2, retry_delay=0.1)


class TestAudioAcquirer:
    """Test suite for AudioAcquirer."""

    def test_init_creates_output_dir(self, temp_dir):
        output = temp_dir / "subdir" / "audio"
        acq = AudioAcquirer(output_dir=output)
        assert output.exists()

    def test_ingest_local_valid_file(self, acquirer, temp_dir):
        # Create a fake audio file
        fake_audio = temp_dir / "input" / "test.wav"
        fake_audio.parent.mkdir(parents=True, exist_ok=True)
        fake_audio.write_bytes(b"RIFF" + b"\x00" * 100)

        result = acquirer.ingest_local(fake_audio)
        assert result.exists()
        assert result.name == "test.wav"

    def test_ingest_local_missing_file(self, acquirer):
        with pytest.raises(FileNotFoundError):
            acquirer.ingest_local("/nonexistent/file.wav")

    def test_ingest_local_unsupported_format(self, acquirer, temp_dir):
        bad_file = temp_dir / "input" / "test.txt"
        bad_file.parent.mkdir(parents=True, exist_ok=True)
        bad_file.write_text("not audio")

        with pytest.raises(ValueError, match="Unsupported format"):
            acquirer.ingest_local(bad_file)

    def test_ingest_local_skip_existing(self, acquirer, temp_dir):
        # Create source and destination
        fake_audio = temp_dir / "input" / "test.mp3"
        fake_audio.parent.mkdir(parents=True, exist_ok=True)
        fake_audio.write_bytes(b"\x00" * 50)

        # First ingest
        result1 = acquirer.ingest_local(fake_audio)
        # Second ingest — should skip
        result2 = acquirer.ingest_local(fake_audio)
        assert result1 == result2

    @patch("src.audio_acquisition.subprocess.run")
    def test_download_success(self, mock_run, acquirer, temp_dir):
        # Create a fake downloaded file
        fake_file = temp_dir / "test_id.mp3"
        fake_file.write_bytes(b"\x00" * 100)

        mock_run.return_value = MagicMock(returncode=0, stderr="", stdout="")

        result = acquirer.download("https://example.com/video", output_name="test_id")
        assert result.exists()

    @patch("src.audio_acquisition.subprocess.run")
    def test_download_failure_raises_acquisition_error(self, mock_run, acquirer):
        mock_run.return_value = MagicMock(
            returncode=1,
            stderr="ERROR: Video unavailable",
            stdout="",
        )

        with pytest.raises(AcquisitionError, match="Failed to download"):
            acquirer.download("https://example.com/bad_video")

    @patch("src.audio_acquisition.subprocess.run")
    def test_download_retries_on_failure(self, mock_run, acquirer):
        mock_run.return_value = MagicMock(
            returncode=1, stderr="network error", stdout=""
        )

        with pytest.raises(AcquisitionError):
            acquirer.download("https://example.com/video")

        assert mock_run.call_count == acquirer.max_retries

    def test_batch_download_skip_errors(self, acquirer):
        with patch.object(acquirer, "download") as mock_dl:
            mock_dl.side_effect = [
                Path("/fake/file1.mp3"),
                AcquisitionError("fail"),
                Path("/fake/file3.mp3"),
            ]

            results = acquirer.download_batch(
                ["url1", "url2", "url3"], skip_errors=True
            )

            assert len(results["succeeded"]) == 2
            assert len(results["failed"]) == 1

    def test_supported_formats(self, acquirer, temp_dir):
        supported = [".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus",
                      ".webm", ".mp4", ".mkv", ".avi", ".mov"]
        
        for ext in supported:
            f = temp_dir / "input" / f"test{ext}"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"\x00" * 10)
            result = acquirer.ingest_local(f)
            assert result.exists()
