"""
Tests for Pipeline Orchestrator
================================
Tests checkpoint management, pipeline configuration,
and batch processing flow.
"""

import json
import shutil
import tempfile
import pytest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import CheckpointManager


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield Path(d)
    shutil.rmtree(d)


class TestCheckpointManager:
    """Test checkpoint-based idempotency."""

    def test_init_creates_dir(self, temp_dir):
        cp_dir = temp_dir / "checkpoints"
        mgr = CheckpointManager(cp_dir)
        assert cp_dir.exists()

    def test_mark_processed(self, temp_dir):
        mgr = CheckpointManager(temp_dir)
        mgr.mark_processed("file_001", {"segments": 5})

        assert mgr.is_processed("file_001")
        assert not mgr.is_processed("file_002")

    def test_mark_failed(self, temp_dir):
        mgr = CheckpointManager(temp_dir)
        mgr.mark_failed("file_001", "download error")

        assert not mgr.is_processed("file_001")

    def test_failed_then_processed(self, temp_dir):
        mgr = CheckpointManager(temp_dir)
        mgr.mark_failed("file_001", "first attempt failed")
        mgr.mark_processed("file_001")

        assert mgr.is_processed("file_001")

    def test_persistence(self, temp_dir):
        mgr1 = CheckpointManager(temp_dir)
        mgr1.mark_processed("file_001")

        # Create new manager (simulates restart)
        mgr2 = CheckpointManager(temp_dir)
        assert mgr2.is_processed("file_001")

    def test_reset(self, temp_dir):
        mgr = CheckpointManager(temp_dir)
        mgr.mark_processed("file_001")
        mgr.mark_processed("file_002")

        mgr.reset()

        assert not mgr.is_processed("file_001")
        assert not mgr.is_processed("file_002")

    def test_get_stats(self, temp_dir):
        mgr = CheckpointManager(temp_dir)
        mgr.mark_processed("file_001")
        mgr.mark_processed("file_002")
        mgr.mark_failed("file_003", "error")

        stats = mgr.get_stats()
        assert stats["total_processed"] == 2
        assert stats["total_failed"] == 1

    def test_corrupted_checkpoint_recovery(self, temp_dir):
        # Write corrupted data
        cp_file = temp_dir / "checkpoint.json"
        cp_file.write_text("not valid json {{{")

        mgr = CheckpointManager(temp_dir)
        assert mgr.get_stats()["total_processed"] == 0

    def test_many_checkpoints(self, temp_dir):
        mgr = CheckpointManager(temp_dir)
        for i in range(100):
            mgr.mark_processed(f"file_{i:04d}")

        assert mgr.get_stats()["total_processed"] == 100
        assert mgr.is_processed("file_0050")
        assert not mgr.is_processed("file_0200")
