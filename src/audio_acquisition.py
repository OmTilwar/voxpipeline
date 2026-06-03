"""
Audio Acquisition Module
========================
Downloads audio/video content from URLs using yt-dlp with robust
failsafe logic: retries, rate-limit handling, and format validation.
"""

import logging
import subprocess
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class AcquisitionError(Exception):
    """Raised when audio acquisition fails after all retries."""
    pass


class AudioAcquirer:
    """Downloads and extracts audio from URLs using yt-dlp.
    
    Handles:
    - YouTube, Vimeo, and 100+ sites supported by yt-dlp
    - Rate limiting with exponential backoff
    - Failed download retries
    - Format validation post-download
    - Direct audio file ingestion (local files)
    """

    def __init__(self, output_dir: Path, max_retries: int = 3,
                 retry_delay: float = 2.0, rate_limit_delay: float = 5.0):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.rate_limit_delay = rate_limit_delay

    def download(self, url: str, output_name: Optional[str] = None) -> Path:
        """Download audio from a URL.
        
        Args:
            url: URL to download audio from.
            output_name: Optional custom filename (without extension).
                         If None, uses the video ID.
        
        Returns:
            Path to the downloaded audio file.
        
        Raises:
            AcquisitionError: If download fails after all retries.
        """
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._attempt_download(url, output_name, attempt)
            except Exception as e:
                error_msg = str(e).lower()
                
                if "429" in error_msg or "rate" in error_msg:
                    wait = self.rate_limit_delay * attempt
                    logger.warning(
                        f"Rate limited on attempt {attempt}/{self.max_retries}. "
                        f"Waiting {wait:.1f}s before retry..."
                    )
                    time.sleep(wait)
                elif attempt < self.max_retries:
                    wait = self.retry_delay * attempt
                    logger.warning(
                        f"Download failed (attempt {attempt}/{self.max_retries}): {e}. "
                        f"Retrying in {wait:.1f}s..."
                    )
                    time.sleep(wait)
                else:
                    raise AcquisitionError(
                        f"Failed to download '{url}' after {self.max_retries} attempts: {e}"
                    ) from e

    def _attempt_download(self, url: str, output_name: Optional[str],
                          attempt: int) -> Path:
        """Single download attempt using yt-dlp subprocess."""
        if output_name:
            outtmpl = str(self.output_dir / f"{output_name}.%(ext)s")
        else:
            outtmpl = str(self.output_dir / "%(id)s.%(ext)s")

        cmd = [
            "yt-dlp",
            "--extract-audio",
            "--audio-format", "mp3",
            "--audio-quality", "192K",
            "--output", outtmpl,
            "--no-playlist",
            "--socket-timeout", "30",
            "--retries", "2",
            "--quiet",
            "--no-warnings",
            url,
        ]

        logger.info(f"[Attempt {attempt}] Downloading: {url}")
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout per download
        )

        if result.returncode != 0:
            error = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(f"yt-dlp failed (code {result.returncode}): {error}")

        # Find the downloaded file
        downloaded = self._find_downloaded_file(output_name, url)
        logger.info(f"Downloaded: {downloaded.name} ({downloaded.stat().st_size / 1024:.1f} KB)")
        return downloaded

    def _find_downloaded_file(self, output_name: Optional[str],
                               url: str) -> Path:
        """Locate the downloaded file in the output directory."""
        # Try to find by output_name first
        if output_name:
            for ext in [".mp3", ".m4a", ".wav", ".webm", ".opus", ".ogg"]:
                candidate = self.output_dir / f"{output_name}{ext}"
                if candidate.exists():
                    return candidate

        # Fall back to most recently modified file
        files = sorted(
            self.output_dir.glob("*"),
            key=lambda f: f.stat().st_mtime if f.is_file() else 0,
            reverse=True,
        )
        for f in files:
            if f.is_file() and f.suffix in {".mp3", ".m4a", ".wav", ".webm", ".opus", ".ogg"}:
                return f

        raise FileNotFoundError(
            f"Could not locate downloaded file for URL: {url}"
        )

    def ingest_local(self, file_path: str | Path) -> Path:
        """Ingest a local audio/video file by copying to raw directory.
        
        Args:
            file_path: Path to local audio/video file.
            
        Returns:
            Path to the file in the raw directory.
            
        Raises:
            FileNotFoundError: If the source file doesn't exist.
            ValueError: If the file format is not supported.
        """
        source = Path(file_path)
        if not source.exists():
            raise FileNotFoundError(f"Source file not found: {source}")

        supported = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus",
                      ".webm", ".mp4", ".mkv", ".avi", ".mov"}
        if source.suffix.lower() not in supported:
            raise ValueError(
                f"Unsupported format '{source.suffix}'. "
                f"Supported: {', '.join(sorted(supported))}"
            )

        import shutil
        dest = self.output_dir / source.name
        if not dest.exists():
            shutil.copy2(source, dest)
            logger.info(f"Ingested local file: {dest.name}")
        else:
            logger.info(f"File already exists, skipping: {dest.name}")

        return dest

    def download_batch(self, urls: list[str],
                       skip_errors: bool = True) -> dict:
        """Download multiple URLs with error tracking.
        
        Args:
            urls: List of URLs to download.
            skip_errors: If True, continue on failures. If False, raise on first error.
            
        Returns:
            Dict with 'succeeded' (list of Paths) and 'failed' (list of dicts).
        """
        results = {"succeeded": [], "failed": []}

        for i, url in enumerate(urls, 1):
            logger.info(f"[{i}/{len(urls)}] Processing: {url}")
            try:
                path = self.download(url)
                results["succeeded"].append(path)
            except (AcquisitionError, Exception) as e:
                logger.error(f"Failed to download {url}: {e}")
                results["failed"].append({"url": url, "error": str(e)})
                if not skip_errors:
                    raise

        logger.info(
            f"Batch complete: {len(results['succeeded'])} succeeded, "
            f"{len(results['failed'])} failed"
        )
        return results
