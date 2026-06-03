"""
Output Formatter
================
Produces structured outputs from pipeline results:
- RTTM files (speaker diarization standard)
- JSON annotations (timestamp → speaker → emotion)
- CSV files (tabular format for training data)
"""

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class OutputFormatter:
    """Formats pipeline results into structured files for downstream consumption.
    
    Supports three output formats:
    - RTTM: Rich Transcription Time Marked (diarization standard)
    - JSON: Full annotation with speaker + emotion per segment
    - CSV: Tabular format for direct use in model training
    """

    def __init__(self, rttm_dir: Path, json_dir: Path, csv_dir: Path):
        self.rttm_dir = Path(rttm_dir)
        self.json_dir = Path(json_dir)
        self.csv_dir = Path(csv_dir)

        for d in [self.rttm_dir, self.json_dir, self.csv_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def write_rttm(self, segments: list, file_id: str) -> Path:
        """Write diarization segments to RTTM file.
        
        RTTM format (per line):
        SPEAKER <file_id> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>
        
        Args:
            segments: List of DiarizationSegment objects.
            file_id: Audio file identifier.
            
        Returns:
            Path to written RTTM file.
        """
        output_path = self.rttm_dir / f"{file_id}.rttm"

        with open(output_path, "w") as f:
            for seg in segments:
                duration = seg.end - seg.start
                line = (
                    f"SPEAKER {file_id} 1 {seg.start:.3f} {duration:.3f} "
                    f"<NA> <NA> {seg.speaker} <NA> <NA>\n"
                )
                f.write(line)

        logger.info(f"Wrote RTTM: {output_path.name} ({len(segments)} segments)")
        return output_path

    def write_json_annotations(self, file_id: str,
                                diarization_segments: list,
                                emotion_results: Optional[list] = None,
                                audio_info: Optional[dict] = None,
                                speaker_stats: Optional[dict] = None) -> Path:
        """Write full annotation JSON with diarization + emotion data.
        
        JSON structure:
        {
            "file_id": "...",
            "metadata": { ... },
            "segments": [
                {
                    "speaker": "SPEAKER_00",
                    "start": 0.0,
                    "end": 3.5,
                    "duration": 3.5,
                    "emotion": "neutral",
                    "emotion_confidence": 0.85,
                    "emotion_scores": { ... }
                },
                ...
            ],
            "speaker_stats": { ... },
            "emotion_summary": { ... }
        }
        """
        output_path = self.json_dir / f"{file_id}.json"

        # Build emotion lookup by (start, end) for matching
        emotion_lookup = {}
        if emotion_results:
            for er in emotion_results:
                key = (round(er.start, 3), round(er.end, 3))
                emotion_lookup[key] = er

        # Build segments with merged data
        segments = []
        for seg in diarization_segments:
            entry = {
                "speaker": seg.speaker,
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "duration": round(seg.end - seg.start, 3),
            }

            # Match emotion data
            key = (round(seg.start, 3), round(seg.end, 3))
            if key in emotion_lookup:
                er = emotion_lookup[key]
                entry["emotion"] = er.emotion
                entry["emotion_confidence"] = round(er.confidence, 4)
                entry["emotion_scores"] = {
                    k: round(v, 4) for k, v in er.all_scores.items()
                }
            else:
                entry["emotion"] = None
                entry["emotion_confidence"] = None

            segments.append(entry)

        # Build annotation document
        annotation = {
            "file_id": file_id,
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "pipeline": "VoxPipeline",
                "total_segments": len(segments),
                "num_speakers": len(set(s["speaker"] for s in segments)),
                "total_speech_duration": round(
                    sum(s["duration"] for s in segments), 2
                ),
            },
            "segments": segments,
        }

        if audio_info:
            annotation["metadata"]["audio_info"] = audio_info
        if speaker_stats:
            annotation["speaker_stats"] = speaker_stats

        # Compute emotion summary
        if emotion_results:
            emotion_counts = {}
            for er in emotion_results:
                emotion_counts[er.emotion] = emotion_counts.get(er.emotion, 0) + 1
            annotation["emotion_summary"] = {
                "total_tagged": len(emotion_results),
                "distribution": emotion_counts,
            }

        with open(output_path, "w") as f:
            json.dump(annotation, f, indent=2, default=str)

        logger.info(f"Wrote JSON: {output_path.name} ({len(segments)} segments)")
        return output_path

    def write_csv(self, file_id: str,
                  diarization_segments: list,
                  emotion_results: Optional[list] = None) -> Path:
        """Write segments to CSV for direct use in training pipelines.
        
        CSV columns:
        file_id, speaker, start, end, duration, emotion, confidence
        
        Args:
            file_id: Audio file identifier.
            diarization_segments: List of DiarizationSegment objects.
            emotion_results: Optional list of EmotionResult objects.
            
        Returns:
            Path to written CSV file.
        """
        output_path = self.csv_dir / f"{file_id}.csv"

        # Build emotion lookup
        emotion_lookup = {}
        if emotion_results:
            for er in emotion_results:
                key = (round(er.start, 3), round(er.end, 3))
                emotion_lookup[key] = er

        fieldnames = [
            "file_id", "speaker", "start", "end", "duration",
            "emotion", "emotion_confidence",
        ]

        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for seg in diarization_segments:
                key = (round(seg.start, 3), round(seg.end, 3))
                er = emotion_lookup.get(key)

                writer.writerow({
                    "file_id": file_id,
                    "speaker": seg.speaker,
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "duration": round(seg.end - seg.start, 3),
                    "emotion": er.emotion if er else "",
                    "emotion_confidence": round(er.confidence, 4) if er else "",
                })

        logger.info(f"Wrote CSV: {output_path.name}")
        return output_path

    def write_all(self, file_id: str,
                  diarization_segments: list,
                  emotion_results: Optional[list] = None,
                  audio_info: Optional[dict] = None,
                  speaker_stats: Optional[dict] = None) -> dict:
        """Write all output formats (RTTM + JSON + CSV).
        
        Returns:
            Dict mapping format name to output path.
        """
        outputs = {}

        outputs["rttm"] = self.write_rttm(diarization_segments, file_id)
        outputs["json"] = self.write_json_annotations(
            file_id, diarization_segments, emotion_results,
            audio_info, speaker_stats,
        )
        outputs["csv"] = self.write_csv(
            file_id, diarization_segments, emotion_results,
        )

        return outputs

    def write_pipeline_summary(self, summary_path: Path,
                                processed_files: list[dict]) -> Path:
        """Write a pipeline-level summary of all processed files.
        
        Args:
            summary_path: Path for the summary JSON.
            processed_files: List of per-file result dicts.
            
        Returns:
            Path to the summary file.
        """
        summary = {
            "pipeline": "VoxPipeline",
            "generated_at": datetime.now().isoformat(),
            "total_files": len(processed_files),
            "succeeded": sum(1 for f in processed_files if f.get("status") == "success"),
            "failed": sum(1 for f in processed_files if f.get("status") == "failed"),
            "skipped": sum(1 for f in processed_files if f.get("status") == "skipped"),
            "files": processed_files,
        }

        summary_path = Path(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)

        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        logger.info(f"Wrote pipeline summary: {summary_path.name}")
        return summary_path
