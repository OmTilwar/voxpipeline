"""
VoxPipeline Demo
================
End-to-end demonstration of the speech data processing pipeline.
Uses synthetic audio data for testing without external dependencies.
"""

import json
import logging
import sys
import wave
import struct
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import RAW_DIR, PROCESSED_DIR, OUTPUTS_DIR, LOGS_DIR, CHECKPOINTS_DIR
from src.format_handler import FormatHandler
from src.diarization import DiarizationSegment
from src.output_formatter import OutputFormatter
from src.emotion_tagger import EmotionResult


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )


def generate_synthetic_audio(output_path: Path,
                              duration: float = 10.0,
                              sample_rate: int = 16000,
                              channels: int = 1) -> Path:
    """Generate a synthetic WAV file with simple tones for testing.
    
    Creates audio with different frequencies to simulate different speakers:
    - 0-3s: 440Hz (Speaker A)
    - 3-3.5s: silence
    - 3.5-7s: 880Hz (Speaker B) 
    - 7-7.5s: silence
    - 7.5-10s: 440Hz (Speaker A again)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_samples = int(duration * sample_rate)
    samples = []

    for i in range(n_samples):
        t = i / sample_rate

        if t < 3.0:
            # Speaker A: 440Hz
            sample = 0.5 * math.sin(2 * math.pi * 440 * t)
        elif t < 3.5:
            # Silence
            sample = 0.0
        elif t < 7.0:
            # Speaker B: 880Hz
            sample = 0.5 * math.sin(2 * math.pi * 880 * t)
        elif t < 7.5:
            # Silence
            sample = 0.0
        else:
            # Speaker A again: 440Hz
            sample = 0.5 * math.sin(2 * math.pi * 440 * t)

        samples.append(int(sample * 32767))

    with wave.open(str(output_path), "w") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)  # 16-bit
        wav.setframerate(sample_rate)
        for s in samples:
            wav.writeframes(struct.pack("<h", s))

    print(f"  Generated: {output_path.name} ({duration}s, {sample_rate}Hz, "
          f"{'mono' if channels == 1 else 'stereo'})")
    return output_path


def demo_format_handler():
    """Demonstrate audio format conversion."""
    print("\n" + "=" * 60)
    print("DEMO 1: Audio Format Handling")
    print("=" * 60)

    # Generate stereo audio at 44100Hz
    raw_path = generate_synthetic_audio(
        RAW_DIR / "demo_stereo.wav",
        duration=10.0,
        sample_rate=44100,
        channels=1,  # Using mono for simplicity in wave module
    )

    handler = FormatHandler(
        output_dir=PROCESSED_DIR,
        target_sample_rate=16000,
        target_channels=1,
    )

    # Get audio info
    info = handler.get_audio_info(raw_path)
    print(f"\n  Input audio info:")
    for k, v in info.items():
        print(f"    {k}: {v}")

    # Validate duration
    is_valid, reason = handler.validate_duration(raw_path)
    print(f"\n  Duration validation: {reason}")

    # Convert
    converted = handler.convert(raw_path, output_name="demo_converted")
    converted_info = handler.get_audio_info(converted)
    print(f"\n  Converted audio info:")
    for k, v in converted_info.items():
        print(f"    {k}: {v}")


def demo_diarization_output():
    """Demonstrate diarization output processing (with simulated segments)."""
    print("\n" + "=" * 60)
    print("DEMO 2: Speaker Diarization Output")
    print("=" * 60)
    print("  (Using simulated segments — real diarization requires pyannote)")

    # Simulate diarization segments
    segments = [
        DiarizationSegment("SPEAKER_00", 0.0, 3.0),
        DiarizationSegment("SPEAKER_01", 3.5, 7.0),
        DiarizationSegment("SPEAKER_00", 7.5, 10.0),
    ]

    print(f"\n  Simulated {len(segments)} segments:")
    for seg in segments:
        print(f"    {seg}")

    # Write RTTM
    from src.diarization import SpeakerDiarizer
    rttm_path = OUTPUTS_DIR / "rttm" / "demo.rttm"
    rttm_path.parent.mkdir(parents=True, exist_ok=True)

    with open(rttm_path, "w") as f:
        for seg in segments:
            f.write(seg.to_rttm("demo") + "\n")

    print(f"\n  RTTM file written: {rttm_path.name}")
    print(f"  Contents:")
    for line in rttm_path.read_text().strip().split("\n"):
        print(f"    {line}")

    # Parse it back
    parsed = SpeakerDiarizer.parse_rttm(rttm_path)
    print(f"\n  Parsed back: {len(parsed)} segments ✓")

    # Speaker stats
    diarizer = SpeakerDiarizer.__new__(SpeakerDiarizer)
    stats = SpeakerDiarizer.get_speaker_stats(diarizer, segments)
    print(f"\n  Speaker statistics:")
    for speaker, s in stats.items():
        print(f"    {speaker}: {s['total_time']}s ({s['percentage']}%), "
              f"{s['num_segments']} segments")


def demo_structured_outputs():
    """Demonstrate structured output generation."""
    print("\n" + "=" * 60)
    print("DEMO 3: Structured Output Generation")
    print("=" * 60)

    # Simulated data
    segments = [
        DiarizationSegment("SPEAKER_00", 0.0, 3.0),
        DiarizationSegment("SPEAKER_01", 3.5, 7.0),
        DiarizationSegment("SPEAKER_00", 7.5, 10.0),
    ]

    emotion_results = [
        EmotionResult("SPEAKER_00", 0.0, 3.0, "neutral", 0.85,
                       {"neutral": 0.85, "happy": 0.10, "sad": 0.05}),
        EmotionResult("SPEAKER_01", 3.5, 7.0, "happy", 0.72,
                       {"happy": 0.72, "neutral": 0.20, "surprised": 0.08}),
        EmotionResult("SPEAKER_00", 7.5, 10.0, "calm", 0.91,
                       {"calm": 0.91, "neutral": 0.07, "sad": 0.02}),
    ]

    formatter = OutputFormatter(
        rttm_dir=OUTPUTS_DIR / "rttm",
        json_dir=OUTPUTS_DIR / "annotations",
        csv_dir=OUTPUTS_DIR / "csv",
    )

    # Write all formats
    outputs = formatter.write_all(
        file_id="demo",
        diarization_segments=segments,
        emotion_results=emotion_results,
        audio_info={"duration": 10.0, "sample_rate": 16000, "channels": 1},
    )

    print(f"\n  Output files:")
    for fmt, path in outputs.items():
        print(f"    {fmt}: {Path(path).name}")

    # Show JSON content
    json_path = outputs["json"]
    with open(json_path) as f:
        data = json.load(f)
    print(f"\n  JSON annotation preview:")
    print(f"    Metadata: {json.dumps(data['metadata'], indent=6)}")
    print(f"    First segment: {json.dumps(data['segments'][0], indent=6)}")

    # Show CSV content
    csv_path = outputs["csv"]
    print(f"\n  CSV content:")
    for line in Path(csv_path).read_text().strip().split("\n"):
        print(f"    {line}")


def main():
    setup_logging()

    print("\n" + "#" * 60)
    print("#  VoxPipeline — End-to-End Demo")
    print("#  Speech Data Processing Pipeline")
    print("#" * 60)

    demo_format_handler()
    demo_diarization_output()
    demo_structured_outputs()

    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)
    print(f"\n  Output directory: {OUTPUTS_DIR}")
    print(f"  RTTM files:       {OUTPUTS_DIR / 'rttm'}")
    print(f"  JSON annotations: {OUTPUTS_DIR / 'annotations'}")
    print(f"  CSV files:        {OUTPUTS_DIR / 'csv'}")
    print()


if __name__ == "__main__":
    main()
