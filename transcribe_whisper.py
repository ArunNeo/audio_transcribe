#!/usr/bin/env python3
"""
Audio Transcription Agent using OpenAI Whisper (Local)

Transcribes audio and video files using OpenAI's Whisper model running locally.
Supports all formats that ffmpeg can decode.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
from typing import Optional, Tuple

try:
    import whisper
except ImportError:
    print("ERROR: openai-whisper package not installed.")
    print("Please install it using: pip install openai-whisper")
    sys.exit(1)

# Optional speaker diarization support
try:
    from pyannote.audio import Pipeline
    DIARIZATION_AVAILABLE = True
except ImportError:
    DIARIZATION_AVAILABLE = False


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available in the system."""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def validate_file(filepath: str) -> Tuple[bool, Optional[str]]:
    """
    Validate that the file exists and can be read by ffmpeg.
    
    Returns:
        (is_valid, error_message)
    """
    path = Path(filepath)
    
    if not path.exists():
        return False, f"File not found: {filepath}"
    
    if not path.is_file():
        return False, f"Path is not a file: {filepath}"
    
    # Try to probe the file with ffmpeg
    try:
        result = subprocess.run(
            ["ffmpeg", "-i", str(path), "-f", "null", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10
        )
        
        # ffmpeg returns non-zero exit code even for valid files when outputting to null
        # Check stderr for "Stream" or "Duration" to confirm file is readable
        stderr_output = result.stderr.decode('utf-8', errors='ignore')
        if "Stream" in stderr_output or "Duration" in stderr_output:
            return True, None
        elif "No such file or directory" in stderr_output:
            return False, f"Cannot read file: {filepath}"
        elif "Invalid data found" in stderr_output:
            return False, f"Invalid or corrupted file: {filepath}"
        else:
            # If we can't determine, assume it's valid (ffmpeg might still work)
            return True, None
            
    except subprocess.TimeoutExpired:
        return False, "File validation timed out. File may be corrupted or very large."
    except FileNotFoundError:
        return False, "ffmpeg not found. Please install ffmpeg and ensure it's in your PATH."
    except Exception as e:
        return False, f"Error validating file: {str(e)}"


def get_model_size(filepath: str, default: str = "small") -> str:
    """
    Automatically select the best Whisper model based on file size.
    
    Args:
        filepath: Path to the audio/video file
        default: Default model size if auto-detection is skipped
    
    Returns:
        Model size string (tiny, base, small, medium, large)
    """
    file_size_mb = Path(filepath).stat().st_size / (1024 * 1024)
    
    # Auto-select based on file size and available memory
    # For very small files, use smaller models
    if file_size_mb < 1:
        return "tiny"
    elif file_size_mb < 5:
        return "base"
    elif file_size_mb < 50:
        return "small"
    elif file_size_mb < 200:
        return "medium"
    else:
        return "large"


def perform_speaker_diarization(filepath: str) -> Optional[list]:
    """
    Perform speaker diarization on the audio file.
    
    Args:
        filepath: Path to the audio/video file
    
    Returns:
        List of speaker segments (start, end, speaker_label) or None if unavailable
    """
    if not DIARIZATION_AVAILABLE:
        return None
    
    try:
        print("Loading speaker diarization model...")
        print("Note: First-time use requires HuggingFace authentication.")
        print("Accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1")
        
        import os
        hf_token = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
        
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token
        )
        
        print("Identifying speakers (this may take a few minutes)...")
        diarization = pipeline(filepath)
        
        # Extract speaker segments
        speaker_segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })
        
        if speaker_segments:
            num_speakers = len(set(seg["speaker"] for seg in speaker_segments))
            print(f"Found {num_speakers} speaker(s)")
        
        return speaker_segments
    except Exception as e:
        error_msg = str(e).lower()
        if "authentication" in error_msg or "token" in error_msg:
            print(f"\nError: HuggingFace authentication required for speaker diarization.")
            print("To use speaker labels:")
            print("1. Get a token from: https://huggingface.co/settings/tokens")
            print("2. Accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1")
            print("3. Set environment variable: set HUGGINGFACE_TOKEN=your_token_here")
            print("   Or install pyannote.audio and authenticate when prompted")
        else:
            print(f"Warning: Speaker diarization failed: {str(e)}")
        print("Continuing without speaker labels...")
        return None


def simple_speaker_detection(segments: list, pause_threshold: float = 1.0) -> dict:
    """
    Simple speaker detection based on pauses between segments.
    This is a fallback method that works without additional dependencies.
    
    Args:
        segments: List of transcription segments
        pause_threshold: Minimum pause in seconds to indicate speaker change
    
    Returns:
        Dictionary mapping segment indices to speaker labels
    """
    if not segments:
        return {}
    
    speaker_map = {}
    current_speaker = 0
    speaker_counter = 0
    
    for i, segment in enumerate(segments):
        if i == 0:
            speaker_map[i] = f"SPEAKER_{speaker_counter:02d}"
            current_speaker = speaker_counter
        else:
            prev_end = segments[i-1].get("end", 0)
            curr_start = segment.get("start", 0)
            pause_duration = curr_start - prev_end
            
            # If there's a significant pause, assume speaker change
            if pause_duration >= pause_threshold:
                speaker_counter += 1
                current_speaker = speaker_counter
            
            speaker_map[i] = f"SPEAKER_{current_speaker:02d}"
    
    return speaker_map


def assign_speaker_to_segment(segment_start: float, segment_end: float, speaker_segments: list) -> Optional[str]:
    """
    Assign a speaker label to a transcription segment based on overlap.
    
    Args:
        segment_start: Start time of the transcription segment
        segment_end: End time of the transcription segment
        speaker_segments: List of speaker diarization segments
    
    Returns:
        Speaker label (e.g., "SPEAKER_00") or None
    """
    if not speaker_segments:
        return None
    
    # Find the speaker segment that overlaps most with this transcription segment
    segment_mid = (segment_start + segment_end) / 2
    
    for spk_seg in speaker_segments:
        if spk_seg["start"] <= segment_mid <= spk_seg["end"]:
            return spk_seg["speaker"]
    
    # If no exact match, find the closest speaker segment
    best_speaker = None
    best_overlap = 0
    
    for spk_seg in speaker_segments:
        overlap_start = max(segment_start, spk_seg["start"])
        overlap_end = min(segment_end, spk_seg["end"])
        overlap = max(0, overlap_end - overlap_start)
        
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = spk_seg["speaker"]
    
    return best_speaker


def transcribe_file(
    filepath: str,
    model_size: Optional[str] = None,
    with_timestamps: bool = False,
    language: Optional[str] = None,
    with_speakers: bool = False
) -> dict:
    """
    Transcribe an audio/video file using Whisper.
    
    Args:
        filepath: Path to the audio/video file
        model_size: Whisper model size (tiny, base, small, medium, large)
                   If None, auto-detects based on file size
        with_timestamps: Whether to include timestamps in output
        language: Optional language code (e.g., 'en', 'es', 'fr')
    
    Returns:
        Transcription result dictionary from Whisper
    """
    # Auto-detect model size if not specified
    if model_size is None:
        model_size = get_model_size(filepath)
        print(f"Auto-selected model: {model_size}")
    
    print(f"Loading Whisper model '{model_size}'...")
    try:
        model = whisper.load_model(model_size)
    except Exception as e:
        print(f"ERROR: Failed to load Whisper model '{model_size}': {str(e)}")
        if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
            print("\nTIP: Try using a smaller model (tiny or base) to reduce memory usage.")
        sys.exit(1)
    
    print(f"Transcribing: {filepath}")
    print("This may take a while for long files. Please wait...\n")
    
    # Prepare transcription options
    transcribe_options = {
        "fp16": False,  # Use FP32 for better compatibility
        "verbose": True  # Show progress
    }
    
    if with_timestamps:
        transcribe_options["word_timestamps"] = True
    
    if language:
        transcribe_options["language"] = language
    
    try:
        result = model.transcribe(filepath, **transcribe_options)
        
        # Add speaker labels if requested
        if with_speakers and "segments" in result:
            speaker_segments = perform_speaker_diarization(filepath)
            if speaker_segments:
                # Use pyannote speaker diarization
                for segment in result["segments"]:
                    speaker = assign_speaker_to_segment(
                        segment.get("start", 0),
                        segment.get("end", 0),
                        speaker_segments
                    )
                    segment["speaker"] = speaker if speaker else "UNKNOWN"
            else:
                # Fallback to simple pause-based detection
                print("Using simple speaker detection based on pauses...")
                speaker_map = simple_speaker_detection(result["segments"])
                for i, segment in enumerate(result["segments"]):
                    segment["speaker"] = speaker_map.get(i, "UNKNOWN")
        
        return result
    except Exception as e:
        error_msg = str(e).lower()
        if "out of memory" in error_msg:
            print(f"\nERROR: Out of memory while transcribing.")
            print("TIP: Try using a smaller Whisper model (tiny or base).")
        elif "cuda" in error_msg:
            print(f"\nERROR: CUDA/GPU error: {str(e)}")
            print("TIP: Try using CPU-only mode or a smaller model.")
        else:
            print(f"\nERROR: Transcription failed: {str(e)}")
        sys.exit(1)


def format_transcript(result: dict, with_timestamps: bool = False, with_speakers: bool = False) -> str:
    """
    Format the transcription result into a clean, readable text.
    
    Args:
        result: Whisper transcription result dictionary
        with_timestamps: Whether to include timestamps
        with_speakers: Whether to include speaker labels
    
    Returns:
        Formatted transcript string
    """
    if (with_timestamps or with_speakers) and "segments" in result:
        lines = []
        
        # Create speaker label mapping for cleaner output
        speaker_map = {}
        speaker_counter = 1
        
        for segment in result["segments"]:
            start = segment.get("start", 0)
            end = segment.get("end", 0)
            text = segment.get("text", "").strip()
            speaker = segment.get("speaker")
            
            # Build the line
            parts = []
            
            # Add speaker label if available
            if with_speakers and speaker:
                if speaker not in speaker_map:
                    speaker_map[speaker] = f"Speaker {speaker_counter}"
                    speaker_counter += 1
                parts.append(f"{speaker_map[speaker]}:")
            
            # Add timestamps if requested
            if with_timestamps:
                start_time = format_timestamp(start)
                end_time = format_timestamp(end)
                parts.append(f"[{start_time} - {end_time}]")
            
            # Add text
            parts.append(text)
            
            lines.append(" ".join(parts))
        
        return "\n".join(lines)
    else:
        return result.get("text", "").strip()


def format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS.mmm format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    else:
        return f"{minutes:02d}:{secs:02d}.{millis:03d}"


def save_transcript(transcript: str, input_filepath: str) -> str:
    """
    Save transcript to a .txt file next to the input file.
    
    Args:
        transcript: The transcript text to save
        input_filepath: Path to the original audio/video file
    
    Returns:
        Path to the saved transcript file
    """
    input_path = Path(input_filepath)
    output_path = input_path.with_suffix(".txt")
    
    # If file already exists, append a number
    counter = 1
    original_output_path = output_path
    while output_path.exists():
        output_path = original_output_path.parent / f"{original_output_path.stem}_{counter}{original_output_path.suffix}"
        counter += 1
    
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(transcript)
        return str(output_path)
    except Exception as e:
        print(f"WARNING: Failed to save transcript: {str(e)}")
        return ""


def main():
    """Main entry point for the transcription script."""
    parser = argparse.ArgumentParser(
        description="Transcribe audio/video files using OpenAI Whisper (local)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python transcribe_whisper.py audio.mp3
  python transcribe_whisper.py video.mp4 --model small --timestamps
  python transcribe_whisper.py audio.m4a --model tiny --language en
  python transcribe_whisper.py audio.mp3 --speakers --timestamps
        """
    )
    
    parser.add_argument(
        "filepath",
        type=str,
        help="Path to the audio or video file to transcribe"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        choices=["tiny", "base", "small", "medium", "large"],
        default=None,
        help="Whisper model size (default: auto-detect based on file size)"
    )
    
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="Include timestamps in the transcript output"
    )
    
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language code (e.g., 'en', 'es', 'fr'). Auto-detect if not specified."
    )
    
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save transcript to file, only print to console"
    )
    
    parser.add_argument(
        "--speakers",
        action="store_true",
        help="Identify and label different speakers (requires pyannote.audio)"
    )
    
    args = parser.parse_args()
    
    # Expand user path (~) and resolve to absolute path
    filepath = os.path.expanduser(args.filepath)
    filepath = os.path.abspath(filepath)
    
    print("=" * 70)
    print("Audio Transcription Agent - OpenAI Whisper (Local)")
    print("=" * 70)
    print(f"Input file: {filepath}\n")
    
    # Check ffmpeg availability
    if not check_ffmpeg():
        print("ERROR: ffmpeg is not installed or not in your PATH.")
        print("Please install ffmpeg:")
        print("  Windows: Download from https://ffmpeg.org/download.html")
        print("  macOS:   brew install ffmpeg")
        print("  Linux:   sudo apt-get install ffmpeg (Ubuntu/Debian)")
        sys.exit(1)
    
    print("[OK] ffmpeg is available")
    
    # Validate file
    is_valid, error_msg = validate_file(filepath)
    if not is_valid:
        print(f"ERROR: {error_msg}")
        print("\nPlease check:")
        print("  - The file path is correct")
        print("  - The file exists and is accessible")
        print("  - The file is not corrupted")
        sys.exit(1)
    
    print("[OK] File validated successfully\n")
    
    # Check speaker diarization availability
    if args.speakers and not DIARIZATION_AVAILABLE:
        print("\nWARNING: Speaker diarization requested but pyannote.audio is not installed.")
        print("Install it with: pip install pyannote.audio")
        print("You may also need to accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1")
        print("Continuing without speaker labels...\n")
        args.speakers = False
    
    # Perform transcription
    try:
        result = transcribe_file(
            filepath,
            model_size=args.model,
            with_timestamps=args.timestamps,
            language=args.language,
            with_speakers=args.speakers
        )
    except KeyboardInterrupt:
        print("\n\nTranscription cancelled by user.")
        sys.exit(1)
    
    # Format and display transcript
    transcript = format_transcript(result, with_timestamps=args.timestamps, with_speakers=args.speakers)
    
    print("\n" + "=" * 70)
    print("TRANSCRIPT:")
    print("=" * 70)
    print(transcript)
    print("=" * 70)
    
    # Detect language if not specified
    detected_language = result.get("language", "unknown")
    print(f"\nDetected language: {detected_language}")
    
    # Save transcript to file
    if not args.no_save:
        output_file = save_transcript(transcript, filepath)
        if output_file:
            print(f"\n[OK] Transcript saved to: {output_file}")
        else:
            print("\n[WARNING] Failed to save transcript file")
    
    print("\nTranscription complete!")


if __name__ == "__main__":
    main()
