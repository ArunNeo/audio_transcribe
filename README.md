# Audio Transcription Agent

A local audio/video transcription tool using OpenAI Whisper. Transcribes any audio or video format that ffmpeg can decode, without requiring internet connectivity or API keys.

## Features

- 🎵 **Universal Format Support**: MP3, M4A, WAV, FLAC, OGG, OPUS, MP4, MOV, AVI, MKV, and more
- 🤖 **Local Processing**: Runs entirely on your machine - no API keys or internet required
- 🚀 **Auto Model Selection**: Automatically selects the best Whisper model based on file size
- ⏱️ **Optional Timestamps**: Include timestamps in transcript output
- 💾 **Auto-Save**: Automatically saves transcript to `.txt` file next to the audio file
- 🌍 **Multi-Language**: Supports transcription in multiple languages

## Prerequisites

### 1. Python 3.8 or Higher

Download and install Python from [python.org](https://www.python.org/downloads/)

**Verify installation:**
```bash
python --version
```

### 2. FFmpeg

FFmpeg is required for decoding audio/video files.

#### Windows:
1. Download from [ffmpeg.org](https://ffmpeg.org/download.html) or use [chocolatey](https://chocolatey.org/):
   ```powershell
   choco install ffmpeg
   ```
2. Or download a Windows build from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/)
3. Add ffmpeg to your PATH, or place it in the same folder as the script

**Verify installation:**
```bash
ffmpeg -version
```

#### macOS:
```bash
brew install ffmpeg
```

#### Linux (Ubuntu/Debian):
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

Or install directly:
```bash
pip install openai-whisper torch torchaudio
```

**Note:** The first time you run the script, Whisper will download the selected model (if not already cached). Models are saved to `~/.cache/whisper/`.

## Usage

### Basic Usage

```bash
python transcribe_whisper.py "path/to/your/audio.mp3"
```

Example:
```bash
python transcribe_whisper.py "C:\Users\mailm\OneDrive\Desktop\testwire.mp3"
```

### Advanced Options

```bash
# Use a specific model size
python transcribe_whisper.py audio.mp3 --model small

# Include timestamps
python transcribe_whisper.py audio.mp3 --timestamps

# Specify language (optional, auto-detects if not provided)
python transcribe_whisper.py audio.mp3 --language en

# Don't save to file, only print to console
python transcribe_whisper.py audio.mp3 --no-save
```

### Command Line Options

- `filepath` (required): Path to the audio/video file
- `--model`: Whisper model size (`tiny`, `base`, `small`, `medium`, `large`)
  - If not specified, automatically selects based on file size
  - Smaller models are faster but less accurate
  - Larger models are more accurate but slower and require more memory
- `--timestamps`: Include timestamps in the format `[HH:MM:SS.mmm - HH:MM:SS.mmm]`
- `--language`: Language code (e.g., `en`, `es`, `fr`, `de`, `ja`)
  - Auto-detects if not specified
- `--no-save`: Don't save transcript to file, only display in terminal

### Model Selection Guide

- **tiny**: Fastest, least accurate (~39M parameters)
- **base**: Fast, good for simple audio (~74M parameters)
- **small**: Balanced speed/accuracy, **default** (~244M parameters)
- **medium**: More accurate, slower (~769M parameters)
- **large**: Most accurate, slowest (~1550M parameters)

For long files or low memory, start with `tiny` or `base`.

## Output

The script will:
1. Validate the input file
2. Load the Whisper model
3. Transcribe the audio (shows progress)
4. Display the transcript in the terminal
5. Automatically save to `<filename>.txt` in the same directory

Example output file: `testwire.txt` (next to `testwire.mp3`)

## Supported File Formats

All formats that ffmpeg can decode, including:
- **Audio**: MP3, M4A, WAV, FLAC, OGG, OPUS, WMA, AIFF, AAC
- **Video**: MP4, MOV, AVI, MKV, WebM, FLV, WMV

## Troubleshooting

### "ffmpeg not found"
- Ensure ffmpeg is installed and in your PATH
- On Windows, you may need to restart your terminal after installing

### "Out of memory" error
- Use a smaller model: `--model tiny` or `--model base`
- Close other applications to free up RAM
- For very long files, consider splitting them

### "File not found"
- Check the file path is correct (use quotes if path contains spaces)
- Use absolute paths if relative paths don't work
- On Windows, use forward slashes `/` or double backslashes `\\`

### "Invalid or corrupted file"
- Verify the file plays in a media player
- Try re-encoding the file with ffmpeg:
  ```bash
  ffmpeg -i input.mp3 -c copy output.mp3
  ```

### Slow transcription
- Use a smaller model (`tiny` or `base`)
- Transcription speed depends on:
  - Model size (larger = slower)
  - File length
  - CPU/GPU performance
- GPU acceleration is automatic if CUDA is available

### Poor transcription quality
- Use a larger model (`medium` or `large`)
- Ensure audio is clear and not too noisy
- Check if the correct language is being detected

## Example Workflow

```bash
# 1. Navigate to the script directory
cd audio_transcribe

# 2. Install dependencies (first time only)
pip install -r requirements.txt

# 3. Transcribe your audio file
python transcribe_whisper.py "C:\Users\mailm\OneDrive\Desktop\testwire.mp3"

# 4. Check the output file
# Transcript saved to: C:\Users\mailm\OneDrive\Desktop\testwire.txt
```

## Technical Details

- Uses `openai-whisper` Python package (local Whisper implementation)
- Relies on `ffmpeg` for audio/video decoding
- Models are cached in `~/.cache/whisper/` after first download
- Uses FP32 precision by default for maximum compatibility
- Automatically validates files before transcription

## License

This script uses OpenAI Whisper, which is MIT licensed.

## Support

For issues with:
- **Whisper**: See [openai/whisper](https://github.com/openai/whisper)
- **FFmpeg**: See [ffmpeg.org](https://ffmpeg.org/)
- **This script**: Check error messages for helpful tips