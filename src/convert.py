import subprocess
from pathlib import Path

INPUT_DIR = Path("data")
OUTPUT_DIR = Path("outputs") / "wav"


def convert_mp3_to_wav(mp3_path: Path, wav_path: Path) -> None:
    """
    Converts a single MP3 audio file into a WAV file with standardized settings.

    The conversion is performed using FFmpeg with the following parameters:
    - Mono audio (1 channel)
    - Sampling rate of 16 kHz
    - PCM 16-bit encoding (pcm_s16le)

    These settings are chosen to ensure compatibility with downstream
    speech processing models (e.g., ASR and diarization pipelines).

    Args:
        mp3_path (Path): Path to the input MP3 file.
        wav_path (Path): Path where the output WAV file will be saved.

    Raises:
        subprocess.CalledProcessError: If FFmpeg fails during conversion.
    """
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",                 # overwrite if exists
        "-i", str(mp3_path),
        "-ac", "1",           # mono
        "-ar", "16000",       # 16 kHz
        "-c:a", "pcm_s16le",  # WAV PCM 16-bit
        str(wav_path),
    ]
    subprocess.run(cmd, check=True)


def main():
    """
    Batch-converts all MP3 files in the input directory into WAV format.

    The function:
    1. Searches for all `.mp3` files in the INPUT_DIR.
    2. Converts each file into a standardized WAV format using `convert_mp3_to_wav`.
    3. Saves the resulting files into OUTPUT_DIR (outputs/wav/).

    If no MP3 files are found, a message is printed and execution stops.

    This step acts as the initial preprocessing stage of the pipeline,
    ensuring that all audio inputs are in a consistent format for
    subsequent ASR and diarization processing.
    """
    mp3_files = sorted(INPUT_DIR.glob("*.mp3"))
    if not mp3_files:
        print(f"No mp3 files found in {INPUT_DIR.resolve()}")
        return

    print(f"Found {len(mp3_files)} mp3 files.")
    for mp3 in mp3_files:
        wav = OUTPUT_DIR / (mp3.stem + ".wav")
        print(f"Converting: {mp3.name} -> {wav}")
        convert_mp3_to_wav(mp3, wav)

    print("Done. WAV files are in outputs/wav/")


if __name__ == "__main__":
    main()