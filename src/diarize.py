import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pyannote.audio import Pipeline

AUDIO_PATH = Path("outputs/wav/C02_1009.wav")
OUTPUT_DIR = Path("outputs/diarization")


def load_audio_for_pyannote(path: Path):
    """
    Loads an audio file into a format compatible with pyannote.audio.

    The function:
    - Reads the audio file as float32
    - Ensures the shape is (channels, time), as required by pyannote
    - Converts the NumPy array into a PyTorch tensor

    Args:
        path (Path): Path to the WAV audio file.

    Returns:
        dict: Dictionary with keys:
            - "waveform": torch.Tensor of shape (channels, time)
            - "sample_rate": int
    """
    # Read WAV as float32
    waveform, sample_rate = sf.read(str(path), dtype="float32")

    # Ensure shape is (channels, time)
    if waveform.ndim == 1:
        waveform = waveform[np.newaxis, :]  # (1, time)
    else:
        waveform = waveform.T  # (time, channels) -> (channels, time)

    waveform = torch.from_numpy(waveform)
    return {"waveform": waveform, "sample_rate": int(sample_rate)}


def main():
    """
    Performs speaker diarization on a single audio file.

    The function:
    1. Loads a pretrained pyannote diarization pipeline.
    2. Converts the audio into the required tensor format.
    3. Runs diarization with a fixed number of speakers (2).
    4. Saves the result as an RTTM file.

    The RTTM (Rich Transcription Time Marked) format contains
    time-stamped speaker segments, which are later used to align
    transcribed speech with individual speakers.

    Notes:
    - Requires a valid Hugging Face token (HF_TOKEN) in environment variables.
    - Assumes exactly two speakers (interviewer + child).
    - Skips processing if the RTTM file already exists.

    Output:
        outputs/diarization/<audio_name>.rttm
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rttm_path = OUTPUT_DIR / f"{AUDIO_PATH.stem}.rttm"

    if rttm_path.exists():
        print(f"RTTM already exists, skipping: {rttm_path}")
        return

    print("Loading diarization pipeline...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=os.environ["HF_TOKEN"],
    )

    print("Loading audio into memory...")
    audio_dict = load_audio_for_pyannote(AUDIO_PATH)

    print("Running diarization...")
    output = pipeline(audio_dict, num_speakers=2)

    diarization = output.speaker_diarization

    print("Saving RTTM...")
    with open(rttm_path, "w", encoding="utf-8") as f:
        diarization.write_rttm(f)

    print(f"Saved RTTM to {rttm_path}")


if __name__ == "__main__":
    main()