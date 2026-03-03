from pathlib import Path
import json
from faster_whisper import WhisperModel

AUDIO_PATH = Path("outputs/wav/C02_1009.wav")
OUT_DIR = Path("outputs/asr")
MODEL_SIZE = "small"

def main():
    """
    Run ASR on AUDIO_PATH using faster-whisper and save segments to JSON.
        - Uses word-level timestamps and probabilities.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / f"{AUDIO_PATH.stem}_segments.json"

    print("Loading Whisper model...")
    model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")

    print("Transcribing ...")
    segments, info = model.transcribe(
        str(AUDIO_PATH),
        language="en",
        vad_filter=False,      
        word_timestamps=True,
        beam_size=5,
    )

    result = {
        "audio": str(AUDIO_PATH),
        "language": info.language,
        "duration": info.duration,
        "segments": [],
    }

    for seg in segments:
        item = {"start": seg.start, "end": seg.end, "text": seg.text, "words": []}
        if seg.words:
            for w in seg.words:
                item["words"].append(
                    {
                        "start": w.start,
                        "end": w.end,
                        "word": w.word,
                        "probability": getattr(w, "probability", None),
                    }
                )
        result["segments"].append(item)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Saved ASR to: {out_json}")

if __name__ == "__main__":
    main()