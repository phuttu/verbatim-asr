import json
from pathlib import Path

from faster_whisper import WhisperModel


AUDIO_PATH = Path("outputs/wav/C02_1009.wav")
OUT_DIR = Path("outputs/asr")


def main() -> None:
    """
    Run CrisperWhisper ASR to obtain verbatim transcription with fillers.

    Compared to standard Whisper:
    - Includes fillers (uh, um)
    - Keeps disfluencies and repetitions
    - Produces noisier but more faithful output

    This output is NOT used directly as final transcript, but merged later
    with clean ASR results.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    out_json = OUT_DIR / f"{AUDIO_PATH.stem}_segments_crisper.json"

    print("Loading CrisperWhisper (faster-whisper / CTranslate2) model...")
    model = WhisperModel(
        "nyrahealth/faster_CrisperWhisper",
        device="cpu",
        compute_type="int8",
    )

    print("Transcribing (verbatim mode)...")
    segments, info = model.transcribe(
        str(AUDIO_PATH),
        language="en",
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
        suppress_tokens=[-1],
        beam_size=5,
        temperature=0.0,
    )

    result = {
        "audio": str(AUDIO_PATH),
        "language": getattr(info, "language", None),
        "duration": float(info.duration) if getattr(info, "duration", None) is not None else None,
        "segments": [],
    }

    for s in segments:
        seg = {
            "start": float(s.start),
            "end": float(s.end),
            "text": s.text,
            "words": [],
        }

        words = getattr(s, "words", None) or []
        for w in words:
            seg["words"].append(
                {
                    "start": float(w.start) if w.start is not None else None,
                    "end": float(w.end) if w.end is not None else None,
                    "word": w.word,
                    "probability": float(w.probability)
                    if w.probability is not None
                    else None,
                }
            )

        result["segments"].append(seg)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Saved ASR (crisper) to: {out_json}")


if __name__ == "__main__":
    main()