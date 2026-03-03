from pathlib import Path
from collections import defaultdict
import json

RTTM_PATH = Path("outputs/diarization/C02_1009.rttm")
OUT_CONFIG = Path("outputs/config.json")

TOP_K = 5


def parse_rttm(path: Path):
    """
    Parse RTTM into dict: speaker -> list of (start, duration).
    """
    speakers = defaultdict(list)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 8 or parts[0].upper() != "SPEAKER":
                continue

            start = float(parts[3])
            duration = float(parts[4])
            speaker = parts[7]
            speakers[speaker].append((start, duration))

    return speakers


def analyze_speakers(speakers):
    """
    Print basic diarization stats per speaker.
    """
    print("\n=== SPEAKER STATS ===\n")

    stats = {}
    for speaker, segments in speakers.items():
        total_duration = sum(d for _, d in segments)
        avg_duration = total_duration / len(segments) if segments else 0.0

        stats[speaker] = {
            "segments": len(segments),
            "total_speech_sec": total_duration,
            "avg_segment_sec": avg_duration,
        }

        print(f"{speaker}:")
        print(f"  segments: {len(segments)}")
        print(f"  total speech: {total_duration:.2f} sec")
        print(f"  avg segment: {avg_duration:.2f} sec\n")

    return stats


def print_top_segments(speakers, top_k=5):
    """
    Print top-K longest segments per speaker (for manual listening checks).
    """
    print("\n=== TOP SEGMENTS (longest) ===\n")
    for speaker, segments in speakers.items():
        longest = sorted(segments, key=lambda x: x[1], reverse=True)[:top_k]
        print(f"{speaker}:")
        for start, dur in longest:
            end = start + dur
            print(f"  {start:8.3f} - {end:8.3f}   ({dur:5.2f}s)")
        print()


def propose_target(stats):
    """
    Heuristic proposal:
    - pick the speaker with the largest total speech duration as target.
      (This is NOT guaranteed correct; confirm by listening.)
    """
    if not stats:
        return None

    return max(stats.keys(), key=lambda spk: stats[spk]["total_speech_sec"])


def write_config(target_speaker: str, speakers):
    """
    Write a simple config file used later by labeling scripts.
    """
    all_speakers = sorted(speakers.keys())
    interviewer = None
    for spk in all_speakers:
        if spk != target_speaker:
            interviewer = spk
            break

    cfg = {
        "rttm": str(RTTM_PATH),
        "target_speaker": target_speaker,
        "interviewer_speaker": interviewer,
        "note": "Auto-proposed based on max total speech. Confirm by listening to TOP SEGMENTS.",
    }

    OUT_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CONFIG, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"Saved config: {OUT_CONFIG}")
    print(json.dumps(cfg, ensure_ascii=False, indent=2))


def main():
    if not RTTM_PATH.exists():
        raise FileNotFoundError(f"RTTM not found: {RTTM_PATH}")

    speakers = parse_rttm(RTTM_PATH)
    stats = analyze_speakers(speakers)
    print_top_segments(speakers, top_k=TOP_K)

    target = propose_target(stats)
    if target is None:
        print("Could not propose target speaker (no speakers found).")
        return

    print(f"Proposed target_speaker = {target} (based on max total speech)")
    write_config(target, speakers)


if __name__ == "__main__":
    main()