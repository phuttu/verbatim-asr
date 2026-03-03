import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional


# -----------------------------
# CONFIG
# -----------------------------
MERGED_JSON = Path("outputs/asr/C02_1009_segments_merged.json")
RTTM_PATH = Path("outputs/diarization/C02_1009.rttm")

CONFIG_JSON = Path("config.json")  # {"target_speaker": "SPEAKER_00"}

OUT_DIR = Path("outputs/transcripts")
OUT_JSON = OUT_DIR / "C02_1009_labeled.json"
OUT_TXT = OUT_DIR / "C02_1009_labeled.txt"

MIN_OVERLAP_SECONDS = 0.15
MIN_WIN_SHARE = 0.55

# If segment has no usable word timestamps, fallback to segment.start/end
FALLBACK_TO_SEGMENT_BOUNDS = True


@dataclass
class Interval:
    """
    Simple closed-open style time interval [start, end] in seconds.
    """
    start: float
    end: float


def overlap(a: Interval, b: Interval) -> float:
    """
    Compute overlap duration (seconds) between two intervals.

    Returns
    -------
    float
        Overlap in seconds, 0.0 if they do not overlap.
    """
    s = max(a.start, b.start)
    e = min(a.end, b.end)
    return max(0.0, e - s)


def load_target_speaker(path: Path) -> str:
    """
    Load the diarization speaker ID (e.g. "SPEAKER_00") that should be treated as TARGET.

    Parameters
    ----------
    path : Path
        Path to CONFIG_JSON, expected to contain {"target_speaker": "<SPEAKER_ID>"}.

    Returns
    -------
    str
        The diarization speaker ID (non-empty).

    Raises
    ------
    FileNotFoundError
        If config file is missing.
    ValueError
        If file exists but does not contain a valid "target_speaker" string.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Create it e.g. {{\"target_speaker\": \"SPEAKER_00\"}}"
        )
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    target = cfg.get("target_speaker")
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"{path} must contain a non-empty 'target_speaker' string.")
    return target.strip()


def role_name(diar_speaker: str, target_speaker: str) -> str:
    """
    Map diarization speaker IDs to higher-level roles.

    Rules
    -----
    - diar_speaker == "UNKNOWN" -> "UNKNOWN"
    - diar_speaker == target_speaker -> "TARGET"
    - any other SPEAKER_* -> "INTERVIEWER"

    Returns
    -------
    str
        One of: "TARGET", "INTERVIEWER", "UNKNOWN"
    """
    if diar_speaker == "UNKNOWN":
        return "UNKNOWN"
    if diar_speaker == target_speaker:
        return "TARGET"
    return "INTERVIEWER"


def parse_rttm(path: Path) -> Dict[str, List[Interval]]:
    """
    Parse RTTM file into per-speaker interval lists.

    RTTM format (subset used):
        SPEAKER <file-id> 1 <start> <dur> <NA> <NA> <speaker> <NA> <NA>

    Returns
    -------
    Dict[str, List[Interval]]
        Mapping speaker_id -> sorted list of intervals [start, start+dur].
    """
    speakers: Dict[str, List[Interval]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 8 or parts[0].upper() != "SPEAKER":
                continue
            start = float(parts[3])
            dur = float(parts[4])
            spk = parts[7]
            speakers.setdefault(spk, []).append(Interval(start, start + dur))

    for spk in speakers:
        speakers[spk].sort(key=lambda x: x.start)
    return speakers


def score_interval(iv: Interval, diar: Dict[str, List[Interval]]) -> Dict[str, float]:
    """
    Compute total overlap (seconds) between iv and each diarization speaker's intervals.

    Parameters
    ----------
    iv : Interval
        The time window to score.
    diar : Dict[str, List[Interval]]
        Diarization speaker intervals from parse_rttm().

    Returns
    -------
    Dict[str, float]
        speaker_id -> overlap seconds within iv.
    """
    totals: Dict[str, float] = {}
    for spk, intervals in diar.items():
        s = 0.0
        for d in intervals:
            # intervals are sorted; allow early break
            if d.end <= iv.start:
                continue
            if d.start >= iv.end:
                break
            s += overlap(iv, d)
        totals[spk] = s
    return totals


def pick_speaker(totals: Dict[str, float]) -> Tuple[str, float, float]:
    """
    Choose best speaker given overlap totals and apply acceptance thresholds.

    Parameters
    ----------
    totals : Dict[str, float]
        speaker_id -> overlap seconds

    Returns
    -------
    (speaker, best_overlap, win_share)
        speaker:
            best speaker if thresholds pass, otherwise "UNKNOWN"
        best_overlap:
            overlap seconds for the best speaker
        win_share:
            best_overlap / sum(overlaps) (how dominant the winner is)
    """
    if not totals:
        return "UNKNOWN", 0.0, 0.0

    total_all = sum(totals.values())
    if total_all <= 0.0:
        return "UNKNOWN", 0.0, 0.0

    best_spk = max(totals, key=lambda k: totals[k])
    best_ov = totals[best_spk]
    win_share = best_ov / total_all if total_all > 0 else 0.0

    if best_ov < MIN_OVERLAP_SECONDS or win_share < MIN_WIN_SHARE:
        return "UNKNOWN", best_ov, win_share

    return best_spk, best_ov, win_share


def mmss(t: float) -> str:
    """
    Format seconds as mm:ss.mmm for readable timestamps.
    """
    m = int(t // 60)
    s = t - 60 * m
    return f"{m:02d}:{s:06.3f}"


def segment_speech_bounds(seg: dict) -> Optional[Interval]:
    """
    Determine "speech bounds" for a segment using word timestamps.

    Why:
    - segment start/end can include silence padding depending on ASR segmentation.
    - word timestamps give a tighter window that often better matches diarization intervals.

    Returns
    -------
    Interval | None
        Tightest interval covering all valid words, or None if no valid word timestamps exist.
    """
    words = seg.get("words") or []
    times = [
        (w.get("start"), w.get("end"))
        for w in words
        if w.get("start") is not None and w.get("end") is not None
    ]
    times = [
        (float(a), float(b))
        for a, b in times
        if a is not None and b is not None and float(b) > float(a)
    ]
    if not times:
        return None
    return Interval(start=min(a for a, _ in times), end=max(b for _, b in times))


def label_by_word_vote(seg: dict, diar: Dict[str, List[Interval]]) -> Tuple[str, Dict[str, float]]:
    """
    Assign a segment speaker by voting over word-level overlaps.

    Algorithm
    ---------
    - For each word with a valid [start,end]:
        - compute overlaps with all diarization speakers
        - select the best speaker for that word (pick_speaker)
        - if word result is UNKNOWN -> ignore it
        - else add (word_duration) seconds to that speaker's vote total

    Returns
    -------
    (segment_speaker, vote_durations_by_speaker)
        segment_speaker:
            best-voted speaker or "UNKNOWN" if no votes
        vote_durations_by_speaker:
            speaker_id -> voted seconds (sum of word durations)
    """
    votes: Dict[str, float] = {}
    words = seg.get("words") or []

    for w in words:
        if w.get("start") is None or w.get("end") is None:
            continue
        wiv = Interval(float(w["start"]), float(w["end"]))
        if wiv.end <= wiv.start:
            continue

        totals = score_interval(wiv, diar)
        spk, _best_ov, _share = pick_speaker(totals)

        # ignore uncertain word assignments
        if spk == "UNKNOWN":
            continue

        votes[spk] = votes.get(spk, 0.0) + (wiv.end - wiv.start)

    if not votes:
        return "UNKNOWN", {}

    best = max(votes, key=lambda k: votes[k])
    return best, votes


def main() -> None:
    """
    Entry point:
    - load target speaker ID from CONFIG_JSON
    - parse diarization RTTM
    - load merged transcript segments
    - label each segment via word-vote + fallback overlap
    - map diar speakers to roles (TARGET vs INTERVIEWER)
    - write JSON + TXT outputs
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    target_speaker = load_target_speaker(CONFIG_JSON)
    diar = parse_rttm(RTTM_PATH)

    if target_speaker not in diar:
        print(
            f"WARNING: target_speaker '{target_speaker}' not found in RTTM speakers: {sorted(diar.keys())}"
        )

    with open(MERGED_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    out_segments = []
    txt_lines = []

    for seg in data.get("segments", []):
        seg_start = float(seg["start"])
        seg_end = float(seg["end"])

        # 1) choose speech bounds (prefer word timestamps)
        bounds = segment_speech_bounds(seg)
        if bounds is None:
            if FALLBACK_TO_SEGMENT_BOUNDS:
                bounds = Interval(seg_start, seg_end)
            else:
                bounds = Interval(seg_start, seg_end)

        # 2) try word-vote label
        speaker_vote, vote_durs = label_by_word_vote(seg, diar)

        # 3) fallback: if vote fails, use bounds overlap
        if speaker_vote == "UNKNOWN":
            totals = score_interval(bounds, diar)
            speaker, best_ov, win_share = pick_speaker(totals)
            chosen = speaker
            debug_totals = totals
            debug_best_ov = best_ov
            debug_share = win_share
        else:
            # still compute bounds overlap for debugging
            totals = score_interval(bounds, diar)
            _speaker, best_ov, win_share = pick_speaker(totals)

            chosen = speaker_vote
            debug_totals = totals
            debug_best_ov = best_ov
            debug_share = win_share

        # map diar speaker -> role
        role = role_name(chosen, target_speaker)

        seg_out = dict(seg)
        seg_out["speaker"] = chosen                  # diar speaker ID (SPEAKER_00/01/UNKNOWN)
        seg_out["role"] = role                       # TARGET / INTERVIEWER / UNKNOWN
        seg_out["speech_bounds_used"] = {"start": round(bounds.start, 3), "end": round(bounds.end, 3)}
        seg_out["diarization_overlap_by_speaker"] = {k: round(v, 4) for k, v in debug_totals.items()}
        seg_out["diarization_best_overlap_seconds"] = round(debug_best_ov, 4)
        seg_out["diarization_win_share"] = round(debug_share, 4)
        seg_out["word_vote_seconds_by_speaker"] = {k: round(v, 4) for k, v in vote_durs.items()}

        out_segments.append(seg_out)
        txt_lines.append(f"[{mmss(seg_start)}-{mmss(seg_end)}] {role}: {seg.get('text','')}")

    out = dict(data)
    out["source_rttm"] = str(RTTM_PATH)
    out["target_speaker"] = target_speaker
    out["roles"] = {
        "TARGET": target_speaker,
        "INTERVIEWER": f"any speaker != {target_speaker}",
    }
    out["labeling"] = {
        "method": "word_vote_then_segment_overlap_fallback",
        "min_overlap_seconds": MIN_OVERLAP_SECONDS,
        "min_win_share": MIN_WIN_SHARE,
    }
    out["segments"] = out_segments

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(txt_lines) + "\n")

    print(f"Saved labeled JSON: {OUT_JSON}")
    print(f"Saved labeled TXT : {OUT_TXT}")


if __name__ == "__main__":
    main()