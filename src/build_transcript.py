import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

# -----------------------------
# FILE PATHS
# -----------------------------
CLEAN_JSON = Path(r"outputs\asr\C02_1009_segments.json")
CRISPER_JSON = Path(r"outputs\asr\C02_1009_segments_crisper.json")
OUT_JSON = Path(r"outputs\asr\C02_1009_segments_merged.json")

# -----------------------------
# MERGE + FIDELITY CONFIG
# -----------------------------
FILLER_MARGIN = 0.35          # seconds: include fillers slightly outside clean segment bounds
LOW_CONF_THRESHOLD = 0.30     # below this -> replace word with "[?]"
LOW_CONF_TOKEN = "[?]"

ELLIPSIS_GAP_SEC = 0.75       # seconds: insert "..." if pause >= this
ELLIPSIS_TOKEN = "..."

# Map Crisper tags to normalized filler tokens
FILLER_MAP = {
    "UH": "uh",
    "UM": "um",
    "AH": "ah",
    "ER": "er",
    "HMM": "hmm",
    "HM": "hm",
    "MM": "mm",
}

# Detect tokens like "[UH]" or ",[UH]" (Crisper sometimes prefixes commas)
FILLER_RE = re.compile(r"^\s*,?\s*\[(?P<tag>[A-Za-z]+)\]\s*$")


def load_json(path: Path) -> Dict[str, Any]:
    """Load JSON file from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def norm_clean_word(w: str) -> str:
    """Normalize clean ASR token text (minimal trimming)."""
    return w.strip()


def is_punctuation_token(tok: str) -> bool:
    """
    Return True if token is a punctuation-like token that should attach to previous word.
    """
    tok = tok.strip()
    return tok in {".", ",", "!", "?", ":", ";"} or tok in {"…", "..."} or tok == "'"


def is_wordlike_token(tok: str) -> bool:
    """
    Return True for tokens that should be considered 'word-like' for pause detection.

    Notes:
    - fillers ("uh") and "[?]" count as word-like
    - punctuation tokens do NOT count as word-like
    """
    tok = tok.strip()
    if not tok:
        return False
    if is_punctuation_token(tok):
        return False
    return True


def build_text_from_tokens(tokens: List[str]) -> str:
    """
    Construct a readable text string from token list.

    Rules:
    - punctuation tokens attach to the previous word (no leading space)
    - "..."" attaches to previous word
    - tokens like "friend?" are treated as already containing punctuation
    """
    out = ""
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue

        # attach punctuation to previous token
        if tok in {".", ",", "!", "?", ":", ";", "..."}:
            out = out.rstrip() + tok
            continue

        # token already includes end punctuation (e.g., "friend?")
        if tok[-1] in {".", ",", "!", "?", ":", ";"} and len(tok) > 1:
            if out and not out.endswith(" "):
                out += " "
            out += tok
            continue

        if out and not out.endswith(" "):
            out += " "
        out += tok

    return out.strip()


def normalize_filler_token(raw: str) -> Optional[str]:
    """
    Normalize Crisper filler token to plain lowercase (no brackets).
    Example:
        ",[UH]" -> "uh"
        "[UM]"  -> "um"
    Return None if raw token is not a recognized filler tag.
    """
    raw = raw.strip()
    m = FILLER_RE.match(raw)
    if not m:
        return None
    tag = m.group("tag").upper()
    return FILLER_MAP.get(tag)


def extract_fillers_from_crisper(crisper: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract filler tokens from Crisper JSON word timestamps.

    Returns a list of word-like dicts:
      {"start": ..., "end": ..., "word": "uh", "probability": None, "source": "filler"}

    These are later merged into clean segments by timestamp.
    """
    fillers: List[Dict[str, Any]] = []
    for seg in crisper.get("segments", []):
        for w in seg.get("words", []) or []:
            raw_word = str(w.get("word", "")).strip()
            norm = normalize_filler_token(raw_word)
            if norm is None:
                continue
            fillers.append(
                {
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                    "word": norm,            # filler lower-case, no brackets
                    "probability": None,
                    "source": "filler",
                }
            )
    fillers.sort(key=lambda x: (x["start"], x["end"]))
    return fillers


def insert_ellipsis_tokens(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Insert "..." when there is a long pause between consecutive word-like tokens.

    If gap >= ELLIPSIS_GAP_SEC and previous token does NOT already end with strong punctuation,
    insert a synthetic token:
      {"start": prev_end, "end": next_start, "word": "...", "source": "ellipsis"}
    """
    if not words:
        return words

    out: List[Dict[str, Any]] = []
    prev_wordlike: Optional[Dict[str, Any]] = None

    for w in words:
        tok = str(w.get("word", "")).strip()

        if prev_wordlike is not None and is_wordlike_token(tok):
            gap = float(w["start"]) - float(prev_wordlike["end"])
            if gap >= ELLIPSIS_GAP_SEC:
                prev_tok = str(prev_wordlike.get("word", "")).strip()
                # avoid adding ellipsis after a strong end mark
                if prev_tok and prev_tok[-1] not in {".", "!", "?", ":"} and prev_tok != ELLIPSIS_TOKEN:
                    out.append(
                        {
                            "start": float(prev_wordlike["end"]),
                            "end": float(w["start"]),
                            "word": ELLIPSIS_TOKEN,
                            "probability": None,
                            "source": "ellipsis",
                        }
                    )

        out.append(w)

        if is_wordlike_token(tok):
            prev_wordlike = w

    return out


def merge_fillers_into_clean_segments(
    clean: Dict[str, Any],
    fillers: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Merge filler tokens into each clean segment based on timestamps.

    Steps per segment:
      1) Copy clean words; replace low-confidence tokens with "[?]"
      2) Insert fillers that fall within [segment_start - margin, segment_end + margin]
      3) Sort merged tokens by time
      4) Insert "..." based on long pauses
      5) Build final human-readable 'text' from tokens
    """
    out: Dict[str, Any] = {
        "audio": clean.get("audio"),
        "language": clean.get("language"),
        "duration": clean.get("duration"),
        "source_clean": str(CLEAN_JSON),
        "source_crisper": str(CRISPER_JSON),
        "filler_margin": float(FILLER_MARGIN),
        "low_conf_threshold": float(LOW_CONF_THRESHOLD),
        "ellipsis_gap_sec": float(ELLIPSIS_GAP_SEC),
        "segments": [],
    }

    fi = 0
    n_fill = len(fillers)

    for seg in clean.get("segments", []):
        s_start = float(seg["start"])
        s_end = float(seg["end"])

        merged_words: List[Dict[str, Any]] = []

        # 1) add clean words (low-confidence -> "[?]")
        for w in seg.get("words", []) or []:
            ws = float(w["start"])
            we = float(w["end"])
            tok = norm_clean_word(str(w.get("word", "")))
            prob = w.get("probability", None)
            prob_f = float(prob) if prob is not None else None

            if prob_f is not None and prob_f < LOW_CONF_THRESHOLD:
                tok = LOW_CONF_TOKEN

            merged_words.append(
                {
                    "start": ws,
                    "end": we,
                    "word": tok,
                    "probability": prob_f,
                    "source": "clean",
                }
            )

        # 2) advance filler pointer to near this segment window
        while fi < n_fill and fillers[fi]["end"] < (s_start - FILLER_MARGIN):
            fi += 1

        # collect fillers in window
        fj = fi
        while fj < n_fill and fillers[fj]["start"] <= (s_end + FILLER_MARGIN):
            f = fillers[fj]
            if f["start"] >= (s_start - FILLER_MARGIN) and f["end"] <= (s_end + FILLER_MARGIN):
                merged_words.append(f)
            fj += 1

        # 3) sort by time; prefer fillers before clean token if timestamps match
        merged_words.sort(key=lambda x: (x["start"], x["end"], 0 if x["source"] == "filler" else 1))

        # 4) insert ellipsis tokens
        merged_words = insert_ellipsis_tokens(merged_words)

        # 5) build segment text
        tokens = [mw["word"] for mw in merged_words if mw.get("word")]
        text = build_text_from_tokens(tokens)

        out["segments"].append(
            {
                "start": s_start,
                "end": s_end,
                "text": text,
                "words": merged_words,
            }
        )

    return out


def main() -> None:
    """
    Entry point:
    - load clean + crisper JSON
    - extract fillers
    - merge into clean segments + add "[?]" and "..."
    - save merged JSON
    """
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    clean = load_json(CLEAN_JSON)
    crisper = load_json(CRISPER_JSON)

    fillers = extract_fillers_from_crisper(crisper)
    merged = merge_fillers_into_clean_segments(clean, fillers)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"Saved merged segments to: {OUT_JSON}")


if __name__ == "__main__":
    main()