# Verbatim Transcription System

A pipeline-based system for generating **verbatim multi-speaker transcripts** from audio recordings.

---

## Features

- MP3 → WAV audio conversion (16kHz mono)
- Speaker diarization using pyannote
- Dual ASR approach:
  - Whisper (clean, structured text)
  - CrisperWhisper (verbatim, fillers)
- Hybrid transcript merging
- Filler word insertion (uh, um, etc.)
- Low-confidence marking `[?]`
- Pause detection with `...`
- Speaker labeling (TARGET vs INTERVIEWER)
- JSON + readable TXT outputs

---

## System Logic

The system follows this pipeline:

1. Convert audio to WAV format
2. Perform speaker diarization (RTTM output)
3. Run ASR with Whisper (clean segmentation)
4. Run ASR with CrisperWhisper (capture disfluencies)
5. Merge outputs:
   - Keep structure from Whisper
   - Insert fillers from Crisper
6. Post-process:
   - Replace low-confidence words with `[?]`
   - Add `...` for pauses
7. Label speakers using diarization + config

---

## Installation and Setup

### 1. Clone project

```bash
git clone <repository-url>
cd <project-folder>
```

---

### 2. Create virtual environment

```bash
python -m venv venv
```

---

### 3. Activate virtual environment

```bash
.\venv\Scripts\activate
```

---

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 5. Install FFmpeg (REQUIRED)

Download:
https://ffmpeg.org/download.html

Make sure it's available:

```bash
ffmpeg -version
```

---

### 6. Setup Hugging Face token (REQUIRED)

Create token:
https://huggingface.co/settings/tokens

Set environment variable:

```powershell
setx HF_TOKEN "your_token_here"
```

---

## Running the Pipeline

### 1. Convert audio

```bash
python src/convert.py
```

---

### 2. Run diarization

```bash
python src/diarize.py
```

---

### 3. Analyze speakers

```bash
python src/analyze_diarization.py
```

Create config.json:

```json
{
  "target_speaker": "SPEAKER_00"
}
```

---

### 4. Run ASR (clean)

```bash
python src/asr.py
```

---

### 5. Run ASR (verbatim)

```bash
python src/asr_crisper.py
```

---

### 6. Merge transcripts

```bash
python src/build_transcript.py
```

---

### 7. Label speakers

```bash
python src/label_speakers.py
```

---

## Output

Final outputs:

```bash
outputs/transcripts/*.json
outputs/transcripts/*.txt
```


## Notes

- Whisper produces clean, well-structured sentences but removes disfluencies
- CrisperWhisper captures fillers but may introduce errors or repetition
- Best results are achieved by combining both models
- Speaker labeling is based on diarization overlap and word-level voting
- Some diarization errors may remain, especially in short or overlapping segments

---

## Limitations

- Overlapping speech is difficult to separate accurately
- CrisperWhisper may produce looping or unstable outputs
- Diarization may mislabel very short utterances

---


