import os
import tempfile
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from faster_whisper import WhisperModel

# ---------------------------------------------------------------------------
# Model — loaded once at startup (small = fast + fits free Render RAM)
# Use "medium" for better accuracy (needs ~2 GB RAM, may be slow on free tier)
# ---------------------------------------------------------------------------
MODEL_SIZE = os.getenv("WHISPER_MODEL", "small")
model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")

MAX_BYTES = 50 * 1024 * 1024  # 50 MB

app = FastAPI(title="Whisper STT API", version="1.0.0")


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {"status": "ok", "model": MODEL_SIZE, "message": "STT API is running"}


# ---------------------------------------------------------------------------
# Main transcription endpoint
# POST /transcribe
#   file        : audio file (mp3, wav, m4a, ogg, flac …)  up to 50 MB
#   timestamps  : "word"  → include per-word timestamps
#                 omitted → text + duration only
# ---------------------------------------------------------------------------
@app.post("/transcribe")
def transcribe(
    file: UploadFile = File(...),
    timestamps: Optional[str] = Form(None),
):
    # --- size-limited read ---
    suffix = os.path.splitext(file.filename or "audio")[1] or ".mp3"
    size = 0

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        while True:
            chunk = file.file.read(1024 * 1024)  # 1 MB chunks
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_BYTES:
                tmp.close()
                os.remove(tmp.name)
                raise HTTPException(
                    status_code=413,
                    detail="File too large. Maximum allowed size is 50 MB.",
                )
            tmp.write(chunk)
        path = tmp.name

    # --- transcribe ---
    try:
        want_words = timestamps == "word"
        segments, info = model.transcribe(
            path,
            word_timestamps=want_words,
            vad_filter=True,
        )

        text_parts: list[str] = []
        words: list[dict] = []

        for seg in segments:
            text_parts.append(seg.text.strip())
            if want_words and seg.words:
                for w in seg.words:
                    words.append(
                        {
                            "word": w.word.strip(),
                            "start": round(w.start, 2),
                            "end": round(w.end, 2),
                        }
                    )

        result: dict = {
            "text": " ".join(text_parts),
            "duration": round(info.duration, 2),
        }
        if want_words:
            result["words"] = words

        return result

    finally:
        os.remove(path)
