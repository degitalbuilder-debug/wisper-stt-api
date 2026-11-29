# ---- base image ----
FROM python:3.11-slim

# ffmpeg is required by faster-whisper to decode audio files
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# install Python deps first (layer-cached unless requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy application code
COPY app.py .

# Render sets PORT env var; default to 8000 locally
ENV PORT=8000

# pre-download the Whisper model so cold-starts are fast
# (removes network dependency at request time)
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"

EXPOSE $PORT

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port $PORT"]
