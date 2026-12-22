FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH"

# System libraries required by aiortc / audio / ONNX runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .
RUN mkdir -p .local_data .local_uploads && chown -R user:user .local_data .local_uploads

USER user

EXPOSE 7860

CMD ["python", "bot.py", "-t", "webrtc", "--host", "0.0.0.0", "--port", "7860", "--ice-servers", "stun:stun.l.google.com:19302"]
