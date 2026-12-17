
FROM python:3.12-slim

# Python runtime configuration
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install Linux system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch
RUN pip install --upgrade pip && \
    pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY requirements.txt .

RUN pip install -r requirements.txt

# Copy third-party model repositories
COPY auto_avsr/ /app/auto_avsr/
COPY face_detection/ /app/face_detection/
COPY face_alignment/ /app/face_alignment/

# Install face detection and alignment packages
RUN pip install -e /app/face_detection \
    && pip install -e /app/face_alignment

# Make third-party source packages accessible
ENV PYTHONPATH="/app/face_detection:/app/face_alignment:/app/auto_avsr:/app"

# Verify critical imports during image build
RUN python -c "from ibug.face_alignment import FANPredictor; from ibug.face_detection import RetinaFacePredictor; print('Face detection and alignment imports successful')"

# Copy application source code
COPY backend/ /app/backend/
COPY frontend/ /app/frontend/

# Copy pretrained model checkpoint
COPY checkpoints/ /app/checkpoints/

# Verify model checkpoint exists and is non-empty
RUN test -s /app/checkpoints/vsr_trlrs2lrs3vox2avsp_base.pth

# Create runtime directories
RUN mkdir -p /app/uploads

# Expose application port
EXPOSE 8000

# Start FastAPI
CMD ["python", "-m", "uvicorn", "backend.main:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1"]
