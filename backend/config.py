from pathlib import Path
import os
from dotenv import load_dotenv
BASE_DIR = Path(__file__).resolve().parent.parent

AUTO_AVSR_DIR = BASE_DIR / "auto_avsr"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"

CHECKPOINT_PATH = (
    CHECKPOINT_DIR /
    "vsr_trlrs2lrs3vox2avsp_base.pth"
)

UPLOAD_DIR = BASE_DIR / "uploads"

# Video configuration
TARGET_FPS = 25
MOUTH_CROP_SIZE = 96
MODEL_INPUT_SIZE = 88

# CPU inference configuration
CPU_DETECTION_SCALE = 0.25
CPU_LANDMARK_STRIDE = 5

# GPU inference configuration
GPU_DETECTION_SCALE = 0.50
GPU_LANDMARK_STRIDE = 3

# Default values for existing functions
DETECTION_SCALE = CPU_DETECTION_SCALE
LANDMARK_STRIDE = CPU_LANDMARK_STRIDE

# Application constraints
MAX_FILE_SIZE_MB = 50
MAX_VIDEO_DURATION = 5

# Application information
APP_NAME = "Visual Speech Recognition API"
APP_VERSION = "1.0.0"

# LLM configuration

load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 512
LLM_TIMEOUT = 15