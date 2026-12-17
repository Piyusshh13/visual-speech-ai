import asyncio
import logging
import tempfile

from contextlib import asynccontextmanager
from pathlib import Path

from pydantic import BaseModel, Field

from groq import (
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    APIError
)

from backend.llm_refiner import refine_transcript
from backend.config import GROQ_API_KEY
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from backend.config import BASE_DIR

import torch

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Request
)

from starlette.concurrency import run_in_threadpool

from backend.model_loader import load_model
from backend.inference import predict_video

from backend.config import (
    APP_NAME,
    APP_VERSION,
    UPLOAD_DIR,
    TARGET_FPS,
    MAX_FILE_SIZE_MB,
    MAX_VIDEO_DURATION,
    CPU_DETECTION_SCALE,
    CPU_LANDMARK_STRIDE,
    GPU_DETECTION_SCALE,
    GPU_LANDMARK_STRIDE
)


logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {
    ".mp4", ".webm", ".mov", ".avi"
}

FRONTEND_DIR = BASE_DIR / "frontend"

@asynccontextmanager
async def lifespan(app: FastAPI):

    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not torch.cuda.is_available():
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)

    # Load all models once during startup
    resources = load_model()

    device = resources["device"]

    # Automatically select hardware configuration
    if device.type == "cuda":

        scale = GPU_DETECTION_SCALE
        stride = GPU_LANDMARK_STRIDE

    else:

        scale = CPU_DETECTION_SCALE
        stride = CPU_LANDMARK_STRIDE

    app.state.resources = resources
    app.state.scale = scale
    app.state.stride = stride

    # Allow only one inference at a time
    app.state.inference_lock = asyncio.Lock()

    print("\n========== SERVER READY ==========")
    print(f"Device: {device}")
    print(f"Detection scale: {scale}")
    print(f"Landmark stride: {stride}")

    yield

    # Release resources during shutdown
    app.state.resources.clear()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    lifespan=lifespan
)


class RefineRequest(BaseModel):

    transcript: str = Field(
        min_length=1,
        max_length=1000
    )

app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="static"
)

@app.get("/", include_in_schema=False)
def root():
    return FileResponse(
        FRONTEND_DIR / "index.html"
    )


@app.get("/health")
def health(request: Request):

    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(
            request.app.state.resources["device"]
        )
    }


@app.get("/config")
def get_config(request: Request):

    return {
        "device": str(
            request.app.state.resources["device"]
        ),
        "target_fps": TARGET_FPS,
        "detection_scale": request.app.state.scale,
        "landmark_stride": request.app.state.stride,
        "max_video_duration": MAX_VIDEO_DURATION,
        "max_file_size_mb": MAX_FILE_SIZE_MB
    }


@app.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...)
):

    temp_path = None

    try:

        extension = Path(
            file.filename or ""
        ).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:

            raise HTTPException(
                status_code=415,
                detail="Unsupported video format"
            )

        # Reject additional inference requests
        # while the model is busy
        if request.app.state.inference_lock.locked():

            raise HTTPException(
                status_code=503,
                detail="Model is busy. Please try again."
            )

        async with request.app.state.inference_lock:

            max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
            total_bytes = 0

            # Save uploaded video temporarily
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=extension,
                dir=UPLOAD_DIR
            ) as temp_file:

                temp_path = Path(temp_file.name)

                while chunk := await file.read(1024 * 1024):

                    total_bytes += len(chunk)

                    if total_bytes > max_bytes:

                        raise HTTPException(
                            status_code=413,
                            detail="Video exceeds 50 MB"
                        )

                    temp_file.write(chunk)

            if total_bytes == 0:

                raise HTTPException(
                    status_code=400,
                    detail="Empty video file"
                )

            # Execute blocking ML inference
            # outside the async event loop
            result = await run_in_threadpool(
                predict_video,
                temp_path,
                request.app.state.resources,
                scale=request.app.state.scale,
                stride=request.app.state.stride
            )

            return {
                "status": "success",
                **result
            }

    except HTTPException:
        raise

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Video processing failed"
        )

    finally:

        await file.close()

        # Remove uploaded video after processing
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
 
 
@app.post("/refine")
async def refine(request: RefineRequest):

    transcript = request.transcript.strip()

    if not transcript:
        raise HTTPException(
            status_code=400,
            detail="Transcript cannot be empty"
        )

    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="AI refinement is not configured"
        )

    try:

        result = await run_in_threadpool(
            refine_transcript,
            transcript
        )

        return {
            "status": "success",
            **result
        }

    except RateLimitError:

        raise HTTPException(
            status_code=429,
            detail="AI refinement rate limit exceeded"
        )

    except APITimeoutError:

        raise HTTPException(
            status_code=504,
            detail="AI refinement request timed out"
        )

    except APIConnectionError:

        raise HTTPException(
            status_code=503,
            detail="Unable to connect to AI provider"
        )

    except APIError:

        logging.exception("Groq API error")

        raise HTTPException(
            status_code=502,
            detail="AI provider returned an error"
        )

    except Exception:

        logging.exception("Transcript refinement failed")

        raise HTTPException(
            status_code=500,
            detail="Transcript refinement failed"
        )