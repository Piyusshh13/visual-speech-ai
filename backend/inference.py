import time
import torch

from contextlib import contextmanager

from backend.config import (
    TARGET_FPS,
    DETECTION_SCALE,
    LANDMARK_STRIDE
)

from backend.preprocessing import (
    load_video_optimized,
    detect_landmarks_sparse,
    crop_mouth,
    prepare_tensor
)


@contextmanager
def measure_time(name, timings, device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()

    yield

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    timings[name] = time.perf_counter() - start


def predict_video(
    video_path,
    resources,
    scale=DETECTION_SCALE,
    stride=LANDMARK_STRIDE
):

    modelmodule = resources["modelmodule"]
    landmarks_detector = resources["landmarks_detector"]
    video_processor = resources["video_processor"]
    video_transform = resources["video_transform"]
    device = resources["device"]

    timings = {}

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    total_start = time.perf_counter()

    # Step 1: Video loading
    with measure_time("video_loading", timings, device):

        frames = load_video_optimized(video_path)

    # Step 2: Optimized landmark detection
    with measure_time("landmark_detection", timings, device):

        landmarks, stats = detect_landmarks_sparse(
            frames,
            landmarks_detector,
            scale=scale,
            stride=stride
        )

    if stats["successful_detections"] == 0:
        raise ValueError("No face detected in video")

    # Step 3: Mouth cropping
    with measure_time("mouth_cropping", timings, device):

        mouth = crop_mouth(
            frames,
            landmarks,
            video_processor
        )

    n_frames = len(frames)

    # Release original frames after cropping
    del frames
    del landmarks

    # Step 4: Tensor transformation
    with measure_time("tensor_transformation", timings, device):

        tensor = prepare_tensor(
            mouth,
            video_transform,
            device
        )

    del mouth

    # Step 5: Model inference
    with measure_time("model_inference", timings, device):

        with torch.inference_mode():

            prediction = modelmodule(tensor)

    total_latency = time.perf_counter() - total_start

    video_duration = n_frames / TARGET_FPS

    preprocessing_time = sum(
        value
        for name, value in timings.items()
        if name != "model_inference"
    )

    return {
        "prediction": prediction,
        "frames": n_frames,
        "video_duration": video_duration,
        "scale": scale,
        "stride": stride,
        "detection_calls": stats["detection_calls"],
        "successful_detections": stats["successful_detections"],
        "detection_rate": stats["sampled_detection_rate"],
        "preprocessing_time": preprocessing_time,
        "inference_time": timings["model_inference"],
        "total_latency": total_latency,
        "real_time_factor": total_latency / video_duration,
        "device": str(device),
        "timings": timings
    }