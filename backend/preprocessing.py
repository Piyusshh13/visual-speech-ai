import subprocess
import json
import cv2
import numpy as np
import torch

from backend.config import (
    TARGET_FPS,
    DETECTION_SCALE,
    LANDMARK_STRIDE,
    MAX_VIDEO_DURATION
)


def load_video_optimized(video_path):

    video_path = str(video_path)

    probe = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "json",
            video_path
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30
    )

    metadata = json.loads(probe.stdout)

    if not metadata.get("streams"):
        raise ValueError("No video stream found")

    width = metadata["streams"][0]["width"]
    height = metadata["streams"][0]["height"]

    # Limit decoded frames to protect memory
    max_frames = MAX_VIDEO_DURATION * TARGET_FPS

    command = [
        "ffmpeg",
        "-v", "error",
        "-noautorotate",
        "-i", video_path,
        "-map", "0:v:0",
        "-an",
        "-vf", f"fps={TARGET_FPS}",
        "-frames:v", str(max_frames + 1),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "pipe:1"
    ]

    process = subprocess.run(
        command,
        capture_output=True,
        check=True,
        timeout=60
    )

    frames = np.frombuffer(
        process.stdout,
        dtype=np.uint8
    ).reshape(-1, height, width, 3)

    if len(frames) == 0:
        raise ValueError("No video frames extracted")

    if len(frames) > max_frames:
        raise ValueError("Video duration exceeds limit")

    return frames

def detect_landmarks_optimized(
    frames,
    landmarks_detector,
    scale=DETECTION_SCALE
):

    if not 0 < scale <= 1:
        raise ValueError("Invalid detection scale")

    height, width = frames.shape[1:3]

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    small_frames = np.stack([
        cv2.resize(
            frame,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )
        for frame in frames
    ])

    with torch.inference_mode():

        small_landmarks = landmarks_detector(
            small_frames
        )

    scale_x = width / new_width
    scale_y = height / new_height

    original_landmarks = []

    for points in small_landmarks:

        if points is None:
            original_landmarks.append(None)
            continue

        points = points.astype(np.float32).copy()

        points[:, 0] *= scale_x
        points[:, 1] *= scale_y

        original_landmarks.append(points)

    return original_landmarks

def detect_landmarks_sparse(
    frames,
    landmarks_detector,
    scale=DETECTION_SCALE,
    stride=LANDMARK_STRIDE
):

    if not isinstance(stride, int) or stride < 1:
        raise ValueError("Invalid landmark stride")

    n_frames = len(frames)

    if n_frames == 0:
        raise ValueError("Empty video")

    indices = list(range(0, n_frames, stride))

    # Always include the final frame
    if indices[-1] != n_frames - 1:
        indices.append(n_frames - 1)

    detected = detect_landmarks_optimized(
        frames[indices],
        landmarks_detector,
        scale=scale
    )

    landmarks = [None] * n_frames

    for idx, points in zip(indices, detected):
        landmarks[idx] = points

    successful = sum(
        points is not None for points in detected
    )

    stats = {
        "total_frames": n_frames,
        "detection_calls": len(indices),
        "successful_detections": successful,
        "sampled_detection_rate":
            successful / len(indices) * 100
    }

    return landmarks, stats

def crop_mouth(frames, landmarks, video_processor):

    mouth = video_processor(
        frames,
        landmarks.copy()
    )

    if mouth is None:
        raise ValueError("Mouth cropping failed")

    if len(mouth) != len(frames):
        raise ValueError("Frame count mismatch")

    return mouth


def prepare_tensor(mouth, video_transform, device):

    tensor = torch.from_numpy(mouth)

    # (T, H, W, C) -> (T, C, H, W)
    tensor = tensor.permute(0, 3, 1, 2)

    tensor = video_transform(tensor)

    return tensor.to(device)