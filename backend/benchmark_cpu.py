import torch

from backend.config import BASE_DIR
from backend.model_loader import load_model
from backend.inference import predict_video
from jiwer import wer
import subprocess 


VIDEO_PATH = BASE_DIR / "test_folder" / "hello.mp4"
REFERENCE = "hello how are you"

CONFIGURATIONS = [
    (0.50, 3),
    (0.50, 5),
    (0.25, 3),
    (0.25, 5),
    (0.25, 7)
]


def main():

    # Validate input before loading expensive models
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    # Check whether FFprobe can read the video
    probe = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "json",
            str(VIDEO_PATH)
        ],
        capture_output=True,
        text=True,
        timeout=30
    )

    if probe.returncode != 0:
        raise RuntimeError(
            f"FFprobe failed: {probe.stderr}"
        )

    print("Video validation successful")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    print("PyTorch threads:", torch.get_num_threads())
    print("Interop threads:", torch.get_num_interop_threads())

    resources = load_model()

    # Keep the remaining benchmark code unchanged

    results = []

    for scale, stride in CONFIGURATIONS:

        print(f"\n===== Scale: {scale} | Stride: {stride} =====")

        try:

            result = predict_video(
                VIDEO_PATH,
                resources,
                scale=scale,
                stride=stride
            )

            prediction = " ".join(
                result["prediction"].lower().split()
            )

            row = {
                "scale": scale,
                "stride": stride,
                "prediction": prediction,
                "wer": wer(REFERENCE, prediction),
                "detection_calls": result["detection_calls"],
                "detection_rate": result["detection_rate"],
                "landmark_time": result["timings"][
                    "landmark_detection"
                ],
                "total_latency": result["total_latency"]
            }

            results.append(row)

            for key, value in row.items():
                print(f"{key}: {value}")

        except Exception as exc:

            print(f"Configuration failed: {exc}")

    print("\n========== FINAL COMPARISON ==========")

    for row in sorted(
        results,
        key=lambda x: x["total_latency"]
    ):

        print(
            f"Scale: {row['scale']} | "
            f"Stride: {row['stride']} | "
            f"WER: {row['wer']:.2%} | "
            f"Landmarks: {row['landmark_time']:.2f}s | "
            f"Total: {row['total_latency']:.2f}s"
        )


if __name__ == "__main__":
    main()