import time
import psutil
import os
import statistics

from jiwer import wer, cer

from backend.config import BASE_DIR
from backend.model_loader import load_model
from backend.inference import predict_video


VIDEO_PATH = BASE_DIR / "test_folder" / "hello.mp4"
REFERENCE = "hello how are you"

process = psutil.Process(os.getpid())


def get_memory_mb():
    return process.memory_info().rss / (1024 ** 2)


def normalize_text(text):
    return " ".join(text.lower().split())


def main():

    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(VIDEO_PATH)

    # Load model only once
    print("Loading model...")

    start = time.perf_counter()

    resources = load_model()

    loading_time = time.perf_counter() - start

    print(f"Loading time: {loading_time:.2f} s")
    print(f"RAM after loading: {get_memory_mb():.2f} MiB")

    latencies = []

    # Reuse the loaded model
    for run in range(3):

        print(f"\n========== RUN {run + 1} ==========")

        memory_before = get_memory_mb()

        result = predict_video(
            VIDEO_PATH,
            resources
        )

        memory_after = get_memory_mb()

        prediction = normalize_text(
            result["prediction"]
        )

        latencies.append(result["total_latency"])

        print(f"Reference: {REFERENCE}")
        print(f"Prediction: {prediction}")

        print(f"WER: {wer(REFERENCE, prediction):.2%}")
        print(f"CER: {cer(REFERENCE, prediction):.2%}")

        print(f"Device: {result['device']}")
        print(f"Frames: {result['frames']}")
        print(f"Video duration: {result['video_duration']:.2f} s")

        print(
            f"Detection calls: "
            f"{result['detection_calls']}"
        )

        print(
            f"Detection rate: "
            f"{result['detection_rate']:.2f}%"
        )

        print("\n----- LATENCY BREAKDOWN -----")

        for name, value in result["timings"].items():
            print(f"{name}: {value:.4f} s")

        print(
            f"Total latency: "
            f"{result['total_latency']:.4f} s"
        )

        print(
            f"Real-time factor: "
            f"{result['real_time_factor']:.4f}"
        )

        print(f"RAM before: {memory_before:.2f} MiB")
        print(f"RAM after: {memory_after:.2f} MiB")

    print("\n========== FINAL RESULTS ==========")

    print(f"First prediction: {latencies[0]:.4f} s")

    print(
        f"Mean latency: "
        f"{statistics.mean(latencies):.4f} s"
    )

    print(
        f"Median latency: "
        f"{statistics.median(latencies):.4f} s"
    )

    print(
        f"Warm inference mean: "
        f"{statistics.mean(latencies[1:]):.4f} s"
    )


if __name__ == "__main__":
    main()