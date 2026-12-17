import csv
import statistics
import torch

from jiwer import wer, cer

from backend.config import BASE_DIR
from backend.model_loader import load_model
from backend.inference import predict_video


VIDEO_DIR = BASE_DIR / "test_data"

# Change references to match exactly what you spoke
TEST_VIDEOS = {
    "ai.mp4": "I am learning artificial intelligence",
    "ml.mp4": "Machine learning helps computers learn from data and make better predictions.",
    "para.mp4": "Artificial intelligence is one of the most important technologies in the modern world. It allows computers to learn from experience, recognize patterns, and make intelligent decisions. Machine learning is already being used in healthcare, education, transportation, and many other industries. As technology continues to improve, we need to focus on building systems that are accurate, efficient, and reliable. My goal is to become a machine learning engineer and develop intelligent applications that solve real world problems",
    "technology.mp4": "Technology plays an important role in our daily lives. From smartphones to intelligent transportation systems, we use technology to communicate, learn, and solve problems. In the future, artificial intelligence will create even more opportunities.",
    #"water.mp4": "the meeting starts at nine"
}

CONFIGURATIONS = [
    (0.50, 3),
    (0.25, 5),
    (0.25, 7)
]


def normalize_text(text):
    return " ".join(text.lower().split())


def main():

    # Validate paths before model loading
    for filename in TEST_VIDEOS:
        path = VIDEO_DIR/filename
        if not path.is_file():
            raise FileNotFoundError(path)

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    resources = load_model()

    results = []

    for scale, stride in CONFIGURATIONS:

        print(
            f"\n===== Scale: {scale} | "
            f"Stride: {stride} ====="
        )

        for filename, reference in TEST_VIDEOS.items():

            print(f"\nProcessing: {filename}")

            row = {
                "filename": filename,
                "scale": scale,
                "stride": stride,
                "reference": normalize_text(reference),
                "prediction": "",
                "wer": None,
                "cer": None,
                "landmark_time": None,
                "total_latency": None,
                "status": "failed",
                "error": ""
            }

            try:

                result = predict_video(
                    VIDEO_DIR / filename,
                    resources,
                    scale=scale,
                    stride=stride
                )

                prediction = normalize_text(
                    result["prediction"]
                )

                row.update({
                    "prediction": prediction,
                    "wer": wer(
                        row["reference"], prediction
                    ),
                    "cer": cer(
                        row["reference"], prediction
                    ),
                    "landmark_time": result["timings"][
                        "landmark_detection"
                    ],
                    "total_latency": result[
                        "total_latency"
                    ],
                    "status": "success"
                })

                print("Reference:", row["reference"])
                print("Prediction:", prediction)
                print(f"WER: {row['wer']:.2%}")
                print(
                    f"Latency: "
                    f"{row['total_latency']:.2f}s"
                )

            except Exception as exc:

                row["error"] = str(exc)
                print(f"Failed: {exc}")

            results.append(row)

    # Save detailed results
    output_path = BASE_DIR / "cpu_evaluation.csv"

    with open(
        output_path, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n========== FINAL COMPARISON ==========")

    for scale, stride in CONFIGURATIONS:

        group = [
            row for row in results
            if row["scale"] == scale
            and row["stride"] == stride
        ]

        successful = [
            row for row in group
            if row["status"] == "success"
        ]

        print(f"\nScale: {scale} | Stride: {stride}")
        print(f"Successful: {len(successful)}/{len(group)}")

        if not successful:
            continue

        references = [
            row["reference"] for row in successful
        ]

        predictions = [
            row["prediction"] for row in successful
        ]

        latencies = [
            row["total_latency"] for row in successful
        ]

        print(f"Corpus WER: {wer(references, predictions):.2%}")
        print(f"Corpus CER: {cer(references, predictions):.2%}")
        print(f"Mean latency: {statistics.mean(latencies):.2f}s")
        print(f"Median latency: {statistics.median(latencies):.2f}s")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()