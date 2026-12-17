import re
from jiwer import wer, cer
from backend.llm_refiner import refine_transcript


TEST_CASES = [
    (
        "Hello how are you",
        "HELLO HOW ARE YOU"
    ),
    (
        "I need a glass of water",
        "I EAT A GLASS OF WATER"
    ),
    (
        "The meeting starts at nine",
        "THE MEETING IS NOT THAT NICE"
    ),
    (
        "Please open the door",
        "PLEASE DONT BE SO COLD"
    ),
    (
        "The weather is getting colder",
        "THE WEATHER IS GETTING COLDER"
    ),
    (
        "I want to build an intelligent system",
        "I WANT TO BUILD AN INTELLIGENCE SYSTEM"
    )
]


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def main():

    references = []
    raw_predictions = []
    refined_predictions = []
    latencies = []

    for reference, raw in TEST_CASES:

        try:
            result = refine_transcript(raw)
            refined = result["refined_transcript"]

            references.append(normalize(reference))
            raw_predictions.append(normalize(raw))
            refined_predictions.append(normalize(refined))
            latencies.append(result["refinement_time"])

            print("\n" + "=" * 60)
            print("Actual: ", reference)
            print("Raw:    ", raw)
            print("Refined:", refined)

            print(
                "Raw WER:",
                round(wer(normalize(reference),
                          normalize(raw)) * 100, 2)
            )

            print(
                "Refined WER:",
                round(wer(normalize(reference),
                          normalize(refined)) * 100, 2)
            )

            print("Latency:", result["refinement_time"])

        except Exception as exc:
            print("Error:", exc)

    if not references:
        print("No successful predictions")
        return

    print("\n========== FINAL EVALUATION ==========")

    print("Successful tests:", len(references))
    print("Failed tests:", len(TEST_CASES) - len(references))

    print(f"Raw WER: {wer(references, raw_predictions):.2%}")
    print(f"Refined WER: {wer(references, refined_predictions):.2%}")

    print(f"Raw CER: {cer(references, raw_predictions):.2%}")
    print(f"Refined CER: {cer(references, refined_predictions):.2%}")

    print(
        f"Average LLM latency: "
        f"{sum(latencies) / len(latencies):.4f} seconds"
    )


if __name__ == "__main__":
    main()