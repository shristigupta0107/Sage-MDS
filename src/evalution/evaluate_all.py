import json
import os

from evaluation_pipeline import EvaluationPipeline
from results_logger import ResultsLogger


def load_data(filepath):

    with open(
        filepath,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def main():

    data_path = "data/evaluation_samples.json"

    if not os.path.exists(data_path):

        print("Evaluation dataset not found.")
        return

    data = load_data(data_path)

    source_documents = [
        sample["documents"]
        for sample in data
    ]

    generated_summaries = [
        sample["generated_summary"]
        for sample in data
    ]

    reference_summaries = [
        sample["reference_summary"]
        for sample in data
    ]

    evaluator = EvaluationPipeline()

    results = evaluator.evaluate_batch(
        source_documents_batch=source_documents,
        generated_summaries=generated_summaries,
        reference_summaries=reference_summaries
    )

    logger = ResultsLogger(
        output_dir="outputs/evaluation"
    )

    output_file = logger.save_results(results)

    print("\nEvaluation completed!")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()