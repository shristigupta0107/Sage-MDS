from pathlib import Path
import pandas as pd

from datasets import load_dataset
from transformers import pipeline
from rouge_score import rouge_scorer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "outputs" / "baseline_model"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "results"


def evaluate_model():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            "Trained baseline model not found. Train it first."
        )

    dataset = load_dataset("multi_news", split="test")

    device = 0 if __import__("torch").cuda.is_available() else -1

    summarizer = pipeline(
        "summarization",
        model=str(MODEL_DIR),
        tokenizer=str(MODEL_DIR),
        device=device
    )

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )

    results = []

    # Small initial evaluation subset.
    for example in dataset.select(range(min(20, len(dataset)))):

        prediction = summarizer(
            example["document"],
            max_length=256,
            min_length=30,
            truncation=True
        )[0]["summary_text"]

        reference = example["summary"]

        scores = scorer.score(reference, prediction)

        results.append({
            "prediction": prediction,
            "reference": reference,
            "rouge1": scores["rouge1"].fmeasure,
            "rouge2": scores["rouge2"].fmeasure,
            "rougeL": scores["rougeL"].fmeasure
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "baseline_evaluation.csv",
        index=False
    )

    print("\nAverage ROUGE Scores:")
    print(results_df[["rouge1", "rouge2", "rougeL"]].mean())


if __name__ == "__main__":
    evaluate_model()