import re
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def clean_text(text):
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<[^>]+>", "", text)
    return text.strip()


def split_sentences(text):
    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def preprocess_data():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    input_file = RAW_DIR / "train.csv"

    if not input_file.exists():
        raise FileNotFoundError(
            "Dataset not found. Run download_data.py first."
        )

    df = pd.read_csv(input_file)

    df["document"] = df["document"].apply(clean_text)
    df["summary"] = df["summary"].apply(clean_text)

    df["sentences"] = df["document"].apply(split_sentences)

    df["document_length"] = df["document"].apply(
        lambda x: len(x.split())
    )

    df["summary_length"] = df["summary"].apply(
        lambda x: len(x.split())
    )

    output_file = PROCESSED_DIR / "train_preprocessed.pkl"

    df.to_pickle(output_file)

    print("Preprocessing completed!")
    print("Saved:", output_file)


if __name__ == "__main__":
    preprocess_data()