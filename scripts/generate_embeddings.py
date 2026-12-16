import torch
import numpy as np
import pandas as pd

from pathlib import Path
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "train_preprocessed.pkl"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "embeddings"


def generate_embeddings():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "Preprocessed dataset not found."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Using device:", device)

    model = SentenceTransformer(
        "sentence-transformers/all-mpnet-base-v2",
        device=device
    )

    df = pd.read_pickle(INPUT_FILE)

    all_embeddings = []

    for index, sentences in enumerate(df["sentences"]):

        if not sentences:
            all_embeddings.append(
                np.empty((0, model.get_sentence_embedding_dimension()))
            )
            continue

        embeddings = model.encode(
            sentences,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=16
        )

        all_embeddings.append(embeddings)

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1} documents")

    output_file = OUTPUT_DIR / "train_embeddings.npy"

    np.save(
        output_file,
        np.array(all_embeddings, dtype=object),
        allow_pickle=True
    )

    print("Embeddings generated successfully!")
    print("Saved:", output_file)


if __name__ == "__main__":
    generate_embeddings()