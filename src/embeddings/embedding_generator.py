"""
SAGE-MDS Embedding Generator

Generates and saves:
1. Sentence embeddings
2. Document embeddings
3. Sentence metadata

Uses BERTEncoder and stores outputs in:
data/intermediate/embeddings/
"""

import argparse
import json
import logging

from pathlib import Path
from typing import Optional

import torch

from src.data.dataset_loader import load_dataset_splits
from src.data.sentence_splitter import split_into_sentences
from src.embeddings.bert_encoder import BERTEncoder


# --------------------------------------------------
# Project Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "intermediate"
    / "embeddings"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Embedding Generator
# --------------------------------------------------

class EmbeddingGenerator:
    """
    Generates BERT embeddings for documents and sentences.
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        batch_size: int = 4,
        device: str = "auto"
    ):

        self.batch_size = batch_size

        self.encoder = BERTEncoder(
            model_name=model_name,
            batch_size=batch_size,
            device=device
        )

        logger.info(
            "Embedding Generator initialized."
        )

    def generate_sentence_embeddings(
        self,
        sentences: list
    ) -> torch.Tensor:
        """
        Generate embeddings for a list of sentences.
        """

        if not sentences:
            return torch.empty(
                (0, self.encoder.embedding_dimension)
            )

        return self.encoder.encode_sentences(
            sentences
        )

    def generate_document_embedding(
        self,
        document: str
    ) -> torch.Tensor:
        """
        Generate one embedding for a complete document.
        """

        return self.encoder.encode(
            document
        )

    def process_record(
        self,
        record: dict,
        document_id: str,
        document_column: str,
        summary_column: str
    ) -> Optional[dict]:
        """
        Generate embeddings for one dataset record.

        Returns:
            Dictionary containing document embedding,
            sentence embeddings and metadata.
        """

        document = record.get(document_column)

        summary = record.get(summary_column)

        if not isinstance(document, str) or not document.strip():
            logger.warning(
                "Skipping empty document: %s",
                document_id
            )
            return None

        sentences = split_into_sentences(
            document
        )

        if not sentences:
            logger.warning(
                "No sentences found: %s",
                document_id
            )
            return None

        # Generate sentence embeddings
        sentence_embeddings = (
            self.generate_sentence_embeddings(
                sentences
            )
        )

        # Generate document embedding
        document_embedding = (
            self.generate_document_embedding(
                document
            )
        )

        return {
            "document_id": document_id,
            "sentences": sentences,
            "summary": summary,
            "sentence_embeddings": sentence_embeddings,
            "document_embedding": document_embedding
        }

    def generate_dataset_embeddings(
        self,
        dataset_name: str,
        split: str = "train",
        max_samples: Optional[int] = None
    ):
        """
        Generate embeddings for a dataset split.

        Saves outputs in separate files to avoid
        keeping the entire dataset in memory.
        """

        if dataset_name == "multi_news":
            document_column = "document"
            summary_column = "summary"

        elif dataset_name == "cnn_dailymail":
            document_column = "article"
            summary_column = "highlights"

        else:
            raise ValueError(
                f"Unsupported dataset: {dataset_name}"
            )

        logger.info(
            "Loading %s dataset: %s",
            dataset_name,
            split
        )

        dataset = load_dataset_splits(
            dataset_name,
            split=split
        )

        if max_samples is not None:
            dataset = dataset.select(
                range(min(max_samples, len(dataset)))
            )

        total_records = len(dataset)

        logger.info(
            "Total records to process: %d",
            total_records
        )

        output_path = (
            OUTPUT_DIR
            / dataset_name
            / split
        )

        output_path.mkdir(
            parents=True,
            exist_ok=True
        )

        processed_count = 0
        skipped_count = 0

        for start in range(
            0,
            total_records,
            self.batch_size
        ):

            end = min(
                start + self.batch_size,
                total_records
            )

            batch_records = dataset.select(
                range(start, end)
            )

            batch_results = []

            for offset, record in enumerate(batch_records):

                index = start + offset

                document_id = (
                    f"{dataset_name}_{split}_{index}"
                )

                try:

                    result = self.process_record(
                        record=record,
                        document_id=document_id,
                        document_column=document_column,
                        summary_column=summary_column
                    )

                    if result is None:
                        skipped_count += 1
                        continue

                    batch_results.append(result)

                    processed_count += 1

                except Exception:

                    skipped_count += 1

                    logger.exception(
                        "Failed processing record: %s",
                        document_id
                    )

            # Save each batch independently
            if batch_results:

                batch_file = (
                    output_path
                    / f"batch_{start:08d}.pt"
                )

                torch.save(
                    batch_results,
                    batch_file
                )

            logger.info(
                "Processed %d/%d records",
                end,
                total_records
            )

        # Save metadata
        metadata = {
            "dataset": dataset_name,
            "split": split,
            "total_records": total_records,
            "processed_records": processed_count,
            "skipped_records": skipped_count,
            "model": self.encoder.model_name,
            "embedding_dimension": (
                self.encoder.embedding_dimension
            )
        }

        metadata_path = (
            output_path / "metadata.json"
        )

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        logger.info(
            "Embedding generation completed."
        )

        logger.info(
            "Results saved at: %s",
            output_path
        )

        return metadata


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="SAGE-MDS Embedding Generator"
    )

    parser.add_argument(
        "--dataset",
        choices=["multi_news", "cnn_dailymail"],
        default="multi_news"
    )

    parser.add_argument(
        "--split",
        default="train"
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=2
    )

    args = parser.parse_args()

    generator = EmbeddingGenerator(
        batch_size=args.batch_size
    )

    metadata = generator.generate_dataset_embeddings(
        dataset_name=args.dataset,
        split=args.split,
        max_samples=args.max_samples
    )

    print("\nEmbedding Generation Summary")
    print("-" * 40)

    for key, value in metadata.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()