"""
SAGE-MDS Dataset Downloader

Downloads:
1. Multi-News dataset
2. CNN/DailyMail dataset

Saves datasets inside data/raw/.
"""

import argparse
import logging
from pathlib import Path

from datasets import load_dataset, DatasetDict


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATHS = {
    "multi_news": PROJECT_ROOT / "data" / "raw" / "multi_news",
    "cnn_dailymail": PROJECT_ROOT / "data" / "raw" / "cnn_dailymail",
}


# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def download_dataset(
    dataset_name: str,
    max_samples: int = None
):
    """
    Download a dataset from Hugging Face
    and save it locally.

    Args:
        dataset_name: Dataset identifier.
        max_samples: Optional maximum samples per split.
    """

    if dataset_name not in DATASET_PATHS:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    output_path = DATASET_PATHS[dataset_name]

    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    logger.info("Starting download: %s", dataset_name)

    try:

        # Load Multi-News
        if dataset_name == "multi_news":

            dataset = load_dataset(
                "multi_news"
            )

        # Load CNN/DailyMail
        elif dataset_name == "cnn_dailymail":

            dataset = load_dataset(
                "cnn_dailymail",
                "3.0.0"
            )

        # Optional sample selection
        if max_samples is not None:

            sampled_splits = {}

            for split_name, split_data in dataset.items():

                sample_count = min(
                    max_samples,
                    len(split_data)
                )

                sampled_splits[split_name] = (
                    split_data.select(
                        range(sample_count)
                    )
                )

            dataset = DatasetDict(sampled_splits)

        # Save dataset locally
        dataset.save_to_disk(
            str(output_path)
        )

        logger.info(
            "Dataset successfully saved at: %s",
            output_path
        )

        for split_name, split_data in dataset.items():

            logger.info(
                "%s split: %d records",
                split_name,
                len(split_data)
            )

        return dataset

    except Exception as error:

        logger.exception(
            "Dataset download failed: %s",
            error
        )

        raise


def main():

    parser = argparse.ArgumentParser(
        description="SAGE-MDS Dataset Downloader"
    )

    parser.add_argument(
        "--dataset",
        choices=[
            "multi_news",
            "cnn_dailymail"
        ],
        required=True
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=None
    )

    args = parser.parse_args()

    download_dataset(
        dataset_name=args.dataset,
        max_samples=args.max_samples
    )


if __name__ == "__main__":
    main()