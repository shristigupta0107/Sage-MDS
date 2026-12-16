"""
SAGE-MDS Dataset Loader

Loads locally downloaded datasets:
1. Multi-News
2. CNN/DailyMail

Supports train, validation and test splits.
"""

import logging
from pathlib import Path
from typing import Optional

from datasets import load_from_disk, DatasetDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATHS = {
    "multi_news": PROJECT_ROOT / "data" / "raw" / "multi_news",
    "cnn_dailymail": PROJECT_ROOT / "data" / "raw" / "cnn_dailymail",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def get_dataset_path(dataset_name: str) -> Path:
    """Return the local path of a supported dataset."""

    if dataset_name not in DATASET_PATHS:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. "
            f"Available datasets: {list(DATASET_PATHS)}"
        )

    return DATASET_PATHS[dataset_name]


def load_dataset_splits(
    dataset_name: str,
    split: Optional[str] = None
):
    """
    Load a dataset saved using save_to_disk().

    Args:
        dataset_name: 'multi_news' or 'cnn_dailymail'.
        split: Optional split name ('train', 'validation', 'test').

    Returns:
        DatasetDict if split is None, otherwise a Dataset.
    """

    dataset_path = get_dataset_path(dataset_name)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {dataset_path}. "
            "Download it first using download_datasets.py."
        )

    logger.info("Loading dataset: %s", dataset_name)

    dataset = load_from_disk(str(dataset_path))

    if isinstance(dataset, DatasetDict):

        available_splits = list(dataset.keys())

        logger.info(
            "Available splits: %s",
            available_splits
        )

        if split is None:
            return dataset

        if split not in dataset:
            raise ValueError(
                f"Split '{split}' not available. "
                f"Available splits: {available_splits}"
            )

        return dataset[split]

    # Handle a single Dataset saved without DatasetDict.
    if split is not None:
        raise ValueError(
            "This dataset contains a single split, "
            "not a DatasetDict."
        )

    return dataset


def get_dataset_info(dataset_name: str) -> dict:
    """
    Return basic information about a locally saved dataset.
    """

    dataset = load_dataset_splits(dataset_name)

    if isinstance(dataset, DatasetDict):

        split_info = {
            split_name: len(split_data)
            for split_name, split_data in dataset.items()
        }

        total_records = sum(split_info.values())

    else:

        split_info = {
            "single": len(dataset)
        }

        total_records = len(dataset)

    return {
        "dataset_name": dataset_name,
        "splits": split_info,
        "total_records": total_records
    }


def get_sample(
    dataset_name: str,
    split: str = "train",
    index: int = 0
) -> dict:
    """
    Retrieve one record from a dataset.

    Args:
        dataset_name: Dataset identifier.
        split: Dataset split.
        index: Record index.

    Returns:
        A dictionary containing the selected record.
    """

    dataset = load_dataset_splits(
        dataset_name,
        split
    )

    if index < 0 or index >= len(dataset):
        raise IndexError(
            f"Index {index} is out of range. "
            f"Dataset size: {len(dataset)}"
        )

    return dataset[index]


if __name__ == "__main__":

    try:

        dataset = load_dataset_splits(
            "multi_news"
        )

        print("\nDataset loaded successfully!")

        print(get_dataset_info("multi_news"))

        sample = get_sample(
            "multi_news",
            split="train",
            index=0
        )

        print("\nSample record:")
        print(sample)

    except (FileNotFoundError, ValueError, IndexError) as error:

        logger.error("Dataset loading error: %s", error)