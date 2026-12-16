"""
SAGE-MDS Dataset Audit

Performs data quality checks on:
1. Multi-News
2. CNN/DailyMail

Checks:
- Missing values
- Empty documents
- Empty summaries
- Duplicate records
- Document and summary lengths
- Dataset statistics

Saves audit reports in results/error_analysis/.
"""

import json
import logging
from pathlib import Path
from collections import Counter
from typing import Dict, Any

from datasets import DatasetDict

from src.data.dataset_loader import load_dataset_splits


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "results" / "error_analysis"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# Dataset-specific column names
DATASET_COLUMNS = {
    "multi_news": {
        "document": "document",
        "summary": "summary"
    },
    "cnn_dailymail": {
        "document": "article",
        "summary": "highlights"
    }
}


def get_text_length(text: Any) -> int:
    """Return approximate whitespace-token count."""

    if not isinstance(text, str):
        return 0

    return len(text.split())


def audit_split(
    dataset,
    dataset_name: str,
    split_name: str
) -> Dict[str, Any]:
    """
    Audit one dataset split.

    Returns a dictionary containing quality statistics.
    """

    columns = DATASET_COLUMNS[dataset_name]

    document_column = columns["document"]
    summary_column = columns["summary"]

    available_columns = dataset.column_names

    required_columns = [
        document_column,
        summary_column
    ]

    for column in required_columns:
        if column not in available_columns:
            raise ValueError(
                f"Required column '{column}' missing "
                f"in {dataset_name}/{split_name}. "
                f"Available columns: {available_columns}"
            )

    total_records = len(dataset)

    missing_documents = 0
    missing_summaries = 0

    empty_documents = 0
    empty_summaries = 0

    document_lengths = []
    summary_lengths = []

    duplicate_documents = Counter()

    for record in dataset:

        document = record.get(document_column)
        summary = record.get(summary_column)

        # Missing-value checks
        if document is None:
            missing_documents += 1

        if summary is None:
            missing_summaries += 1

        document = (
            document.strip()
            if isinstance(document, str)
            else ""
        )

        summary = (
            summary.strip()
            if isinstance(summary, str)
            else ""
        )

        # Empty-value checks
        if not document:
            empty_documents += 1

        if not summary:
            empty_summaries += 1

        document_lengths.append(
            get_text_length(document)
        )

        summary_lengths.append(
            get_text_length(summary)
        )

        if document:
            duplicate_documents[document] += 1

    duplicate_count = sum(
        count - 1
        for count in duplicate_documents.values()
        if count > 1
    )

    # Statistics
    def calculate_statistics(values):

        if not values:
            return {
                "min": 0,
                "max": 0,
                "average": 0.0
            }

        return {
            "min": min(values),
            "max": max(values),
            "average": round(
                sum(values) / len(values),
                2
            )
        }

    report = {
        "dataset": dataset_name,
        "split": split_name,
        "total_records": total_records,

        "missing_documents": missing_documents,
        "missing_summaries": missing_summaries,

        "empty_documents": empty_documents,
        "empty_summaries": empty_summaries,

        "duplicate_documents": duplicate_count,

        "document_length": calculate_statistics(
            document_lengths
        ),

        "summary_length": calculate_statistics(
            summary_lengths
        )
    }

    return report


def audit_dataset(
    dataset_name: str
) -> Dict[str, Any]:
    """
    Audit all available splits of a dataset.
    """

    logger.info(
        "Starting dataset audit: %s",
        dataset_name
    )

    dataset = load_dataset_splits(dataset_name)

    reports = {}

    if isinstance(dataset, DatasetDict):

        for split_name, split_data in dataset.items():

            reports[split_name] = audit_split(
                split_data,
                dataset_name,
                split_name
            )

    else:

        reports["single"] = audit_split(
            dataset,
            dataset_name,
            "single"
        )

    final_report = {
        "dataset": dataset_name,
        "splits": reports
    }

    return final_report


def save_audit_report(
    report: Dict[str, Any]
) -> Path:
    """Save audit report as JSON."""

    dataset_name = report["dataset"]

    output_path = (
        REPORT_DIR /
        f"{dataset_name}_audit_report.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info(
        "Audit report saved: %s",
        output_path
    )

    return output_path


def print_audit_report(
    report: Dict[str, Any]
):
    """Display audit results."""

    print("\n" + "=" * 55)
    print("SAGE-MDS DATASET AUDIT REPORT")
    print("=" * 55)

    print("Dataset:", report["dataset"])

    for split_name, stats in report["splits"].items():

        print("\nSplit:", split_name)
        print("-" * 40)

        print(
            "Total records:",
            stats["total_records"]
        )

        print(
            "Missing documents:",
            stats["missing_documents"]
        )

        print(
            "Missing summaries:",
            stats["missing_summaries"]
        )

        print(
            "Empty documents:",
            stats["empty_documents"]
        )

        print(
            "Empty summaries:",
            stats["empty_summaries"]
        )

        print(
            "Duplicate documents:",
            stats["duplicate_documents"]
        )

        print(
            "Document length:",
            stats["document_length"]
        )

        print(
            "Summary length:",
            stats["summary_length"]
        )

    print("\n" + "=" * 55)


if __name__ == "__main__":

    for dataset_name in [
        "multi_news",
        "cnn_dailymail"
    ]:

        try:

            report = audit_dataset(dataset_name)

            print_audit_report(report)

            save_audit_report(report)

        except (FileNotFoundError, ValueError) as error:

            logger.error(
                "Could not audit %s: %s",
                dataset_name,
                error
            )