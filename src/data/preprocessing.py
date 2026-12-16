"""
SAGE-MDS Text Preprocessing Module

Handles:
- HTML tag removal
- Unicode normalization
- Whitespace normalization
- Text cleaning
- Document and summary preprocessing
"""

import re
import html
import unicodedata
import logging

from typing import Optional, Dict, Any


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def normalize_unicode(text: str) -> str:
    """
    Normalize Unicode characters using NFC normalization.
    """

    return unicodedata.normalize("NFC", text)


def remove_html_tags(text: str) -> str:
    """
    Remove HTML tags from text.
    """

    text = html.unescape(text)

    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    return text


def normalize_whitespace(text: str) -> str:
    """
    Replace multiple spaces, tabs and newlines
    with a single space.
    """

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def clean_text(
    text: Optional[str],
    lowercase: bool = False,
    remove_urls: bool = False
) -> str:
    """
    Clean a text string.

    Args:
        text: Input document or summary.
        lowercase: Whether to convert text to lowercase.
        remove_urls: Whether to remove URLs.

    Returns:
        Cleaned text string.
    """

    if text is None:
        return ""

    if not isinstance(text, str):

        logger.warning(
            "Expected string input, received %s",
            type(text).__name__
        )

        return ""

    # Unicode normalization
    text = normalize_unicode(text)

    # HTML tag removal
    text = remove_html_tags(text)

    # Optional URL removal
    if remove_urls:

        text = re.sub(
            r"https?://\S+|www\.\S+",
            " ",
            text
        )

    # Remove control characters except whitespace
    text = "".join(
        character
        for character in text
        if unicodedata.category(character) != "Cc"
        or character in "\n\t\r"
    )

    # Normalize whitespace
    text = normalize_whitespace(text)

    # Optional lowercase conversion
    if lowercase:
        text = text.lower()

    return text


def preprocess_document(
    document: Optional[str]
) -> str:
    """
    Preprocess a source document.
    """

    return clean_text(
        document,
        lowercase=False,
        remove_urls=False
    )


def preprocess_summary(
    summary: Optional[str]
) -> str:
    """
    Preprocess a reference summary.
    """

    return clean_text(
        summary,
        lowercase=False,
        remove_urls=False
    )


def preprocess_record(
    record: Dict[str, Any],
    document_column: str = "document",
    summary_column: str = "summary"
) -> Dict[str, Any]:
    """
    Clean document and summary fields in one dataset record.

    Original fields are preserved and cleaned values
    are stored in new fields.
    """

    if not isinstance(record, dict):
        raise TypeError("Record must be a dictionary.")

    document = record.get(document_column)
    summary = record.get(summary_column)

    processed_record = dict(record)

    processed_record["clean_document"] = (
        preprocess_document(document)
    )

    processed_record["clean_summary"] = (
        preprocess_summary(summary)
    )

    return processed_record


def validate_text_pair(
    document: str,
    summary: str
) -> bool:
    """
    Check whether a document-summary pair
    contains usable text.
    """

    return bool(
        isinstance(document, str)
        and document.strip()
        and isinstance(summary, str)
        and summary.strip()
    )


if __name__ == "__main__":

    sample_document = """
        <p>Artificial Intelligence is transforming the world.</p>

        Machine Learning is an important part of AI.
    """

    sample_summary = """
        AI and Machine Learning are changing technology.
    """

    cleaned_document = preprocess_document(
        sample_document
    )

    cleaned_summary = preprocess_summary(
        sample_summary
    )

    print("\nSAGE-MDS PREPROCESSING TEST")
    print("-" * 45)

    print("Original Document:")
    print(sample_document)

    print("\nCleaned Document:")
    print(cleaned_document)

    print("\nCleaned Summary:")
    print(cleaned_summary)

    print(
        "\nValid Text Pair:",
        validate_text_pair(
            cleaned_document,
            cleaned_summary
        )
    )