"""
SAGE-MDS Sentence Splitter

Splits documents into individual sentences.

Features:
- NLTK-based sentence tokenization
- Rule-based fallback
- Empty sentence removal
- Sentence indexing
- Multiple document processing
"""

import re
import logging

from typing import List, Dict, Any, Optional

from nltk.tokenize import sent_tokenize


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def rule_based_split(text: str) -> List[str]:
    """
    Fallback sentence splitter.

    Uses punctuation boundaries when NLTK
    sentence tokenization is unavailable.
    """

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def split_into_sentences(
    text: Optional[str],
    use_nltk: bool = True
) -> List[str]:
    """
    Split a document into sentences.

    Args:
        text: Input document.
        use_nltk: Whether to use NLTK tokenizer.

    Returns:
        List of sentences.
    """

    if not text or not isinstance(text, str):
        return []

    text = text.strip()

    if not text:
        return []

    sentences = []

    if use_nltk:

        try:

            sentences = sent_tokenize(
                text,
                language="english"
            )

        except LookupError:

            logger.warning(
                "NLTK tokenizer data unavailable. "
                "Using rule-based fallback."
            )

        except Exception as error:

            logger.warning(
                "NLTK tokenization failed: %s",
                error
            )

    if not sentences:

        sentences = rule_based_split(text)

    # Remove empty sentences and normalize whitespace
    cleaned_sentences = []

    for sentence in sentences:

        sentence = re.sub(
            r"\s+",
            " ",
            sentence
        ).strip()

        if sentence:
            cleaned_sentences.append(sentence)

    return cleaned_sentences


def split_document(
    document: str,
    document_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Split one document and preserve sentence indices.
    """

    sentences = split_into_sentences(document)

    sentence_records = []

    for index, sentence in enumerate(sentences):

        sentence_records.append({
            "sentence_id": index,
            "document_id": document_id,
            "text": sentence,
            "word_count": len(sentence.split())
        })

    return {
        "document_id": document_id,
        "total_sentences": len(sentence_records),
        "sentences": sentence_records
    }


def split_multiple_documents(
    documents: List[str]
) -> List[Dict[str, Any]]:
    """
    Split multiple documents.

    Each document receives a unique document ID.
    """

    results = []

    for index, document in enumerate(documents):

        document_id = f"document_{index}"

        result = split_document(
            document=document,
            document_id=document_id
        )

        results.append(result)

    return results


def get_sentence_statistics(
    sentences: List[str]
) -> Dict[str, Any]:
    """
    Calculate basic sentence statistics.
    """

    if not sentences:

        return {
            "total_sentences": 0,
            "average_words": 0,
            "min_words": 0,
            "max_words": 0
        }

    word_counts = [
        len(sentence.split())
        for sentence in sentences
    ]

    return {
        "total_sentences": len(sentences),
        "average_words": round(
            sum(word_counts) / len(word_counts),
            2
        ),
        "min_words": min(word_counts),
        "max_words": max(word_counts)
    }


if __name__ == "__main__":

    sample_document = """
    Artificial Intelligence is transforming the world.

    Machine Learning is an important branch of AI.
    Deep Learning uses neural networks to learn patterns.

    These technologies are widely used in modern applications.
    """

    print("\nSAGE-MDS SENTENCE SPLITTER TEST")
    print("-" * 45)

    sentences = split_into_sentences(
        sample_document
    )

    for index, sentence in enumerate(sentences):

        print(f"Sentence {index + 1}: {sentence}")

    print("\nSentence Statistics:")

    print(
        get_sentence_statistics(sentences)
    )