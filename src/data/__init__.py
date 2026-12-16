"""
SAGE-MDS Data Module

Handles:
- Dataset downloading
- Dataset loading
- Dataset auditing
- Text preprocessing
- Sentence splitting
- Batch data preparation
"""

from .dataset_loader import load_dataset_splits
from .preprocessing import clean_text
from .sentence_splitter import split_into_sentences

__all__ = [
    "load_dataset_splits",
    "clean_text",
    "split_into_sentences",
]