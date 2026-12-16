"""
SAGE-MDS Data Collator

Prepares batches for Transformer-based summarization.

Features:
- Document tokenization
- Summary tokenization
- Dynamic padding
- Attention mask generation
- Label preparation
- PyTorch tensor conversion

Compatible with BART-style encoder-decoder models.
"""

import logging
from typing import Dict, List, Any, Optional

import torch


logger = logging.getLogger(__name__)


class SAGEMDSDataCollator:
    """
    Data collator for SAGE-MDS summarization models.

    Expected input examples:

    Multi-News:
        {
            "document": "...",
            "summary": "..."
        }

    CNN/DailyMail:
        {
            "article": "...",
            "highlights": "..."
        }
    """

    def __init__(
        self,
        tokenizer,
        max_source_length: int = 1024,
        max_target_length: int = 256,
        source_column: str = "document",
        target_column: str = "summary",
        pad_to_multiple_of: Optional[int] = None
    ):
        self.tokenizer = tokenizer

        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

        self.source_column = source_column
        self.target_column = target_column

        self.pad_to_multiple_of = pad_to_multiple_of

        if self.tokenizer.pad_token_id is None:
            raise ValueError(
                "Tokenizer must have a pad_token_id."
            )

    def _extract_text(
        self,
        example: Dict[str, Any],
        column: str
    ) -> str:
        """Extract and validate text from an example."""

        text = example.get(column)

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Missing or empty text in column: {column}"
            )

        return text.strip()

    def _tokenize_sources(
        self,
        documents: List[str]
    ) -> Dict[str, torch.Tensor]:
        """Tokenize source documents."""

        return self.tokenizer(
            documents,
            max_length=self.max_source_length,
            truncation=True,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt"
        )

    def _tokenize_targets(
        self,
        summaries: List[str]
    ) -> Dict[str, torch.Tensor]:
        """Tokenize target summaries."""

        return self.tokenizer(
            text_target=summaries,
            max_length=self.max_target_length,
            truncation=True,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt"
        )

    def __call__(
        self,
        features: List[Dict[str, Any]]
    ) -> Dict[str, torch.Tensor]:
        """
        Convert a list of examples into a model-ready batch.

        Returns:
            input_ids
            attention_mask
            labels
        """

        if not features: