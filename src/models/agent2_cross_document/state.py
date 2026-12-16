from dataclasses import dataclass
from typing import List

import torch

@dataclass
class AggregationState:

    sentences: List[str]
    embeddings: torch.Tensor
    document_ids: List[int]

    def __post_init__(self):

        if not isinstance(self.embeddings, torch.Tensor):
            raise TypeError("Embeddings must be a PyTorch tensor.")

        if self.embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must have shape (num_sentences, embedding_dim)."
            )

        if len(self.sentences) != self.embeddings.shape[0]:
            raise ValueError(
                "Sentence count and embedding count must match."
            )

        if len(self.sentences) != len(self.document_ids):
            raise ValueError(
                "Each sentence must have a document ID."
            )

    @property
    def num_sentences(self):
        return len(self.sentences)

    @property
    def embedding_dim(self):
        return self.embeddings.shape[-1]

    def to(self, device):

        return AggregationState(
            sentences=self.sentences,
            embeddings=self.embeddings.to(device),
            document_ids=self.document_ids
        )

    def get_document_sentences(self, document_id):

        return [
            sentence
            for sentence, doc_id in zip(
                self.sentences,
                self.document_ids
            )
            if doc_id == document_id
        ]