from dataclasses import dataclass
from typing import List

import torch

@dataclass
class PackingState:

    sentences: List[str]
    features: torch.Tensor

    def __post_init__(self):

        if not isinstance(self.features, torch.Tensor):
            raise TypeError("features must be a PyTorch tensor")

        if self.features.ndim != 2:
            raise ValueError(
                "Features must have shape (number_of_sentences, feature_dim)"
            )

        if len(self.sentences) != self.features.shape[0]:
            raise ValueError(
                "Number of sentences and feature rows must match"
            )

    @property
    def num_sentences(self):
        return len(self.sentences)

    @property
    def feature_dim(self):
        return self.features.shape[1]

    def to(self, device):

        return PackingState(
            sentences=self.sentences,
            features=self.features.to(device)
        )

    def get_sentence(self, index):

        return self.sentences[index]

    def get_features(self, index):

        return self.features[index]