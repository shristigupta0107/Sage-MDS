import torch
import torch.nn as nn

from .state import AggregationState
from .cross_attention import CrossDocumentAttention
from .entity_alignment import EntityAlignment
from .contradiction_detector import ContradictionDetector

class CrossDocumentAggregationAgent(nn.Module):

    def __init__(
        self,
        embedding_dim=768,
        num_heads=8,
        dropout=0.1
    ):

        super().__init__()

        self.cross_attention = CrossDocumentAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        self.entity_alignment = EntityAlignment()

        self.contradiction_detector = (
            ContradictionDetector()
        )

        self.fusion_layer = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )

        self.layer_norm = nn.LayerNorm(embedding_dim)

    def build_state(
        self,
        sentences,
        embeddings,
        document_ids
    ):

        return AggregationState(
            sentences=sentences,
            embeddings=embeddings,
            document_ids=document_ids
        )

    def aggregate(self, state):

        if state.num_sentences == 0:

            return {
                "aggregated_embeddings": state.embeddings,
                "attention_weights": None,
                "aligned_entities": {},
                "contradictions": [],
                "unified_context": ""
            }

        embeddings = state.embeddings

        if embeddings.ndim != 2:

            raise ValueError(
                "Expected embeddings with shape (sentences, embedding_dim)."
            )

        # Add batch dimension.
        batch_embeddings = embeddings.unsqueeze(0)

        attended, attention_weights = self.cross_attention(
            batch_embeddings
        )

        attended = attended.squeeze(0)

        fused = self.fusion_layer(attended)

        aggregated_embeddings = self.layer_norm(
            attended + fused
        )

        aligned_entities = self.entity_alignment.align(
            state.sentences
        )

        contradictions = self.contradiction_detector.detect(
            state.sentences
        )

        # Preserve sentence order in unified context.
        unified_context = " ".join(
            state.sentences
        )

        return {
            "aggregated_embeddings": aggregated_embeddings,
            "attention_weights": attention_weights,
            "aligned_entities": aligned_entities,
            "contradictions": contradictions,
            "unified_context": unified_context
        }

    def forward(self, state):

        return self.aggregate(state)

if __name__ == "__main__":

    agent = CrossDocumentAggregationAgent(
        embedding_dim=128,
        num_heads=8
    )

    sentences = [
        "OpenAI announced a new AI model.",
        "OpenAI introduced an advanced artificial intelligence system.",
        "The new model was released in 2026."
    ]

    document_ids = [0, 1, 1]

    # Demonstration embeddings only.
    # Replace these with actual embeddings from the embedding module.
    embeddings = torch.randn(
        len(sentences),
        128
    )

    state = agent.build_state(
        sentences,
        embeddings,
        document_ids
    )

    results = agent(state)

    print("Unified Context:")
    print(results["unified_context"])

    print("\nAligned Entities:")
    print(results["aligned_entities"])

    print("\nPossible Contradictions:")
    print(results["contradictions"])

    print("\nAggregated Embedding Shape:")
    print(results["aggregated_embeddings"].shape)