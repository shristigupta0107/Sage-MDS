"""
SAGE-MDS Embedding Utilities

Provides mathematical operations for sentence embeddings.

Features:
- Embedding normalization
- Cosine similarity
- Pairwise similarity
- Similarity matrix
- Redundancy detection
- Embedding validation
"""

import torch
import torch.nn.functional as F

from typing import List, Tuple, Optional


def validate_embeddings(
    embeddings: torch.Tensor
) -> torch.Tensor:
    """
    Validate embedding tensor.

    Expected shape:
        (embedding_dimension,)
        or
        (number_of_sentences, embedding_dimension)
    """

    if not isinstance(embeddings, torch.Tensor):
        embeddings = torch.as_tensor(
            embeddings,
            dtype=torch.float32
        )

    if embeddings.ndim not in (1, 2):
        raise ValueError(
            "Embeddings must be a 1D or 2D tensor."
        )

    if embeddings.numel() == 0:
        raise ValueError(
            "Embedding tensor cannot be empty."
        )

    if not torch.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings contain NaN or infinite values."
        )

    return embeddings.float()


def normalize_embeddings(
    embeddings: torch.Tensor,
    eps: float = 1e-12
) -> torch.Tensor:
    """
    Apply L2 normalization to embeddings.

    Args:
        embeddings: Input embedding tensor.
        eps: Small value for numerical stability.

    Returns:
        Normalized embeddings.
    """

    embeddings = validate_embeddings(
        embeddings
    )

    if embeddings.ndim == 1:
        embeddings = embeddings.unsqueeze(0)
        squeeze_output = True
    else:
        squeeze_output = False

    normalized = F.normalize(
        embeddings,
        p=2,
        dim=-1,
        eps=eps
    )

    if squeeze_output:
        return normalized.squeeze(0)

    return normalized


def cosine_similarity(
    embedding1: torch.Tensor,
    embedding2: torch.Tensor
) -> float:
    """
    Calculate cosine similarity between two embeddings.

    Returns a scalar similarity score.
    """

    embedding1 = validate_embeddings(
        embedding1
    )

    embedding2 = validate_embeddings(
        embedding2
    )

    if embedding1.ndim != 1 or embedding2.ndim != 1:
        raise ValueError(
            "cosine_similarity expects two 1D embeddings."
        )

    if embedding1.shape != embedding2.shape:
        raise ValueError(
            "Both embeddings must have the same dimension."
        )

    embedding1 = normalize_embeddings(
        embedding1
    )

    embedding2 = normalize_embeddings(
        embedding2
    )

    similarity = torch.dot(
        embedding1,
        embedding2
    )

    return float(similarity.item())


def compute_similarity_matrix(
    embeddings: torch.Tensor
) -> torch.Tensor:
    """
    Compute pairwise cosine similarity.

    Args:
        embeddings:
            Shape (number_of_sentences, embedding_dimension).

    Returns:
        Similarity matrix:
            Shape (number_of_sentences, number_of_sentences).
    """

    embeddings = validate_embeddings(
        embeddings
    )

    if embeddings.ndim != 2:
        raise ValueError(
            "Expected a 2D embedding matrix."
        )

    normalized = normalize_embeddings(
        embeddings
    )

    similarity_matrix = torch.mm(
        normalized,
        normalized.T
    )

    return similarity_matrix.clamp(
        min=-1.0,
        max=1.0
    )


def get_most_similar_sentences(
    embeddings: torch.Tensor,
    sentence_index: int,
    top_k: int = 5
) -> List[Tuple[int, float]]:
    """
    Find the most similar sentences to a given sentence.

    The query sentence itself is excluded.
    """

    similarity_matrix = compute_similarity_matrix(
        embeddings
    )

    number_of_sentences = (
        similarity_matrix.shape[0]
    )

    if not 0 <= sentence_index < number_of_sentences:
        raise IndexError(
            "Invalid sentence index."
        )

    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1."
        )

    similarities = similarity_matrix[
        sentence_index
    ].clone()

    similarities[sentence_index] = -float("inf")

    actual_k = min(
        top_k,
        number_of_sentences - 1
    )

    if actual_k == 0:
        return []

    values, indices = torch.topk(
        similarities,
        k=actual_k
    )

    return [
        (int(index), float(value))
        for index, value in zip(
            indices.tolist(),
            values.tolist()
        )
    ]


def detect_redundancy(
    embeddings: torch.Tensor,
    threshold: float = 0.90
) -> List[Tuple[int, int, float]]:
    """
    Identify highly similar sentence pairs.

    Args:
        embeddings: Sentence embedding matrix.
        threshold: Similarity threshold.

    Returns:
        List of redundant sentence pairs.
    """

    if not -1.0 <= threshold <= 1.0:
        raise ValueError(
            "Threshold must be between -1 and 1."
        )

    similarity_matrix = compute_similarity_matrix(
        embeddings
    )

    redundant_pairs = []

    number_of_sentences = (
        similarity_matrix.shape[0]
    )

    for i in range(number_of_sentences):

        for j in range(
            i + 1,
            number_of_sentences
        ):

            similarity = float(
                similarity_matrix[i, j].item()
            )

            if similarity >= threshold:

                redundant_pairs.append(
                    (i, j, similarity)
                )

    return redundant_pairs


def get_similarity_statistics(
    embeddings: torch.Tensor
) -> dict:
    """
    Calculate basic similarity statistics.
    """

    similarity_matrix = compute_similarity_matrix(
        embeddings
    )

    number_of_sentences = (
        similarity_matrix.shape[0]
    )

    if number_of_sentences < 2:
        return {
            "mean_similarity": 0.0,
            "max_similarity": 0.0,
            "min_similarity": 0.0
        }

    mask = ~torch.eye(
        number_of_sentences,
        dtype=torch.bool,
        device=similarity_matrix.device
    )

    values = similarity_matrix[mask]

    return {
        "mean_similarity": round(
            values.mean().item(),
            4
        ),
        "max_similarity": round(
            values.max().item(),
            4
        ),
        "min_similarity": round(
            values.min().item(),
            4
        )
    }


if __name__ == "__main__":

    print("\nSAGE-MDS EMBEDDING UTILITIES TEST")
    print("-" * 45)

    # Sample embeddings for testing.
    # These are synthetic vectors, not BERT outputs.

    embeddings = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.9, 0.1]
        ],
        dtype=torch.float32
    )

    # Normalization
    normalized = normalize_embeddings(
        embeddings
    )

    print(
        "Normalized shape:",
        normalized.shape
    )

    # Cosine similarity
    similarity = cosine_similarity(
        embeddings[0],
        embeddings[1]
    )

    print(
        "Cosine similarity:",
        round(similarity, 4)
    )

    # Similarity matrix
    matrix = compute_similarity_matrix(
        embeddings
    )

    print("\nSimilarity Matrix:")
    print(matrix)

    # Most similar sentences
    similar = get_most_similar_sentences