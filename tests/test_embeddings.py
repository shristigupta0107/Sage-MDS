import pytest
import torch

from src.embeddings.embedding_utils import (
    validate_embeddings,
    normalize_embeddings,
    cosine_similarity,
    compute_similarity_matrix,
    get_most_similar_sentences,
    detect_redundancy,
    get_similarity_statistics
)

@pytest.fixture
def sample_embeddings():
    return torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ],
        dtype=torch.float32
    )

def test_validate_embeddings(sample_embeddings):
    result = validate_embeddings(sample_embeddings)
    assert result is not False

def test_normalize_embeddings(sample_embeddings):
    result = normalize_embeddings(sample_embeddings)

    assert result.shape == sample_embeddings.shape

    norms = torch.norm(result, dim=-1)

    assert torch.allclose(
        norms,
        torch.ones_like(norms),
        atol=1e-5
    )

def test_cosine_similarity(sample_embeddings):
    similarity = cosine_similarity(
        sample_embeddings[0],
        sample_embeddings[1]
    )

    assert -1.0 <= float(similarity) <= 1.0

def test_similarity_matrix(sample_embeddings):
    matrix = compute_similarity_matrix(sample_embeddings)

    assert matrix.shape == (4, 4)

    assert torch.allclose(
        torch.diag(matrix),
        torch.ones(4),
        atol=1e-5
    )

def test_most_similar_sentences(sample_embeddings):
    result = get_most_similar_sentences(
        sample_embeddings,
        sentence_index=0,
        top_k=2
    )

    assert result is not None

def test_redundancy_detection(sample_embeddings):
    result = detect_redundancy(
        sample_embeddings,
        threshold=0.90
    )

    assert result is not None

def test_similarity_statistics(sample_embeddings):
    result = get_similarity_statistics(sample_embeddings)

    assert result is not None