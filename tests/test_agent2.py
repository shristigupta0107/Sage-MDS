import pytest
import torch

from src.models.agent2_cross_document_aggregation.agent import (
    CrossDocumentAggregationAgent
)

@pytest.fixture
def agent2():
    return CrossDocumentAggregationAgent()

@pytest.fixture
def sample_data():
    sentences = [
        "AI is being used in healthcare.",
        "Machine learning improves medical diagnosis.",
        "Deep learning is useful for image analysis.",
        "Healthcare technology is evolving rapidly."
    ]

    embeddings = torch.randn(len(sentences), 768)

    document_ids = [0, 0, 1, 1]

    return sentences, embeddings, document_ids

def test_agent2_initialization(agent2):
    assert agent2 is not None

def test_build_state(agent2, sample_data):
    sentences, embeddings, document_ids = sample_data

    state = agent2.build_state(
        sentences,
        embeddings,
        document_ids
    )

    assert state is not None
    assert state.embeddings.shape[0] == len(sentences)

def test_aggregation(agent2, sample_data):
    sentences, embeddings, document_ids = sample_data

    state = agent2.build_state(
        sentences,
        embeddings,
        document_ids
    )

    result = agent2.aggregate(state)

    assert result is not None

def test_entity_alignment(agent2, sample_data):
    sentences, _, _ = sample_data

    result = agent2.entity_alignment.align(sentences)

    assert result is not None

def test_contradiction_detection(agent2, sample_data):
    sentences, _, _ = sample_data

    result = agent2.contradiction_detector.detect(sentences)

    assert result is not None