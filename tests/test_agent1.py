import pytest
import torch

from src.models.agent1_hamilton_packing.agent import HamiltonPackingAgent

@pytest.fixture
def agent1():
    return HamiltonPackingAgent(
        max_tokens=100,
        device="cpu"
    )

@pytest.fixture
def sample_documents():
    return [
        "Artificial intelligence is transforming healthcare.",
        "Machine learning helps doctors detect diseases.",
        "Deep learning models can analyse medical images.",
        "AI systems can support clinical decision making."
    ]

def test_agent1_initialization(agent1):
    assert agent1 is not None

def test_sentence_splitting(agent1, sample_documents):
    sentences = agent1.split_sentences(sample_documents)

    assert isinstance(sentences, list)
    assert len(sentences) > 0

def test_build_state(agent1, sample_documents):
    state = agent1.build_state(sample_documents)

    assert state is not None
    assert state.num_sentences > 0

def test_packing(agent1, sample_documents):
    result = agent1.pack(sample_documents)

    assert result is not None
    assert hasattr(result, "selected_sentences")
    assert isinstance(result.selected_sentences, list)

def test_token_budget(agent1, sample_documents):
    result = agent1.pack(sample_documents)

    assert result.used_tokens <= agent1.max_tokens