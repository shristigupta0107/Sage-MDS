import pytest

from src.reinforcement_learning.reward_function import (
    SharedRewardFunction
)

@pytest.fixture
def reward_function():
    return SharedRewardFunction()

@pytest.fixture
def sample_data():
    source_documents = [
        "Artificial intelligence is transforming healthcare. "
        "Machine learning helps doctors detect diseases. "
        "Deep learning analyses medical images."
    ]

    selected_sentences = [
        "Artificial intelligence is transforming healthcare.",
        "Deep learning analyses medical images."
    ]

    return source_documents, selected_sentences

def test_reward_initialization(reward_function):
    assert reward_function is not None

def test_reward_calculation(reward_function, sample_data):
    source_documents, selected_sentences = sample_data

    reward = reward_function.calculate(
        source_documents=source_documents,
        selected_sentences=selected_sentences,
        max_tokens=100
    )

    assert reward is not None

def test_reward_is_finite(reward_function, sample_data):
    source_documents, selected_sentences = sample_data

    reward = reward_function.calculate(
        source_documents=source_documents,
        selected_sentences=selected_sentences,
        max_tokens=100
    )

    if isinstance(reward, (int, float)):
        assert reward == reward
        assert abs(reward) != float("inf")

def test_empty_selection(reward_function, sample_data):
    source_documents, _ = sample_data

    reward = reward_function.calculate(
        source_documents=source_documents,
        selected_sentences=[],
        max_tokens=100
    )

    assert reward is not None