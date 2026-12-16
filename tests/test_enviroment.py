import pytest
import torch

from src.reinforcement_learning.environment import SAGEMDSEnvironment
from src.reinforcement_learning.reward_function import (
    SharedRewardFunction
)

@pytest.fixture
def environment():
    sentences = [
        "Artificial intelligence is transforming healthcare.",
        "Machine learning improves disease detection.",
        "Deep learning analyses medical images.",
        "AI supports clinical decision making."
    ]

    features = torch.rand(4, 5)

    source_documents = [
        "Artificial intelligence and machine learning "
        "are transforming healthcare. Deep learning "
        "helps analyse medical images and detect diseases."
    ]

    reward_function = SharedRewardFunction()

    return SAGEMDSEnvironment(
        sentences=sentences,
        features=features,
        source_documents=source_documents,
        max_tokens=100,
        reward_function=reward_function
    )

def test_environment_initialization(environment):
    assert environment is not None

def test_environment_reset(environment):
    state = environment.reset()

    assert state is not None

def test_environment_get_state(environment):
    state = environment.get_state()

    assert state is not None

def test_environment_step(environment):
    environment.reset()

    result = environment.step(1)

    assert result is not None
    assert len(result) == 4

def test_get_selected_sentences(environment):
    environment.reset()

    environment.step(1)

    selected = environment.get_selected_sentences()

    assert isinstance(selected, list)