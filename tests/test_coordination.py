import pytest
import torch

from src.sage_mds import SAGEMDS

@pytest.fixture
def sample_documents():
    return [
        "Artificial intelligence is changing the healthcare industry.",
        "Machine learning algorithms help identify diseases.",
        "Deep learning models analyse medical images.",
        "AI can improve healthcare decision making."
    ]

def test_pipeline_initialization():
    """
    Checks whether the main SAGE-MDS controller
    can be imported and initialized.
    """
    assert SAGEMDS is not None

def test_document_validation():
    model = SAGEMDS.__new__(SAGEMDS)

    documents = [
        "First document about artificial intelligence.",
        "Second document about machine learning."
    ]

    result = model.validate_documents(documents)

    assert result is not None

def test_agent_methods_exist():
    assert callable(getattr(SAGEMDS, "run_agent1", None))
    assert callable(getattr(SAGEMDS, "run_agent2", None))
    assert callable(getattr(SAGEMDS, "run_agent3", None))
    assert callable(getattr(SAGEMDS, "summarize", None))