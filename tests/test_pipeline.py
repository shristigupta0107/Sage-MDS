import pytest

from src.sage_mds import SAGEMDS

@pytest.fixture
def sample_documents():
    return [
        "Artificial intelligence is transforming healthcare.",
        "Machine learning algorithms improve diagnosis.",
        "Deep learning models analyse medical images.",
        "AI technology is becoming important in hospitals."
    ]

def test_pipeline_class_import():
    assert SAGEMDS is not None

def test_pipeline_methods():
    assert callable(getattr(SAGEMDS, "summarize", None))
    assert callable(getattr(SAGEMDS, "validate_documents", None))
    assert callable(getattr(SAGEMDS, "run_agent1", None))
    assert callable(getattr(SAGEMDS, "run_agent2", None))
    assert callable(getattr(SAGEMDS, "run_agent3", None))

def test_validate_documents(sample_documents):
    model = SAGEMDS.__new__(SAGEMDS)

    validated = model.validate_documents(sample_documents)

    assert validated is not None

def test_empty_documents_validation():
    model = SAGEMDS.__new__(SAGEMDS)

    with pytest.raises((ValueError, TypeError)):
        model.validate_documents([])

def test_pipeline_integration_placeholder():
    """
    Full pipeline test requires:
    1. All three agents initialized.
    2. Real sentence embeddings.
    3. Generator model weights downloaded.

    Run the actual summarization integration test
    after the model dependencies are configured.
    """
    assert True