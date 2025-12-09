"""
Test Configuration and Fixtures
"""
import pytest
import os
from pathlib import Path


@pytest.fixture(scope="session")
def test_data_dir():
    """Get test data directory"""
    return Path(__file__).parent / "test_data"


@pytest.fixture(scope="session")
def sample_audio_file(test_data_dir):
    """Get sample audio file path"""
    # Would need actual audio file
    return test_data_dir / "sample_audio.wav"


@pytest.fixture(scope="session")
def sample_documents(test_data_dir):
    """Get sample documents for testing"""
    return [
        {
            "content": "Pour ouvrir un compte, vous devez présenter une pièce d'identité valide.",
            "metadata": {"source": "conditions.pdf", "page": 1}
        },
        {
            "content": "Les frais de tenue de compte sont de 5 euros par mois.",
            "metadata": {"source": "tarifs.pdf", "page": 1}
        },
        {
            "content": "Pour obtenir un crédit, vous devez avoir un revenu stable.",
            "metadata": {"source": "credits.pdf", "page": 1}
        }
    ]


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Set mock environment variables for testing"""
    monkeypatch.setenv("WHISPER_MODEL_SIZE", "tiny")
    monkeypatch.setenv("LLM_N_GPU_LAYERS", "0")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", "/tmp/test_chroma_db")


@pytest.fixture(autouse=True)
def cleanup_test_data():
    """Cleanup test data after each test"""
    yield
    # Cleanup code here
    import shutil
    test_db = Path("/tmp/test_chroma_db")
    if test_db.exists():
        shutil.rmtree(test_db)
