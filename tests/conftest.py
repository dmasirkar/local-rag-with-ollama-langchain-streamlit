"""Pytest configuration and fixtures."""

import tempfile
from collections.abc import Generator
from pathlib import Path

import pytest
from langchain.schema import Document

from src.config import AppConfig, DatabaseConfig, OllamaConfig, SearchConfig


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create temporary directory for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_documents() -> list[Document]:
    """Create sample documents for testing."""
    return [
        Document(
            page_content="This is the first test document with some content.",
            metadata={"source": "test1.pdf", "page": 1},
        ),
        Document(
            page_content="This is the second test document with different content.",
            metadata={"source": "test2.pdf", "page": 1},
        ),
        Document(
            page_content="This is a longer test document with much more content that should be useful for testing various aspects of the system.",
            metadata={"source": "test3.pdf", "page": 1},
        ),
    ]


@pytest.fixture
def test_database_config() -> DatabaseConfig:
    """Create test database configuration."""
    return DatabaseConfig(
        host="localhost",
        port=5432,
        database="test_rag_db",
        user="test_user",
        password="test_password",
    )


@pytest.fixture
def test_ollama_config() -> OllamaConfig:
    """Create test Ollama configuration."""
    return OllamaConfig(
        base_url="http://localhost:11434",
        model_name="test-model",
        embedding_model="test-embed-model",
    )


@pytest.fixture
def test_search_config() -> SearchConfig:
    """Create test search configuration."""
    return SearchConfig(
        tavily_api_key="test-api-key",
        max_search_results=3,
    )


@pytest.fixture
def test_app_config(
    test_database_config: DatabaseConfig,
    test_ollama_config: OllamaConfig,
    test_search_config: SearchConfig,
) -> AppConfig:
    """Create test application configuration."""
    config = AppConfig()
    config.database = test_database_config
    config.ollama = test_ollama_config
    config.search = test_search_config
    config.chunk_size = 500
    config.chunk_overlap = 100
    config.similarity_threshold = 0.8
    config.max_relevant_docs = 3
    return config


@pytest.fixture
def mock_embeddings() -> list[list[float]]:
    """Create mock embeddings for testing."""
    return [
        [0.1, 0.2, 0.3, 0.4, 0.5] * 77,  # 385 dimensions
        [0.2, 0.3, 0.4, 0.5, 0.6] * 77,
        [0.3, 0.4, 0.5, 0.6, 0.7] * 77,
    ]
