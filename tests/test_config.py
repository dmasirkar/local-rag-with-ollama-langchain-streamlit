"""Tests for configuration module."""

import os
from unittest.mock import patch

from src.config import AppConfig, DatabaseConfig, OllamaConfig, SearchConfig


class TestDatabaseConfig:
    """Test cases for DatabaseConfig."""

    def test_default_values(self) -> None:
        """Test default configuration values."""
        config = DatabaseConfig()
        assert config.host == "localhost"
        assert config.port == 5432
        assert config.database == "rag_db"
        assert config.user == "rag"
        assert config.password == "ragapp"

    @patch.dict(
        os.environ,
        {
            "DB_HOST": "localhost",
            "DB_PORT": "5432",
            "DB_NAME": "rag_db",
            "DB_USER": "rag",
            "DB_PASSWORD": "ragapp",
        },
    )
    def test_environment_variables(self) -> None:
        """Test configuration from environment variables."""
        config = DatabaseConfig()
        assert config.host == "localhost"
        assert config.port == 5432
        assert config.database == "rag_db"
        assert config.user == "rag"
        assert config.password == "ragapp"

    def test_connection_string(self) -> None:
        """Test connection string generation."""
        config = DatabaseConfig(
            host="localhost",
            port=5432,
            database="rag_db",
            user="rag",
            password="ragapp",
        )
        expected = "postgresql://rag:ragapp@localhost:5432/rag_db"
        assert config.connection_string == expected


class TestOllamaConfig:
    """Test cases for OllamaConfig."""

    def test_default_values(self) -> None:
        """Test default configuration values."""
        config = OllamaConfig()
        assert config.base_url == "http://localhost:11434"
        assert config.model_name == "llama3.2"
        assert config.embedding_model == "nomic-embed-text"

    @patch.dict(
        os.environ,
        {
            "OLLAMA_BASE_URL": "http://localhost:11434",
            "OLLAMA_MODEL": "llama3.2",
            "OLLAMA_EMBEDDING_MODEL": "nomic-embed-text",
        },
    )
    def test_environment_variables(self) -> None:
        """Test configuration from environment variables."""
        config = OllamaConfig()
        assert config.base_url == "http://localhost:11434"
        assert config.model_name == "llama3.2"
        assert config.embedding_model == "nomic-embed-text"


class TestSearchConfig:
    """Test cases for SearchConfig."""

    def test_default_values(self) -> None:
        """Test default configuration values."""
        config = SearchConfig()
        assert config.tavily_api_key == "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"
        assert config.max_search_results == 5

    @patch.dict(
        os.environ,
        {
            "TAVILY_API_KEY": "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",
            "MAX_SEARCH_RESULTS": "5",
        },
    )
    def test_environment_variables(self) -> None:
        """Test configuration from environment variables."""
        config = SearchConfig()
        assert config.tavily_api_key == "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"
        assert config.max_search_results == 5


class TestAppConfig:
    """Test cases for AppConfig."""

    def test_default_values(self) -> None:
        """Test default configuration values."""
        config = AppConfig()
        assert isinstance(config.database, DatabaseConfig)
        assert isinstance(config.ollama, OllamaConfig)
        assert isinstance(config.search, SearchConfig)
        assert config.chunk_size == 1000
        assert config.chunk_overlap == 200
        assert config.similarity_threshold == 0.7
        assert config.max_relevant_docs == 5
        assert config.page_title == "Local RAG with Ollama"
        assert config.page_icon == "🤖"

    @patch.dict(
        os.environ,
        {
            "CHUNK_SIZE": "1000",
            "CHUNK_OVERLAP": "200",
            "SIMILARITY_THRESHOLD": "0.7",
            "MAX_RELEVANT_DOCS": "5",
        },
    )
    def test_environment_variables(self) -> None:
        """Test configuration from environment variables."""
        config = AppConfig()
        assert config.chunk_size == 1000
        assert config.chunk_overlap == 200
        assert config.similarity_threshold == 0.7
        assert config.max_relevant_docs == 5
