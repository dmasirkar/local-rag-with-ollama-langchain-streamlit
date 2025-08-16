"""Configuration settings for the RAG application."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Load environment variables (can be skipped in tests)
if not os.getenv("SKIP_DOTENV_LOAD"):
    load_dotenv()


@dataclass
class DatabaseConfig:
    """Database configuration."""

    host: str = os.getenv("DB_HOST", "localhost")
    port: int = int(os.getenv("DB_PORT", "5432"))
    database: str = os.getenv("DB_NAME", "rag_db")
    user: str = os.getenv("DB_USER", "postgres")
    password: str = os.getenv("DB_PASSWORD", "postgres")

    @property
    def connection_string(self) -> str:
        """Get PostgreSQL connection string."""
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


@dataclass
class OllamaConfig:
    """Ollama configuration."""

    base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model_name: str = os.getenv("OLLAMA_MODEL", "llama2")
    embedding_model: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")


@dataclass
class SearchConfig:
    """Web search configuration."""

    tavily_api_key: str | None = os.getenv("TAVILY_API_KEY")
    max_search_results: int = int(os.getenv("MAX_SEARCH_RESULTS", "5"))


@dataclass
class AppConfig:
    """Main application configuration."""

    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    search: SearchConfig = field(default_factory=SearchConfig)

    # Document processing
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # Vector search
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.7"))
    max_relevant_docs: int = int(os.getenv("MAX_RELEVANT_DOCS", "5"))

    # Streamlit
    page_title: str = "Local RAG with Ollama"
    page_icon: str = "🤖"
