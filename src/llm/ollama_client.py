"""Ollama LLM client for text generation and embeddings."""

import logging

import ollama
from langchain_community.llms import Ollama as LangChainOllama

from ..config import OllamaConfig

logger = logging.getLogger(__name__)


class OllamaClient:
    """Client for interacting with Ollama for LLM and embedding operations."""

    def __init__(self, config: OllamaConfig) -> None:
        """Initialize Ollama client.

        Args:
            config: Ollama configuration.
        """
        self.config = config
        self.client = ollama.Client(host=config.base_url)
        self._langchain_llm: LangChainOllama | None = None
        self._validate_connection()

    def _validate_connection(self) -> None:
        """Validate connection to Ollama server."""
        try:
            models = self.client.list()
            available_models = [model["name"] for model in models["models"]]
            logger.info(f"Connected to Ollama. Available models: {available_models}")

            if self.config.model_name not in available_models:
                logger.warning(
                    f"Model {self.config.model_name} not found. "
                    f"Available models: {available_models}"
                )

        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {e}")
            raise ConnectionError(
                f"Cannot connect to Ollama server at {self.config.base_url}"
            )

    def get_langchain_llm(self) -> LangChainOllama:
        """Get LangChain-compatible LLM instance.

        Returns:
            LangChain Ollama LLM instance.
        """
        if self._langchain_llm is None:
            self._langchain_llm = LangChainOllama(
                base_url=self.config.base_url,
                model=self.config.model_name,
                temperature=0.7,
            )
        return self._langchain_llm

    def generate_text(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> str:
        """Generate text using Ollama.

        Args:
            prompt: Input prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text.
        """
        try:
            messages = []

            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})

            messages.append({"role": "user", "content": prompt})

            options = {"temperature": temperature}
            if max_tokens:
                options["num_predict"] = max_tokens

            response = self.client.chat(
                model=self.config.model_name,
                messages=messages,
                options=options,
            )

            return response["message"]["content"]

        except Exception as e:
            logger.error(f"Failed to generate text: {e}")
            raise

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for texts.

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors.
        """
        try:
            embeddings = []

            for text in texts:
                response = self.client.embeddings(
                    model=self.config.embedding_model,
                    prompt=text,
                )
                embeddings.append(response["embedding"])

            logger.info(f"Generated embeddings for {len(texts)} texts")
            return embeddings

        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise

    def generate_single_embedding(self, text: str) -> list[float]:
        """Generate embedding for a single text.

        Args:
            text: Text to embed.

        Returns:
            Embedding vector.
        """
        return self.generate_embeddings([text])[0]

    def list_available_models(self) -> list[str]:
        """List available models.

        Returns:
            List of available model names.
        """
        try:
            models = self.client.list()
            return [model["name"] for model in models["models"]]
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            raise

    def pull_model(self, model_name: str) -> bool:
        """Pull a model from Ollama registry.

        Args:
            model_name: Name of the model to pull.

        Returns:
            True if successful, False otherwise.
        """
        try:
            logger.info(f"Pulling model {model_name}...")
            self.client.pull(model_name)
            logger.info(f"Successfully pulled model {model_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to pull model {model_name}: {e}")
            return False

    def is_model_available(self, model_name: str) -> bool:
        """Check if a model is available locally.

        Args:
            model_name: Name of the model to check.

        Returns:
            True if model is available, False otherwise.
        """
        try:
            available_models = self.list_available_models()
            return model_name in available_models
        except Exception as e:
            logger.error(f"Failed to check model availability: {e}")
            return False
