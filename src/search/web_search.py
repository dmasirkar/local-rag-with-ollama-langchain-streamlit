"""Web search client for DuckDuckGo and Tavily search."""

import logging
from dataclasses import dataclass
from typing import Any

from duckduckgo_search import DDGS
from langchain.schema import Document

from ..config import SearchConfig

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Search result data class."""

    title: str
    url: str
    content: str
    source: str
    snippet: str | None = None
    published_date: str | None = None


class WebSearchClient:
    """Web search client supporting multiple providers."""

    def __init__(self, config: SearchConfig) -> None:
        """Initialize web search client.

        Args:
            config: Search configuration.
        """
        self.config = config
        self.ddgs = DDGS()

        # Initialize Tavily if API key is provided
        self.tavily_client = None
        if config.tavily_api_key:
            try:
                from tavily import TavilyClient

                self.tavily_client = TavilyClient(api_key=config.tavily_api_key)
                logger.info("Tavily client initialized successfully")
            except ImportError:
                logger.warning("Tavily package not found. DuckDuckGo search only.")
            except Exception as e:
                logger.error(f"Failed to initialize Tavily client: {e}")

    def search_duckduckgo(
        self,
        query: str,
        max_results: int | None = None,
        region: str = "us-en",
        safesearch: str = "moderate",
    ) -> list[SearchResult]:
        """Search using DuckDuckGo.

        Args:
            query: Search query.
            max_results: Maximum number of results.
            region: Search region.
            safesearch: Safe search level.

        Returns:
            List of search results.
        """
        if max_results is None:
            max_results = self.config.max_search_results

        try:
            results = []
            ddgs_results = self.ddgs.text(
                keywords=query,
                region=region,
                safesearch=safesearch,
                max_results=max_results,
            )

            for result in ddgs_results:
                search_result = SearchResult(
                    title=result.get("title", ""),
                    url=result.get("href", ""),
                    content=result.get("body", ""),
                    snippet=result.get("body", ""),
                    source="duckduckgo",
                )
                results.append(search_result)

            logger.info(f"DuckDuckGo search found {len(results)} results for: {query}")
            return results

        except Exception as e:
            logger.error(f"DuckDuckGo search failed for '{query}': {e}")
            return []

    def search_tavily(
        self,
        query: str,
        max_results: int | None = None,
        search_depth: str = "basic",
        include_answer: bool = False,
    ) -> list[SearchResult]:
        """Search using Tavily.

        Args:
            query: Search query.
            max_results: Maximum number of results.
            search_depth: Search depth (basic or advanced).
            include_answer: Whether to include AI-generated answer.

        Returns:
            List of search results.
        """
        if not self.tavily_client:
            logger.warning("Tavily client not available, falling back to DuckDuckGo")
            return self.search_duckduckgo(query, max_results)

        if max_results is None:
            max_results = self.config.max_search_results

        try:
            response = self.tavily_client.search(
                query=query,
                max_results=max_results,
                search_depth=search_depth,
                include_answer=include_answer,
            )

            results = []
            for result in response.get("results", []):
                search_result = SearchResult(
                    title=result.get("title", ""),
                    url=result.get("url", ""),
                    content=result.get("content", ""),
                    snippet=result.get("content", "")[:200] + "..."
                    if len(result.get("content", "")) > 200
                    else result.get("content", ""),
                    published_date=result.get("published_date"),
                    source="tavily",
                )
                results.append(search_result)

            logger.info(f"Tavily search found {len(results)} results for: {query}")
            return results

        except Exception as e:
            logger.error(f"Tavily search failed for '{query}': {e}")
            # Fallback to DuckDuckGo
            return self.search_duckduckgo(query, max_results)

    def search(
        self,
        query: str,
        provider: str = "auto",
        max_results: int | None = None,
    ) -> list[SearchResult]:
        """Search using specified provider or auto-select.

        Args:
            query: Search query.
            provider: Search provider (duckduckgo, tavily, or auto).
            max_results: Maximum number of results.

        Returns:
            List of search results.
        """
        if provider == "duckduckgo":
            return self.search_duckduckgo(query, max_results)
        elif provider == "tavily":
            return self.search_tavily(query, max_results)
        elif provider == "auto":
            # Use Tavily if available, otherwise DuckDuckGo
            if self.tavily_client:
                return self.search_tavily(query, max_results)
            else:
                return self.search_duckduckgo(query, max_results)
        else:
            raise ValueError(f"Unsupported search provider: {provider}")

    def search_to_documents(
        self,
        query: str,
        provider: str = "auto",
        max_results: int | None = None,
    ) -> list[Document]:
        """Search and convert results to LangChain documents.

        Args:
            query: Search query.
            provider: Search provider.
            max_results: Maximum number of results.

        Returns:
            List of LangChain Document objects.
        """
        search_results = self.search(query, provider, max_results)

        documents = []
        for result in search_results:
            metadata = {
                "title": result.title,
                "url": result.url,
                "source": result.source,
                "search_query": query,
                "content_type": "web_search",
            }

            if result.published_date:
                metadata["published_date"] = result.published_date

            doc = Document(
                page_content=result.content,
                metadata=metadata,
            )
            documents.append(doc)

        logger.info(f"Converted {len(documents)} search results to documents")
        return documents

    def get_search_summary(self, results: list[SearchResult]) -> dict[str, Any]:
        """Get summary of search results.

        Args:
            results: List of search results.

        Returns:
            Summary dictionary.
        """
        if not results:
            return {"total_results": 0}

        sources = {}
        for result in results:
            sources[result.source] = sources.get(result.source, 0) + 1

        total_content_length = sum(len(result.content) for result in results)

        return {
            "total_results": len(results),
            "sources": sources,
            "total_content_length": total_content_length,
            "average_content_length": total_content_length // len(results),
            "urls": [result.url for result in results],
        }

    def is_tavily_available(self) -> bool:
        """Check if Tavily client is available.

        Returns:
            True if Tavily is available, False otherwise.
        """
        return self.tavily_client is not None
