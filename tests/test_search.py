"""Tests for search module."""

from unittest.mock import Mock, patch

import pytest
from langchain.schema import Document

from src.config import SearchConfig
from src.search import WebSearchClient
from src.search.web_search import SearchResult


class TestSearchResult:
    """Test cases for SearchResult data class."""

    def test_search_result_creation(self) -> None:
        """Test SearchResult creation."""
        result = SearchResult(
            title="Test Title",
            url="https://example.com",
            content="Test content",
            source="duckduckgo",
            snippet="Test snippet",
            published_date="2023-01-01",
        )

        assert result.title == "Test Title"
        assert result.url == "https://example.com"
        assert result.content == "Test content"
        assert result.source == "duckduckgo"
        assert result.snippet == "Test snippet"
        assert result.published_date == "2023-01-01"


class TestWebSearchClient:
    """Test cases for WebSearchClient."""

    def setup_method(self) -> None:
        """Setup test fixtures."""
        self.config = SearchConfig(tavily_api_key=None, max_search_results=3)
        self.client = WebSearchClient(self.config)

    def test_initialization(self) -> None:
        """Test client initialization."""
        assert self.client.config == self.config
        assert self.client.ddgs is not None

    @patch("src.search.web_search.DDGS")
    def test_search_duckduckgo_success(self, mock_ddgs_class: Mock) -> None:
        """Test successful DuckDuckGo search."""
        # Mock DDGS instance
        mock_ddgs = Mock()
        mock_ddgs.text.return_value = [
            {
                "title": "Result 1",
                "href": "https://example1.com",
                "body": "Content 1",
            },
            {
                "title": "Result 2",
                "href": "https://example2.com",
                "body": "Content 2",
            },
        ]
        mock_ddgs_class.return_value = mock_ddgs
        self.client.ddgs = mock_ddgs

        results = self.client.search_duckduckgo("test query", max_results=2)

        assert len(results) == 2
        assert results[0].title == "Result 1"
        assert results[0].url == "https://example1.com"
        assert results[0].content == "Content 1"
        assert results[0].source == "duckduckgo"
        assert results[1].title == "Result 2"

    @patch("src.search.web_search.DDGS")
    def test_search_duckduckgo_failure(self, mock_ddgs_class: Mock) -> None:
        """Test DuckDuckGo search failure."""
        mock_ddgs = Mock()
        mock_ddgs.text.side_effect = Exception("Search failed")
        mock_ddgs_class.return_value = mock_ddgs
        self.client.ddgs = mock_ddgs

        results = self.client.search_duckduckgo("test query")

        assert results == []

    def test_search_tavily_without_client(self) -> None:
        """Test Tavily search without client."""
        self.client.tavily_client = None

        with patch.object(self.client, "search_duckduckgo") as mock_ddg:
            mock_ddg.return_value = [
                SearchResult("Test", "https://example.com", "Content", "duckduckgo")
            ]

            results = self.client.search_tavily("test query")

            mock_ddg.assert_called_once_with("test query", None)
            assert len(results) == 1

    def test_search_auto_provider(self) -> None:
        """Test auto provider selection."""
        with patch.object(self.client, "search_duckduckgo") as mock_ddg:
            mock_ddg.return_value = []

            # Without Tavily client, should use DuckDuckGo
            self.client.tavily_client = None
            self.client.search("test", provider="auto")
            mock_ddg.assert_called_once()

    def test_search_unsupported_provider(self) -> None:
        """Test unsupported provider."""
        with pytest.raises(ValueError, match="Unsupported search provider"):
            self.client.search("test", provider="unsupported")

    def test_search_to_documents(self) -> None:
        """Test converting search results to documents."""
        mock_results = [
            SearchResult(
                title="Test Title",
                url="https://example.com",
                content="Test content",
                source="duckduckgo",
                published_date="2023-01-01",
            )
        ]

        with patch.object(self.client, "search") as mock_search:
            mock_search.return_value = mock_results

            documents = self.client.search_to_documents("test query")

            assert len(documents) == 1
            doc = documents[0]
            assert isinstance(doc, Document)
            assert doc.page_content == "Test content"
            assert doc.metadata["title"] == "Test Title"
            assert doc.metadata["url"] == "https://example.com"
            assert doc.metadata["source"] == "duckduckgo"
            assert doc.metadata["search_query"] == "test query"
            assert doc.metadata["published_date"] == "2023-01-01"

    def test_get_search_summary(self) -> None:
        """Test search result summary."""
        results = [
            SearchResult("Title 1", "https://example1.com", "A" * 100, "duckduckgo"),
            SearchResult("Title 2", "https://example2.com", "B" * 50, "tavily"),
            SearchResult("Title 3", "https://example3.com", "C" * 75, "duckduckgo"),
        ]

        summary = self.client.get_search_summary(results)

        assert summary["total_results"] == 3
        assert summary["sources"]["duckduckgo"] == 2
        assert summary["sources"]["tavily"] == 1
        assert summary["total_content_length"] == 225
        assert summary["average_content_length"] == 75
        assert len(summary["urls"]) == 3

    def test_get_search_summary_empty(self) -> None:
        """Test search summary for empty results."""
        summary = self.client.get_search_summary([])
        assert summary["total_results"] == 0

    def test_is_tavily_available(self) -> None:
        """Test Tavily availability check."""
        assert not self.client.is_tavily_available()

        # Mock Tavily client
        self.client.tavily_client = Mock()
        assert self.client.is_tavily_available()
