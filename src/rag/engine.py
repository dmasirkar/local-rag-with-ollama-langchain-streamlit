"""RAG engine for retrieval-augmented generation."""

import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain.schema import Document

from ..config import AppConfig
from ..database import VectorStore
from ..documents import DocumentLoader, DocumentProcessor
from ..llm import OllamaClient
from ..search import WebSearchClient

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """RAG response data class."""

    answer: str
    sources: list[dict[str, Any]]
    query: str
    used_web_search: bool
    used_documents: bool
    processing_time: float


class RAGEngine:
    """RAG engine combining document retrieval and web search."""

    def __init__(self, config: AppConfig) -> None:
        """Initialize RAG engine.

        Args:
            config: Application configuration.
        """
        self.config = config
        self.vector_store = VectorStore(config.database)
        self.document_loader = DocumentLoader()
        self.document_processor = DocumentProcessor(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        self.ollama_client = OllamaClient(config.ollama)
        self.web_search_client = WebSearchClient(config.search)

    def add_documents(
        self,
        documents: list[Document],
        source_id: str,
        source_type: str = "document",
    ) -> int:
        """Add documents to the knowledge base.

        Args:
            documents: List of documents to add.
            source_id: Identifier for the source.
            source_type: Type of source.

        Returns:
            Number of document chunks added.
        """
        try:
            # Process documents (chunk them)
            processed_docs = self.document_processor.process_documents(
                documents, source_id
            )

            if not processed_docs:
                return 0

            # Generate embeddings
            texts = [doc.page_content for doc in processed_docs]
            embeddings = self.ollama_client.generate_embeddings(texts)

            # Prepare metadata
            metadata_list = []
            for doc in processed_docs:
                metadata = doc.metadata.copy() if doc.metadata else {}
                metadata_list.append(metadata)

            # Add to vector store
            document_ids = self.vector_store.add_documents(
                texts=texts,
                embeddings=embeddings,
                metadata=metadata_list,
                source_type=source_type,
                source_id=source_id,
            )

            logger.info(f"Added {len(document_ids)} document chunks to knowledge base")
            return len(document_ids)

        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise

    def query(
        self,
        query: str,
        use_web_search: bool = True,
        use_documents: bool = True,
        max_docs: int | None = None,
        web_search_provider: str = "auto",
    ) -> RAGResponse:
        """Query the RAG system.

        Args:
            query: User query.
            use_web_search: Whether to use web search.
            use_documents: Whether to use document retrieval.
            max_docs: Maximum number of documents to retrieve.
            web_search_provider: Web search provider to use.

        Returns:
            RAG response.
        """
        import time

        start_time = time.time()

        if max_docs is None:
            max_docs = self.config.max_relevant_docs

        try:
            # Parse query for document references (# command)
            document_filter = self._extract_document_filter(query)
            clean_query = self._clean_query(query)

            # Collect context from different sources
            context_docs = []
            sources = []

            # Retrieve documents if enabled
            if use_documents:
                doc_results = self._retrieve_documents(
                    clean_query, max_docs, document_filter
                )
                context_docs.extend(doc_results)
                sources.extend(
                    [
                        {
                            "type": "document",
                            "title": doc.metadata.get("source_filename", "Document"),
                            "content": doc.page_content[:200] + "...",
                            "metadata": doc.metadata,
                        }
                        for doc, _ in doc_results
                    ]
                )

            # Perform web search if enabled
            if use_web_search:
                web_results = self._web_search(
                    clean_query, max_docs, web_search_provider
                )
                context_docs.extend([(doc, 1.0) for doc in web_results])
                sources.extend(
                    [
                        {
                            "type": "web",
                            "title": doc.metadata.get("title", "Web Result"),
                            "url": doc.metadata.get("url", ""),
                            "content": doc.page_content[:200] + "...",
                            "metadata": doc.metadata,
                        }
                        for doc in web_results
                    ]
                )

            # Generate answer
            answer = self._generate_answer(clean_query, context_docs)

            processing_time = time.time() - start_time

            return RAGResponse(
                answer=answer,
                sources=sources,
                query=query,
                used_web_search=use_web_search and len(web_results) > 0
                if use_web_search
                else False,
                used_documents=use_documents and len([d for d, _ in doc_results]) > 0
                if use_documents
                else False,
                processing_time=processing_time,
            )

        except Exception as e:
            logger.error(f"Failed to process query '{query}': {e}")
            raise

    def _extract_document_filter(self, query: str) -> str | None:
        """Extract document filter from query using # command.

        Args:
            query: User query.

        Returns:
            Document filter if found, None otherwise.
        """
        # Look for patterns like #document_name or #"document name"
        pattern = r'#(?:"([^"]+)"|(\S+))'
        match = re.search(pattern, query)
        if match:
            return match.group(1) or match.group(2)
        return None

    def _clean_query(self, query: str) -> str:
        """Clean query by removing # commands.

        Args:
            query: User query.

        Returns:
            Cleaned query.
        """
        # Remove # commands
        pattern = r'#(?:"[^"]+"|S+)\s*'
        cleaned = re.sub(pattern, "", query).strip()
        return cleaned

    def _retrieve_documents(
        self,
        query: str,
        max_docs: int,
        document_filter: str | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve relevant documents.

        Args:
            query: Search query.
            max_docs: Maximum number of documents.
            document_filter: Optional document filter.

        Returns:
            List of (document, similarity_score) tuples.
        """
        try:
            # Generate query embedding
            query_embedding = self.ollama_client.generate_single_embedding(query)

            # Search vector store
            results = self.vector_store.similarity_search(
                query_embedding=query_embedding,
                k=max_docs,
                similarity_threshold=self.config.similarity_threshold,
                source_type="document" if not document_filter else None,
            )

            # Convert to documents and filter if needed
            documents = []
            for content, similarity, metadata in results:
                if document_filter:
                    # Check if document matches filter
                    source_filename = metadata.get("source_filename", "")
                    source_id = metadata.get("source_id", "")
                    if (
                        document_filter.lower() not in source_filename.lower()
                        and document_filter.lower() not in source_id.lower()
                    ):
                        continue

                doc = Document(page_content=content, metadata=metadata)
                documents.append((doc, similarity))

            logger.info(f"Retrieved {len(documents)} relevant documents")
            return documents

        except Exception as e:
            logger.error(f"Failed to retrieve documents: {e}")
            return []

    def _web_search(
        self,
        query: str,
        max_results: int,
        provider: str = "auto",
    ) -> list[Document]:
        """Perform web search.

        Args:
            query: Search query.
            max_results: Maximum number of results.
            provider: Search provider.

        Returns:
            List of web search documents.
        """
        try:
            documents = self.web_search_client.search_to_documents(
                query=query,
                provider=provider,
                max_results=max_results,
            )

            logger.info(f"Retrieved {len(documents)} web search results")
            return documents

        except Exception as e:
            logger.error(f"Failed to perform web search: {e}")
            return []

    def _generate_answer(
        self,
        query: str,
        context_docs: list[tuple[Document, float]],
    ) -> str:
        """Generate answer using LLM.

        Args:
            query: User query.
            context_docs: List of context documents with similarity scores.

        Returns:
            Generated answer.
        """
        if not context_docs:
            # No context available, generate answer without context
            return self.ollama_client.generate_text(
                prompt=f"Please answer the following question: {query}",
                system_prompt="You are a helpful AI assistant. Provide accurate and helpful answers.",
            )

        # Prepare context
        context_parts = []
        for i, (doc, _score) in enumerate(context_docs[: self.config.max_relevant_docs]):
            source_info = ""
            if doc.metadata:
                if "source_filename" in doc.metadata:
                    source_info = f" (Source: {doc.metadata['source_filename']})"
                elif "url" in doc.metadata:
                    source_info = f" (Source: {doc.metadata['url']})"

            context_parts.append(f"[{i+1}] {doc.page_content}{source_info}")

        context = "\n\n".join(context_parts)

        # Generate prompt
        system_prompt = """You are a helpful AI assistant that answers questions based on the provided context.
Use the context information to provide accurate and relevant answers.
If the context doesn't contain enough information to answer the question completely, say so.
Always cite your sources using the reference numbers [1], [2], etc. when referring to specific information."""

        prompt = f"""Context information:
{context}

Question: {query}

Please provide a comprehensive answer based on the context information above."""

        return self.ollama_client.generate_text(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.3,  # Lower temperature for more focused answers
        )

    def delete_document_source(self, source_id: str) -> int:
        """Delete all documents from a specific source.

        Args:
            source_id: Source identifier.

        Returns:
            Number of deleted documents.
        """
        return self.vector_store.delete_documents_by_source(source_id)

    def list_document_sources(self) -> list[dict[str, Any]]:
        """List all document sources in the knowledge base.

        Returns:
            List of source information.
        """
        return self.vector_store.list_sources()

    def get_stats(self) -> dict[str, Any]:
        """Get RAG system statistics.

        Returns:
            Statistics dictionary.
        """
        return {
            "total_documents": self.vector_store.get_document_count(),
            "available_models": self.ollama_client.list_available_models(),
            "tavily_available": self.web_search_client.is_tavily_available(),
            "sources": self.list_document_sources(),
        }
