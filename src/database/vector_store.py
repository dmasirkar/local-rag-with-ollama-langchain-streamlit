"""Vector store implementation using PostgreSQL with pgvector."""

import logging
from typing import Any

import psycopg2
from pgvector.psycopg2 import register_vector
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ..config import DatabaseConfig

logger = logging.getLogger(__name__)


class VectorStore:
    """Vector store for document embeddings using PostgreSQL with pgvector."""

    def __init__(self, config: DatabaseConfig) -> None:
        """Initialize vector store.

        Args:
            config: Database configuration.
        """
        self.config = config
        self.engine = create_engine(config.connection_string)
        self.SessionLocal = sessionmaker(bind=self.engine)
        self._setup_database()

    def _setup_database(self) -> None:
        """Setup database with pgvector extension and tables."""
        try:
            with psycopg2.connect(self.config.connection_string) as conn:
                register_vector(conn)
                with conn.cursor() as cur:
                    # Enable pgvector extension
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")

                    # Create documents table
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS documents (
                            id SERIAL PRIMARY KEY,
                            content TEXT NOT NULL,
                            metadata JSONB DEFAULT '{}',
                            embedding VECTOR(384),  -- Adjust dimension based on your model
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                            source_type VARCHAR(50),
                            source_id VARCHAR(255)
                        )
                    """
                    )

                    # Create index for vector similarity search
                    cur.execute(
                        """
                        CREATE INDEX IF NOT EXISTS documents_embedding_idx
                        ON documents USING ivfflat (embedding vector_cosine_ops)
                        WITH (lists = 100)
                    """
                    )

                    conn.commit()
                    logger.info("Database setup completed successfully")

        except Exception as e:
            logger.error(f"Failed to setup database: {e}")
            raise

    def add_documents(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        metadata: list[dict[str, Any]] | None = None,
        source_type: str = "document",
        source_id: str | None = None,
    ) -> list[int]:
        """Add documents with embeddings to the vector store.

        Args:
            texts: List of document texts.
            embeddings: List of embedding vectors.
            metadata: Optional metadata for each document.
            source_type: Type of source (document, web, etc.).
            source_id: Identifier for the source.

        Returns:
            List of document IDs.
        """
        if len(texts) != len(embeddings):
            raise ValueError("Number of texts and embeddings must match")

        if metadata is None:
            metadata = [{}] * len(texts)

        document_ids = []

        try:
            with psycopg2.connect(self.config.connection_string) as conn:
                register_vector(conn)
                with conn.cursor() as cur:
                    for _i, (text, embedding, meta) in enumerate(
                        zip(texts, embeddings, metadata, strict=False)
                    ):
                        cur.execute(
                            """
                            INSERT INTO documents (content, metadata, embedding, source_type, source_id)
                            VALUES (%s, %s, %s, %s, %s)
                            RETURNING id
                        """,
                            (text, meta, embedding, source_type, source_id),
                        )

                        doc_id = cur.fetchone()[0]
                        document_ids.append(doc_id)

                    conn.commit()
                    logger.info(f"Added {len(document_ids)} documents to vector store")

        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise

        return document_ids

    def similarity_search(
        self,
        query_embedding: list[float],
        k: int = 5,
        similarity_threshold: float = 0.7,
        source_type: str | None = None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        """Search for similar documents.

        Args:
            query_embedding: Query embedding vector.
            k: Number of results to return.
            similarity_threshold: Minimum similarity threshold.
            source_type: Optional filter by source type.

        Returns:
            List of (text, similarity_score, metadata) tuples.
        """
        try:
            with psycopg2.connect(self.config.connection_string) as conn:
                register_vector(conn)
                with conn.cursor() as cur:
                    base_query = """
                        SELECT content, 1 - (embedding <=> %s) as similarity, metadata
                        FROM documents
                        WHERE 1 - (embedding <=> %s) > %s
                    """
                    params = [query_embedding, query_embedding, similarity_threshold]

                    if source_type:
                        base_query += " AND source_type = %s"
                        params.append(source_type)

                    base_query += " ORDER BY similarity DESC LIMIT %s"
                    params.append(k)

                    cur.execute(base_query, params)
                    results = cur.fetchall()

                    logger.info(f"Found {len(results)} similar documents")
                    return [
                        (content, float(similarity), metadata)
                        for content, similarity, metadata in results
                    ]

        except Exception as e:
            logger.error(f"Failed to search documents: {e}")
            raise

    def delete_documents_by_source(
        self, source_id: str, source_type: str = "document"
    ) -> int:
        """Delete documents by source.

        Args:
            source_id: Source identifier.
            source_type: Type of source.

        Returns:
            Number of deleted documents.
        """
        try:
            with psycopg2.connect(self.config.connection_string) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        DELETE FROM documents
                        WHERE source_id = %s AND source_type = %s
                    """,
                        (source_id, source_type),
                    )

                    deleted_count = cur.rowcount
                    conn.commit()
                    logger.info(
                        f"Deleted {deleted_count} documents from source {source_id}"
                    )
                    return deleted_count

        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            raise

    def get_document_count(self) -> int:
        """Get total document count.

        Returns:
            Number of documents in the store.
        """
        try:
            with psycopg2.connect(self.config.connection_string) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM documents")
                    count = cur.fetchone()[0]
                    return count

        except Exception as e:
            logger.error(f"Failed to get document count: {e}")
            raise

    def list_sources(self) -> list[dict[str, Any]]:
        """List all document sources.

        Returns:
            List of source information.
        """
        try:
            with psycopg2.connect(self.config.connection_string) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT source_type, source_id, COUNT(*) as doc_count, MAX(created_at) as last_updated
                        FROM documents
                        WHERE source_id IS NOT NULL
                        GROUP BY source_type, source_id
                        ORDER BY last_updated DESC
                    """
                    )

                    results = cur.fetchall()
                    return [
                        {
                            "source_type": source_type,
                            "source_id": source_id,
                            "doc_count": doc_count,
                            "last_updated": last_updated,
                        }
                        for source_type, source_id, doc_count, last_updated in results
                    ]

        except Exception as e:
            logger.error(f"Failed to list sources: {e}")
            raise
