"""Tests for document processing modules."""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain.schema import Document

from src.documents import DocumentLoader, DocumentProcessor


class TestDocumentLoader:
    """Test cases for DocumentLoader."""

    def setup_method(self) -> None:
        """Setup test fixtures."""
        self.loader = DocumentLoader()

    def test_supported_extensions(self) -> None:
        """Test supported file extensions."""
        assert ".pdf" in self.loader.supported_extensions

    def test_is_supported_file(self) -> None:
        """Test file support checking."""
        assert self.loader.is_supported_file("test.pdf")
        assert self.loader.is_supported_file("document.PDF")
        assert not self.loader.is_supported_file("test.txt")
        assert not self.loader.is_supported_file("document.docx")

    def test_load_from_file_not_found(self) -> None:
        """Test loading non-existent file."""
        with pytest.raises(FileNotFoundError):
            self.loader.load_from_file(Path("nonexistent.pdf"))

    def test_load_from_file_unsupported(self) -> None:
        """Test loading unsupported file format."""
        with tempfile.NamedTemporaryFile(suffix=".txt") as tmp:
            with pytest.raises(ValueError, match="Unsupported file format"):
                self.loader.load_from_file(Path(tmp.name))

    @patch("src.documents.loader.PyPDFLoader")
    def test_load_pdf_success(self, mock_pdf_loader: Mock) -> None:
        """Test successful PDF loading."""
        # Mock PyPDFLoader
        mock_loader_instance = Mock()
        mock_documents = [
            Document(page_content="Page 1 content", metadata={"page": 1}),
            Document(page_content="Page 2 content", metadata={"page": 2}),
        ]
        mock_loader_instance.load.return_value = mock_documents
        mock_pdf_loader.return_value = mock_loader_instance

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            documents = self.loader.load_from_file(tmp_path)

            assert len(documents) == 2
            assert documents[0].page_content == "Page 1 content"
            assert documents[1].page_content == "Page 2 content"

            # Check metadata was added
            for i, doc in enumerate(documents):
                assert doc.metadata["source_file"] == str(tmp_path)
                assert doc.metadata["page_number"] == i + 1
                assert doc.metadata["total_pages"] == 2
                assert "file_size" in doc.metadata

        finally:
            tmp_path.unlink()

    def test_load_from_bytes(self) -> None:
        """Test loading from bytes."""
        with patch.object(self.loader, "load_from_file") as mock_load:
            mock_documents = [Document(page_content="Test content")]
            mock_load.return_value = mock_documents

            result = self.loader.load_from_bytes(b"fake pdf content", "test.pdf", "pdf")

            assert len(result) == 1
            assert result[0].metadata["source_filename"] == "test.pdf"
            assert result[0].metadata["file_type"] == "pdf"

    def test_get_document_info(self) -> None:
        """Test document information extraction."""
        documents = [
            Document(
                page_content="Short content", metadata={"source_file": "test1.pdf"}
            ),
            Document(
                page_content="Much longer content here",
                metadata={"source_file": "test2.pdf"},
            ),
        ]

        info = self.loader.get_document_info(documents)

        assert info["total_documents"] == 2
        assert info["total_characters"] == 37
        assert info["total_sources"] == 2
        assert info["average_chars_per_doc"] == 18
        assert "test1.pdf" in info["sources"]
        assert "test2.pdf" in info["sources"]

    def test_get_document_info_empty(self) -> None:
        """Test document information for empty list."""
        info = self.loader.get_document_info([])
        assert info["total_documents"] == 0
        assert info["total_characters"] == 0


class TestDocumentProcessor:
    """Test cases for DocumentProcessor."""

    def setup_method(self) -> None:
        """Setup test fixtures."""
        self.processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)

    def test_initialization(self) -> None:
        """Test processor initialization."""
        assert self.processor.chunk_size == 100
        assert self.processor.chunk_overlap == 20
        assert self.processor.text_splitter is not None

    def test_clean_text(self) -> None:
        """Test text cleaning."""
        dirty_text = "  Extra   spaces  \n\n  and\tnewlines  \x00\ufeff  "
        clean_text = self.processor.clean_text(dirty_text)
        assert clean_text == "Extra spaces and newlines"

    def test_generate_chunk_id(self) -> None:
        """Test chunk ID generation."""
        chunk_id = self.processor._generate_chunk_id("test content")
        assert isinstance(chunk_id, str)
        assert len(chunk_id) == 16

        # Same content should generate same ID
        chunk_id2 = self.processor._generate_chunk_id("test content")
        assert chunk_id == chunk_id2

        # Different content should generate different ID
        chunk_id3 = self.processor._generate_chunk_id("different content")
        assert chunk_id != chunk_id3

    def test_process_documents(self) -> None:
        """Test document processing."""
        documents = [
            Document(
                page_content="A" * 150,  # Long enough to be split
                metadata={"source": "test1"},
            ),
            Document(
                page_content="B" * 80,  # Short enough to stay as one chunk
                metadata={"source": "test2"},
            ),
        ]

        processed = self.processor.process_documents(documents, "test_source")

        # Should have more chunks than original documents due to splitting
        assert len(processed) >= len(documents)

        # Check metadata was added
        for chunk in processed:
            assert "chunk_index" in chunk.metadata
            assert "chunk_size" in chunk.metadata
            assert "chunk_id" in chunk.metadata
            assert chunk.metadata["source_id"] == "test_source"

    def test_process_documents_empty(self) -> None:
        """Test processing empty document list."""
        result = self.processor.process_documents([])
        assert result == []

    def test_extract_metadata(self) -> None:
        """Test metadata extraction."""
        document = Document(
            page_content="Test content with multiple words\nand some lines",
            metadata={"existing": "metadata"},
        )

        metadata = self.processor.extract_metadata(document)

        assert metadata["existing"] == "metadata"
        assert metadata["content_length"] == len(document.page_content)
        assert metadata["word_count"] == 8
        assert metadata["line_count"] == 2

    def test_merge_chunks(self) -> None:
        """Test chunk merging."""
        chunks = [
            Document(
                page_content="First chunk",
                metadata={"chunk_index": 0, "source": "test"},
            ),
            Document(
                page_content="Second chunk",
                metadata={"chunk_index": 1, "source": "test"},
            ),
        ]

        merged = self.processor.merge_chunks(chunks)

        assert "First chunk" in merged.page_content
        assert "Second chunk" in merged.page_content
        assert merged.metadata["merged_from_chunks"] == 2
        assert merged.metadata["source"] == "test"

    def test_merge_chunks_empty(self) -> None:
        """Test merging empty chunk list."""
        merged = self.processor.merge_chunks([])
        assert merged.page_content == ""
        assert merged.metadata == {}

    def test_merge_chunks_max_length(self) -> None:
        """Test chunk merging with max length."""
        chunks = [
            Document(page_content="A" * 50, metadata={"chunk_index": 0}),
            Document(page_content="B" * 50, metadata={"chunk_index": 1}),
        ]

        merged = self.processor.merge_chunks(chunks, max_length=60)

        # Should be truncated to fit max_length
        assert len(merged.page_content) <= 60
        assert "A" * 50 in merged.page_content
        assert "B" * 9 in merged.page_content  # Truncated (60 - 50 A's - 1 newline = 9 B's)

    def test_get_processing_stats(self) -> None:
        """Test processing statistics."""
        documents = [
            Document(page_content="A" * 100),
            Document(page_content="B" * 50),
            Document(page_content="C" * 75),
        ]

        stats = self.processor.get_processing_stats(documents)

        assert stats["total_chunks"] == 3
        assert stats["total_characters"] == 225
        assert stats["average_chunk_size"] == 75
        assert stats["min_chunk_size"] == 50
        assert stats["max_chunk_size"] == 100
        assert stats["configured_chunk_size"] == 100
        assert stats["configured_overlap"] == 20

    def test_get_processing_stats_empty(self) -> None:
        """Test processing statistics for empty list."""
        stats = self.processor.get_processing_stats([])
        assert stats["total_chunks"] == 0
