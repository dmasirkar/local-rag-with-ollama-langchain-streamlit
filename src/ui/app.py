"""Streamlit application for RAG system."""

import logging
from typing import Any

import streamlit as st

from ..config import AppConfig
from ..rag import RAGEngine

logger = logging.getLogger(__name__)


class StreamlitApp:
    """Streamlit application for the RAG system."""

    def __init__(self) -> None:
        """Initialize Streamlit app."""
        self.config = AppConfig()

        # Initialize session state
        if "rag_engine" not in st.session_state:
            st.session_state.rag_engine = None
        if "messages" not in st.session_state:
            st.session_state.messages = []
        if "document_sources" not in st.session_state:
            st.session_state.document_sources = []

    def initialize_rag_engine(self) -> bool:
        """Initialize RAG engine.

        Returns:
            True if successful, False otherwise.
        """
        try:
            if st.session_state.rag_engine is None:
                with st.spinner("Initializing RAG engine..."):
                    st.session_state.rag_engine = RAGEngine(self.config)
                    st.session_state.document_sources = (
                        st.session_state.rag_engine.list_document_sources()
                    )
                st.success("RAG engine initialized successfully!")
            return True
        except Exception as e:
            st.error(f"Failed to initialize RAG engine: {e}")
            logger.error(f"Failed to initialize RAG engine: {e}")
            return False

    def render_sidebar(self) -> dict[str, Any]:
        """Render sidebar with settings and document management.

        Returns:
            Dictionary of settings.
        """
        with st.sidebar:
            st.header("⚙️ Settings")

            # RAG Settings
            st.subheader("RAG Configuration")
            use_documents = st.checkbox("Use Documents", value=True)
            use_web_search = st.checkbox("Use Web Search", value=True)

            web_search_provider = st.selectbox(
                "Web Search Provider",
                options=["auto", "duckduckgo", "tavily"],
                index=0,
            )

            max_docs = st.slider(
                "Max Documents",
                min_value=1,
                max_value=10,
                value=self.config.max_relevant_docs,
            )

            st.divider()

            # Document Management
            st.subheader("📚 Document Library")

            # File upload
            uploaded_files = st.file_uploader(
                "Upload PDF Documents",
                type=["pdf"],
                accept_multiple_files=True,
                help="Upload PDF documents to add to your knowledge base",
            )

            if uploaded_files:
                if st.button("Add Documents"):
                    self.process_uploaded_files(uploaded_files)

            # Display document sources
            if st.session_state.document_sources:
                st.subheader("📖 Available Documents")
                for source in st.session_state.document_sources:
                    with st.expander(
                        f"{source['source_id']} ({source['doc_count']} chunks)"
                    ):
                        st.write(f"**Type:** {source['source_type']}")
                        st.write(f"**Last Updated:** {source['last_updated']}")
                        if st.button("Delete", key=f"delete_{source['source_id']}"):
                            self.delete_document_source(source["source_id"])

            st.divider()

            # System Stats
            if st.button("🔄 Refresh Stats"):
                self.display_system_stats()

            return {
                "use_documents": use_documents,
                "use_web_search": use_web_search,
                "web_search_provider": web_search_provider,
                "max_docs": max_docs,
            }

    def process_uploaded_files(self, uploaded_files: list[Any]) -> None:
        """Process uploaded files.

        Args:
            uploaded_files: List of uploaded files.
        """
        if not st.session_state.rag_engine:
            st.error("RAG engine not initialized")
            return

        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            total_files = len(uploaded_files)
            total_chunks = 0

            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing {uploaded_file.name}...")

                # Load document from bytes
                documents = st.session_state.rag_engine.document_loader.load_from_bytes(
                    uploaded_file.getvalue(), uploaded_file.name, "pdf"
                )

                # Add to knowledge base
                chunks_added = st.session_state.rag_engine.add_documents(
                    documents=documents,
                    source_id=uploaded_file.name,
                    source_type="document",
                )

                total_chunks += chunks_added
                progress_bar.progress((i + 1) / total_files)

            # Refresh document sources
            st.session_state.document_sources = (
                st.session_state.rag_engine.list_document_sources()
            )

            status_text.text("")
            progress_bar.empty()
            st.success(
                f"Successfully added {total_files} documents ({total_chunks} chunks) to knowledge base!"
            )

        except Exception as e:
            st.error(f"Failed to process documents: {e}")
            logger.error(f"Failed to process documents: {e}")

    def delete_document_source(self, source_id: str) -> None:
        """Delete a document source.

        Args:
            source_id: Source ID to delete.
        """
        if not st.session_state.rag_engine:
            st.error("RAG engine not initialized")
            return

        try:
            deleted_count = st.session_state.rag_engine.delete_document_source(
                source_id
            )
            st.session_state.document_sources = (
                st.session_state.rag_engine.list_document_sources()
            )
            st.success(f"Deleted {deleted_count} chunks from {source_id}")
        except Exception as e:
            st.error(f"Failed to delete source: {e}")
            logger.error(f"Failed to delete source {source_id}: {e}")

    def display_system_stats(self) -> None:
        """Display system statistics."""
        if not st.session_state.rag_engine:
            return

        try:
            stats = st.session_state.rag_engine.get_stats()

            with st.sidebar:
                st.subheader("📊 System Statistics")
                st.metric("Total Documents", stats["total_documents"])
                st.metric("Document Sources", len(stats["sources"]))
                st.write(
                    f"**Available Models:** {', '.join(stats['available_models'])}"
                )
                st.write(
                    f"**Tavily Available:** {'✅' if stats['tavily_available'] else '❌'}"
                )

        except Exception as e:
            st.error(f"Failed to get stats: {e}")

    def render_chat_interface(self, settings: dict[str, Any]) -> None:
        """Render main chat interface.

        Args:
            settings: Chat settings from sidebar.
        """
        st.header("💬 RAG Chat Assistant")

        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    st.markdown(message["content"])

                    # Display sources if available
                    if "sources" in message and message["sources"]:
                        with st.expander("📚 Sources"):
                            for i, source in enumerate(message["sources"]):
                                st.write(f"**[{i+1}] {source['title']}**")
                                if source["type"] == "web" and source.get("url"):
                                    st.write(f"🔗 {source['url']}")
                                st.write(source["content"])
                                st.divider()

                    # Display metadata
                    if "metadata" in message:
                        metadata = message["metadata"]
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric(
                                "Processing Time",
                                f"{metadata.get('processing_time', 0):.2f}s",
                            )
                        with col2:
                            st.metric(
                                "Used Docs",
                                "✅" if metadata.get("used_documents") else "❌",
                            )
                        with col3:
                            st.metric(
                                "Used Web",
                                "✅" if metadata.get("used_web_search") else "❌",
                            )
                else:
                    st.markdown(message["content"])

        # Chat input
        if prompt := st.chat_input(
            "Ask a question (use # to reference specific documents)"
        ):
            self.handle_user_input(prompt, settings)

    def handle_user_input(self, prompt: str, settings: dict[str, Any]) -> None:
        """Handle user input and generate response.

        Args:
            prompt: User input.
            settings: Chat settings.
        """
        if not st.session_state.rag_engine:
            st.error("RAG engine not initialized")
            return

        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.rag_engine.query(
                        query=prompt,
                        use_web_search=settings["use_web_search"],
                        use_documents=settings["use_documents"],
                        max_docs=settings["max_docs"],
                        web_search_provider=settings["web_search_provider"],
                    )

                    # Display response
                    st.markdown(response.answer)

                    # Display sources
                    if response.sources:
                        with st.expander("📚 Sources"):
                            for i, source in enumerate(response.sources):
                                st.write(f"**[{i+1}] {source['title']}**")
                                if source["type"] == "web" and source.get("url"):
                                    st.write(f"🔗 {source['url']}")
                                st.write(source["content"])
                                st.divider()

                    # Display metadata
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Processing Time", f"{response.processing_time:.2f}s")
                    with col2:
                        st.metric("Used Docs", "✅" if response.used_documents else "❌")
                    with col3:
                        st.metric("Used Web", "✅" if response.used_web_search else "❌")

                    # Add assistant message to chat
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response.answer,
                            "sources": response.sources,
                            "metadata": {
                                "processing_time": response.processing_time,
                                "used_documents": response.used_documents,
                                "used_web_search": response.used_web_search,
                            },
                        }
                    )

                except Exception as e:
                    error_msg = f"Failed to generate response: {e}"
                    st.error(error_msg)
                    logger.error(error_msg)

                    # Add error message to chat
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": error_msg,
                        }
                    )

    def render_help_section(self) -> None:
        """Render help section."""
        with st.expander("ℹ️ How to use this app"):
            st.markdown(
                """
            ### Features:

            **📄 Document Upload**
            - Upload PDF documents using the sidebar
            - Documents are processed and added to your knowledge base
            - Use the `#document_name` syntax to reference specific documents in your queries

            **🔍 Web Search**
            - Enable web search to get real-time information
            - Choose between DuckDuckGo and Tavily search providers
            - Web results are automatically integrated into responses

            **💬 Chat Interface**
            - Ask questions in natural language
            - View sources and metadata for each response
            - Chat history is maintained during your session

            ### Example Queries:
            - "What is machine learning?"
            - "#my_document.pdf What are the key findings?"
            - "Latest news about AI developments"
            - "Explain the concept mentioned in #research_paper.pdf"

            ### Tips:
            - Use the `#` command to reference specific documents
            - Enable both document search and web search for comprehensive answers
            - Check the sources to verify information
            """
            )

    def run(self) -> None:
        """Run the Streamlit application."""
        st.set_page_config(
            page_title=self.config.page_title,
            page_icon=self.config.page_icon,
            layout="wide",
            initial_sidebar_state="expanded",
        )

        st.title(f"{self.config.page_icon} {self.config.page_title}")

        # Initialize RAG engine
        if not self.initialize_rag_engine():
            st.stop()

        # Render help section
        self.render_help_section()

        # Render sidebar and get settings
        settings = self.render_sidebar()

        # Render main chat interface
        self.render_chat_interface(settings)
