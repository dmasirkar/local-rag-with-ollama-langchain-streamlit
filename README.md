# Local RAG with Ollama, LangChain & Streamlit

A comprehensive Retrieval-Augmented Generation (RAG) application that combines local document processing with web search capabilities, powered by Ollama for local LLM inference and featuring a modern Streamlit interface.

## 🚀 Features

### 📄 Document Management
- **PDF Upload & Processing**: Upload PDF documents directly through the web interface
- **Document Library**: Manage your document collection with easy access using the `#` command
- **Intelligent Chunking**: Automatic text splitting with configurable chunk size and overlap
- **Vector Storage**: PostgreSQL with pgvector extension for efficient similarity search

### 🔍 Web Search Integration
- **Multiple Providers**: Support for DuckDuckGo and TavilySearch
- **Real-time Information**: Get up-to-date information from the web
- **Seamless Integration**: Web search results automatically integrated into responses

### 🤖 Local LLM Processing
- **Ollama Integration**: Use any Ollama-supported model locally
- **Custom Embeddings**: Generate embeddings using local models
- **Privacy-First**: All processing happens locally on your machine

### 💬 Interactive Chat Interface
- **Streamlit GUI**: Modern, responsive web interface
- **Chat History**: Persistent conversation history during sessions
- **Source Citations**: View sources and metadata for each response
- **Document References**: Use `#document_name` to query specific documents

## 🏗️ Architecture

The application follows a modular design with clear separation of concerns:

```
src/
├── config.py          # Configuration management
├── database/          # Vector storage with PostgreSQL + pgvector
├── documents/         # PDF loading and text processing
├── llm/              # Ollama LLM integration
├── rag/              # RAG engine combining retrieval and generation
├── search/           # Web search integration
└── ui/               # Streamlit user interface
```

## 📋 Prerequisites

### System Requirements
- Python 3.10 or higher
- PostgreSQL with pgvector extension
- Ollama running locally

### Dependencies
All dependencies are managed through Poetry and include:
- **LangChain**: Document processing and RAG framework
- **Streamlit**: Web interface
- **Ollama**: Local LLM inference
- **PostgreSQL + pgvector**: Vector database
- **Development Tools**: Black, isort, Ruff, MyPy, pytest

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd local-rag-with-ollama-langchain-streamlit
```

### 2. Install Poetry (if not already installed)
```bash
curl -sSL https://install.python-poetry.org | python3 -
```

### 3. Install Dependencies
```bash
poetry install
```

### 4. Setup PostgreSQL with pgvector

#### Option A: Docker (Recommended)
```bash
docker run --name rag-postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=rag_db -p 5432:5432 -d ankane/pgvector
```

#### Option B: Manual Installation
1. Install PostgreSQL
2. Install pgvector extension:
   ```bash
   # On Ubuntu/Debian
   sudo apt-get install postgresql-14-pgvector
   
   # On macOS with Homebrew
   brew install pgvector
   ```
3. Enable extension in your database:
   ```sql
   CREATE EXTENSION vector;
   ```

### 5. Install and Setup Ollama

1. Install Ollama from [ollama.ai](https://ollama.ai)
2. Pull required models:
   ```bash
   ollama pull llama2
   ollama pull nomic-embed-text
   ```

### 6. Configure Environment

Create a `.env` file in the project root:
```bash
# Database Configuration
DB_HOST=localhost
DB_PORT=5432
DB_NAME=rag_db
DB_USER=postgres
DB_PASSWORD=postgres

# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama2
OLLAMA_EMBEDDING_MODEL=nomic-embed-text

# Search Configuration (optional)
TAVILY_API_KEY=your_tavily_api_key_here
MAX_SEARCH_RESULTS=5

# RAG Configuration
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
SIMILARITY_THRESHOLD=0.7
MAX_RELEVANT_DOCS=5
```

## 🚀 Usage

### Start the Application
```bash
poetry run streamlit run app.py
```

The application will be available at `http://localhost:8501`

### Using the Interface

#### 1. Document Upload
- Use the sidebar to upload PDF documents
- Documents are automatically processed and stored in the vector database
- View your document library in the sidebar

#### 2. Chat with Your Documents
- Type questions in the chat interface
- Use `#document_name` to reference specific documents
- Example: `#research_paper.pdf What are the main findings?`

#### 3. Web Search
- Enable web search in the sidebar settings
- Choose between DuckDuckGo and Tavily providers
- Questions will automatically include relevant web results

#### 4. View Sources
- Each response includes expandable sources section
- See which documents or web pages were used
- Review processing time and metadata

### Example Queries

```
# General questions with web search
"What are the latest developments in AI?"

# Document-specific queries
"#annual_report.pdf What was the revenue growth last year?"

# Combined queries
"Compare the findings in #paper1.pdf with recent research on machine learning"

# Multi-document analysis
"Summarize the key points from #doc1.pdf and #doc2.pdf"
```

## 🧪 Development

### Code Quality Tools

The project includes comprehensive development tools:

```bash
# Format code
poetry run black src/ tests/

# Sort imports
poetry run isort src/ tests/

# Lint code
poetry run ruff check src/ tests/

# Type checking
poetry run mypy src/

# Run tests
poetry run pytest

# Run tests with coverage
poetry run pytest --cov=src --cov-report=html
```

### Running Tests

```bash
# Run all tests
poetry run pytest

# Run with coverage
poetry run pytest --cov=src

# Run specific test file
poetry run pytest tests/test_documents.py

# Run with verbose output
poetry run pytest -v
```

### Project Structure

```
local-rag-with-ollama-langchain-streamlit/
├── README.md
├── app.py                 # Main application entry point
├── pyproject.toml         # Poetry configuration and dependencies
├── src/
│   ├── __init__.py
│   ├── config.py          # Application configuration
│   ├── database/          # Vector storage implementation
│   │   ├── __init__.py
│   │   └── vector_store.py
│   ├── documents/         # Document processing
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   └── processor.py
│   ├── llm/              # Ollama integration
│   │   ├── __init__.py
│   │   └── ollama_client.py
│   ├── rag/              # RAG engine
│   │   ├── __init__.py
│   │   └── engine.py
│   ├── search/           # Web search
│   │   ├── __init__.py
│   │   └── web_search.py
│   └── ui/               # Streamlit interface
│       ├── __init__.py
│       └── app.py
└── tests/
    ├── __init__.py
    ├── conftest.py        # Pytest fixtures
    ├── test_config.py
    ├── test_documents.py
    └── test_search.py
```

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DB_HOST` | localhost | PostgreSQL host |
| `DB_PORT` | 5432 | PostgreSQL port |
| `DB_NAME` | rag_db | Database name |
| `DB_USER` | postgres | Database user |
| `DB_PASSWORD` | postgres | Database password |
| `OLLAMA_BASE_URL` | http://localhost:11434 | Ollama server URL |
| `OLLAMA_MODEL` | llama2 | LLM model name |
| `OLLAMA_EMBEDDING_MODEL` | nomic-embed-text | Embedding model |
| `TAVILY_API_KEY` | - | Tavily API key (optional) |
| `MAX_SEARCH_RESULTS` | 5 | Max web search results |
| `CHUNK_SIZE` | 1000 | Document chunk size |
| `CHUNK_OVERLAP` | 200 | Chunk overlap size |
| `SIMILARITY_THRESHOLD` | 0.7 | Vector similarity threshold |
| `MAX_RELEVANT_DOCS` | 5 | Max documents per query |

### Ollama Models

Recommended models for different use cases:

#### For Chat/Q&A:
- `llama2` (7B) - Good balance of speed and quality
- `mistral` (7B) - Fast and efficient
- `llama2:13b` - Better quality, slower

#### For Embeddings:
- `nomic-embed-text` - Optimized for text similarity
- `all-minilm` - Lightweight option

## 🐛 Troubleshooting

### Common Issues

#### 1. Database Connection Error
```
Error: Connection to database failed
```
**Solution**: Ensure PostgreSQL is running and pgvector is installed.

#### 2. Ollama Model Not Found
```
Error: Model 'llama2' not found
```
**Solution**: Pull the required models:
```bash
ollama pull llama2
ollama pull nomic-embed-text
```

#### 3. Memory Issues with Large Documents
**Solution**: Reduce `CHUNK_SIZE` and `MAX_RELEVANT_DOCS` in your configuration.

#### 4. Slow Performance
- Use smaller models for faster inference
- Increase `SIMILARITY_THRESHOLD` to return fewer results
- Optimize PostgreSQL with proper indexing

### Performance Tuning

1. **Database Optimization**:
   ```sql
   -- Tune pgvector index
   CREATE INDEX documents_embedding_idx 
   ON documents USING ivfflat (embedding vector_cosine_ops)
   WITH (lists = 100);
   ```

2. **Model Selection**:
   - Use 7B models for faster inference
   - Consider quantized versions for lower memory usage

3. **Chunk Configuration**:
   - Smaller chunks (500-800) for better precision
   - Larger chunks (1200-1500) for more context

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linting
5. Submit a pull request

### Development Setup

```bash
# Clone your fork
git clone <your-fork-url>
cd local-rag-with-ollama-langchain-streamlit

# Install development dependencies
poetry install

# Install pre-commit hooks (optional)
poetry run pre-commit install

# Run tests
poetry run pytest
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Ollama](https://ollama.ai) for local LLM inference
- [LangChain](https://langchain.com) for RAG framework
- [Streamlit](https://streamlit.io) for the web interface
- [pgvector](https://github.com/pgvector/pgvector) for vector storage
- [Poetry](https://python-poetry.org) for dependency management

## 📧 Support

For questions and support:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the configuration options

---

Built with ❤️ using Python, LangChain, Ollama, and Streamlit
