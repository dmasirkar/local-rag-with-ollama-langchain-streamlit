#!/bin/bash
# Setup script for Local RAG application

set -e

echo "🚀 Setting up Local RAG with Ollama..."

# Check if Poetry is installed
if ! command -v poetry &> /dev/null; then
    echo "❌ Poetry is not installed. Please install Poetry first:"
    echo "curl -sSL https://install.python-poetry.org | python3 -"
    exit 1
fi

# Install dependencies
echo "📦 Installing Python dependencies..."
poetry install

# Check if .env file exists
if [ ! -f .env ]; then
    echo "⚙️ Creating .env file from template..."
    cp env_template .env
    echo "✅ Created .env file. Please update it with your configuration."
fi

# Check if Docker is available for PostgreSQL
if command -v docker &> /dev/null; then
    echo "🐳 Docker found. You can start PostgreSQL with:"
    echo "docker run --name rag-postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=rag_db -p 5432:5432 -d ankane/pgvector"
else
    echo "⚠️  Docker not found. Please install PostgreSQL with pgvector extension manually."
fi

# Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    echo "❌ Ollama is not installed. Please install Ollama from https://ollama.ai"
    echo "After installation, run:"
    echo "ollama pull llama2"
    echo "ollama pull nomic-embed-text"
else
    echo "🤖 Ollama found. Pulling required models..."
    ollama pull llama2
    ollama pull nomic-embed-text
    echo "✅ Models downloaded successfully!"
fi

echo "✅ Setup complete! To start the application, run:"
echo "poetry run streamlit run app.py"
