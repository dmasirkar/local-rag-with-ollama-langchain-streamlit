.PHONY: help setup install run test format lint typecheck coverage clean dev-all

help:
	@echo "Local RAG with Ollama - Development Commands"
	@echo ""
	@echo "Setup Commands:"
	@echo "  setup      - Complete project setup"
	@echo "  install    - Install dependencies with Poetry"
	@echo ""
	@echo "Development Commands:"
	@echo "  run        - Start the Streamlit application"
	@echo "  test       - Run tests"
	@echo "  format     - Format code with Black and isort"
	@echo "  lint       - Run linting with Ruff"
	@echo "  typecheck  - Run type checking with MyPy"
	@echo "  coverage   - Run tests with coverage report"
	@echo "  dev-all    - Run all development checks"
	@echo ""
	@echo "Utility Commands:"
	@echo "  clean      - Clean temporary files and caches"

setup:
	@echo "🚀 Running complete setup..."
	@chmod +x scripts/setup.sh
	@./scripts/setup.sh

install:
	@echo "📦 Installing dependencies..."
	@poetry install

run:
	@echo "🚀 Starting Streamlit application..."
	@poetry run streamlit run app.py

test:
	@echo "🧪 Running tests..."
	@poetry run pytest -v

format:
	@echo "🎨 Formatting code..."
	@poetry run black src/ tests/
	@poetry run isort src/ tests/

lint:
	@echo "🔍 Running linting..."
	@poetry run ruff check src/ tests/

typecheck:
	@echo "🔍 Running type checking..."
	@poetry run mypy src/

coverage:
	@echo "📊 Running tests with coverage..."
	@poetry run pytest --cov=src --cov-report=term-missing --cov-report=html

dev-all:
	@echo "🔧 Running all development checks..."
	@$(MAKE) format
	@$(MAKE) lint
	@$(MAKE) typecheck
	@$(MAKE) test
	@echo "✅ All checks completed!"

clean:
	@echo "🧹 Cleaning temporary files..."
	@find . -type f -name "*.pyc" -delete
	@find . -type d -name "__pycache__" -delete
	@find . -type d -name "*.egg-info" -exec rm -rf {} +
	@rm -rf .pytest_cache/
	@rm -rf .mypy_cache/
	@rm -rf htmlcov/
	@rm -rf dist/
	@rm -rf build/
	@echo "✅ Cleanup complete!"
