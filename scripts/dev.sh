#!/bin/bash
# Development utilities script

set -e

function show_help() {
    echo "Development utilities for Local RAG application"
    echo ""
    echo "Usage: ./scripts/dev.sh COMMAND"
    echo ""
    echo "Commands:"
    echo "  format     Format code with Black and isort"
    echo "  lint       Run linting with Ruff"
    echo "  typecheck  Run type checking with MyPy"
    echo "  test       Run tests with pytest"
    echo "  coverage   Run tests with coverage report"
    echo "  all        Run all checks (format, lint, typecheck, test)"
    echo "  help       Show this help message"
}

function format_code() {
    echo "🎨 Formatting code..."
    poetry run black src/ tests/
    poetry run isort src/ tests/
    echo "✅ Code formatted!"
}

function lint_code() {
    echo "🔍 Linting code..."
    poetry run ruff check src/ tests/
    echo "✅ Linting complete!"
}

function typecheck_code() {
    echo "🔍 Type checking..."
    poetry run mypy src/
    echo "✅ Type checking complete!"
}

function run_tests() {
    echo "🧪 Running tests..."
    poetry run pytest -v
    echo "✅ Tests complete!"
}

function run_coverage() {
    echo "🧪 Running tests with coverage..."
    poetry run pytest --cov=src --cov-report=term-missing --cov-report=html
    echo "✅ Coverage report generated!"
    echo "📊 Open htmlcov/index.html to view detailed coverage report"
}

function run_all() {
    format_code
    lint_code
    typecheck_code
    run_tests
    echo "🎉 All checks passed!"
}

case "$1" in
    format)
        format_code
        ;;
    lint)
        lint_code
        ;;
    typecheck)
        typecheck_code
        ;;
    test)
        run_tests
        ;;
    coverage)
        run_coverage
        ;;
    all)
        run_all
        ;;
    help|--help|-h|"")
        show_help
        ;;
    *)
        echo "Unknown command: $1"
        echo ""
        show_help
        exit 1
        ;;
esac
