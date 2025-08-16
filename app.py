"""Main application entry point for the RAG system."""

import logging
import sys
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from src.ui import StreamlitApp

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("app.log"),
    ],
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Main function to run the Streamlit app."""
    try:
        app = StreamlitApp()
        app.run()
    except Exception as e:
        logger.error(f"Failed to run application: {e}")
        raise


if __name__ == "__main__":
    main()
