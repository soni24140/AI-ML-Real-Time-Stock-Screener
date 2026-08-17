"""PyInstaller entry point for the Streamlit dashboard."""
from pathlib import Path
import sys

from streamlit.web import cli as streamlit_cli


def main() -> None:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    app_path = root / "app.py"
    sys.argv = ["streamlit", "run", str(app_path), "--server.headless=true"]
    streamlit_cli.main()


if __name__ == "__main__":
    main()
