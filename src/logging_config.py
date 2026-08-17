"""Logging setup that deliberately never includes environment values."""
import logging
from pathlib import Path


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[logging.FileHandler("logs/application.log", encoding="utf-8"), logging.StreamHandler()])
    return logging.getLogger("stock_screen")
