"""Loguru-based logger setup."""
from __future__ import annotations
import os
import sys
from pathlib import Path
from loguru import logger
from .config import project_root


def setup_logger(level: str | None = None):
    """Configure loguru sinks: stderr (color) + rotating file."""
    logger.remove()
    lvl = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    logger.add(
        sys.stderr,
        level=lvl,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | "
               "<cyan>{module}</cyan>:<cyan>{line}</cyan> | <level>{message}</level>",
        backtrace=False,
        diagnose=False,
    )
    log_dir = project_root() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.add(
        log_dir / "dse_trader_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="10 MB",
        retention="14 days",
        compression="zip",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <7} | {module}:{function}:{line} | {message}",
    )
    return logger
