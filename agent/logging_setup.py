"""Logging: write what happens to logs/agent.log, so problems can be found later.

print() is for the person using the agent.
logging is for the developer: timestamps, levels, and full error tracebacks.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "voice_agent"


def setup_logging(log_dir: str | Path, level: str = "INFO",
                  console_level: str | None = None) -> logging.Logger:
    """console_level=None: log only to the file (the app already prints friendly messages)."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()  # avoid duplicate lines if called twice

    # File: everything from `level` up. Rotates at 1 MB, keeps 3 old files.
    file_handler = RotatingFileHandler(log_dir / "agent.log", maxBytes=1_000_000,
                                       backupCount=3, encoding="utf-8")
    file_handler.setLevel(level.upper())
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))

    logger.addHandler(file_handler)

    # Console: off by default so the chat stays clean. main.py --debug turns it on.
    if console_level:
        console = logging.StreamHandler()
        console.setLevel(console_level.upper())
        console.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(console)
    return logger


def get_logger(name: str = "") -> logging.Logger:
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)
