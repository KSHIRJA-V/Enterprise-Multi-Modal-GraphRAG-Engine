"""
Logging configuration with Rich formatting for structured, readable terminal output.
Windows UTF-8 encoding safe.
"""

import logging
import sys
from rich.logging import RichHandler
from rich.console import Console

# Ensure Windows terminal handles UTF-8 smoothly
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

console = Console(force_terminal=True, legacy_windows=False)


def setup_logger(name: str = "graphrag", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = RichHandler(
            console=console,
            show_time=True,
            show_path=False,
            rich_tracebacks=True,
            markup=True
        )
        formatter = logging.Formatter(
            fmt="[%(name)s] %(message)s",
            datefmt="[%X]"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = setup_logger()
