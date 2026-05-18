"""
Centralised logging setup.

Call ``setup_logging()`` once at app startup; use ``get_logger(__name__)``
everywhere else.  Both a console handler and an optional rotating-file
handler are configured so problems are visible in the terminal and
persisted to disk for post-mortem inspection.
"""

import logging
from logging.handlers import RotatingFileHandler

_FMT = "%(asctime)s | %(levelname)-8s | %(name)-35s | %(message)s"
_DATE = "%H:%M:%S"

_configured = False


_NOISY_LOGGERS = (
    "httpx", "httpcore", "gradio", "gradio.processing_utils",
    "uvicorn", "uvicorn.access", "uvicorn.error",
    "fastapi", "multipart", "websockets", "PIL",
)


def setup_logging(
    log_to_file: bool = True,
    log_file: str = "pipeline.log",
    level: int = logging.INFO,
) -> None:
    """
    Configure the root logger.  Safe to call multiple times — only acts once.

    Args:
        log_to_file: Also write to a rotating log file.
        log_file:    Path to the log file.
        level:       Minimum log level for project loggers.
                     DEBUG shows the full pipeline trace including array stats.
                     INFO (default) shows stage progress only.
    """
    global _configured
    if _configured:
        return

    root = logging.getLogger()
    root.setLevel(level)

    # ── Console handler ────────────────────────────────────────────────────────
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(logging.Formatter(_FMT, _DATE))
    root.addHandler(ch)

    # ── File handler ───────────────────────────────────────────────────────────
    if log_to_file:
        fh = RotatingFileHandler(
            log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
        )
        fh.setLevel(level)
        fh.setFormatter(logging.Formatter(_FMT, _DATE))
        root.addHandler(fh)

    # ── Suppress framework/network noise ──────────────────────────────────────
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    _configured = True
    logging.getLogger(__name__).info(
        "Logging initialised  level=%s  file=%s",
        logging.getLevelName(level),
        log_file if log_to_file else "disabled",
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named child logger (assumes setup_logging has been called)."""
    return logging.getLogger(name)
