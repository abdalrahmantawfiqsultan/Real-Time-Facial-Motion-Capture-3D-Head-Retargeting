"""Structured logging utilities with optional Qt signal bridge for live GUI log view."""

from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import Callable

from facial_mocap.config import PROJECT_ROOT


class RingBufferHandler(logging.Handler):
    """In-memory ring buffer handler that also notifies registered GUI listeners."""

    def __init__(self, maxlen: int = 300) -> None:
        super().__init__()
        self.records: deque[str] = deque(maxlen=maxlen)
        self._listeners: list[Callable[[str], None]] = []

    def add_listener(self, cb: Callable[[str], None]) -> None:
        if cb not in self._listeners:
            self._listeners.append(cb)

    def remove_listener(self, cb: Callable[[str], None]) -> None:
        if cb in self._listeners:
            self._listeners.remove(cb)

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        self.records.append(msg)
        for cb in list(self._listeners):
            try:
                cb(msg)
            except Exception:
                pass


_RING_HANDLER: RingBufferHandler | None = None


def get_ring_handler() -> RingBufferHandler:
    global _RING_HANDLER
    if _RING_HANDLER is None:
        _RING_HANDLER = RingBufferHandler()
        _RING_HANDLER.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S")
        )
    return _RING_HANDLER


def setup_logging(level: int = logging.INFO, log_file: Path | None = None) -> logging.Logger:
    """Configure root logger for the facial_mocap package."""
    logger = logging.getLogger("facial_mocap")
    logger.setLevel(level)
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(fmt)
    logger.addHandler(console)

    ring = get_ring_handler()
    ring.setLevel(level)
    logger.addHandler(ring)

    target_log = log_file or (PROJECT_ROOT / "experiments" / "facial_mocap.log")
    target_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(target_log, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger
