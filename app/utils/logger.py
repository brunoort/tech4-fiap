"""Logger estruturado para auditoria."""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime


def get_audit_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())

    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s | extra=%(extra_data)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    class _Filter(logging.Filter):
        def filter(self, record):
            extras = {
                k: v for k, v in record.__dict__.items()
                if k not in logging.LogRecord("", 0, "", 0, "", (), None).__dict__
                and k != "extra_data"
            }
            record.extra_data = extras or "{}"
            return True

    handler.setFormatter(formatter)
    handler.addFilter(_Filter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def audit_event(event_type: str, payload: dict) -> None:
    logger = get_audit_logger("audit")
    logger.info(event_type, extra=payload | {"event_ts": datetime.utcnow().isoformat()})
