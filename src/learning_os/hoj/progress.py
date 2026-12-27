"""Ephemeral progress for the current signed ingestion request."""
from contextvars import ContextVar

subscriber = ContextVar("ingest_progress", default=None)


def report(stage, done=0, total=0):
    callback = subscriber.get()
    if callback is not None:
        callback({"stage": stage, "done": done, "total": total})
