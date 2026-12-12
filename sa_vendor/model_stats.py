"""Model call counts sent to the model statistics endpoint of the API gateway (POST /open/v1/modelstatis/batchlogs).

Each call to a model -- one HTTP request to the ASR, VAD, aligner or MT server, one OCR or speaker subprocess -- is
counted in memory and sent from a background thread every FLUSH_S seconds: one row per model and job, use_count being
the calls, detail a JSON object {"job_type", "job_id", "items", "errors"} (items: audio pieces / prompts / videos the
calls carried; errors: calls that raised). Reporting never gets in the way of a job: counting is a dict update under a
lock, the send has a timeout and runs in its own thread, a send the endpoint did not take keeps its counts for the
next round (up to MAX_PENDING rows, after which new rows are dropped and logged).

Configured by MODEL_STATS_URL (the full batchlogs URL) and MODEL_STATS_TOKEN (sent as a bearer token when set). With
MODEL_STATS_URL empty nothing is counted and no thread is started.
"""

from __future__ import annotations

import atexit
import contextlib
import contextvars
import functools
import json
import logging
import os
import re
import threading
from typing import Any, Callable, Iterator, Optional

import requests

SOURCE = "sa-subtitle"
FLUSH_S = 10.0
TIMEOUT_S = (3.0, 5.0)
MAX_PENDING = 10_000
MAX_ROWS_PER_POST = 500

logger = logging.getLogger("model_stats")

# (job_type, job_id) of the job the current thread works for, set by bind_job / carry.
_job: contextvars.ContextVar[Optional[tuple[str, str]]] = contextvars.ContextVar("model_stats_job", default=None)

_VERSION = re.compile(r"\d+(\.\d+)*")


def split_model(model: str) -> tuple[str, str]:
    """"PanShi-ASR-2.0" -> ("PanShi-ASR", "2.0"); a name without a trailing version comes back whole with ""."""
    name, _, version = model.rpartition("-")
    if name and _VERSION.fullmatch(version):
        return name, version
    return model, ""


class Reporter:
    def __init__(self, url: str, token: str = "", *, source: str = SOURCE, flush_s: float = FLUSH_S,
                 session: Optional[requests.Session] = None):
        self.url = url
        self.token = token
        self.source = source
        self.flush_s = flush_s
        self.session = session or requests.Session()
        # (model, job_type, job_id) -> [calls, items, errors]
        self.pending: dict[tuple[str, str, str], list[int]] = {}
        self.dropped = 0
        self.lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.stop = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def add(self, model: str, job: Optional[tuple[str, str]], items: int, errors: int) -> None:
        key = (model, *(job or ("", "")))
        with self.lock:
            counts = self.pending.get(key)
            if counts is None:
                if len(self.pending) >= MAX_PENDING:
                    self.dropped += 1
                    return
                counts = self.pending[key] = [0, 0, 0]
            counts[0] += 1
            counts[1] += items
            counts[2] += errors
            if self.thread is None:
                self.thread = threading.Thread(target=self._loop, name="model-stats", daemon=True)
                self.thread.start()

    def _loop(self) -> None:
        while not self.stop.wait(self.flush_s):
            self.flush()

    def flush(self) -> bool:
        """Sends everything counted so far; False when a send failed. Rows the endpoint did not take (no connection,
        an error status) are kept for the next round; rows it did not answer for in time are not sent again, as they
        may have been written."""
        with self.send_lock:
            with self.lock:
                taken, self.pending = self.pending, {}
                dropped, self.dropped = self.dropped, 0
            if dropped:
                logger.warning("model stats: %d rows dropped, %d already waiting to be sent", dropped, MAX_PENDING)
            keys = list(taken)
            ok = True
            for start in range(0, len(keys), MAX_ROWS_PER_POST):
                chunk = keys[start:start + MAX_ROWS_PER_POST]
                try:
                    self._post([self._row(key, taken[key]) for key in chunk])
                except requests.ReadTimeout as exc:
                    logger.warning("model stats: no answer from %s for %d rows, not sent again: %s",
                                   self.url, len(chunk), exc)
                    ok = False
                except Exception as exc:  # noqa: BLE001 -- whatever went wrong, the counts are kept and the job goes on
                    logger.warning("model stats: sending %d rows to %s failed, kept for the next round: %s",
                                   len(keys) - start, self.url, exc)
                    self._put_back({key: taken[key] for key in keys[start:]})
                    return False
            return ok

    def _row(self, key: tuple[str, str, str], counts: list[int]) -> dict[str, Any]:
        model, job_type, job_id = key
        name, version = split_model(model)
        detail: dict[str, Any] = {"job_type": job_type, "job_id": job_id} if job_id else {}
        detail.update(items=counts[1], errors=counts[2])
        return {"model_name": name, "model_version": version, "use_count": counts[0],
                "detail": json.dumps(detail, ensure_ascii=False, separators=(",", ":"))}

    def _post(self, logs: list[dict[str, Any]]) -> None:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        response = self.session.post(self.url, json={"source": self.source, "logs": logs}, headers=headers,
                                     timeout=TIMEOUT_S)
        if response.status_code >= 300:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")

    def _put_back(self, rows: dict[tuple[str, str, str], list[int]]) -> None:
        with self.lock:
            for key, counts in rows.items():
                current = self.pending.get(key)
                if current is not None:
                    for index, value in enumerate(counts):
                        current[index] += value
                elif len(self.pending) < MAX_PENDING:
                    self.pending[key] = counts
                else:
                    self.dropped += 1

    def close(self) -> None:
        self.stop.set()
        self.flush()


_reporter: Optional[Reporter] = None
_reporter_ready = False
_reporter_lock = threading.Lock()


def reporter() -> Optional[Reporter]:
    """The process's reporter, built from the environment on first use; None when MODEL_STATS_URL is empty."""
    global _reporter, _reporter_ready
    if not _reporter_ready:
        with _reporter_lock:
            if not _reporter_ready:
                url = os.environ.get("MODEL_STATS_URL", "").strip()
                if url:
                    _reporter = Reporter(url, os.environ.get("MODEL_STATS_TOKEN", "").strip())
                    atexit.register(_reporter.close)
                _reporter_ready = True
    return _reporter


def record(model: str, *, items: int = 1, errors: int = 0) -> None:
    """Counts one call to model (a full name such as PanShi-ASR-2.0) for the current job. Never raises."""
    try:
        current = reporter()
        if current is not None:
            current.add(model, _job.get(), items, errors)
    except Exception:  # noqa: BLE001 -- counting must not break the call it counts
        logger.exception("model stats: counting a call to %s failed", model)


@contextlib.contextmanager
def call(model: str, items: int = 1) -> Iterator[None]:
    """Counts the call made inside the block; one that raises is counted as an error and the exception goes on."""
    try:
        yield
    except BaseException:
        record(model, items=items, errors=1)
        raise
    record(model, items=items)


def bind_job(job_type: str, job_id: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """fn wrapped to run as job job_id: the calls it makes are counted against that job."""
    return _run_as((job_type, job_id), fn)


def carry(fn: Callable[..., Any]) -> Callable[..., Any]:
    """fn wrapped to run as the caller's job, for handing work to another thread."""
    return _run_as(_job.get(), fn)


def _run_as(job: Optional[tuple[str, str]], fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        token = _job.set(job)
        try:
            return fn(*args, **kwargs)
        finally:
            _job.reset(token)

    return run
