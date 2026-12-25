"""Lightweight, non-intrusive atomic status writer for experiments."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .core import atomic_write_json, register, state_dir, validate_name


def _iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class ProgressWriter:
    """Atomically write experiment progress to status.json and register with `xp`.

    All filesystem operations are isolated so I/O failures never interrupt the
    running experiment. Check `writer.last_error` if you want to inspect errors.
    """

    def __init__(
        self,
        name: str,
        status_file: str | Path | None = None,
        *,
        total: int | None = None,
        experiment: str | None = None,
        log_file: str | Path | None = None,
        session: str | None = None,
        auto_register: bool = True,
        overwrite_registration: bool = True,
        min_interval: float = 0.0,
        extra: dict[str, Any] | None = None,
        root: Path | None = None,
    ) -> None:
        self.name = validate_name(name)
        self._root = root
        self.status_file = (
            Path(status_file).expanduser().resolve()
            if status_file is not None
            else (root or state_dir()) / "runs" / f"{self.name}.status.json"
        )
        self.min_interval = max(0.0, float(min_interval))
        self.last_error: Exception | None = None
        self._start_wall = time.monotonic()
        self._last_flush = 0.0
        self._state: dict[str, Any] = {
            "name": experiment or self.name,
            "status": "running",
            "completed": 0,
            "total": int(total) if total is not None else 0,
            "pid": os.getpid(),
            "started_at": _iso_now(),
            "updated": _iso_now(),
        }
        if log_file is not None:
            self._state["log_file"] = str(Path(log_file).expanduser().resolve())
        if session is not None:
            self._state["session"] = str(session)
        if extra:
            self._state.update(extra)

        self._flush(force=True)
        if auto_register:
            try:
                register(
                    self.name,
                    self.status_file,
                    log_file=log_file,
                    session=session,
                    overwrite=overwrite_registration,
                    root=self._root,
                )
            except Exception as exc:  # pragma: no cover - defensive isolation
                self.last_error = exc

    def _flush(self, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and self.min_interval > 0 and (now - self._last_flush) < self.min_interval:
            return False
        self._state["updated"] = _iso_now()
        try:
            atomic_write_json(self.status_file, self._state)
            self._last_flush = now
            self.last_error = None
            return True
        except Exception as exc:
            self.last_error = exc
            return False

    def update(
        self,
        *,
        completed: int | None = None,
        total: int | None = None,
        status: str | None = None,
        stage: str | None = None,
        epoch: int | str | None = None,
        fold: int | str | None = None,
        shot: int | str | None = None,
        step: int | str | None = None,
        metrics: dict[str, Any] | None = None,
        queue: list[Any] | None = None,
        tables: list[dict[str, Any]] | None = None,
        error: str | None = None,
        force: bool = False,
        **extra: Any,
    ) -> bool:
        """Update tracked fields and atomically write status.json (throttled by min_interval)."""
        prev_status = self._state.get("status")
        if completed is not None:
            self._state["completed"] = int(completed)
        if total is not None:
            self._state["total"] = int(total)
        if status is not None:
            self._state["status"] = str(status)
        if stage is not None:
            self._state["stage"] = str(stage)
        for key, val in (("epoch", epoch), ("fold", fold), ("shot", shot), ("step", step)):
            if val is not None:
                self._state[key] = val
        if metrics is not None:
            merged = dict(self._state.get("metrics") or {})
            merged.update(metrics)
            self._state["metrics"] = merged
        if queue is not None:
            self._state["queue"] = queue
        if tables is not None:
            self._state["tables"] = tables
        if error is not None:
            self._state["error"] = str(error)
        if extra:
            self._state.update(extra)

        comp = self._state.get("completed", 0)
        tot = self._state.get("total", 0)
        elapsed = time.monotonic() - self._start_wall
        if comp > 0 and elapsed > 0:
            sec_per_task = elapsed / comp
            self._state["sec_per_task"] = round(sec_per_task, 4)
            if tot > comp:
                self._state["eta_seconds"] = round((tot - comp) * sec_per_task, 1)
            elif tot > 0:
                self._state["eta_seconds"] = 0.0

        status_changed = status is not None and status != prev_status
        return self._flush(force=force or status_changed or error is not None)

    def finish(
        self,
        *,
        status: str = "completed",
        error: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> bool:
        """Mark the experiment finished and force-write status.json."""
        if status == "completed":
            tot = self._state.get("total", 0)
            if tot > 0 and self._state.get("completed", 0) < tot:
                self._state["completed"] = tot
            self._state["eta_seconds"] = 0.0
        return self.update(status=status, error=error, metrics=metrics, force=True)

    def __enter__(self) -> "ProgressWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc_type is None:
            self.finish(status="completed")
        elif issubclass(exc_type, KeyboardInterrupt):
            self.finish(status="interrupted")
        else:
            self.finish(status="failed", error=f"{exc_type.__name__}: {exc}")
        return False
