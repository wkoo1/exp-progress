"""Read-only terminal UI (`xp`) for monitoring registered background experiments."""

from __future__ import annotations

import argparse
import curses
import math
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

from . import __version__
from .core import (
    clear_all,
    discover_running_tasks,
    is_isolated,
    list_records,
    ordered_records,
    pid_alive,
    prune_completed,
    read_json_obj,
    register,
    registry_entry,
    unregister,
    validate_name,
)

try:
    import psutil
except ImportError:
    psutil = None

ISOLATED = is_isolated()
ACTIVE = {"running", "training", "preflight", "starting", "evaluating", "validating", "in_progress"}
WAIT_STATES = {"waiting", "queued", "pending"}
BLOCKS = " ▏▎▍▌▋▊▉█"
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_LOG_ERR_RE = re.compile(
    r"traceback|out of memory|\b(?:error|exception|critical|fatal|oom|killed|segfault|assert(?:ion)?error|runtimeerror|valueerror|keyerror|typeerror|nan)\b",
    re.IGNORECASE,
)
_LOG_WARN_RE = re.compile(r"\b(?:warn|warning|deprecated|retry|retrying|timeout|stalled)\b", re.IGNORECASE)

VIEWS = {
    "o": "Overview",
    "d": "Details",
    "s": "Results",
    "l": "Logs",
    "t": "Queue",
    "g": "Resources",
    "h": "Help",
}

FOOT_FULL = [
    "[1-9] Detail  [0] Overview  [G] Res  [S] Results  [T] Queue  [L] Logs  [V] All/One  [E] Errs",
    "[Up/Dn] Select  [Enter] Open  [A] Scan  [D] Del  [X] Clear  [Space] Pause  [R] Refresh  [H] Help  [Q] Quit",
]
FOOT_MID = ["0 Over  G Res  S Res  T Q  L Log  V All  E Err", "A Scan  D Del  X Clr  Space  R Ref  H Help  Q Quit"]
FOOT_MIN = ["L Log  E Err  A Scan  D Del  X Clr  H Help  Q Quit"]

GUIDE = [
    "1-9        Open experiment by index     0 / Esc    Back to overview",
    "Up / Down  Move selection               Enter      Open details",
    "G          GPU, CPU, RAM, Disk          S          Metrics & tables",
    "T          Queue & stages               L          Recent log lines",
    "V          Toggle single / all jobs     E          Filter errors & warnings",
    "A          Auto-scan running tasks      D          Delete selected entry",
    "X          Clear (completed / all)      Space      Pause / resume refresh",
    "j / k      Scroll lines  PgUp / PgDn    Home / End Jump top / bottom",
    "R          Refresh now                  H / ?      Toggle help",
    "Q / Ctrl+C Quit monitor (jobs keep running; deleting entries never stops jobs)",
    "",
    "xp                  Interactive monitor  xp NAME       Single job details",
    "xp -1               Static snapshot      xp scan       Discover running jobs",
    "xp -g               System resources     xp -r NAME    Metrics & results",
    "xp -q               Queue & stages       xp -l NAME    Recent logs",
    "xp add NAME /path/to/status.json [--log LOG] [--session SESSION]",
    "xp forget NAME      Remove one entry     xp prune      Remove completed",
    "xp clear            Remove all entries (processes, files & logs stay intact)",
]


def char_width(ch: str) -> int:
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def disp_width(text: str) -> int:
    return sum(char_width(c) for c in text)


def wrap(line: str, width: int):
    n = 0
    start = 0
    for i, char in enumerate(line):
        w = char_width(char)
        if n + w > width and i > start:
            yield line[start:i]
            start = i
            n = 0
        n += w
    yield line[start:]


def pad_lr(left: str, right: str, width: int) -> str:
    lw, rw = disp_width(left), disp_width(right)
    gap = width - lw - rw
    if gap >= 2:
        return left + " " * gap + right
    if width <= rw + 2:
        return next(wrap(left, max(1, width)))
    return next(wrap(left, max(1, width - rw - 2))) + "  " + right


def clean(val: Any) -> str:
    return "".join(c if c.isprintable() else " " for c in str(val))


def num(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError, OverflowError):
        return default


def duration(seconds: float) -> str:
    n = max(0, int(seconds))
    return f"{n // 3600:02}:{n // 60 % 60:02}:{n % 60:02}"


def stamp(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return datetime.fromisoformat(str(val)).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def smooth_bar(ratio: float, width: int) -> str:
    r = max(0.0, min(1.0, ratio))
    units = int(round(r * width * 8))
    full, rem = divmod(units, 8)
    if full >= width:
        return "█" * width
    mid = BLOCKS[rem] if rem else ""
    empty = width - full - (1 if rem else 0)
    return "█" * full + mid + "░" * max(0, empty)


def progress_bar(completed: int, total: int, width: int) -> str:
    if total <= 0:
        return f"Done {completed}   total unknown"
    w = max(8, min(42, width - 38))
    return f"[{smooth_bar(completed / total, w)}] {completed / total:6.1%}  {completed}/{total}"


def mini_bar(ratio: float, width: int = 10) -> str:
    return f"[{smooth_bar(ratio, width)}]"


def _fmt_metric_val(v: Any) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return str(v)
        if abs(v) >= 100:
            return f"{v:.2f}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def _pad_col(text: str, width: int, right: bool = False) -> str:
    pad = max(0, width - disp_width(text))
    return (" " * pad + text) if right else (text + " " * pad)


def metrics_rows(status: dict[str, Any], width: int, brief: bool = False) -> list[tuple[str, str]]:
    data = status.get("metrics") or status.get("results")
    if not isinstance(data, dict) or not data:
        return []
    scalars = [
        (str(k), _fmt_metric_val(v))
        for k, v in data.items()
        if isinstance(v, (int, float, str)) and not isinstance(v, bool)
    ]
    nested = [(str(k), v) for k, v in data.items() if isinstance(v, dict) and v]
    lines: list[tuple[str, str]] = []
    if scalars:
        if brief:
            items = [f"{k} {v}" for k, v in scalars]
            max_line = max(24, width - 6)
            cur: list[str] = []
            cur_w = 0
            for item in items:
                iw = disp_width(item)
                if cur and (len(cur) >= 4 or cur_w + 3 + iw > max_line):
                    lines.append(("   ".join(cur), "normal"))
                    cur, cur_w = [item], iw
                else:
                    cur.append(item)
                    cur_w = iw if len(cur) == 1 else cur_w + 3 + iw
            if cur:
                lines.append(("   ".join(cur), "normal"))
        else:
            kw = max(6, max(disp_width(k) for k, _ in scalars))
            vw = max(5, max(disp_width(v) for _, v in scalars))
            lines.append((f"{_pad_col('Metric', kw)}   {_pad_col('Value', vw, True)}", "dim"))
            for k, v in scalars:
                lines.append((f"{_pad_col(k, kw)}   {_pad_col(v, vw, True)}", "normal"))
    if nested:
        cols: list[str] = []
        for _, sub in nested:
            for ck, cv in sub.items():
                if isinstance(cv, (int, float, str)) and not isinstance(cv, bool) and str(ck) not in cols:
                    cols.append(str(ck))
        if cols:
            if brief:
                for rk, sub in nested:
                    parts = [
                        f"{c} {_fmt_metric_val(sub[c])}"
                        for c in cols[:4]
                        if c in sub and isinstance(sub[c], (int, float, str)) and not isinstance(sub[c], bool)
                    ]
                    if parts:
                        lines.append((f"{rk}  " + "   ".join(parts), "normal"))
            else:
                if lines:
                    lines.append(("", "normal"))
                rw = max(6, max(disp_width(rk) for rk, _ in nested))
                cws = {
                    c: max(
                        disp_width(c),
                        max((disp_width(_fmt_metric_val(sub[c])) for _, sub in nested if c in sub), default=1),
                    )
                    for c in cols
                }
                hdr = _pad_col("", rw) + "".join("   " + _pad_col(c, cws[c], True) for c in cols)
                lines.append((hdr, "dim"))
                for rk, sub in nested:
                    row_txt = _pad_col(rk, rw) + "".join(
                        "   " + _pad_col(_fmt_metric_val(sub[c]) if c in sub else "—", cws[c], True) for c in cols
                    )
                    lines.append((row_txt, "normal"))
    return lines


def ago_str(sec: int) -> str:
    sec = max(0, int(sec))
    if sec < 60:
        return f"{sec}s ago"
    if sec < 3600:
        m, s = divmod(sec, 60)
        return f"{m}m{s:02}s ago"
    h, rem = divmod(sec, 3600)
    return f"{h}h{rem // 60:02}m ago"


def clean_log_line(raw: str) -> str:
    if "\r" in raw:
        parts = [p for p in raw.split("\r") if p.strip()]
        raw = parts[-1] if parts else ""
    return clean(_ANSI_RE.sub("", raw)).strip()


def log_style(line: str) -> str:
    if _LOG_ERR_RE.search(line):
        return "err"
    if _LOG_WARN_RE.search(line):
        return "warn"
    return "normal"


def log_age(path: Path | None) -> int | None:
    try:
        return max(0, int(time.time() - path.stat().st_mtime)) if path and path.is_file() else None
    except OSError:
        return None


def last_log_error(path: Path | None) -> str:
    if not path or not path.is_file():
        return ""
    try:
        with path.open("rb") as f:
            st = os.fstat(f.fileno())
            f.seek(max(0, st.st_size - 65536))
            data = f.read().decode(errors="replace")
    except OSError:
        return ""
    for raw in reversed(data.split("\n")):
        ln = clean_log_line(raw)
        if ln and log_style(ln) == "err":
            return ln[:120] + ("…" if len(ln) > 120 else "")
    return ""


def tail_log(path: Path | None, limit: int, err_only: bool = False) -> list[tuple[str, str]]:
    if not path or not path.is_file():
        return [("No log file. Specify with: xp add NAME STATUS --log PATH", "dim")]
    with path.open("rb") as f:
        st = os.fstat(f.fileno())
        f.seek(max(0, st.st_size - 131072))
        data = f.read().decode(errors="replace")
    age = max(0, int(time.time() - st.st_mtime))
    rows = [ln for ln in (clean_log_line(v) for v in data.split("\n")) if ln]
    out: list[tuple[str, str]] = [(f"{path}   {ago_str(age)}", "dim")]
    if err_only:
        filtered = [(r, log_style(r)) for r in rows if log_style(r) in ("err", "warn")]
        if filtered:
            out.extend(filtered[-max(1, limit) :])
        else:
            out.append(("No errors or warnings in recent logs", "ok"))
        return out
    if rows:
        out.extend((r, log_style(r)) for r in rows[-max(1, limit) :])
    else:
        out.append(("Waiting for log output", "dim"))
    return out


class Job:
    def __init__(self, rec: Path) -> None:
        self.name = rec.stem
        meta = read_json_obj(rec)
        sf = meta.get("status_file")
        self.process_only = not bool(sf)
        self.cmd = str(meta.get("cmd") or "")

        if sf:
            self.path: Path | None = Path(sf)
            self.root = self.path.parent
            s = self.s = read_json_obj(self.path)
            self.age = max(0, int(time.time() - self.path.stat().st_mtime)) if self.path.exists() else None
            self.raw_state = str(s.get("status", "waiting" if self.age is None else "unknown"))
            self.pid = int(num(s.get("pid") or meta.get("tracked_pid")))
            self.alive = pid_alive(self.pid)
            self.start = stamp(s.get("started", s.get("started_at", meta.get("started_at"))))
            self.title = str(s.get("experiment") or s.get("name") or self.root.name)
        else:
            self.path = None
            self.root = Path(meta["cwd"]) if meta.get("cwd") else rec.parent
            s = self.s = {}
            self.age = None
            self.pid = int(num(meta.get("tracked_pid")))
            self.alive = pid_alive(self.pid)
            self.start = stamp(meta.get("started_at"))
            self.raw_state = "running" if (self.alive or ISOLATED) else "completed"
            self.title = self.cmd[:64] if self.cmd else self.root.name

        self.state = self.raw_state
        if self.raw_state in ACTIVE or self.raw_state == "completed":
            self.health = "ok"
        elif self.raw_state in WAIT_STATES:
            self.health = "warn"
        else:
            self.health = "err"

        self.session = meta.get("session") or s.get("tmux_session") or s.get("session")
        log = meta.get("log_file") or s.get("log_file") or s.get("log_path")
        self.log = (
            self.root / str(log)
            if log
            else next(
                (
                    f
                    for f in (
                        Path(str(self.root) + ".log"),
                        self.root / "run.log",
                        self.root / "train.log",
                        self.root / "experiment.log",
                    )
                    if f.is_file()
                ),
                None,
            )
        )
        self.n = int(num(s.get("completed")))
        self.t = int(num(s.get("total")))
        self.speed = num(s.get("sec_per_task"))
        if not self.process_only and self.raw_state in ACTIVE:
            if self.pid and not self.alive and not ISOLATED:
                self.state = "process exited - check logs"
                self.health = "err"
            elif self.age is not None and self.age > num(s.get("stale_after"), 600):
                self.state = "stalled - check job"
                self.health = "warn"
        elif self.process_only and not self.alive and not ISOLATED:
            self.state = "exited"
        default_eta = (self.t - self.n) * self.speed if self.speed > 0 and self.t > self.n else -1
        self.eta = num(s.get("eta_seconds"), default_eta)

    def badge(self) -> tuple[str, str]:
        if self.health == "err":
            return "✖", "err"
        if self.health == "warn":
            return ("○" if self.raw_state in WAIT_STATES else "▲"), "warn"
        if self.raw_state == "completed":
            return "✓", "ok"
        return "●", "ok"

    def result(self, width: int = 80, brief: bool = False) -> list[tuple[str, str]]:
        lines: list[tuple[str, str]] = metrics_rows(self.s, width, brief=brief)
        tables = self.s.get("tables")
        if not brief and isinstance(tables, list):
            for tbl in tables:
                if not isinstance(tbl, dict):
                    continue
                cols = tbl.get("columns")
                rows = tbl.get("rows")
                if not isinstance(cols, list) or not isinstance(rows, list):
                    continue
                title = tbl.get("title")
                if title:
                    lines.extend([("", "normal"), (str(title), "accent")])
                str_cols = [str(c) for c in cols]
                str_rows = [[str(v) for v in r] for r in rows if isinstance(r, list)]
                widths = [
                    max([disp_width(c)] + [disp_width(r[idx]) for r in str_rows if idx < len(r)])
                    for idx, c in enumerate(str_cols)
                ]

                def fmt_row(items: list[str]) -> str:
                    cells = []
                    for idx, w in enumerate(widths):
                        val = items[idx] if idx < len(items) else ""
                        pad = max(0, w - disp_width(val))
                        cells.append(val + " " * pad if idx == 0 else " " * pad + val)
                    return "   ".join(cells)

                lines.append((fmt_row(str_cols), "dim"))
                for r in str_rows:
                    lines.append((fmt_row(r), "normal"))
        return lines or ([] if brief else [("No metrics reported yet", "dim")])

    def queue(self) -> list[tuple[str, str]]:
        lines: list[tuple[str, str]] = [(f"Status  {self.state}", self.health)]
        q = self.s.get("queue")
        if q is None and (self.root / "queue.json").is_file():
            q = read_json_obj(self.root / "queue.json").get("queue")
        if isinstance(q, list):
            for idx, item in enumerate(q, 1):
                if isinstance(item, dict):
                    item = "  ".join(
                        str(item[k]) for k in ("name", "stage", "status", "eta_seconds") if item.get(k) is not None
                    )
                lines.append((f"  {idx}. {item}", "normal"))
            if not q:
                lines.append(("Queue empty", "dim"))
        else:
            lines.append(("No queued tasks reported", "dim"))
        if self.s.get("queue_eta_seconds") is not None:
            lines.append((f"Queue ETA {duration(num(self.s['queue_eta_seconds']))}", "accent"))
        return lines

    def log_summary(self, width: int) -> list[tuple[str, str]]:
        lines: list[tuple[str, str]] = []
        if self.process_only:
            elapsed_txt = ""
            if self.start:
                elapsed_txt = f"   Elapsed {duration(max(0.0, time.time() - self.start))}"
            lines.append((f"  Process tracked (no status.json)   PID {self.pid}{elapsed_txt}", "accent" if self.alive else "dim"))
            return lines
        s = self.s
        parts: list[str] = []
        if s.get("stage"):
            parts.append(str(s["stage"]))
        if s.get("shot") is not None:
            parts.append(f"{s['shot']}-shot")
        parts += [f"{k} {s[k]}" for k in ("fold", "epoch", "step", "iteration") if s.get(k) is not None]
        if self.raw_state in ACTIVE and self.eta >= 0:
            parts.append(f"ETA {duration(self.eta)}")
        bar_style = (
            "ok"
            if self.raw_state == "completed"
            else ("err" if self.health == "err" else ("warn" if self.health == "warn" else "accent"))
        )
        prog = progress_bar(self.n, self.t, min(width, 62))
        tail = ("   " + "  ".join(parts)) if parts else ""
        lines.append((f"  {prog}{tail}", bar_style))
        if s.get("error"):
            lines.append((f"  Error  {s['error']}", "err"))
        return lines

    def info(self, width: int, detail: bool = False, log_limit: int = 8, height: int | None = None) -> list[tuple[str, str]]:
        def append_recent_log(out: list[tuple[str, str]]) -> None:
            if not self.log:
                return
            age = log_age(self.log)
            hdr = f"  Recent Logs  {self.log.name}" + (f"   {ago_str(age)}" if age is not None else "")
            out.extend([("", "normal"), (hdr, "accent")])
            limit = max(log_limit, height - len(out) - 2) if height else log_limit
            out.extend(("  " + txt, st) for txt, st in tail_log(self.log, limit)[1:])

        if self.process_only:
            elapsed_txt = ""
            if self.start:
                elapsed = max(0.0, time.time() - self.start)
                elapsed_txt = f"   Elapsed {duration(elapsed)}"
            st_line = f"  Process tracked (no status.json)   PID {self.pid}{elapsed_txt}"
            lines: list[tuple[str, str]] = [(st_line, "accent" if self.alive else "dim")]
            if self.cmd:
                lines.append((f"  Cmd  {self.cmd}", "dim"))
            if detail:
                if self.start:
                    lines.append((f"  Started {time.strftime('%F %T', time.localtime(self.start))}", "normal"))
                st = "alive" if self.alive else ("hidden in sandbox" if ISOLATED else "exited")
                lines.append((f"  PID {self.pid}   {st}", "normal" if self.alive or ISOLATED else "dim"))
                if self.session:
                    lines.append((f"  Session  {self.session}", "normal"))
                lines.append((f"  Dir  {self.root}", "dim"))
                append_recent_log(lines)
            return lines

        s = self.s
        parts = [str(s.get("stage") or "")]
        if s.get("shot") is not None:
            parts.append(f"{s['shot']}-shot")
        parts += [f"{k} {s[k]}" for k in ("fold", "epoch", "step", "iteration") if s.get(k) is not None]
        if self.speed > 0:
            parts.append(f"{self.speed:.3f} s/task")
        if self.raw_state in ACTIVE and self.eta >= 0:
            parts.append(f"ETA {duration(self.eta)}")
        bar_style = (
            "ok"
            if self.raw_state == "completed"
            else ("err" if self.health == "err" else ("warn" if self.health == "warn" else "accent"))
        )
        lines = [(f"  Progress  {progress_bar(self.n, self.t, width)}", bar_style)]
        meta_line = "   ".join(filter(None, parts))
        if meta_line:
            lines.append(("  " + meta_line, "dim"))
        if detail:
            if s.get("stage_total"):
                lines.append(
                    (
                        f"  Stage     {progress_bar(int(num(s.get('stage_completed'))), int(num(s['stage_total'])), width)}",
                        "normal",
                    )
                )
            if self.t:
                lines.append((f"  Remaining {max(0, self.t - self.n)}", "normal"))
            if self.start:
                elapsed = (time.time() if self.raw_state in ACTIVE else (stamp(s.get("updated")) or self.start)) - self.start
                msg = f"Started {time.strftime('%F %T', time.localtime(self.start))}   Elapsed {duration(elapsed)}"
                if self.n and elapsed > 0:
                    msg += f"   Avg {elapsed / self.n:.3f} s/task"
                lines.append(("  " + msg, "normal"))
            if self.eta >= 0 and self.raw_state in ACTIVE:
                lines.append((f"  Est. finish {time.strftime('%F %T', time.localtime(time.time() + self.eta))}", "accent"))
            if self.pid:
                st = "alive" if self.alive else ("hidden in sandbox" if ISOLATED else "exited")
                lines.append((f"  PID {self.pid}   {st}", "normal" if self.alive or ISOLATED else "err"))
            if self.session:
                lines.append((f"  Session  {self.session}", "normal"))
            if s.get("peak_MiB"):
                lines.append((f"  Peak VRAM {num(s['peak_MiB']) / 1024:.2f} GiB", "normal"))
            for k in ("project", "dataset", "methods", "resume", "checkpoint"):
                if s.get(k) is not None:
                    lines.append((f"  {k}  {s[k]}", "normal"))
            lines.append((f"  Dir  {self.root}", "dim"))
        if s.get("error"):
            lines.append((f"  Error  {s['error']}", "err"))
        elif not detail and self.health == "err" and self.log:
            err_ln = last_log_error(self.log)
            if err_ln:
                lines.append((f"  Error  {err_ln}", "err"))
        for txt, st in self.result(width, brief=True):
            lines.append(("  " + txt, st))
        if detail and self.log:
            append_recent_log(lines)
        return lines


def gpu_query(kind: str, fields: str) -> list[list[str]]:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        return [[v.strip() for v in line.split(",")] for line in out.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def load_style(ratio: float, temp: float = 0.0) -> str:
    if ratio >= 0.9 or temp >= 82:
        return "err"
    if ratio >= 0.75 or temp >= 72:
        return "warn"
    return "normal"


def resources(jobs: list[Any], detail: bool, width: int, nonblock: bool = False) -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = []
    compact = width < 72
    for row in gpu_query(
        "gpu",
        "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
    ):
        if len(row) != 8:
            continue
        idx, name, gpu, used, total, temp, power, cap = row
        u, t = num(used), num(total)
        ratio = u / t if t > 0 else 0.0
        st = load_style(ratio, num(temp))
        bar_txt = "" if compact else f"  {mini_bar(ratio, 10)}"
        lines.append((f"GPU {idx}  {name}  {gpu}%{bar_txt}  {u / 1024:.1f}/{t / 1024:.1f} GiB  {temp}°C", st))
        if detail:
            lines.append((f"  Power  {power} / {cap} W", "dim"))
    if not lines:
        lines.append(("GPU info unavailable", "dim"))
    if psutil:
        mem = psutil.virtual_memory()
        cpu = psutil.cpu_percent(interval=None if nonblock else 0.05)
        mratio = mem.used / mem.total if mem.total else 0.0
        mbar = "" if compact else f"  {mini_bar(mratio, 10)}"
        lines.append((f"CPU {cpu:4.1f}%   RAM{mbar}  {mem.used / 2**30:.1f}/{mem.total / 2**30:.1f} GiB", load_style(mratio)))
    if detail:
        usage: dict[int, int] = {}
        for row in gpu_query("compute-apps", "pid,used_gpu_memory"):
            if len(row) == 2 and row[1].isdigit():
                usage[int(row[0])] = usage.get(int(row[0]), 0) + int(row[1])
        for job in jobs:
            if not isinstance(job, Job):
                continue
            lines.extend([("", "normal"), (f"{job.name}   {job.root}", "accent")])
            if job.root.is_dir():
                disk = shutil.disk_usage(job.root)
                lines.append((f"  Disk free {disk.free / 2**30:.1f}/{disk.total / 2**30:.1f} GiB", "normal"))
            if job.pid and job.alive:
                ids = {job.pid}
                if psutil:
                    try:
                        ids.update(p.pid for p in psutil.Process(job.pid).children(recursive=True))
                    except psutil.Error:
                        pass
                if ids & usage.keys():
                    lines.append((f"  Process tree VRAM  {sum(usage.get(p, 0) for p in ids) / 1024:.2f} GiB", "normal"))
                else:
                    lines.append(("  Process tree VRAM unreported", "dim"))
            if job.s.get("peak_MiB"):
                lines.append((f"  Recorded peak  {num(job.s['peak_MiB']) / 1024:.2f} GiB", "normal"))
    return lines


def render(
    mode: str,
    focus: str | None,
    width: int,
    height: int | None = None,
    show_all: bool = False,
    err_only: bool = False,
    paused: bool = False,
    nonblock: bool = False,
) -> tuple[str, str, list[tuple[str, str]]]:
    hdr_l = f" XP · {VIEWS[mode]}"
    hdr_r = time.strftime("%H:%M:%S ") if width < 48 else time.strftime("%F %T ")
    if mode == "h":
        rows = [("Auto-refresh every 2s (Space to pause/resume)", "dim"), ("", "normal")] + [(g, "normal") for g in GUIDE]
        return hdr_l, hdr_r, rows
    ordered = ordered_records(active_states=ACTIVE, wait_states=WAIT_STATES)
    jobs: list[Any] = []
    parents: list[str | None] = []
    for r, par in ordered:
        parents.append(par)
        try:
            jobs.append(Job(r))
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            jobs.append((r.stem, str(exc)))
    names = [j.name if isinstance(j, Job) else j[0] for j in jobs]
    filter_focus = None if (show_all and mode in ("s", "l", "t")) else focus
    if mode in ("d", "s", "l", "t") and names:
        if filter_focus and filter_focus in names:
            hdr_l += f" · {filter_focus} ({names.index(filter_focus) + 1}/{len(names)})"
        elif mode != "d":
            hdr_l += f" · All ({len(names)})"
    if mode == "l" and err_only:
        hdr_l += " [ERR/WARN]"
    if paused:
        hdr_l += " [PAUSED]"
    rows: list[tuple[str, str]] = []
    if mode == "o":
        ok_jobs = [j for j in jobs if isinstance(j, Job)]
        n_run = sum(j.raw_state in ACTIVE and j.health == "ok" for j in ok_jobs)
        n_wait = sum(j.raw_state in WAIT_STATES for j in ok_jobs)
        n_done = sum(j.raw_state == "completed" for j in ok_jobs)
        n_err = len(jobs) - len(ok_jobs) + sum(
            j.health in ("err", "warn") and j.raw_state not in WAIT_STATES for j in ok_jobs
        )
        rows.append((f"Total {len(jobs)}   Active {n_run}   Wait {n_wait}   Done {n_done}   Issue {n_err}", "accent"))
    if mode in ("o", "g"):
        subset = [j for j in jobs if not filter_focus or mode == "o" or (isinstance(j, Job) and j.name == filter_focus)]
        rows.extend(resources(subset, mode == "g", width, nonblock=nonblock))
    if mode == "g":
        return hdr_l, hdr_r, rows
    if mode == "o":
        rows.append(("─" * max(10, width - 1), "rule"))
    if not jobs:
        rows.extend([("", "normal"), ("No experiments tracked. Press [A] to scan running tasks or run: xp add NAME STATUS.json", "dim")])
    if filter_focus and filter_focus not in names:
        rows.append((f"Not registered  {filter_focus}", "warn"))
    visible_jobs = [
        names[i - 1] for i in range(1, len(jobs) + 1) if not (filter_focus and mode != "o" and names[i - 1] != filter_focus)
    ]
    single_view = len(visible_jobs) == 1
    for i, job in enumerate(jobs, 1):
        name = names[i - 1]
        par = parents[i - 1]
        if filter_focus and mode != "o" and name != filter_focus:
            continue
        if rows and rows[-1][1] != "rule":
            rows.append(("", "normal"))
        is_child = bool(par) and not single_view
        selected = mode == "o" and focus == name
        if is_child:
            prefix = "▸ └─ " if selected else "  └─ "
            indent = "  "
            eff_w = max(20, width - 2)
        else:
            prefix = "▸ " if selected else "  "
            indent = ""
            eff_w = width
        if not isinstance(job, Job):
            rows.append((f"{prefix}✖ [{i}] {name}  Unreadable  {job[1]}", "sel" if selected else "err"))
            continue
        sym, sym_st = job.badge()
        age = f"  {job.age}s ago" if job.age is not None else ""
        head = f"{prefix}{sym} [{i}] {name}  {job.state}{age}   {job.title}"
        rows.append((head, "sel" if selected else sym_st))
        try:
            sub_rows: list[tuple[str, str]] = []
            if mode == "l":
                sub_rows.extend(job.log_summary(eff_w))
                if single_view:
                    log_limit = max(12, height - len(rows) - len(sub_rows) - 2) if height else 20
                else:
                    log_limit = 12
                sub_rows.extend(tail_log(job.log, log_limit, err_only=err_only))
            elif mode == "s":
                sub_rows.extend(job.result(eff_w))
            elif mode == "t":
                sub_rows.extend(job.queue())
            else:
                sub_rows.extend(job.info(eff_w, mode == "d", height=height if mode == "d" else None))
            if indent:
                rows.extend(((indent + txt if txt else ""), st) for txt, st in sub_rows)
            else:
                rows.extend(sub_rows)
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as err:
            rows.append((f"{indent}  Data unavailable  {err}", "err"))
    return hdr_l, hdr_r, rows


def live(win: Any, mode: str, focus: str | None) -> None:
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    win.keypad(True)
    colors = curses.has_colors()
    if colors:
        curses.start_color()
        try:
            curses.use_default_colors()
            bg = -1
        except curses.error:
            bg = curses.COLOR_BLACK
        for i, col in enumerate((curses.COLOR_CYAN, curses.COLOR_GREEN, curses.COLOR_RED, curses.COLOR_YELLOW), 1):
            curses.init_pair(i, col, bg)

    def attr_for(st: str) -> int:
        if st == "sel":
            return (curses.color_pair(1) if colors else 0) | curses.A_REVERSE | curses.A_BOLD
        if st in ("dim", "rule"):
            return curses.A_DIM
        if not colors:
            return curses.A_BOLD if st in ("accent", "ok", "err", "warn") else 0
        c = {"accent": 1, "ok": 2, "err": 3, "warn": 4}.get(st, 0)
        return curses.color_pair(c) | (curses.A_BOLD if c else 0)

    if psutil:
        psutil.cpu_percent(interval=None)

    offset = 0
    prior = "o"
    prompt_kind: str | None = None  # None | 'del_one' | 'clear_menu'
    notice: tuple[str, str, float] | None = None  # (msg, style, expire_ts)
    show_all = focus is None
    err_only = False
    paused = False

    def set_notice(msg: str, style: str = "ok", ttl: float = 4.0) -> None:
        nonlocal notice
        notice = (msg, style, time.monotonic() + ttl)

    while True:
        h, w = win.getmaxyx()
        names = [r.stem for r, _ in ordered_records(active_states=ACTIVE, wait_states=WAIT_STATES)]
        if mode == "o" and names and focus not in names:
            focus = names[0]
        elif not names:
            focus = None
            if mode == "d":
                mode = "o"

        if prompt_kind == "del_one" and focus:
            foot = [f"Remove '{focus}' from xp? (keeps process & files)  [y] Yes  [N] Cancel"]
            foot_style = "warn"
        elif prompt_kind == "clear_menu":
            foot = ["Remove entries (keeps processes & files):  [c] Completed  [a] All  [Esc] Cancel"]
            foot_style = "warn"
        else:
            prompt_kind = None
            foot = list(FOOT_FULL if w >= 104 else (FOOT_MID if w >= 56 else FOOT_MIN))
            foot_style = "accent"

        active_notice = notice if (notice and time.monotonic() < notice[2]) else None
        if not active_notice:
            notice = None

        extra_notice = 1 if active_notice else 0
        size = max(1, h - 1 - len(foot) - 1 - extra_notice)
        hdr_l, hdr_r, raw_rows = render(
            mode, focus, w, size, show_all=show_all, err_only=err_only, paused=paused, nonblock=True
        )
        maxw = max(2, w - 1)
        body = [(s, st) for line, st in raw_rows for s in wrap(clean(line), maxw)]
        if len(body) > size:
            foot[-1] += f"  {min(offset + size, len(body))}/{len(body)}"
        offset = max(0, min(offset, max(0, len(body) - size)))
        win.erase()
        hdr_attr = (curses.color_pair(1) if colors else 0) | curses.A_REVERSE | curses.A_BOLD
        try:
            win.addstr(0, 0, pad_lr(hdr_l, hdr_r, maxw), hdr_attr)
        except curses.error:
            pass
        for idx, (line, st) in enumerate(body[offset : offset + size], 1):
            try:
                win.addstr(idx, 0, next(wrap(line, maxw)), attr_for(st))
            except curses.error:
                pass
        cur_y = 1 + size
        if active_notice and cur_y < h:
            try:
                win.addstr(cur_y, 0, next(wrap(clean(active_notice[0]), maxw)), attr_for(active_notice[1]))
            except curses.error:
                pass
            cur_y += 1
        if cur_y < h:
            try:
                win.addstr(cur_y, 0, "─" * maxw, curses.A_DIM)
            except curses.error:
                pass
            cur_y += 1
        for j, fline in enumerate(foot):
            y = cur_y + j
            if y < h:
                try:
                    win.addstr(y, 0, next(wrap(fline, maxw)), attr_for(foot_style))
                except curses.error:
                    pass
        win.refresh()
        win.timeout(-1 if paused else 2000)
        try:
            k = win.get_wch()
        except curses.error:
            continue
        if isinstance(k, str):
            k = k.lower()

        # Handle confirmation prompts first
        if prompt_kind == "del_one":
            prompt_kind = None
            if k == "y" and focus:
                try:
                    unregister(focus)
                    set_notice(f"Removed '{focus}' from xp", "ok")
                    if mode == "d":
                        mode = "o"
                    focus = None
                except OSError as exc:
                    set_notice(f"Cannot remove '{focus}': {exc}", "err")
            else:
                set_notice("Cancelled", "dim", 2.0)
            continue
        if prompt_kind == "clear_menu":
            prompt_kind = None
            if k == "c":
                n = prune_completed()
                set_notice(f"Removed {n} completed entry(s)" if n else "No completed entries to remove", "ok" if n else "dim")
            elif k == "a":
                n = clear_all()
                focus = None
                mode = "o"
                set_notice(f"Cleared {n} entry(s)" if n else "Nothing to clear", "ok" if n else "dim")
            else:
                set_notice("Cancelled", "dim", 2.0)
            continue

        names = [r.stem for r, _ in ordered_records(active_states=ACTIVE, wait_states=WAIT_STATES)]
        if k in ("q", "\x03"):
            break
        if k == " ":
            paused = not paused
            continue
        if k == "v":
            if mode in ("s", "l", "t"):
                show_all = not show_all
                offset = 0
            continue
        if k == "e":
            if mode == "l":
                err_only = not err_only
            else:
                mode = "l"
                err_only = True
            offset = 0
            continue
        if k == "a":
            try:
                added = discover_running_tasks()
                if added:
                    focus = added[0]
                    set_notice(f"Discovered {len(added)} running task(s): {', '.join(added[:4])}", "ok")
                else:
                    set_notice("No new running experiment tasks found", "dim")
            except OSError as exc:
                set_notice(f"Scan failed (read-only registry?): {exc}", "err")
            continue
        if k == "d":
            if focus and focus in names:
                prompt_kind = "del_one"
            else:
                set_notice("No experiment selected", "dim", 2.0)
            continue
        if k == "x":
            if names:
                prompt_kind = "clear_menu"
            else:
                set_notice("No entries to clear", "dim", 2.0)
            continue
        if k == curses.KEY_NPAGE:
            offset += size
            continue
        if k == curses.KEY_PPAGE:
            offset -= size
            continue
        if k == "j":
            offset += 3
            continue
        if k == "k":
            offset -= 3
            continue
        if k == curses.KEY_HOME:
            offset = 0
            continue
        if k == curses.KEY_END:
            offset = max(0, len(body) - size)
            continue
        if k in ("r", curses.KEY_RESIZE):
            continue
        offset = 0
        if k in ("h", "?"):
            if mode == "h":
                mode = prior
            else:
                prior, mode = mode, "h"
        elif k in ("0", "\x1b"):
            mode = "o"
            if names and focus not in names:
                focus = names[0]
        elif k in ("g", "s", "l", "t"):
            mode = k
        elif isinstance(k, str) and k in "123456789" and int(k) <= len(names):
            focus = names[int(k) - 1]
            show_all = False
            mode = "d"
        elif names and k in (curses.KEY_DOWN, curses.KEY_UP):
            pos = names.index(focus) if focus in names else 0
            pos = (pos + (1 if k == curses.KEY_DOWN else -1)) % len(names)
            focus = names[pos]
            if mode in ("s", "l", "t"):
                show_all = False
            if mode == "h":
                mode = "o"
        elif names and k in ("\n", "\r", curses.KEY_ENTER):
            if focus not in names:
                focus = names[0]
            show_all = False
            mode = "d"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="xp",
        usage="xp [-1] [-g | -r | -q | -l] [NAME | scan | prune | clear | add ... | forget ...]",
        description="Lightweight, read-only terminal monitor for background experiments.",
        epilog="\n".join(GUIDE),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("args", nargs="*", metavar="NAME")
    p.add_argument("-1", "--once", action="store_true", help="Render once and exit")
    modes = p.add_mutually_exclusive_group()
    for flag, long_flag, key, help_text in [
        ("-g", "--gpu", "g", "System resources (GPU, CPU, RAM, Disk)"),
        ("-r", "--results", "s", "Metrics and result tables"),
        ("-q", "--queue", "t", "Queue and stages"),
        ("-l", "--logs", "l", "Recent log lines"),
    ]:
        modes.add_argument(flag, long_flag, dest="view", action="store_const", const=key, help=help_text)
    p.add_argument("--log", help="Log file path when registering with 'xp add'")
    p.add_argument("--session", help="Terminal/tmux session name when registering with 'xp add'")
    p.add_argument("--version", action="version", version=f"exp-progress {__version__}")
    return p


def _handle_mutation(o: argparse.Namespace, ap: argparse.ArgumentParser) -> bool:
    a = o.args
    if a == ["scan"]:
        added = discover_running_tasks()
        if added:
            print(f"Discovered {len(added)} running task(s): {', '.join(added)}")
        else:
            print("No new running experiment tasks found.")
        return True
    if a == ["prune"]:
        n = prune_completed()
        print(f"Removed {n} completed entry(s).")
        return True
    if a == ["clear"]:
        n = clear_all()
        print(f"Cleared {n} entry(s).")
        return True
    if a[:1] == ["forget"]:
        if len(a) != 2:
            ap.error("xp forget NAME")
        try:
            unregister(a[1])
        except ValueError as exc:
            ap.error(str(exc))
        return True
    if a[:1] != ["add"]:
        return False
    if len(a) != 3:
        ap.error("xp add NAME STATUS.json")
    try:
        register(a[1], a[2], log_file=o.log, session=o.session, overwrite=False)
    except (ValueError, FileExistsError) as exc:
        ap.error(str(exc))
    print(a[1], Path(a[2]).expanduser().resolve())
    return True


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    o = ap.parse_args(argv)
    if _handle_mutation(o, ap):
        return
    if len(o.args) > 1 or o.log or o.session:
        ap.error("Run 'xp -h' for usage.")
    focus = o.args[0] if o.args else None
    if focus:
        try:
            validate_name(focus)
        except ValueError as exc:
            ap.error(str(exc))
        if not registry_entry(focus).exists():
            ap.error(f"Not registered: {focus} (run 'xp' to list registered experiments).")
    mode = o.view or ("d" if focus else "o")
    if not o.once and sys.stdout.isatty() and sys.stdin.isatty() and os.environ.get("TERM", "dumb") != "dumb":
        try:
            curses.wrapper(live, mode, focus)
        except KeyboardInterrupt:
            pass
    else:
        w = shutil.get_terminal_size().columns
        hdr_l, hdr_r, rows = render(mode, focus, w)
        print(clean(pad_lr(hdr_l.strip(), hdr_r.strip(), max(20, w))))
        for txt, _ in rows:
            print(clean(txt))


if __name__ == "__main__":
    main()
