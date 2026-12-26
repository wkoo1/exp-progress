"""Core helpers for exp-progress: registry, atomic JSON I/O, process discovery, and pruning."""

from __future__ import annotations

import getpass
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import psutil
except ImportError:
    psutil = None

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
MAX_JSON_BYTES = 2_000_000

_IGNORE_TOKENS = (
    "vscode-server",
    "antigravity",
    "exp_progress",
    "/bin/xp",
    "pylsp",
    "pyright",
    "jedi",
    "ipykernel",
    "jupyter",
    "tensorboard",
    "multiprocessing.resource_tracker",
    "multiprocessing.spawn",
    "multiprocessing.forkserver",
    "language_server",
    "codex",
)
_ML_RUNNERS = {
    "python",
    "python3",
    "python.exe",
    "python3.exe",
    "pythonw.exe",
    "torchrun",
    "torchrun.exe",
    "deepspeed",
    "deepspeed.exe",
    "accelerate",
    "accelerate.exe",
}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def state_dir() -> Path:
    """Return the registry directory (override with EXP_PROGRESS_DIR)."""
    override = os.environ.get("EXP_PROGRESS_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".local" / "state" / "exp-progress"


def validate_name(name: str) -> str:
    """Validate an experiment short name to prevent path traversal."""
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise ValueError(
            "Name must start with an alphanumeric character and use only letters, digits, ., _, or - (max 80 chars)."
        )
    return name


def sanitize_name(raw: str, fallback: str = "job") -> str:
    """Convert an arbitrary string into a valid xp short name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw.strip()).strip("._-")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"{fallback}-{cleaned}" if cleaned else fallback
    return cleaned[:64]


def registry_entry(name: str, root: Path | None = None) -> Path:
    """Return the registry JSON path for a validated experiment name."""
    validate_name(name)
    return (root or state_dir()) / f"{name}.json"


def list_records(root: Path | None = None) -> list[Path]:
    """List registered experiment metadata files without creating directories."""
    base = root or state_dir()
    if not base.is_dir():
        return []
    return sorted(p for p in base.glob("*.json") if not p.name.startswith("."))


def ordered_records(
    *,
    root: Path | None = None,
    active_states: set[str] | None = None,
    wait_states: set[str] | None = None,
) -> list[tuple[Path, str | None]]:
    """Return records ordered with parent/queue tasks pinned on top, followed by their subtasks.

    Parent/child relationships are inferred from status.json directory nesting
    (or an explicit ``parent`` field in status.json). Each item is ``(record_path, parent_name)``.
    """
    recs = list_records(root)
    if not recs:
        return []
    active = active_states or {"running", "training", "preflight", "starting", "evaluating", "validating", "in_progress"}
    waits = wait_states or {"waiting", "queued", "pending"}
    isolated = is_isolated()

    info: dict[str, dict[str, Any]] = {}
    root_to_name: dict[Path, str] = {}
    for rec in recs:
        name = rec.stem
        job_root: Path | None = None
        state_rank = 1
        has_queue = False
        explicit_parent: str | None = None
        try:
            meta = read_json_obj(rec)
            sf = meta.get("status_file")
            if sf:
                sp = Path(sf)
                job_root = sp.parent.resolve()
                sd = read_json_obj(sp)
                st = str(sd.get("status", "waiting" if not sp.exists() else "unknown"))
                if st in active:
                    raw_pid = sd.get("pid") or meta.get("tracked_pid") or 0
                    pid = int(float(raw_pid)) if raw_pid else 0
                    state_rank = 1 if (pid and not pid_alive(pid) and not isolated) else 0
                elif st in waits:
                    state_rank = 2
                elif st == "completed":
                    state_rank = 3
                else:
                    state_rank = 1
                has_queue = bool(sd.get("queue") or sd.get("is_queue"))
                if isinstance(sd.get("parent"), str) and sd["parent"]:
                    explicit_parent = sd["parent"]
            else:
                if meta.get("cwd"):
                    job_root = Path(meta["cwd"]).resolve()
                raw_pid = meta.get("tracked_pid") or 0
                pid = int(float(raw_pid)) if raw_pid else 0
                state_rank = 0 if (pid_alive(pid) or isolated) else 3
        except (OSError, ValueError, TypeError):
            state_rank = 1
        info[name] = {
            "rec": rec,
            "root": job_root,
            "rank": state_rank,
            "has_queue": has_queue,
            "explicit_parent": explicit_parent,
        }
        if job_root is not None and job_root not in root_to_name:
            root_to_name[job_root] = name

    parent_of: dict[str, str] = {}
    children_of: dict[str, list[str]] = {}
    for name, d in info.items():
        par: str | None = None
        ep = d["explicit_parent"]
        if ep and ep in info and ep != name:
            par = ep
        elif d["root"] is not None:
            for anc in d["root"].parents:
                cand = root_to_name.get(anc)
                if cand and cand != name:
                    par = cand
                    break
        if par:
            parent_of[name] = par
            children_of.setdefault(par, []).append(name)

    def sort_key(n: str) -> tuple[int, str]:
        return (info[n]["rank"], n)

    top_groups = [n for n in info if n not in parent_of and (n in children_of or info[n]["has_queue"])]
    standalone = [n for n in info if n not in parent_of and n not in top_groups]
    top_groups.sort(key=sort_key)
    standalone.sort(key=sort_key)

    result: list[tuple[Path, str | None]] = []
    seen: set[str] = set()

    def emit(n: str, par: str | None) -> None:
        if n in seen:
            return
        seen.add(n)
        result.append((info[n]["rec"], par))
        for ch in sorted(children_of.get(n, []), key=sort_key):
            emit(ch, n)

    for n in top_groups:
        emit(n, None)
    for n in standalone:
        emit(n, None)
    for n in info:
        if n not in seen:
            emit(n, None)
    return result


def read_json_obj(path: Path, max_bytes: int = MAX_JSON_BYTES) -> dict[str, Any]:
    """Read a JSON object from disk with UTF-8 encoding and size guard."""
    if not path.is_file() or path.stat().st_size > max_bytes:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")
    return data


def atomic_write_json(path: Path, data: dict[str, Any], dir_mode: int = 0o700) -> None:
    """Atomically write a JSON object using a sibling temp file and os.replace."""
    path.parent.mkdir(mode=dir_mode, parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", delete=False
        ) as f:
            tmp_path = f.name
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def register(
    name: str,
    status_file: str | Path | None = None,
    *,
    log_file: str | Path | None = None,
    session: str | None = None,
    tracked_pid: int | None = None,
    cwd: str | Path | None = None,
    cmd: str | None = None,
    started_at: str | None = None,
    overwrite: bool = False,
    root: Path | None = None,
) -> Path:
    """Register an experiment status.json (or a live process) with xp."""
    base = root or state_dir()
    rec = registry_entry(name, base)
    resolved_status = str(Path(status_file).expanduser().resolve()) if status_file is not None else ""
    old: dict[str, Any] = {}
    if rec.exists():
        try:
            old = read_json_obj(rec)
        except (OSError, ValueError):
            old = {}
        existing_status = old.get("status_file", "")
        if not overwrite and existing_status and resolved_status and existing_status != resolved_status:
            raise FileExistsError(
                f"Name '{name}' is already registered to {existing_status}. "
                f"Choose another name or run 'xp forget {name}'."
            )
    if resolved_status:
        old["status_file"] = resolved_status
    if log_file is not None:
        old["log_file"] = str(Path(log_file).expanduser().resolve())
    if session is not None:
        old["session"] = str(session)
    if tracked_pid is not None:
        old["tracked_pid"] = int(tracked_pid)
    if cwd is not None:
        old["cwd"] = str(Path(cwd).expanduser().resolve())
    if cmd is not None:
        old["cmd"] = str(cmd)
    if started_at is not None:
        old["started_at"] = str(started_at)
    atomic_write_json(rec, old)
    return rec


def unregister(name: str, *, root: Path | None = None) -> bool:
    """Remove an experiment registration without touching its process, status, or logs."""
    p = registry_entry(name, root)
    existed = p.exists()
    p.unlink(missing_ok=True)
    return existed


def clear_all(*, root: Path | None = None) -> int:
    """Remove all registered entries without touching any running processes or files."""
    removed = 0
    for rec in list_records(root):
        try:
            rec.unlink(missing_ok=True)
            removed += 1
        except OSError:
            pass
    return removed


def prune_completed(*, root: Path | None = None) -> int:
    """Remove entries whose status is completed (or tracked process has exited)."""
    removed = 0
    for rec in list_records(root):
        try:
            meta = read_json_obj(rec)
            sf = meta.get("status_file")
            is_done = False
            if sf:
                st = read_json_obj(Path(sf)).get("status")
                is_done = st == "completed"
            elif meta.get("tracked_pid"):
                is_done = not pid_alive(int(meta["tracked_pid"]))
            if is_done:
                rec.unlink(missing_ok=True)
                removed += 1
        except (OSError, ValueError):
            pass
    return removed


def _win_pid_alive(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # Access denied (5) means the process exists under another privilege level.
        return ctypes.get_last_error() == 5
    try:
        code = wintypes.DWORD()
        if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return code.value == STILL_ACTIVE
        return True
    finally:
        kernel32.CloseHandle(handle)


def pid_alive(pid: int) -> bool:
    """Cross-platform check (Linux, macOS, and Windows) for whether a PID is running."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        if psutil is not None:
            try:
                return bool(psutil.pid_exists(pid))
            except psutil.Error:
                pass
        try:
            return _win_pid_alive(pid)
        except OSError:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def is_isolated() -> bool:
    """Detect whether we are inside a PID namespace/container where host PIDs are hidden."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        return Path("/proc/1/comm").read_text(encoding="utf-8").strip() not in ("systemd", "init")
    except OSError:
        return True


def _gpu_compute_pids() -> set[int]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
            creationflags=_NO_WINDOW,
        )
        return {int(line.strip()) for line in out.stdout.splitlines() if line.strip().isdigit()}
    except (OSError, subprocess.SubprocessError):
        return set()


def _detect_fd_log(pid: int) -> Path | None:
    if not sys.platform.startswith("linux"):
        return None
    for fd in ("1", "2"):
        try:
            target = os.readlink(f"/proc/{pid}/fd/{fd}")
        except OSError:
            continue
        if target.startswith("/") and not target.startswith(("/dev/", "/proc/", "/sys/")):
            p = Path(target)
            if p.is_file():
                return p
    return None


def _enum_user_processes() -> list[dict[str, Any]]:
    is_win = sys.platform == "win32"
    my_pid = os.getpid()
    my_uid = None if is_win else os.getuid()
    my_user = getpass.getuser().lower() if is_win else ""
    procs: list[dict[str, Any]] = []
    if psutil is not None:
        attrs = ["pid", "ppid", "username", "cmdline", "cwd", "create_time"] if is_win else [
            "pid", "ppid", "uids", "cmdline", "cwd", "create_time"
        ]
        for p in psutil.process_iter(attrs):
            try:
                info = p.info
                if is_win:
                    uname = (info.get("username") or "").split("\\")[-1].lower()
                    if uname and my_user and uname != my_user:
                        continue
                else:
                    uids = info.get("uids")
                    if uids is not None and uids.real != my_uid:
                        continue
                pid = int(info["pid"])
                if pid == my_pid:
                    continue
                cmdline = info.get("cmdline") or []
                if not cmdline:
                    continue
                procs.append(
                    {
                        "pid": pid,
                        "ppid": int(info.get("ppid") or 0),
                        "cmdline": cmdline,
                        "cwd": info.get("cwd") or "",
                        "create_time": float(info.get("create_time") or time.time()),
                    }
                )
            except (psutil.Error, OSError, ValueError):
                continue
        return procs

    if is_win:
        # Fallback without psutil on Windows via PowerShell CIM query.
        ps_cmd = (
            "Get-CimInstance Win32_Process | "
            "Where-Object { $_.CommandLine } | "
            "ForEach-Object { \"$($_.ProcessId)`t$($_.ParentProcessId)`t$($_.CommandLine)\" }"
        )
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=4,
                check=True,
                creationflags=_NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        for line in out.stdout.splitlines():
            parts = line.split("\t", 2)
            if len(parts) < 3 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
                continue
            pid, ppid, cmd_str = int(parts[0].strip()), int(parts[1].strip()), parts[2].strip()
            if pid == my_pid or not cmd_str:
                continue
            try:
                cmdline = [tok.strip('"') for tok in shlex.split(cmd_str, posix=False) if tok.strip('"')]
            except ValueError:
                cmdline = cmd_str.split()
            if cmdline:
                procs.append({"pid": pid, "ppid": ppid, "cmdline": cmdline, "cwd": "", "create_time": time.time()})
        return procs

    # Fallback without psutil using POSIX `ps`
    try:
        out = subprocess.run(
            ["ps", "-u", str(my_uid), "-o", "pid=,ppid=,args="],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    for line in out.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        pid, ppid, args_str = int(parts[0]), int(parts[1]), parts[2]
        if pid == my_pid:
            continue
        cwd = ""
        if sys.platform.startswith("linux"):
            try:
                cwd = os.readlink(f"/proc/{pid}/cwd")
            except OSError:
                cwd = ""
        procs.append(
            {
                "pid": pid,
                "ppid": ppid,
                "cmdline": args_str.split(),
                "cwd": cwd,
                "create_time": time.time(),
            }
        )
    return procs


def _is_experiment_proc(proc: dict[str, Any], gpu_pids: set[int]) -> bool:
    cmdline = proc["cmdline"]
    joined = " ".join(cmdline)
    low = joined.lower()
    if any(tok in low for tok in _IGNORE_TOKENS):
        return False
    if proc["pid"] in gpu_pids:
        return True
    exe = re.split(r"[/\\]", cmdline[0])[-1].lower()
    if exe in _ML_RUNNERS or exe.startswith("python3."):
        # Must run a script file or module (skip bare interactive REPLs or one-liners `-c`).
        for tok in cmdline[1:]:
            if tok == "-c":
                return False
            if tok.endswith(".py") or tok == "-m":
                return True
    return False


def _derive_name(proc: dict[str, Any], taken: set[str]) -> str:
    cmdline = proc["cmdline"]
    base = ""
    for tok in cmdline[1:]:
        if tok.endswith(".py"):
            base = Path(tok).stem
            break
    if not base and proc.get("cwd"):
        base = Path(proc["cwd"]).name
    if not base:
        base = Path(cmdline[0]).name
    cand = sanitize_name(base, fallback="job")
    if cand not in taken:
        return cand
    cand_pid = f"{cand[:60]}-{proc['pid']}"
    if cand_pid not in taken:
        return cand_pid
    i = 2
    while f"{cand[:60]}-{i}" in taken:
        i += 1
    return f"{cand[:60]}-{i}"


def discover_running_tasks(*, root: Path | None = None) -> list[str]:
    """Scan current user's running experiment processes and register newly discovered ones.

    Read-only with respect to experiments: never modifies or signals any process.
    Returns the list of newly registered short names.
    """
    base = root or state_dir()
    existing_pids: set[int] = set()
    existing_status: set[str] = set()
    taken_names: set[str] = set()
    for rec in list_records(base):
        taken_names.add(rec.stem)
        try:
            meta = read_json_obj(rec)
            if meta.get("tracked_pid"):
                existing_pids.add(int(meta["tracked_pid"]))
            sf = meta.get("status_file")
            if sf:
                existing_status.add(str(Path(sf).resolve()))
                sdata = read_json_obj(Path(sf))
                if sdata.get("pid"):
                    existing_pids.add(int(sdata["pid"]))
        except (OSError, ValueError):
            pass

    gpu_pids = _gpu_compute_pids()
    all_procs = _enum_user_processes()
    candidates = [p for p in all_procs if _is_experiment_proc(p, gpu_pids)]
    cand_pids = {p["pid"] for p in candidates}
    # Collapse child worker processes (e.g. DataLoader / DDP workers) whose parent is already a candidate.
    roots = [p for p in candidates if p["ppid"] not in cand_pids]

    added: list[str] = []
    for p in roots:
        pid = p["pid"]
        if pid in existing_pids:
            continue
        cwd = Path(p["cwd"]) if p.get("cwd") else None
        status_path: Path | None = None
        if cwd and (cwd / "status.json").is_file():
            resolved = str((cwd / "status.json").resolve())
            if resolved in existing_status:
                continue
            status_path = cwd / "status.json"
            existing_status.add(resolved)
        log_path = _detect_fd_log(pid)
        name = _derive_name(p, taken_names)
        taken_names.add(name)
        started_iso = datetime.fromtimestamp(p["create_time"], tz=timezone.utc).astimezone().isoformat(timespec="seconds")
        cmd_str = " ".join(p["cmdline"])[:240]
        register(
            name,
            status_path,
            log_file=log_path,
            tracked_pid=pid,
            cwd=cwd,
            cmd=cmd_str,
            started_at=started_iso,
            overwrite=False,
            root=base,
        )
        existing_pids.add(pid)
        added.append(name)
    return added
