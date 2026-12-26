# exp-progress (`xp`)

A lightweight, read-only terminal monitor for background experiments (ML training, evaluation, sweeps, and batch jobs).

![exp-progress terminal monitor preview](docs/preview.svg)

- **Zero-code tracking**: start your experiment as usual, open `xp`, and press **`A`** (or run `xp scan`) to auto-discover running GPU/Python jobs, track PIDs, elapsed time, VRAM (GiB), and redirected logs—no code changes required.
- **Exact progress bars & smart logs**: optionally write a tiny atomic `status.json` (or use `ProgressWriter`) for live bars, ETA, aligned metric tables, and queues. Multi-task queues (nested `status.json` directories or `parent` field) automatically pin parent jobs at the top with indented subtasks; logs auto-strip ANSI codes, collapse `\r` progress bars, highlight errors/warnings, and surface failure causes in the overview.
- **Zero required dependencies (Linux/macOS)**: runs on the Python standard library (`curses`, `json`, `os`); Windows automatically installs `windows-curses`. Optionally install `psutil` (`[system]`) for CPU/RAM and process-tree VRAM metrics.
- **Non-intrusive & cross-platform**: no daemon, zero GPU memory usage, never signals your jobs. Works on Linux, macOS, and Windows (Windows Terminal / WSL2), SSH, `tmux`/`screen`, and read-only sandboxes.

## Installation

Install directly from GitHub:

```bash
pip install "git+https://github.com/wkoo1/exp-progress.git"
```

With optional CPU/RAM and process-tree VRAM support (`psutil`):

```bash
pip install "exp-progress[system] @ git+https://github.com/wkoo1/exp-progress.git"
```

Or install locally (useful on offline servers):

```bash
pip install --user .
```

## Quick Start

Run your experiment as usual, then open `xp` in any terminal and press **`A`** (or run `xp scan`):

```bash
xp
```

That's it—no code changes needed. `xp` finds your running GPU / Python jobs (collapsing DataLoader/DDP child workers) and tracks their status, VRAM, elapsed time, and logs live.

> **Windows & macOS note:** `xp scan` cannot auto-detect arbitrary shell redirections (e.g. `> custom.log 2>&1`). Name the log `run.log` / `train.log` / `experiment.log`, or attach it via `xp add --log PATH`.

## Optional: Exact Progress Bars & Metrics

For live percentage bars, ETA, and metric tables, `xp` reads a `status.json` file that your job periodically overwrites. Two ways to produce it:

- **Python (`ProgressWriter`, recommended)**: automatically writes `status.json` (including PID, speed, ETA) and registers the job with `xp`:

```python
from exp_progress import ProgressWriter

with ProgressWriter("resnet50", total=100) as pw:
    for step in range(1, 101):
        pw.update(completed=step, stage="train", metrics={"loss": round(1.0 / step, 4)})
```

- **Any language / script**: periodically write `status.json` yourself (see schema below). If it lives in the job's working directory, `A` / `xp scan` attaches it automatically; only run `xp add` when it's in another path or you want a custom name / log / session:

```bash
xp add resnet50 /abs/path/to/status.json --log /abs/path/to/train.log --session exp1
```

## CLI Usage

```bash
xp                  # Interactive live monitor (refreshes every 2s)
xp scan             # Auto-discover and register running experiment processes
xp resnet50         # Single experiment details
xp -1               # Static snapshot (great for scripts or non-TTY)
xp -g               # GPU, CPU, RAM, and per-job disk / VRAM
xp -r resnet50      # Metrics and result tables
xp -q               # Queue and stage status
xp -l resnet50      # Tail recent log lines with progress summary & error highlight
xp forget resnet50  # Remove one entry from xp
xp prune            # Remove all completed / exited entries
xp clear            # Remove all entries (processes, files & logs stay intact)
```

## Interactive Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `1`-`9` / `Enter` | Open selected experiment details (adaptive recent logs) |
| `0` / `Esc` | Return to overview |
| `Up` / `Down` | Move selection or switch experiment |
| `G` / `S` / `T` / `L` | Switch to Resources / Results / Queue / Logs |
| `V` | Toggle single experiment vs. all experiments (in `S`/`T`/`L`) |
| `E` | Filter logs to errors & warnings only |
| `A` | Auto-scan and register running tasks on this machine |
| `D` / `X` | Delete selected entry / clear completed or all entries |
| `Space` | Pause / resume auto-refresh |
| `j` / `k`, `PgUp` / `PgDn`, `Home` / `End` | Scroll lines, pages, or jump to top / bottom |
| `Tab` | Switch UI language (`EN` / `ZH` / `JA`, saved automatically) |
| `R` / `H` / `Q` | Refresh now / toggle help / quit (experiments keep running) |

## `status.json` Schema (Example)

Example snapshot of a live `status.json` (overwritten periodically by your job; only `status`, `completed`, and `total` are required):

```json
{
  "name": "ResNet-50 on ImageNet",
  "status": "running",
  "stage": "train",
  "completed": 420,
  "total": 1000,
  "epoch": 5,
  "step": 420,
  "pid": 12345,
  "started_at": "2026-12-25T17:00:00+09:00",
  "updated": "2026-12-25T17:10:00+09:00",
  "sec_per_task": 1.42,
  "eta_seconds": 823.6,
  "stale_after": 600,
  "metrics": {"loss": 0.312, "acc": 76.4},
  "tables": [
    {
      "title": "Validation Summary (%)",
      "columns": ["Method", "Fold0", "Fold1", "Mean"],
      "rows": [["Baseline", "70.1", "71.3", "70.7"], ["Ours", "73.4", "74.0", "73.7"]]
    }
  ],
  "queue": [
    {"name": "eval-val", "stage": "eval", "status": "pending"}
  ]
}
```

## Configuration

- Registry directory defaults to `~/.local/state/exp-progress`. Override it with the `EXP_PROGRESS_DIR` environment variable.
- UI language defaults to English (`en`); switch anytime with `Tab`, `--lang en|zh|ja`, or `XP_LANG`.
- `xp` never creates or modifies the registry directory during read-only views (`xp`, `xp -1`, `xp -g`, etc.).

## License

MIT
