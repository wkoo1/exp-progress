# exp-progress (`xp`)

A lightweight, read-only terminal monitor for background experiments (ML training, evaluation, sweeps, and batch jobs).

- **Zero-code tracking**: start your experiment as usual, open `xp`, and press **`A`** (or run `xp scan`) to auto-discover running GPU/Python jobs, track PIDs, elapsed time, VRAM, and redirected log files—no code changes required.
- **Exact progress bars when you want them**: optionally write a tiny atomic `status.json` (or use the included `ProgressWriter`) for live percentage bars, ETA, metrics, result tables, and queues.
- **Zero required dependencies**: runs on the Python standard library (`curses`, `json`, `os`). Optionally install `psutil` for CPU/RAM and process-tree VRAM metrics.
- **Non-intrusive by design**: no background daemon, zero GPU memory usage, never sends signals to your jobs. Quitting `xp` (`Q`/`Ctrl+C`) or removing entries (`D`/`X`/`xp forget`) never stops an experiment or deletes its files.
- **Cross-platform**: works on Linux and macOS, SSH sessions, `tmux`/`screen`, and read-only sandboxes.

## Installation

Install directly from GitHub:

```bash
pip install "git+https://github.com/wkoo1/exp-progress.git"
```

With optional CPU/RAM and process-tree VRAM support (`psutil`):

```bash
pip install "exp-progress[system] @ git+https://github.com/wkoo1/exp-progress.git"
```

Or install locally / from a built wheel (useful on offline servers):

```bash
pip install --user .
# or:
pip install --user dist/exp_progress-0.1.0-py3-none-any.whl
```

## Quick Start

### Option 1: Zero-code auto-discovery (no changes to your experiment)

1. Start your training or evaluation script as usual (e.g., inside `tmux` or `nohup python train.py > train.log 2>&1 &`).
2. Run `xp` in any terminal and press **`A`** (or run `xp scan` from the shell).
3. `xp` automatically discovers your running GPU / Python experiment processes (collapsing DataLoader/DDP child workers), attaches any redirected log file or `status.json` in their working directory, and tracks them live.

### Option 2: Exact progress bars & metrics via `status.json` or `ProgressWriter`

```python
import time
from exp_progress import ProgressWriter

with ProgressWriter("resnet50", total=100, min_interval=2.0) as pw:
    for step in range(1, 101):
        time.sleep(0.2)
        pw.update(
            completed=step,
            stage="train",
            epoch=(step - 1) // 10 + 1,
            metrics={"loss": round(1.0 / step, 4)},
        )
```

Or register any existing `status.json` manually:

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
xp -l resnet50      # Tail recent log lines (reads last 64 KB only)
xp forget resnet50  # Remove one entry from xp
xp prune            # Remove all completed / exited entries
xp clear            # Remove all entries (processes, files & logs stay intact)
```

## Interactive Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `A` | Auto-scan and register running tasks on this machine |
| `D` | Delete the currently selected entry (asks `[y/N]` confirmation) |
| `X` | Clear entries: `[c]` completed only, `[a]` all entries, `[Esc]` cancel |
| `1`-`9` | Open experiment detail by overview index |
| `0` / `Esc` | Return to overview |
| `Up` / `Down` | Move selection (overview) or switch experiment |
| `Enter` | Open selected experiment details |
| `G` | System resources (GPU, CPU, RAM, disk) |
| `S` | Metrics and result tables |
| `T` | Queue and stages |
| `L` | Recent log lines |
| `PgUp` / `PgDn` | Scroll page |
| `R` | Refresh immediately |
| `H` / `?` | Toggle help |
| `Q` / `Ctrl+C` | Quit monitor (experiments keep running) |

## `status.json` Schema

All fields except `status`, `completed`, and `total` are optional:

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
- `xp` never creates or modifies the registry directory during read-only views (`xp`, `xp -1`, `xp -g`, etc.).

## License

MIT
