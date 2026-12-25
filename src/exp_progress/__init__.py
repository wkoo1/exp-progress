"""exp-progress (xp): lightweight terminal monitor for background experiments."""

from .core import clear_all, discover_running_tasks, prune_completed, register, state_dir, unregister
from .writer import ProgressWriter

__all__ = [
    "ProgressWriter",
    "register",
    "unregister",
    "discover_running_tasks",
    "prune_completed",
    "clear_all",
    "state_dir",
    "__version__",
]
__version__ = "0.1.0"
