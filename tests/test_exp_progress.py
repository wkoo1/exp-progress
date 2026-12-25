"""Unit and CLI tests for exp-progress."""

from __future__ import annotations

import errno
import json
import os
import pty
import select
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from exp_progress import ProgressWriter, clear_all, discover_running_tasks, prune_completed, register, unregister
from exp_progress.cli import render
from exp_progress.core import list_records, pid_alive, read_json_obj, validate_name


class TestCoreAndWriter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "state"
        self._old_env = os.environ.get("EXP_PROGRESS_DIR")
        os.environ["EXP_PROGRESS_DIR"] = str(self.root)

    def tearDown(self) -> None:
        if self._old_env is None:
            os.environ.pop("EXP_PROGRESS_DIR", None)
        else:
            os.environ["EXP_PROGRESS_DIR"] = self._old_env
        self._tmp.cleanup()

    def test_validate_name(self) -> None:
        self.assertEqual(validate_name("exp_1.test-a"), "exp_1.test-a")
        for bad in ("", "../escape", "a/b", ".hidden", "has space", "a" * 81):
            with self.assertRaises(ValueError):
                validate_name(bad)

    def test_pid_alive(self) -> None:
        self.assertTrue(pid_alive(os.getpid()))
        self.assertFalse(pid_alive(0))
        self.assertFalse(pid_alive(-1))
        self.assertFalse(pid_alive(999_999_999))

    def test_progress_writer_success_and_context(self) -> None:
        status_path = Path(self._tmp.name) / "run1" / "status.json"
        with ProgressWriter("run1", status_path, total=10, experiment="Demo Run") as pw:
            pw.update(completed=4, stage="train", epoch=2, metrics={"loss": 0.42})
            data = read_json_obj(status_path)
            self.assertEqual(data["status"], "running")
            self.assertEqual(data["completed"], 4)
            self.assertEqual(data["total"], 10)
            self.assertEqual(data["metrics"]["loss"], 0.42)
        final_data = read_json_obj(status_path)
        self.assertEqual(final_data["status"], "completed")
        self.assertEqual(final_data["completed"], 10)
        self.assertEqual(final_data["eta_seconds"], 0.0)

    def test_progress_writer_exception_records_failure_and_reraises(self) -> None:
        status_path = Path(self._tmp.name) / "run_err" / "status.json"
        with self.assertRaises(RuntimeError):
            with ProgressWriter("run_err", status_path, total=5) as pw:
                pw.update(completed=2, stage="train")
                raise RuntimeError("oom")
        data = read_json_obj(status_path)
        self.assertEqual(data["status"], "failed")
        self.assertIn("RuntimeError: oom", data["error"])

    def test_progress_writer_throttling(self) -> None:
        status_path = Path(self._tmp.name) / "throttled" / "status.json"
        pw = ProgressWriter("throttled", status_path, total=10, min_interval=60.0)
        wrote = pw.update(completed=1)
        self.assertFalse(wrote)
        wrote_forced = pw.update(completed=2, force=True)
        self.assertTrue(wrote_forced)
        self.assertEqual(read_json_obj(status_path)["completed"], 2)

    def test_progress_writer_io_error_does_not_crash_experiment(self) -> None:
        blocker = Path(self._tmp.name) / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")
        pw = ProgressWriter("safe", blocker / "status.json", total=10, auto_register=False)
        self.assertIsNotNone(pw.last_error)
        self.assertFalse(pw.update(completed=1, force=True))
        self.assertIsNotNone(pw.last_error)

    def test_readonly_render_without_existing_state_dir(self) -> None:
        self.assertFalse(self.root.exists())
        hdr_l, _, rows = render("o", None, 100)
        self.assertIn("Overview", hdr_l)
        self.assertTrue(any("Press [A] to scan" in t for t, _ in rows))
        self.assertFalse(self.root.exists())

    def test_null_fields_and_generic_tables(self) -> None:
        status_path = Path(self._tmp.name) / "tbl_exp" / "status.json"
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(
            json.dumps(
                {
                    "name": "Generic Table Test",
                    "status": "running",
                    "stage": "eval",
                    "completed": 50,
                    "total": 100,
                    "shot": None,
                    "epoch": None,
                    "metrics": {"mIoU": 72.5},
                    "tables": [
                        {
                            "title": "Val mIoU (%)",
                            "columns": ["Method", "Fold0", "Mean"],
                            "rows": [["Baseline", "70.0", "70.0"], ["Ours", "72.5", "72.5"]],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        register("tbl_exp", status_path)
        _, _, detail_rows = render("d", "tbl_exp", 100)
        joined_detail = "\n".join(t for t, _ in detail_rows)
        self.assertNotIn("None", joined_detail)
        self.assertIn("50.0%", joined_detail)

        _, _, res_rows = render("s", "tbl_exp", 100)
        joined_res = "\n".join(t for t, _ in res_rows)
        self.assertIn("Val mIoU (%)", joined_res)
        self.assertIn("Baseline", joined_res)
        self.assertIn("72.5", joined_res)

        unregister("tbl_exp")
        self.assertFalse((self.root / "tbl_exp.json").exists())

    def test_discover_running_script_and_prune_clear(self) -> None:
        work = Path(self._tmp.name) / "my_train_job"
        work.mkdir()
        script = work / "train_dummy.py"
        script.write_text("import time; print('epoch 1 loss 0.5', flush=True); time.sleep(30)\n", encoding="utf-8")
        log_file = work / "train.log"
        with log_file.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen([sys.executable, str(script)], cwd=str(work), stdout=lf, stderr=subprocess.STDOUT)
        try:
            time.sleep(0.3)
            added = discover_running_tasks()
            self.assertIn("train_dummy", added)
            # Re-scanning should not duplicate the same PID.
            self.assertNotIn("train_dummy", discover_running_tasks())
            _, _, detail_rows = render("d", "train_dummy", 100)
            detail_text = "\n".join(t for t, _ in detail_rows)
            self.assertIn("Process tracked", detail_text)
            self.assertIn("epoch 1 loss 0.5", detail_text)
        finally:
            proc.terminate()
            proc.wait(timeout=5)

        # Once the process exits, prune_completed should remove it.
        self.assertGreaterEqual(prune_completed(), 1)
        self.assertEqual(list_records(), [])

        # Test clear_all removes both running and completed entries.
        p1 = Path(self._tmp.name) / "a" / "status.json"
        p2 = Path(self._tmp.name) / "b" / "status.json"
        ProgressWriter("a", p1, total=10).update(completed=1, force=True)
        with ProgressWriter("b", p2, total=10):
            pass
        self.assertEqual(len(list_records()), 2)
        self.assertEqual(prune_completed(), 1)
        self.assertEqual([r.stem for r in list_records()], ["a"])
        self.assertEqual(clear_all(), 1)
        self.assertEqual(list_records(), [])

    def test_cli_snapshot_and_pty_curses_actions(self) -> None:
        p1 = Path(self._tmp.name) / "pty1" / "status.json"
        p2 = Path(self._tmp.name) / "pty2" / "status.json"
        ProgressWriter("pty1", p1, total=10).update(completed=5, stage="train", force=True)
        with ProgressWriter("pty2", p2, total=10):
            pass

        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
        res = subprocess.run(
            [sys.executable, "-m", "exp_progress.cli", "-1"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.assertIn("pty1", res.stdout)
        self.assertIn("pty2", res.stdout)

        # Drive PTY: scan (a), prune completed (x -> c), delete remaining (d -> y), quit (q)
        env["TERM"] = "xterm-256color"
        master, slave = pty.openpty()
        proc = subprocess.Popen(
            [sys.executable, "-m", "exp_progress.cli"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            close_fds=True,
        )
        os.close(slave)
        time.sleep(0.3)
        for key in (b"x", b"c", b"d", b"y", b"h", b"0", b"q"):
            os.write(master, key)
            time.sleep(0.12)
            while select.select([master], [], [], 0.05)[0]:
                try:
                    os.read(master, 4096)
                except OSError as exc:
                    if exc.errno == errno.EIO:
                        break
                    raise
        rc = proc.wait(timeout=5)
        os.close(master)
        self.assertEqual(rc, 0)
        self.assertEqual(list_records(), [])


if __name__ == "__main__":
    unittest.main()
