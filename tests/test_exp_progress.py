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

    def test_log_features_error_surface_and_metrics_layout(self) -> None:
        e1 = Path(self._tmp.name) / "fail_job"
        e1.mkdir()
        log1 = e1 / "run.log"
        lines = [f"step {i}: loss={1.0 / (i + 1):.4f}" for i in range(1, 25)]
        lines.extend(
            [
                "\x1b[33mWARNING: grad norm spike\x1b[0m",
                "bar 10%\rbar 60%\rbar 100%",
                "RuntimeError: CUDA out of memory",
                "exiting...",
            ]
        )
        log1.write_text("\n".join(lines) + "\n", encoding="utf-8")
        s1 = e1 / "status.json"
        s1.write_text(
            json.dumps(
                {
                    "status": "failed",
                    "completed": 30,
                    "total": 100,
                    "stage": "train",
                    "epoch": 2,
                    "log_file": str(log1),
                    "metrics": {"loss": 0.41234, "acc": 81.2, "mIoU": 68.55, "f1": 0.77, "lr": 0.0001},
                }
            ),
            encoding="utf-8",
        )
        register("fail_job", s1)

        e2 = Path(self._tmp.name) / "ok_job"
        e2.mkdir()
        log2 = e2 / "run.log"
        log2.write_text("epoch 1 ok\nepoch 2 ok\n", encoding="utf-8")
        s2 = e2 / "status.json"
        s2.write_text(
            json.dumps(
                {
                    "status": "completed",
                    "completed": 100,
                    "total": 100,
                    "log_file": str(log2),
                    "results": {
                        "Baseline": {"mIoU": 65.123, "FB_IoU": 78.4},
                        "Ours": {"mIoU": 68.912, "FB_IoU": 81.25},
                    },
                }
            ),
            encoding="utf-8",
        )
        register("ok_job", s2)

        # Overview surfaces last error from log and uses GiB (no MiB)
        _, _, rows_o = render("o", "fail_job", 100, nonblock=True)
        self.assertTrue(any("CUDA out of memory" in t and st == "err" for t, st in rows_o))
        self.assertFalse(any("MiB" in t for t, _ in rows_o))

        # Detail view shows 8 log lines statically and adapts to tall height
        _, _, rows_d = render("d", "fail_job", 100)
        _, _, rows_d_tall = render("d", "fail_job", 100, height=40)
        log_hdr_idx = next(i for i, (t, _) in enumerate(rows_d) if "run.log" in t)
        self.assertEqual(len(rows_d[log_hdr_idx + 1 :]), 8)
        self.assertGreater(len(rows_d_tall), len(rows_d))

        # Log view: summary bar, ANSI strip, CR collapse, error/warn highlight, err_only, show_all
        hdr_l, _, rows_l = render("l", "fail_job", 100)
        self.assertIn("fail_job (1/2)", hdr_l)
        self.assertTrue(any("30/100" in t for t, _ in rows_l))
        self.assertTrue(any(t == "WARNING: grad norm spike" and st == "warn" for t, st in rows_l))
        self.assertTrue(any(t == "bar 100%" for t, _ in rows_l))
        self.assertFalse(any("bar 10%" in t for t, _ in rows_l))
        self.assertTrue(any("CUDA out of memory" in t and st == "err" for t, st in rows_l))

        hdr_err, _, rows_err = render("l", "fail_job", 100, err_only=True, paused=True)
        self.assertIn("[ERR/WARN]", hdr_err)
        self.assertIn("[PAUSED]", hdr_err)
        self.assertFalse(any("exiting..." in t for t, _ in rows_err))

        _, _, rows_clean = render("l", "ok_job", 100, err_only=True)
        self.assertTrue(any("No errors or warnings" in t and st == "ok" for t, st in rows_clean))

        hdr_all, _, rows_all = render("l", "fail_job", 100, show_all=True)
        self.assertIn("All (2)", hdr_all)
        self.assertTrue(any("fail_job" in t for t, _ in rows_all) and any("ok_job" in t for t, _ in rows_all))

        # Results view: aligned scalar table + nested comparison table
        _, _, rows_s2 = render("s", "ok_job", 100)
        self.assertTrue(any("Baseline" in t and "65.123" in t for t, _ in rows_s2))
        self.assertTrue(any("Ours" in t and "81.25" in t for t, _ in rows_s2))

    def test_parent_queue_pinned_top_and_indented_subtasks(self) -> None:
        base = Path(self._tmp.name) / "batch_run"
        for sub, st in (("a_done", "completed"), ("z_running", "running"), ("m_done", "completed")):
            p = base / sub / "status.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"status": st, "completed": 50, "total": 100}), encoding="utf-8")
            register(sub, p)
        parent_p = base / "status.json"
        parent_p.write_text(json.dumps({"status": "running", "completed": 250, "total": 300}), encoding="utf-8")
        register("q_total", parent_p)

        _, _, rows_o = render("o", "q_total", 100, nonblock=True)
        heads = [t for t, _ in rows_o if "[" in t and ("] q_total" in t or "] z_running" in t or "] a_done" in t or "] m_done" in t)]
        self.assertEqual(len(heads), 4)
        self.assertIn("[1] q_total", heads[0])
        self.assertNotIn("└─", heads[0])
        self.assertIn("└─", heads[1])
        self.assertIn("[2] z_running", heads[1])
        self.assertIn("[3] a_done", heads[2])
        self.assertIn("[4] m_done", heads[3])

        # Single detail view should not indent child heading
        _, _, rows_d = render("d", "z_running", 100)
        self.assertTrue(any("[2] z_running" in t and "└─" not in t for t, _ in rows_d))

    def test_i18n_languages_and_lang_pref(self) -> None:
        from exp_progress.cli import load_lang, save_lang

        self.assertEqual(load_lang(), "en")
        hdr_en, hdr_r_en, _ = render("o", None, 100)
        self.assertIn("Overview", hdr_en)
        self.assertIn("EN", hdr_r_en)
        self.assertFalse(self.root.exists())

        for code, expected in (("zh", "实验总览"), ("ja", "実験一覧"), ("en", "Overview")):
            hdr_l, hdr_r, _ = render("o", None, 100, lang=code)
            self.assertIn(expected, hdr_l)
            self.assertIn(code.upper(), hdr_r)

        save_lang("zh")
        self.assertEqual(load_lang(), "zh")
        hdr_saved, _, _ = render("o", None, 100)
        self.assertIn("实验总览", hdr_saved)

    def test_windows_runner_matching_and_no_curses_fallback(self) -> None:
        from exp_progress import cli as cli_mod
        from exp_progress.core import _is_experiment_proc

        self.assertTrue(_is_experiment_proc({"pid": 100, "cmdline": ["C:\\Python311\\python.exe", "train.py"]}, set()))
        self.assertTrue(_is_experiment_proc({"pid": 101, "cmdline": ["torchrun.exe", "-m", "pkg.train"]}, set()))
        self.assertFalse(_is_experiment_proc({"pid": 102, "cmdline": ["python.exe", "-c", "print(1)"]}, set()))

        old_curses = cli_mod.curses
        cli_mod.curses = None
        try:
            # Should fall back cleanly to static snapshot without raising when curses is unavailable
            cli_mod.main(["-1"])
        finally:
            cli_mod.curses = old_curses


if __name__ == "__main__":
    unittest.main()
