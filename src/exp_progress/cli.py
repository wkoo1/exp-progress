"""Read-only terminal UI (`xp`) for monitoring registered background experiments."""

from __future__ import annotations

import argparse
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

try:
    import curses
except ImportError:
    curses = None  # type: ignore[assignment]

from . import __version__
from .core import (
    atomic_write_json,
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
    state_dir,
    unregister,
    validate_name,
)

try:
    import psutil
except ImportError:
    psutil = None

ISOLATED = is_isolated()
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LANGS = ("en", "zh", "ja")
LANG_TAG = {"en": "EN", "zh": "ZH", "ja": "JA"}
ACTIVE = {"running", "training", "preflight", "starting", "evaluating", "validating", "in_progress"}
WAIT_STATES = {"waiting", "queued", "pending"}
BLOCKS = " ▏▎▍▌▋▊▉█"

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_LOG_ERR_RE = re.compile(
    r"traceback|out of memory|\b(?:error|exception|critical|fatal|oom|killed|segfault|assert(?:ion)?error|runtimeerror|valueerror|keyerror|typeerror|nan)\b",
    re.IGNORECASE,
)
_LOG_WARN_RE = re.compile(r"\b(?:warn|warning|deprecated|retry|retrying|timeout|stalled)\b", re.IGNORECASE)

I18N: dict[str, dict[str, Any]] = {
    "en": {
        "desc": "Lightweight, read-only terminal monitor for background experiments.",
        "h_once": "Render once and exit",
        "h_gpu": "System resources (GPU, CPU, RAM, Disk)",
        "h_res": "Metrics and result tables",
        "h_q": "Queue and stages",
        "h_log": "Recent log lines",
        "h_log_arg": "Log file path when registering with 'xp add'",
        "h_sess_arg": "Terminal/tmux session name when registering with 'xp add'",
        "h_lang": "UI language (en/zh/ja)",
        "err_usage": "Run 'xp -h' for usage.",
        "err_not_found": "Not registered: {name} (run 'xp' to list registered experiments).",
        "views": {
            "o": "Overview",
            "d": "Details",
            "s": "Results",
            "l": "Logs",
            "t": "Queue",
            "g": "Resources",
            "h": "Help",
        },
        "summary": "Total {all}   Active {run}   Wait {wait}   Done {done}   Issue {err}",
        "empty": "No experiments tracked. Press [A] to scan running tasks or run: xp add NAME STATUS.json",
        "unreg": "Not registered  {name}",
        "unreadable": "Unreadable",
        "data_err": "Data unavailable  {err}",
        "ago": "{n}s ago",
        "ago_fmt": "{t} ago",
        "no_log": "No log file. Specify with: xp add NAME STATUS --log PATH",
        "wait_log": "Waiting for log output",
        "no_err_log": "No errors or warnings in recent logs",
        "tag_err": "ERR/WARN",
        "tag_pause": "PAUSED",
        "tag_all": "All",
        "metric_hdr": "Metric",
        "val_hdr": "Value",
        "total_prog": "Progress",
        "cur_stage": "Stage   ",
        "unknown_total": "Done {n}   total unknown",
        "rem_tasks": "Remaining {n}",
        "rem_eta": "ETA {t}",
        "started": "Started {at}   Elapsed {el}",
        "started_only": "Started {at}",
        "avg_speed": "   Avg {v:.3f} s/task",
        "est_end": "Est. finish {at}",
        "pid_alive": "alive",
        "pid_iso": "hidden in sandbox",
        "pid_dead": "exited",
        "proc_tracked": "Process tracked (no status.json)   PID {pid}{el}",
        "elapsed": "   Elapsed {el}",
        "cmd": "Cmd",
        "session": "Session",
        "peak_vram": "Peak VRAM {v:.2f} GiB",
        "dir": "Dir",
        "error": "Error",
        "recent_log": "Recent Logs",
        "st_exited": "process exited - check logs",
        "st_stalled": "stalled - check job",
        "st_proc_done": "exited",
        "no_metrics": "No metrics reported yet",
        "cur_state": "Status",
        "q_empty": "Queue empty",
        "q_none": "No queued tasks reported",
        "q_eta": "Queue ETA {t}",
        "gpu_na": "GPU info unavailable",
        "power": "Power",
        "disk": "Disk free {free:.1f}/{total:.1f} GiB",
        "proc_vram": "Process tree VRAM  {v:.2f} GiB",
        "proc_vram_na": "Process tree VRAM unreported",
        "rec_peak": "Recorded peak  {v:.2f} GiB",
        "prompt_del": "Remove '{name}' from xp? (keeps process & files)  [y] Yes  [N] Cancel",
        "prompt_clear": "Remove entries (keeps processes & files):  [c] Completed  [a] All  [Esc] Cancel",
        "msg_scan_ok": "Discovered {n} running task(s): {names}",
        "msg_scan_none": "No new running experiment tasks found",
        "msg_scan_err": "Scan failed (read-only registry?): {err}",
        "msg_del_ok": "Removed '{name}' from xp",
        "msg_del_err": "Cannot remove '{name}': {err}",
        "msg_prune_ok": "Removed {n} completed entry(s)",
        "msg_prune_none": "No completed entries to remove",
        "msg_clear_ok": "Cleared {n} entry(s)",
        "msg_clear_none": "No entries to clear",
        "msg_no_sel": "No experiment selected",
        "msg_cancel": "Cancelled",
        "foot_full": [
            "[1-9] Detail  [0] Overview  [G] Res  [S] Results  [T] Queue  [L] Logs  [V] All/One  [E] Errs",
            "[Up/Dn] Select  [Enter] Open  [A] Scan  [D] Del  [X] Clear  [Space] Pause  [R] Refresh  [Tab] Lang  [H] Help  [Q] Quit",
        ],
        "foot_mid": [
            "0 Over  G Res  S Res  T Q  L Log  V All  E Err",
            "A Scan  D Del  X Clr  Space  R Ref  Tab Lang  H Help  Q Quit",
        ],
        "foot_min": ["L Log  E Err  A Scan  D Del  X Clr  Tab  Q Quit"],
        "guide_sub": "Auto-refresh every 2s (Space to pause/resume)",
        "guide": [
            "1-9        Open experiment by index     0 / Esc    Back to overview",
            "Up / Down  Move selection               Enter      Open details",
            "G          GPU, CPU, RAM, Disk          S          Metrics & tables",
            "T          Queue & stages               L          Recent log lines",
            "V          Toggle single / all jobs     E          Filter errors & warnings",
            "A          Auto-scan running tasks      D          Delete selected entry",
            "X          Clear (completed / all)      Space      Pause / resume refresh",
            "j / k      Scroll lines  PgUp / PgDn    Home / End Jump top / bottom",
            "R          Refresh now                  Tab        Switch language (EN/ZH/JA)",
            "H / ?      Toggle help                  Q / Ctrl+C Quit (jobs keep running)",
            "",
            "xp                  Interactive monitor  xp NAME       Single job details",
            "xp -1               Static snapshot      xp scan       Discover running jobs",
            "xp -g               System resources     xp -r NAME    Metrics & results",
            "xp -q               Queue & stages       xp -l NAME    Recent logs",
            "xp add NAME /path/to/status.json [--log LOG] [--session SESSION]",
            "xp forget NAME      Remove one entry     xp prune      Remove completed",
            "xp clear            Remove all entries (processes, files & logs stay intact)",
        ],
    },
    "zh": {
        "desc": "轻量级、只读的后台实验进度终端面板",
        "h_once": "只显示一次",
        "h_gpu": "系统资源 (GPU/CPU/RAM/磁盘)",
        "h_res": "实验结果与指标",
        "h_q": "实验队列与阶段",
        "h_log": "最近运行日志",
        "h_log_arg": "登记实验时指定日志路径",
        "h_sess_arg": "登记实验时指定会话名",
        "h_lang": "界面语言 (en/zh/ja)",
        "err_usage": "请用 xp -h 查看用法",
        "err_not_found": "未登记 {name}，请用 xp 查看列表",
        "views": {
            "o": "实验总览",
            "d": "实验详情",
            "s": "实验结果",
            "l": "最近日志",
            "t": "实验队列",
            "g": "系统资源",
            "h": "操作指南",
        },
        "summary": "已登记 {all}   运行 {run}   等待 {wait}   完成 {done}   异常 {err}",
        "empty": "尚未登记实验。按 [A] 自动扫描运行中任务，或运行 xp add NAME STATUS.json",
        "unreg": "未登记  {name}",
        "unreadable": "无法读取",
        "data_err": "数据暂不可读  {err}",
        "ago": "{n}s 前",
        "ago_fmt": "{t} 前",
        "no_log": "暂无日志，可用 xp add NAME STATUS --log PATH 指定",
        "wait_log": "等待日志写入",
        "no_err_log": "最近日志无异常或警告",
        "tag_err": "仅异常",
        "tag_pause": "已暂停",
        "tag_all": "全部",
        "metric_hdr": "指标",
        "val_hdr": "数值",
        "total_prog": "总进度",
        "cur_stage": "当前阶段",
        "unknown_total": "已完成 {n}   总量未知",
        "rem_tasks": "剩余任务 {n}",
        "rem_eta": "剩余 {t}",
        "started": "启动 {at}   已运行 {el}",
        "started_only": "启动 {at}",
        "avg_speed": "   均速 {v:.3f} s/task",
        "est_end": "预计结束 {at}",
        "pid_alive": "进程存在",
        "pid_iso": "进程不可见",
        "pid_dead": "进程已退出",
        "proc_tracked": "进程追踪（无 status.json）   PID {pid}{el}",
        "elapsed": "   已运行 {el}",
        "cmd": "命令",
        "session": "会话",
        "peak_vram": "峰值显存 {v:.2f} GiB",
        "dir": "目录",
        "error": "错误",
        "recent_log": "最近日志",
        "st_exited": "进程已退出，请查日志",
        "st_stalled": "进度停滞，请核对",
        "st_proc_done": "已退出",
        "no_metrics": "暂无已上报指标",
        "cur_state": "当前状态",
        "q_empty": "队列为空",
        "q_none": "未上报其他排队任务",
        "q_eta": "队列剩余 {t}",
        "gpu_na": "GPU 信息不可用",
        "power": "功耗",
        "disk": "磁盘可用 {free:.1f}/{total:.1f} GiB",
        "proc_vram": "进程树显存  {v:.2f} GiB",
        "proc_vram_na": "进程树显存未上报",
        "rec_peak": "程序记录峰值  {v:.2f} GiB",
        "prompt_del": "删除记录 '{name}'？（保留进程与文件）  [y] 确认  [N] 取消",
        "prompt_clear": "清理记录（保留进程与文件）：[c] 已完成  [a] 全部  [Esc] 取消",
        "msg_scan_ok": "已自动发现并登记 {n} 个任务：{names}",
        "msg_scan_none": "未发现新的运行中实验任务",
        "msg_scan_err": "扫描失败（状态目录只读？）：{err}",
        "msg_del_ok": "已移除记录 '{name}'",
        "msg_del_err": "无法移除 '{name}'：{err}",
        "msg_prune_ok": "已清理 {n} 条已完成记录",
        "msg_prune_none": "没有可清理的已完成记录",
        "msg_clear_ok": "已清空 {n} 条记录",
        "msg_clear_none": "当前没有记录可清空",
        "msg_no_sel": "当前未选中实验",
        "msg_cancel": "已取消",
        "foot_full": [
            "[1–9] 详情  [0] 总览  [G] 资源  [S] 结果  [T] 队列  [L] 日志  [V] 全/单  [E] 异常",
            "[↑↓] 选中  [Enter] 打开  [A] 扫描  [D] 删除  [X] 清理  [Space] 暂停  [R] 刷新  [Tab] 语言  [H] 帮助  [Q] 退出",
        ],
        "foot_mid": [
            "0 总览  G 资源  S 结果  T 队列  L 日志  V 全/单  E 异常",
            "A 扫描  D 删除  X 清理  Space 停  R 刷  Tab 语  H 帮  Q 退",
        ],
        "foot_min": ["L 日志  E 异常  A 扫描  D 删  X 清  Tab 语  Q 退"],
        "guide_sub": "每 2 秒自动刷新（按 Space 暂停/恢复）",
        "guide": [
            "1–9   按总览编号打开实验详情    0 / Esc   返回总览",
            "↑ ↓   切换选中实验              Enter     打开详情",
            "G     GPU、CPU、内存、磁盘      S         实验结果与指标",
            "T     实验队列与阶段            L         最近运行日志",
            "V     切换当前实验 / 全部实验   E         日志仅看异常与警告",
            "A     自动扫描本机运行中任务    D         删除当前选中记录",
            "X     一键清理（已完成 / 全部） Space     暂停 / 恢复自动刷新",
            "j / k 滚行  PgUp/Dn 翻页        Home/End  跳至顶部 / 底部",
            "R     立即刷新                  Tab       切换语言 (EN/ZH/JA)",
            "H / ? 开关帮助                  Q / Ctrl+C 退出（不影响实验）",
            "",
            "xp             所有实验         xp scan         扫描运行中任务",
            "xp -1          静态快照         xp demo         单项详情",
            "xp -g          系统资源         xp -r demo      单项结果",
            "xp -q          队列             xp -l demo      最近日志",
            "xp prune       清理已完成       xp clear        清空全部记录",
            "xp add 名称 /路径/status.json [--log 日志] [--session 会话]",
            "xp forget 名称    只移除登记，保留进程、数据和日志",
        ],
    },
    "ja": {
        "desc": "バックグラウンド実験用の軽量・読取専用ターミナルモニター",
        "h_once": "1回だけ表示",
        "h_gpu": "システム資源",
        "h_res": "実験結果と指標",
        "h_q": "キューとステージ",
        "h_log": "最新ログ",
        "h_log_arg": "登録時のログパス",
        "h_sess_arg": "登録時のセッション名",
        "h_lang": "表示言語 (en/zh/ja)",
        "err_usage": "使い方は xp -h を確認してください",
        "err_not_found": "未登録: {name}（xp で一覧を確認）",
        "views": {
            "o": "実験一覧",
            "d": "実験詳細",
            "s": "実験結果",
            "l": "最新ログ",
            "t": "実験キュー",
            "g": "システム資源",
            "h": "操作ガイド",
        },
        "summary": "登録 {all}   実行 {run}   待機 {wait}   完了 {done}   異常 {err}",
        "empty": "実験が未登録です。[A] で実行中タスクを自動検出、または xp add NAME STATUS.json",
        "unreg": "未登録  {name}",
        "unreadable": "読込不可",
        "data_err": "データ読込不可  {err}",
        "ago": "{n}s 前",
        "ago_fmt": "{t} 前",
        "no_log": "ログなし（xp add NAME STATUS --log PATH で指定可）",
        "wait_log": "ログ出力待ち",
        "no_err_log": "最新ログにエラー・警告なし",
        "tag_err": "異常のみ",
        "tag_pause": "一時停止",
        "tag_all": "全て",
        "metric_hdr": "指標",
        "val_hdr": "値",
        "total_prog": "全体進捗",
        "cur_stage": "現在段階",
        "unknown_total": "完了 {n}   総数不明",
        "rem_tasks": "残タスク {n}",
        "rem_eta": "残り {t}",
        "started": "開始 {at}   経過 {el}",
        "started_only": "開始 {at}",
        "avg_speed": "   平均 {v:.3f} s/task",
        "est_end": "終了予測 {at}",
        "pid_alive": "稼働中",
        "pid_iso": "サンドボックス外",
        "pid_dead": "終了済み",
        "proc_tracked": "プロセス監視（status.json なし）   PID {pid}{el}",
        "elapsed": "   経過 {el}",
        "cmd": "コマンド",
        "session": "セッション",
        "peak_vram": "最大VRAM {v:.2f} GiB",
        "dir": "ディレクトリ",
        "error": "エラー",
        "recent_log": "最新ログ",
        "st_exited": "プロセス終了（要ログ確認）",
        "st_stalled": "進捗停止（要確認）",
        "st_proc_done": "終了",
        "no_metrics": "報告済み指標なし",
        "cur_state": "現在状態",
        "q_empty": "キュー空",
        "q_none": "他の待機タスクなし",
        "q_eta": "キュー残り {t}",
        "gpu_na": "GPU 情報なし",
        "power": "消費電力",
        "disk": "ディスク空き {free:.1f}/{total:.1f} GiB",
        "proc_vram": "プロセス木VRAM  {v:.2f} GiB",
        "proc_vram_na": "プロセス木VRAM未報告",
        "rec_peak": "記録ピーク  {v:.2f} GiB",
        "prompt_del": "'{name}' の登録を削除？（プロセス・ファイルは保持） [y] はい [N] キャンセル",
        "prompt_clear": "登録を削除（プロセス・ファイルは保持）：[c] 完了済み  [a] 全て  [Esc] キャンセル",
        "msg_scan_ok": "{n} 件の実行中タスクを検出・登録しました：{names}",
        "msg_scan_none": "新しい実行中タスクは見つかりませんでした",
        "msg_scan_err": "スキャン失敗（読取専用？）：{err}",
        "msg_del_ok": "'{name}' の登録を削除しました",
        "msg_del_err": "'{name}' を削除できません：{err}",
        "msg_prune_ok": "完了済み {n} 件を削除しました",
        "msg_prune_none": "削除対象の完了済み項目がありません",
        "msg_clear_ok": "全 {n} 件を削除しました",
        "msg_clear_none": "削除対象の項目がありません",
        "msg_no_sel": "実験が選択されていません",
        "msg_cancel": "キャンセルしました",
        "foot_full": [
            "[1–9] 詳細  [0] 一覧  [G] 資源  [S] 結果  [T] キュー  [L] ログ  [V] 全/単  [E] 異常",
            "[↑↓] 選択  [Enter] 開く  [A] 検出  [D] 削除  [X] 一括  [Space] 停止  [R] 更新  [Tab] 言語  [H] ヘルプ  [Q] 終了",
        ],
        "foot_mid": [
            "0 一覧  G 資源  S 結果  T キュー  L ログ  V 全/単  E 異常",
            "A 検出  D 削除  X 一括  Space 停  R 更  Tab 語  H 助  Q 終",
        ],
        "foot_min": ["L ログ  E 異常  A 検出  D 削  X 括  Tab 語  Q 終"],
        "guide_sub": "2秒ごとに自動更新（Space で一時停止/再開）",
        "guide": [
            "1–9   番号で実験詳細を開く      0 / Esc   一覧へ戻る",
            "↑ ↓   実験を選択                Enter     詳細を開く",
            "G     GPU・CPU・RAM・ディスク   S         実験結果・指標",
            "T     キューとステージ          L         最新ログ",
            "V     単一 / 全実験の切替       E         エラー・警告のみ表示",
            "A     実行中タスクを自動検出    D         選択項目を削除",
            "X     一括削除（完了 / 全て）   Space     自動更新を一時停止/再開",
            "j / k 行スクロール  PgUp/Dn     Home/End  先頭 / 末尾へ移動",
            "R     今すぐ更新                Tab       言語切替 (EN/ZH/JA)",
            "H / ? ヘルプ切替                Q / Ctrl+C 終了（実験は継続）",
            "",
            "xp             全実験           xp scan         実行中タスク検出",
            "xp -1          静的表示         xp demo         個別詳細",
            "xp -g          システム資源     xp -r demo      個別結果",
            "xp -q          キュー           xp -l demo      最新ログ",
            "xp prune       完了済みを削除   xp clear        全登録を削除",
            "xp add 名前 /path/status.json [--log ログ] [--session セッション]",
            "xp forget 名前    登録のみ解除（プロセス・データ・ログは保持）",
        ],
    },
}


def load_lang(cli_lang: str | None = None) -> str:
    for cand in (cli_lang, os.environ.get("XP_LANG")):
        if cand in LANGS:
            return cand
    prefs = state_dir() / ".prefs.json"
    try:
        saved = read_json_obj(prefs).get("lang")
        if saved in LANGS:
            return str(saved)
    except (OSError, ValueError):
        pass
    return "en"


def save_lang(lang: str) -> None:
    if lang not in LANGS:
        return
    prefs_path = state_dir() / ".prefs.json"
    try:
        prefs = read_json_obj(prefs_path)
    except (OSError, ValueError):
        prefs = {}
    prefs["lang"] = lang
    try:
        atomic_write_json(prefs_path, prefs)
    except OSError:
        pass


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


def progress_bar(completed: int, total: int, width: int, tr: dict[str, Any]) -> str:
    if total <= 0:
        return tr["unknown_total"].format(n=completed)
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


def metrics_rows(status: dict[str, Any], width: int, brief: bool = False, tr: dict[str, Any] | None = None) -> list[tuple[str, str]]:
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
            mh = tr["metric_hdr"] if tr else "Metric"
            vh = tr["val_hdr"] if tr else "Value"
            kw = max(disp_width(mh), max(disp_width(k) for k, _ in scalars))
            vw = max(disp_width(vh), max(disp_width(v) for _, v in scalars))
            lines.append((f"{_pad_col(mh, kw)}   {_pad_col(vh, vw, True)}", "dim"))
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


def ago_str(sec: int, tr: dict[str, Any]) -> str:
    sec = max(0, int(sec))
    if sec < 60:
        return tr["ago"].format(n=sec)
    if sec < 3600:
        m, s = divmod(sec, 60)
        return tr["ago_fmt"].format(t=f"{m}m{s:02}s")
    h, rem = divmod(sec, 3600)
    return tr["ago_fmt"].format(t=f"{h}h{rem // 60:02}m")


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


def tail_log(path: Path | None, limit: int, tr: dict[str, Any], err_only: bool = False) -> list[tuple[str, str]]:
    if not path or not path.is_file():
        return [(tr["no_log"], "dim")]
    with path.open("rb") as f:
        st = os.fstat(f.fileno())
        f.seek(max(0, st.st_size - 131072))
        data = f.read().decode(errors="replace")
    age = max(0, int(time.time() - st.st_mtime))
    rows = [ln for ln in (clean_log_line(v) for v in data.split("\n")) if ln]
    out: list[tuple[str, str]] = [(f"{path}   {ago_str(age, tr)}", "dim")]
    if err_only:
        filtered = [(r, log_style(r)) for r in rows if log_style(r) in ("err", "warn")]
        if filtered:
            out.extend(filtered[-max(1, limit) :])
        else:
            out.append((tr["no_err_log"], "ok"))
        return out
    if rows:
        out.extend((r, log_style(r)) for r in rows[-max(1, limit) :])
    else:
        out.append((tr["wait_log"], "dim"))
    return out


class Job:
    def __init__(self, rec: Path, tr: dict[str, Any]) -> None:
        self.name = rec.stem
        self.tr = tr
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
                self.state = tr["st_exited"]
                self.health = "err"
            elif self.age is not None and self.age > num(s.get("stale_after"), 600):
                self.state = tr["st_stalled"]
                self.health = "warn"
        elif self.process_only and not self.alive and not ISOLATED:
            self.state = tr["st_proc_done"]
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
        lines: list[tuple[str, str]] = metrics_rows(self.s, width, brief=brief, tr=self.tr)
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
        return lines or ([] if brief else [(self.tr["no_metrics"], "dim")])

    def queue(self) -> list[tuple[str, str]]:
        tr = self.tr
        lines: list[tuple[str, str]] = [(f"{tr['cur_state']}  {self.state}", self.health)]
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
                lines.append((tr["q_empty"], "dim"))
        else:
            lines.append((tr["q_none"], "dim"))
        if self.s.get("queue_eta_seconds") is not None:
            lines.append((tr["q_eta"].format(t=duration(num(self.s["queue_eta_seconds"]))), "accent"))
        return lines

    def log_summary(self, width: int) -> list[tuple[str, str]]:
        tr = self.tr
        lines: list[tuple[str, str]] = []
        if self.process_only:
            elapsed_txt = tr["elapsed"].format(el=duration(max(0.0, time.time() - self.start))) if self.start else ""
            lines.append(("  " + tr["proc_tracked"].format(pid=self.pid, el=elapsed_txt), "accent" if self.alive else "dim"))
            return lines
        s = self.s
        parts: list[str] = []
        if s.get("stage"):
            parts.append(str(s["stage"]))
        if s.get("shot") is not None:
            parts.append(f"{s['shot']}-shot")
        parts += [f"{k} {s[k]}" for k in ("fold", "epoch", "step", "iteration") if s.get(k) is not None]
        if self.raw_state in ACTIVE and self.eta >= 0:
            parts.append(tr["rem_eta"].format(t=duration(self.eta)))
        bar_style = (
            "ok"
            if self.raw_state == "completed"
            else ("err" if self.health == "err" else ("warn" if self.health == "warn" else "accent"))
        )
        prog = progress_bar(self.n, self.t, min(width, 62), tr)
        tail = ("   " + "  ".join(parts)) if parts else ""
        lines.append((f"  {prog}{tail}", bar_style))
        if s.get("error"):
            lines.append((f"  {tr['error']}  {s['error']}", "err"))
        return lines

    def info(self, width: int, detail: bool = False, log_limit: int = 8, height: int | None = None) -> list[tuple[str, str]]:
        tr = self.tr

        def append_recent_log(out: list[tuple[str, str]]) -> None:
            if not self.log:
                return
            age = log_age(self.log)
            hdr = f"  {tr['recent_log']}  {self.log.name}" + (f"   {ago_str(age, tr)}" if age is not None else "")
            out.extend([("", "normal"), (hdr, "accent")])
            limit = max(log_limit, height - len(out) - 2) if height else log_limit
            out.extend(("  " + txt, st) for txt, st in tail_log(self.log, limit, tr)[1:])

        if self.process_only:
            elapsed_txt = tr["elapsed"].format(el=duration(max(0.0, time.time() - self.start))) if self.start else ""
            lines: list[tuple[str, str]] = [
                ("  " + tr["proc_tracked"].format(pid=self.pid, el=elapsed_txt), "accent" if self.alive else "dim")
            ]
            if self.cmd:
                lines.append((f"  {tr['cmd']}  {self.cmd}", "dim"))
            if detail:
                if self.start:
                    lines.append(("  " + tr["started_only"].format(at=time.strftime("%F %T", time.localtime(self.start))), "normal"))
                st = tr["pid_alive"] if self.alive else (tr["pid_iso"] if ISOLATED else tr["pid_dead"])
                lines.append((f"  PID {self.pid}   {st}", "normal" if self.alive or ISOLATED else "dim"))
                if self.session:
                    lines.append((f"  {tr['session']}  {self.session}", "normal"))
                lines.append((f"  {tr['dir']}  {self.root}", "dim"))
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
            parts.append(tr["rem_eta"].format(t=duration(self.eta)))
        bar_style = (
            "ok"
            if self.raw_state == "completed"
            else ("err" if self.health == "err" else ("warn" if self.health == "warn" else "accent"))
        )
        lines = [(f"  {tr['total_prog']}  {progress_bar(self.n, self.t, width, tr)}", bar_style)]
        meta_line = "   ".join(filter(None, parts))
        if meta_line:
            lines.append(("  " + meta_line, "dim"))
        if detail:
            if s.get("stage_total"):
                lines.append(
                    (
                        f"  {tr['cur_stage']}  {progress_bar(int(num(s.get('stage_completed'))), int(num(s['stage_total'])), width, tr)}",
                        "normal",
                    )
                )
            if self.t:
                lines.append(("  " + tr["rem_tasks"].format(n=max(0, self.t - self.n)), "normal"))
            if self.start:
                elapsed = (time.time() if self.raw_state in ACTIVE else (stamp(s.get("updated")) or self.start)) - self.start
                msg = tr["started"].format(at=time.strftime("%F %T", time.localtime(self.start)), el=duration(elapsed))
                if self.n and elapsed > 0:
                    msg += tr["avg_speed"].format(v=elapsed / self.n)
                lines.append(("  " + msg, "normal"))
            if self.eta >= 0 and self.raw_state in ACTIVE:
                lines.append(("  " + tr["est_end"].format(at=time.strftime("%F %T", time.localtime(time.time() + self.eta))), "accent"))
            if self.pid:
                st = tr["pid_alive"] if self.alive else (tr["pid_iso"] if ISOLATED else tr["pid_dead"])
                lines.append((f"  PID {self.pid}   {st}", "normal" if self.alive or ISOLATED else "err"))
            if self.session:
                lines.append((f"  {tr['session']}  {self.session}", "normal"))
            if s.get("peak_MiB"):
                lines.append(("  " + tr["peak_vram"].format(v=num(s["peak_MiB"]) / 1024), "normal"))
            for k in ("project", "dataset", "methods", "resume", "checkpoint"):
                if s.get(k) is not None:
                    lines.append((f"  {k}  {s[k]}", "normal"))
            lines.append((f"  {tr['dir']}  {self.root}", "dim"))
        if s.get("error"):
            lines.append((f"  {tr['error']}  {s['error']}", "err"))
        elif not detail and self.health == "err" and self.log:
            err_ln = last_log_error(self.log)
            if err_ln:
                lines.append((f"  {tr['error']}  {err_ln}", "err"))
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
            creationflags=_NO_WINDOW,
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


def resources(jobs: list[Any], detail: bool, width: int, tr: dict[str, Any], nonblock: bool = False) -> list[tuple[str, str]]:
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
            lines.append((f"  {tr['power']}  {power} / {cap} W", "dim"))
    if not lines:
        lines.append((tr["gpu_na"], "dim"))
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
                lines.append(("  " + tr["disk"].format(free=disk.free / 2**30, total=disk.total / 2**30), "normal"))
            if job.pid and job.alive:
                ids = {job.pid}
                if psutil:
                    try:
                        ids.update(p.pid for p in psutil.Process(job.pid).children(recursive=True))
                    except psutil.Error:
                        pass
                if ids & usage.keys():
                    lines.append(("  " + tr["proc_vram"].format(v=sum(usage.get(p, 0) for p in ids) / 1024), "normal"))
                else:
                    lines.append(("  " + tr["proc_vram_na"], "dim"))
            if job.s.get("peak_MiB"):
                lines.append(("  " + tr["rec_peak"].format(v=num(job.s["peak_MiB"]) / 1024), "normal"))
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
    lang: str | None = None,
) -> tuple[str, str, list[tuple[str, str]]]:
    use_lang = lang if lang in LANGS else load_lang()
    tr = I18N[use_lang]
    hdr_l = f" XP · {tr['views'][mode]}"
    hdr_r = f"{LANG_TAG[use_lang]}  " + (time.strftime("%H:%M:%S ") if width < 52 else time.strftime("%F %T "))
    if mode == "h":
        rows = [(tr["guide_sub"], "dim"), ("", "normal")] + [(g, "normal") for g in tr["guide"]]
        return hdr_l, hdr_r, rows
    ordered = ordered_records(active_states=ACTIVE, wait_states=WAIT_STATES)
    jobs: list[Any] = []
    parents: list[str | None] = []
    for r, par in ordered:
        parents.append(par)
        try:
            jobs.append(Job(r, tr))
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            jobs.append((r.stem, str(exc)))
    names = [j.name if isinstance(j, Job) else j[0] for j in jobs]
    filter_focus = None if (show_all and mode in ("s", "l", "t")) else focus
    if mode in ("d", "s", "l", "t") and names:
        if filter_focus and filter_focus in names:
            hdr_l += f" · {filter_focus} ({names.index(filter_focus) + 1}/{len(names)})"
        elif mode != "d":
            hdr_l += f" · {tr['tag_all']} ({len(names)})"
    if mode == "l" and err_only:
        hdr_l += f" [{tr['tag_err']}]"
    if paused:
        hdr_l += f" [{tr['tag_pause']}]"
    rows: list[tuple[str, str]] = []
    if mode == "o":
        ok_jobs = [j for j in jobs if isinstance(j, Job)]
        n_run = sum(j.raw_state in ACTIVE and j.health == "ok" for j in ok_jobs)
        n_wait = sum(j.raw_state in WAIT_STATES for j in ok_jobs)
        n_done = sum(j.raw_state == "completed" for j in ok_jobs)
        n_err = len(jobs) - len(ok_jobs) + sum(
            j.health in ("err", "warn") and j.raw_state not in WAIT_STATES for j in ok_jobs
        )
        rows.append((tr["summary"].format(all=len(jobs), run=n_run, wait=n_wait, done=n_done, err=n_err), "accent"))
    if mode in ("o", "g"):
        subset = [j for j in jobs if not filter_focus or mode == "o" or (isinstance(j, Job) and j.name == filter_focus)]
        rows.extend(resources(subset, mode == "g", width, tr, nonblock=nonblock))
    if mode == "g":
        return hdr_l, hdr_r, rows
    if mode == "o":
        rows.append(("─" * max(10, width - 1), "rule"))
    if not jobs:
        rows.extend([("", "normal"), (tr["empty"], "dim")])
    if filter_focus and filter_focus not in names:
        rows.append((tr["unreg"].format(name=filter_focus), "warn"))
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
            rows.append((f"{prefix}✖ [{i}] {name}  {tr['unreadable']}  {job[1]}", "sel" if selected else "err"))
            continue
        sym, sym_st = job.badge()
        age = f"  {tr['ago'].format(n=job.age)}" if job.age is not None else ""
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
                sub_rows.extend(tail_log(job.log, log_limit, tr, err_only=err_only))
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
            rows.append((f"{indent}  {tr['data_err'].format(err=err)}", "err"))
    return hdr_l, hdr_r, rows


def live(win: Any, mode: str, focus: str | None, lang: str | None = None) -> None:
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

    cur_lang = lang if lang in LANGS else load_lang()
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
        tr = I18N[cur_lang]
        names = [r.stem for r, _ in ordered_records(active_states=ACTIVE, wait_states=WAIT_STATES)]
        if mode == "o" and names and focus not in names:
            focus = names[0]
        elif not names:
            focus = None
            if mode == "d":
                mode = "o"

        if prompt_kind == "del_one" and focus:
            foot = [tr["prompt_del"].format(name=focus)]
            foot_style = "warn"
        elif prompt_kind == "clear_menu":
            foot = [tr["prompt_clear"]]
            foot_style = "warn"
        else:
            prompt_kind = None
            foot = list(tr["foot_full"] if w >= 104 else (tr["foot_mid"] if w >= 56 else tr["foot_min"]))
            foot_style = "accent"

        active_notice = notice if (notice and time.monotonic() < notice[2]) else None
        if not active_notice:
            notice = None

        extra_notice = 1 if active_notice else 0
        size = max(1, h - 1 - len(foot) - 1 - extra_notice)
        hdr_l, hdr_r, raw_rows = render(
            mode, focus, w, size, show_all=show_all, err_only=err_only, paused=paused, nonblock=True, lang=cur_lang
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
                    set_notice(tr["msg_del_ok"].format(name=focus), "ok")
                    if mode == "d":
                        mode = "o"
                    focus = None
                except OSError as exc:
                    set_notice(tr["msg_del_err"].format(name=focus, err=exc), "err")
            else:
                set_notice(tr["msg_cancel"], "dim", 2.0)
            continue
        if prompt_kind == "clear_menu":
            prompt_kind = None
            if k == "c":
                n = prune_completed()
                set_notice(tr["msg_prune_ok"].format(n=n) if n else tr["msg_prune_none"], "ok" if n else "dim")
            elif k == "a":
                n = clear_all()
                focus = None
                mode = "o"
                set_notice(tr["msg_clear_ok"].format(n=n) if n else tr["msg_clear_none"], "ok" if n else "dim")
            else:
                set_notice(tr["msg_cancel"], "dim", 2.0)
            continue

        names = [r.stem for r, _ in ordered_records(active_states=ACTIVE, wait_states=WAIT_STATES)]
        if k in ("q", "\x03"):
            break
        if k == "\t":
            cur_lang = LANGS[(LANGS.index(cur_lang) + 1) % len(LANGS)]
            save_lang(cur_lang)
            continue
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
                    set_notice(tr["msg_scan_ok"].format(n=len(added), names=", ".join(added[:4])), "ok")
                else:
                    set_notice(tr["msg_scan_none"], "dim")
            except OSError as exc:
                set_notice(tr["msg_scan_err"].format(err=exc), "err")
            continue
        if k == "d":
            if focus and focus in names:
                prompt_kind = "del_one"
            else:
                set_notice(tr["msg_no_sel"], "dim", 2.0)
            continue
        if k == "x":
            if names:
                prompt_kind = "clear_menu"
            else:
                set_notice(tr["msg_clear_none"], "dim", 2.0)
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


def build_parser(lang: str = "en") -> argparse.ArgumentParser:
    tr = I18N[lang if lang in LANGS else "en"]
    p = argparse.ArgumentParser(
        prog="xp",
        usage="xp [-1] [-g | -r | -q | -l] [--lang en|zh|ja] [NAME | scan | prune | clear | add ... | forget ...]",
        description=tr["desc"],
        epilog="\n".join(tr["guide"]),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("args", nargs="*", metavar="NAME")
    p.add_argument("-1", "--once", action="store_true", help=tr["h_once"])
    modes = p.add_mutually_exclusive_group()
    for flag, long_flag, key, help_key in [
        ("-g", "--gpu", "g", "h_gpu"),
        ("-r", "--results", "s", "h_res"),
        ("-q", "--queue", "t", "h_q"),
        ("-l", "--logs", "l", "h_log"),
    ]:
        modes.add_argument(flag, long_flag, dest="view", action="store_const", const=key, help=tr[help_key])
    p.add_argument("--log", help=tr["h_log_arg"])
    p.add_argument("--session", help=tr["h_sess_arg"])
    p.add_argument("--lang", choices=LANGS, help=tr["h_lang"])
    p.add_argument("--version", action="version", version=f"exp-progress {__version__}")
    return p


def _handle_mutation(o: argparse.Namespace, ap: argparse.ArgumentParser, tr: dict[str, Any]) -> bool:
    a = o.args
    if a == ["scan"]:
        added = discover_running_tasks()
        print(tr["msg_scan_ok"].format(n=len(added), names=", ".join(added)) if added else tr["msg_scan_none"])
        return True
    if a == ["prune"]:
        n = prune_completed()
        print(tr["msg_prune_ok"].format(n=n) if n else tr["msg_prune_none"])
        return True
    if a == ["clear"]:
        n = clear_all()
        print(tr["msg_clear_ok"].format(n=n) if n else tr["msg_clear_none"])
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
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--lang", choices=LANGS)
    pre_o, _ = pre.parse_known_args(argv)
    cur_lang = load_lang(pre_o.lang)
    tr = I18N[cur_lang]
    ap = build_parser(cur_lang)
    o = ap.parse_args(argv)
    if o.lang:
        save_lang(o.lang)
        cur_lang = o.lang
        tr = I18N[cur_lang]
    if _handle_mutation(o, ap, tr):
        return
    if len(o.args) > 1 or o.log or o.session:
        ap.error(tr["err_usage"])
    focus = o.args[0] if o.args else None
    if focus:
        try:
            validate_name(focus)
        except ValueError as exc:
            ap.error(str(exc))
        if not registry_entry(focus).exists():
            ap.error(tr["err_not_found"].format(name=focus))
    mode = o.view or ("d" if focus else "o")
    can_tui = (
        curses is not None
        and not o.once
        and sys.stdout.isatty()
        and sys.stdin.isatty()
        and (sys.platform == "win32" or os.environ.get("TERM", "dumb") != "dumb")
    )
    if can_tui:
        try:
            curses.wrapper(live, mode, focus, cur_lang)
        except KeyboardInterrupt:
            pass
    else:
        w = shutil.get_terminal_size().columns
        hdr_l, hdr_r, rows = render(mode, focus, w, lang=cur_lang)
        print(clean(pad_lr(hdr_l.strip(), hdr_r.strip(), max(20, w))))
        for txt, _ in rows:
            print(clean(txt))


if __name__ == "__main__":
    main()
