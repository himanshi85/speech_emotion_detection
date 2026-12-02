"""Read-only, local Terminal display. Refreshing does not call a chat model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "artifacts/experiments/generalisation-improvement-v3"


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {} if default is None else default


def age(timestamp):
    try:
        return max(0, int((datetime.now(timezone.utc) - datetime.fromisoformat(timestamp)).total_seconds()))
    except (ValueError, TypeError):
        return None


def bar(done, total):
    n = round(25 * min(done / max(total, 1), 1))
    return "[" + "#" * n + "-" * (25 - n) + "]"


def frame():
    status = read(ROOT / "status.json")
    beat = read(ROOT / "heartbeat.json")
    done, total = status.get("completed_runs", 0), status.get("maximum_runs", 43)
    pid = status.get("pid")
    try:
        os.kill(int(pid), 0); alive = True
    except PermissionError:
        # Signal permission can be restricted while the worker remains alive.
        alive = True
    except (TypeError, ValueError, OSError):
        alive = False
    seconds = age(beat.get("updated_at"))
    state = status.get("status", "not started")
    freshness = f"{seconds}s ago" if seconds is not None else "not yet available"
    if state == "running" and (not alive or seconds is None or seconds > 60):
        state = "ATTENTION: process stopped or heartbeat stale"
    counts = status.get("by_language", {})
    lines = ["VOXNADI | Generalisation training", datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y  %I:%M:%S %p IST"),
             "", f"{state} | PID {pid or '-'} | heartbeat {freshness}",
             f"Fits {bar(done,total)} {done}/{total} | remaining {max(0,total-done)}",
             f"Hindi {counts.get('hi',0)}/15 | Gujarati {counts.get('gu',0)}/15 | English {counts.get('en',0)}/13",
             "Stage: " + status.get("current_stage", "Waiting for queue startup")]
    run = status.get("current_run")
    if run:
        progress = read(PROJECT / run / "progress.json")
        lines += [f"{status.get('language','')} | {status.get('encoder','')} | {status.get('pooling','')} | seed {status.get('seed','')}",
                  "Sampling: " + status.get("condition", "")]
        if progress:
            lines += [f"Epoch {progress['epoch']}/{progress['max_epochs']} | best {progress['best_epoch']} | patience {progress['stale_epochs']}/8",
                      f"Loss train {progress['train_loss']:.4f} | validation {progress['validation_loss']:.4f}",
                      f"Macro F1 train {progress.get('train_macro_f1',0):.4f} | val {progress['validation_macro_f1']:.4f} | best {progress['best_validation_macro_f1']:.4f}",
                      f"Accuracy train {progress.get('train_accuracy',0):.4f} | val {progress.get('validation_accuracy',0):.4f} | UAR {progress.get('validation_uar',0):.4f}"]
        else:
            lines += ["Preparing the first epoch; checkpoints appear after each epoch."]
    feature = status.get("feature_progress")
    if feature:
        progress = read(PROJECT / feature)
        if progress:
            n, maximum = progress["completed"], progress["total"]
            lines += [f"Features {bar(n,maximum)} {n:,}/{maximum:,}"]
            if n and progress.get("elapsed_seconds"):
                lines += [f"Measured throughput {n/progress['elapsed_seconds']:.2f} clips/s (includes reused work on resume)"]
    resources = list((ROOT / "resources/samples").glob("*/samples.jsonl"))
    if resources:
        path = max(resources, key=lambda p: p.stat().st_mtime)
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 8192))
            samples = stream.read().splitlines()
        for row in reversed(samples):
            try:
                sample = json.loads(row); break
            except ValueError:
                continue
        else:
            sample = {}
        if sample:
            lines += ["", f"Memory {sample.get('pressure_label','?')} | free indicator {sample.get('memory_free_percentage_indicator','?')}% | swap {sample.get('swap_used_bytes',0)/2**30:.2f} GiB",
                      f"Free disk {sample.get('disk_free_bytes',0)/2**30:.1f} GiB | resources updated {age(sample.get('recorded_at'))}s ago"]
    if status.get("error"):
        lines += ["Error: " + status["error"]]
    log = ROOT / "events.jsonl"
    if log.exists():
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 10000))
            rows = stream.read().splitlines()
        messages = []
        for row in reversed(rows):
            try: messages.append(json.loads(row)["message"])
            except ValueError: continue
            if len(messages) == 3: break
        lines += ["", "Recent activity:", *reversed(messages)]
    lines += ["", "Ctrl+C closes this viewer only. Background training continues.",
              "Validation is exploratory; independent speaker/conversation gates remain open."]
    width = max(70, shutil.get_terminal_size((110, 35)).columns - 1)
    return "\n".join(line if len(line) <= width else line[:width-3] + "..." for line in lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args()
    try:
        while True:
            if sys.stdout.isatty() and not args.once:
                sys.stdout.write("\033[2J\033[H")
            print(frame(), flush=True)
            if args.once: return
            time.sleep(max(2, args.interval))
    except KeyboardInterrupt:
        print("\nViewer closed. Background training was not changed.")


if __name__ == "__main__":
    main()
