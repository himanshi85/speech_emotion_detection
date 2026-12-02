"""Start the approved resumable queue detached; never launch a duplicate worker."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "artifacts/experiments/generalisation-improvement-v3"


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (ValueError, TypeError, OSError):
        return False


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read(ROOT / "launcher.json")
        status = read(ROOT / "status.json")
        for pid in (previous.get("pid"), status.get("pid") if status.get("status") == "running" else None):
            if pid and alive(pid):
                print(f"Worker already active: PID {pid}. Open the read-only progress viewer.")
                return
        command = [sys.executable, "-u", str(PROJECT / "scripts/run_generalisation_study.py"), "run"]
        with (ROOT / "queue.log").open("ab", buffering=0) as log:
            worker = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        receipt = {"started_at": datetime.now(timezone.utc).isoformat(), "pid": worker.pid,
                   "command": command, "log": str(ROOT / "queue.log"), "resumable": True}
        temporary = ROOT / "launcher.tmp"
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(ROOT / "launcher.json")
        time.sleep(1)
        if worker.poll() is not None:
            raise RuntimeError(f"Worker exited with code {worker.returncode}; inspect queue.log")
        print(f"Background training started: PID {worker.pid}. Log: {ROOT / 'queue.log'}")


if __name__ == "__main__":
    main()
