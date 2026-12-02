"""Resume the approved study in order, retaining interruption evidence."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from local_resource_guard import reasons, snapshot

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "artifacts/experiments/full-ser-32k-v1"


def main():
    with (ROOT / ".resume-owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sample = snapshot()
        blockers = reasons(sample, startup=True)
        if sample["training_jobs"] or blockers:
            raise RuntimeError(
                "Training is already active or startup resources are unavailable: "
                + str(blockers)
            )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        recovery = ROOT / "resources" / ("resume_" + stamp)
        recovery.mkdir(parents=True)
        for source in (
            PROJECT / "artifacts/experiments/language-10k-v1/continuation_status.json",
            ROOT / "status.json",
        ):
            if source.exists():
                shutil.copy2(source, recovery / source.name)
        battery = subprocess.run(
            ["pmset", "-g", "batt"], capture_output=True, text=True, check=True
        ).stdout
        assertion = None
        if "AC Power" in battery:
            assertion = subprocess.Popen(
                ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())]
            )
        (recovery / "preflight.json").write_text(
            json.dumps(
                {
                    "resources": sample,
                    "blockers": blockers,
                    "power": battery,
                    "idle_sleep_assertion": assertion is not None,
                    "recovery": "Resume saved feature files and completed checkpoints; interruption cause was not established",
                },
                indent=2,
            )
            + "\n"
        )
        try:
            for script in ("continue_language_10k.py", "continue_full_ser.py"):
                print("Resuming " + script, flush=True)
                subprocess.run(
                    [sys.executable, "-u", str(PROJECT / "scripts" / script)],
                    cwd=PROJECT,
                    check=True,
                )
        finally:
            if assertion is not None:
                assertion.terminate()
                assertion.wait()


if __name__ == "__main__":
    main()
