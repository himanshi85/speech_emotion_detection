"""Run the approved single-study matrix in a memory-guarded sequential queue."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from full_ser_common import (
    COLLECTION,
    MODELS,
    NAMES,
    PROJECT,
    ROOT,
    checkpoint,
    prepare,
)
from local_resource_guard import reasons, save_json, snapshot, utc_now

PYTHON = PROJECT / ".venv311/bin/python"
STATUS = ROOT / "status.json"


def healthy_preflight():
    previous = None
    while True:
        sample = snapshot()
        blockers = reasons(sample, startup=True)
        save_json(
            ROOT / "resources/latest_preflight.json",
            {"snapshot": sample, "blockers": blockers},
        )
        if not blockers:
            return
        if blockers != previous:
            print("Waiting for safe resources: " + ", ".join(blockers), flush=True)
            previous = blockers
        time.sleep(10)


def run_step(name, arguments, *, owns_guard=True):
    from full_ser_common import heavy_stage

    healthy_preflight()
    env = dict(os.environ)
    extra = str(PROJECT / "artifacts/experiments/expanded-ser-v1/extras")
    env["PYTHONPATH"] = extra + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["MPLCONFIGDIR"] = str(ROOT / "runtime/matplotlib")
    command = [str(PYTHON), *arguments]
    log = (
        ROOT
        / "logs"
        / f'{len(list((ROOT/"logs").glob("*.log")))+1:03d}_{name.replace(" ","_")}.log'
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    print("Starting " + name, flush=True)
    with log.open("w") as output:
        if owns_guard:
            code = subprocess.run(
                command, cwd=PROJECT, env=env, stdout=output, stderr=subprocess.STDOUT
            ).returncode
        else:
            with heavy_stage("all", name):
                child = subprocess.Popen(
                    command,
                    cwd=PROJECT,
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                )
                try:
                    code = child.wait()
                except BaseException:
                    child.send_signal(2)
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.terminate()
                        child.wait(timeout=15)
                    raise
    if code:
        print(log.read_text()[-4500:], flush=True)
        raise RuntimeError(
            f"{name} stopped with code {code}; see {log.relative_to(PROJECT)}"
        )
    return str(log.relative_to(PROJECT))


def main():
    prepare()
    with (ROOT / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {
            "started_at": utc_now(),
            "status": "waiting",
            "target_runs": 72,
            "completed_stages": [],
        }
        # Reuse the exact current-collection MFCC/WavLM work already in progress.
        while True:
            older = json.loads((COLLECTION / "continuation_status.json").read_text())
            if older["status"] == "completed":
                break
            if older["status"] == "stopped":
                state.update(
                    status="needs_recovery",
                    reason="The existing full-input MFCC/WavLM queue stopped",
                    updated_at=utc_now(),
                )
                save_json(STATUS, state)
                return
            state.update(
                current_stage="Waiting for current full-input WavLM training and checks",
                updated_at=utc_now(),
            )
            save_json(STATUS, state)
            time.sleep(20)
        stages = [
            (
                "Resource and temporal correctness tests",
                [
                    "-m",
                    "pytest",
                    "tests/test_local_resource_guard.py",
                    "tests/test_full_ser_temporal.py",
                ],
                False,
            ),
            (
                "Temporal batching and resume verification",
                ["scripts/smoke_full_temporal.py"],
                False,
            ),
        ]
        for language in NAMES:
            for kind in ("mfcc", "wavlm"):
                stages.append(
                    (
                        f"Import full-input {language} {kind}",
                        [
                            "scripts/train_language_10k_full.py",
                            "import",
                            "--language",
                            language,
                            "--model",
                            kind,
                        ],
                        True,
                    )
                )
        for kind in ("hubert", "xls-r", "beats", "emotion2vec"):
            for language in NAMES:
                stages.append(
                    (
                        f"Train {language} {kind}",
                        [
                            "scripts/train_language_10k_full.py",
                            "train",
                            "--language",
                            language,
                            "--model",
                            kind,
                        ],
                        True,
                    )
                )
        for language in NAMES:
            stages.append(
                (
                    f"Train {language} temporal pair",
                    [
                        "scripts/train_language_10k_full.py",
                        "train-pair",
                        "--language",
                        language,
                    ],
                    True,
                )
            )
        stages.append(
            (
                "Seal all 72 validation runs",
                ["scripts/train_language_10k_full.py", "seal"],
                False,
            )
        )
        for language in NAMES:
            for kind in MODELS:
                stages.append(
                    (
                        f"Evaluate {language} {kind}",
                        [
                            "scripts/train_language_10k_full.py",
                            "evaluate",
                            "--language",
                            language,
                            "--model",
                            kind,
                        ],
                        True,
                    )
                )
            stages.append(
                (
                    f"Release verified {language} evaluation cache",
                    [
                        "scripts/train_language_10k_full.py",
                        "evict",
                        "--language",
                        language,
                        "--heldout",
                    ],
                    False,
                )
            )
        stages.append(
            (
                "Reconcile current-study results",
                ["scripts/summarise_full_ser.py"],
                False,
            )
        )
        try:
            for name, arguments, guarded in stages:
                state.update(status="running", current_stage=name, updated_at=utc_now())
                save_json(STATUS, state)
                log = run_step(name, arguments, owns_guard=guarded)
                state["completed_stages"].append(
                    {"stage": name, "completed_at": utc_now(), "log": log}
                )
                save_json(STATUS, state)
        except BaseException as error:
            state.update(
                status="stopped",
                error=f"{type(error).__name__}: {error}",
                updated_at=utc_now(),
            )
            save_json(STATUS, state)
            raise
        state.update(
            status="completed",
            updated_at=utc_now(),
            next_action="Build and visually verify the unified MTech thesis report",
        )
        save_json(STATUS, state)
        checkpoint(
            "FC5",
            "completed",
            "All 72 full-collection runs and source-wise evaluations passed reconciliation.",
            ["artifacts/experiments/full-ser-32k-v1/verification.json"],
            "Build and review the final thesis in the supplied academic format.",
        )


if __name__ == "__main__":
    main()
