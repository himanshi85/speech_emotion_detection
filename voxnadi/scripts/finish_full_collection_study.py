"""Standalone local training-to-report pipeline; no chat polling is required.

The start command detaches one worker into a separate OS session. Existing guarded
training is retained. Interrupted queues resume from saved features/weights.
Final report promotion waits for a human visual review of the rendered pages.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

PROJECT = Path(__file__).resolve().parents[1]
STUDY = PROJECT / "artifacts/experiments/full-ser-32k-v1"
COLLECTION = PROJECT / "artifacts/experiments/language-10k-v1"
BUILD = PROJECT / "artifacts/thesis/report-build-20261120"
DELIVERY = PROJECT / "artifacts/thesis/full-collection-outputs"
STATE = STUDY / "pipeline_status.json"
LOCK = STUDY / ".finish-pipeline.lock"
PYTHON = PROJECT / ".venv311/bin/python"
BUNDLE = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"
DOCUMENT_PYTHON = BUNDLE / "python/bin/python3"
RENDERER = (
    Path.home()
    / ".codex/plugins/cache/openai-primary-runtime/documents/26.1119.11507/skills/documents/render_docx.py"
)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path, default=None):
    for attempt in range(4):
        try:
            return json.loads(path.read_text()) if path.exists() else default
        except (json.JSONDecodeError, FileNotFoundError):
            if attempt == 3:
                return default
            time.sleep(0.1)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def counts():
    keys = set()
    spec = read(PROJECT / "configs/full_collection_ser.json")
    for path in [
        *(STUDY / "validation").glob("*/*.json"),
        *(STUDY / "runs").rglob("run.json"),
    ]:
        doc = read(path, {})
        for run in doc.get("runs", [doc] if "identity" in doc else []):
            identity = run["identity"]
            if (
                run.get("status") == "completed"
                and identity.get("language") in spec["languages"]
                and identity.get("kind") in spec["models"]
                and identity.get("seed") in spec["seeds"]
                and identity.get("training") == spec["training"]
            ):
                keys.add((identity["language"], identity["kind"], identity["seed"]))
    return {
        "complete": len(keys),
        "remaining": 72 - len(keys),
        "target": 72,
        "by_language": {
            lang: sum(k[0] == lang for k in keys) for lang in spec["languages"]
        },
    }


def status(stage, **details):
    DELIVERY.mkdir(parents=True, exist_ok=True)
    state = {
        "updated_at": now(),
        "worker_pid": os.getpid(),
        "stage": stage,
        "training": counts(),
        **details,
    }
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(STATE)
    queue = read(STUDY / "status.json", {})
    text = (
        f"VoxNadi background pipeline\nUpdated UTC: {state['updated_at']}\n"
        f"Stage: {stage}\nTraining: {state['training']['complete']} of 72 completed; "
        f"{state['training']['remaining']} remaining\nCurrent model stage: {queue.get('current_stage','pending')}\n"
        f"Outputs: {DELIVERY}\n\nTraining and output generation run locally without chat tokens.\n"
        "The generated Word/PDF report requires final visual review before it is treated as the final thesis.\n"
    )
    if details.get("error"):
        text += "\nAttention required: " + details["error"] + "\n"
    (DELIVERY / "Progress.txt").write_text(text)
    print(
        f"{state['updated_at']} {stage} ({state['training']['complete']}/72)",
        flush=True,
    )


def training_ready():
    queue = read(STUDY / "status.json", {})
    verification = read(STUDY / "verification.json", {})
    summary = read(STUDY / "summary/summary.json", {})
    if not (
        queue.get("status") == "completed"
        and verification.get("passed")
        and verification.get("training_runs") == 72
        and verification.get("corpus_evaluations") == 168
        and summary.get("complete")
    ):
        return False
    if digest(STUDY / "selection.json") != verification["selection_sha256"]:
        raise ValueError("The verified selection has changed")
    hashes = verification.get("summary_files_sha256")
    if not hashes:
        raise ValueError("The numerical summary files are not sealed")
    for name, expected in hashes.items():
        if digest(PROJECT / name) != expected:
            raise ValueError("Changed numerical output: " + name)
    return True


def latest_resource_stop():
    finishes = list((COLLECTION / "resources").glob("*/finish.json"))
    if not finishes:
        return False
    document = read(max(finishes, key=lambda p: p.stat().st_mtime))
    queue = read(STUDY / "status.json", {})
    return bool(
        document.get("resource_stop")
        and document.get("finished_at", "") >= queue.get("started_at", "")
    )


def run(stage, command, *, document=False):
    status(stage)
    environment = dict(os.environ)
    environment["MPLCONFIGDIR"] = str(STUDY / "runtime/matplotlib")
    if document:
        environment["PATH"] = os.pathsep.join(
            [
                str(BUNDLE / "bin/override"),
                str(BUNDLE / "bin/fallback"),
                str(BUNDLE / "python/bin"),
                environment.get("PATH", ""),
            ]
        )
    subprocess.run([str(x) for x in command], cwd=PROJECT, env=environment, check=True)


def finish_training():
    from local_resource_guard import snapshot, reasons

    resource_restarts = 0
    while not training_ready():
        owners = [
            STUDY / ".controller.lock",
            STUDY / ".resume-owner.lock",
            COLLECTION / ".continuation-controller.lock",
        ]
        if any(locked(p) for p in owners):
            status("training", mode="retaining the existing guarded queue")
            time.sleep(45)
            continue
        queue = read(STUDY / "status.json", {})
        if (
            queue.get("status") in {"stopped", "needs_recovery"}
            and not latest_resource_stop()
        ):
            raise RuntimeError(
                "The training queue needs attention: "
                + str(queue.get("error", queue.get("reason", "see stage log")))
            )
        sample = snapshot()
        blockers = reasons(sample, startup=True)
        if blockers:
            status("waiting_for_safe_resources", blockers=blockers)
            time.sleep(45)
            continue
        first = read(COLLECTION / "continuation_status.json", {})
        script = (
            "continue_full_ser.py"
            if first.get("status") == "completed"
            else "continue_language_10k.py"
        )
        try:
            run("resuming_training", [PYTHON, "-u", PROJECT / "scripts" / script])
        except subprocess.CalledProcessError:
            if latest_resource_stop() and resource_restarts < 3:
                resource_restarts += 1
                status(
                    "waiting_for_safe_resources", resource_restarts=resource_restarts
                )
                time.sleep(45)
            else:
                raise


def render_pass(name):
    folder = BUILD / name
    if folder.exists():
        # Reuse a successful identical rendering; never remove a prior QA run.
        marker = folder / "input_sha256.txt"
        if marker.exists() and marker.read_text().strip() == digest(
            BUILD / "VoxNadi_MTech_Thesis.docx"
        ):
            pdf = folder / "VoxNadi_MTech_Thesis.pdf"
            if pdf.exists():
                return pdf
        folder = BUILD / (
            name + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        )
    run(
        "rendering_report",
        [
            DOCUMENT_PYTHON,
            RENDERER,
            BUILD / "VoxNadi_MTech_Thesis.docx",
            "--output_dir",
            folder,
            "--emit_pdf",
        ],
        document=True,
    )
    (folder / "input_sha256.txt").write_text(
        digest(BUILD / "VoxNadi_MTech_Thesis.docx") + "\n"
    )
    return folder / "VoxNadi_MTech_Thesis.pdf"


def make_outputs():
    import shutil

    existing = [
        BUILD / name
        for name in (
            "VoxNadi_MTech_Thesis.docx",
            "VoxNadi_MTech_Thesis.md",
            "navigation.json",
            "build_inputs.json",
        )
    ]
    existing += list(DELIVERY.glob("VoxNadi_*"))
    existing = [path for path in existing if path.is_file()]
    if existing:
        archived = (
            DELIVERY
            / "versions"
            / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        )
        archived.mkdir(parents=True, exist_ok=True)
        for path in existing:
            shutil.copy2(path, archived / path.name)
    run("generating_figures", [PYTHON, "scripts/build_full_ser_figures.py"])
    run(
        "building_report",
        [DOCUMENT_PYTHON, "scripts/build_full_ser_thesis.py"],
        document=True,
    )
    first = render_pass("unattended-render-v1")
    run(
        "reconciling_report_navigation",
        [DOCUMENT_PYTHON, "scripts/reconcile_full_thesis_navigation.py", first],
        document=True,
    )
    pdf = render_pass("unattended-render-v2")
    run(
        "checking_report_navigation",
        [
            DOCUMENT_PYTHON,
            "scripts/reconcile_full_thesis_navigation.py",
            pdf,
            "--check",
        ],
        document=True,
    )
    import shutil

    # A final report is promoted only after every rendered page has been reviewed.
    docx = DELIVERY / "VoxNadi_MTech_Thesis_for_Review.docx"
    final_pdf = DELIVERY / "VoxNadi_MTech_Thesis_for_Review.pdf"
    shutil.copy2(BUILD / "VoxNadi_MTech_Thesis.docx", docx)
    shutil.copy2(pdf, final_pdf)
    archive = DELIVERY / "VoxNadi_Study_Outputs_for_Review.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=5) as output:
        output.write(docx, docx.name)
        output.write(final_pdf, final_pdf.name)
        for folder, title in (
            (BUILD / "figures", "Figures"),
            (BUILD / "tables", "Tables"),
            (BUILD / "diagrams", "Diagrams"),
        ):
            for path in sorted(folder.iterdir()):
                if path.is_file():
                    output.write(path, title + "/" + path.name)
        selection = read(STUDY / "selection.json")
        for entry in selection["runs"]:
            folder = PROJECT / entry["run"]
            prefix = (
                f"Runs/{entry['language']}/{entry['kind']}/{entry['identity']['seed']}"
            )
            for name in (
                "history.csv",
                "validation_predictions.csv",
                "learning_curves.svg",
                "learning_curves.png",
            ):
                path = folder / name
                if path.exists():
                    output.write(path, prefix + "/" + name)
        for path in sorted((STUDY / "summary").glob("*.csv")):
            output.write(path, "Numerical_summary/" + path.name)
        output.writestr(
            "Read_me.txt",
            "All 72 runs and 168 source evaluations are reconciled.\nThis Word/PDF report is prepared for final visual review.\nIt must not be treated as the reviewed final thesis until every rendered page is checked.\nRaw recordings are retained locally and are not redistributed in this package.\n",
        )
    manifest = {
        "created_at": now(),
        "training_runs": 72,
        "source_evaluations": 168,
        "verification_sha256": digest(STUDY / "verification.json"),
        "review_state": "awaiting_final_visual_review",
        "rendered_pages": str(pdf.parent),
        "outputs": {str(p): digest(p) for p in (docx, final_pdf, archive)},
    }
    (DELIVERY / "Output_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    from full_ser_common import checkpoint

    checkpoint(
        "FC6.2",
        "completed",
        "Generated current-study figures, CSV tables, a rendered Word/PDF thesis draft and the results archive after all 72 runs and 168 source evaluations passed. Final visual review remains pending.",
        [
            str(path.relative_to(PROJECT))
            for path in (docx, final_pdf, archive, DELIVERY / "Output_manifest.json")
        ],
        "Inspect every rendered page, resolve layout findings and promote the reviewed final thesis.",
    )
    status(
        "ready_for_final_visual_review",
        outputs=[str(docx), str(final_pdf), str(archive)],
        note="All training, scoring and report generation finished. Final visual review and canonical promotion remain.",
    )


def worker():
    with LOCK.open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (
            read(STATE, {}).get("stage")
            in {"ready_for_final_visual_review", "completed"}
            and (DELIVERY / "Output_manifest.json").exists()
        ):
            print(
                "Outputs are already prepared; no training restart is needed.",
                flush=True,
            )
            return
        assertion = None
        battery = subprocess.run(
            ["pmset", "-g", "batt"], capture_output=True, text=True, check=True
        ).stdout
        if "AC Power" in battery:
            assertion = subprocess.Popen(
                ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())]
            )
        try:
            status("starting_background_pipeline")
            finish_training()
            status("training_and_evaluation_verified")
            make_outputs()
        except BaseException as error:
            status("needs_attention", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            if assertion is not None:
                assertion.terminate()
                assertion.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "worker", "status"))
    args = parser.parse_args()
    if args.action == "worker":
        worker()
        return
    if args.action == "status":
        print(json.dumps({"pipeline": read(STATE, {}), "training": counts()}, indent=2))
        return
    if locked(LOCK):
        print("The background pipeline is already active.")
        return
    if (
        read(STATE, {}).get("stage") in {"ready_for_final_visual_review", "completed"}
        and (DELIVERY / "Output_manifest.json").exists()
    ):
        print("The outputs are already prepared; no training restart is needed.")
        return
    logs = STUDY / "logs"
    logs.mkdir(exist_ok=True)
    log = logs / (
        "background_pipeline_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + ".log"
    )
    with log.open("ab") as output:
        child = subprocess.Popen(
            [str(PYTHON), "-u", str(Path(__file__)), "worker"],
            cwd=PROJECT,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    (STUDY / "background_launch.json").write_text(
        json.dumps(
            {
                "launched_at": now(),
                "pid": child.pid,
                "log": str(log),
                "separate_os_session": True,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "pid": child.pid,
                "log": str(log),
                "progress": str(DELIVERY / "Progress.txt"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
