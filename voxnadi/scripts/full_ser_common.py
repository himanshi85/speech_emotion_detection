"""Shared immutable inputs and evidence for the complete-collection study."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
from pathlib import Path
import shutil

from abi.common import LABELS, fingerprint, now, read_json, sha256, write_json

PROJECT = Path(__file__).resolve().parents[1]
COLLECTION = PROJECT / "artifacts/experiments/language-10k-v1"
ROOT = PROJECT / "artifacts/experiments/full-ser-32k-v1"
SPEC_PATH = PROJECT / "configs/full_collection_ser.json"
SPEC = read_json(SPEC_PATH)
MODELS = tuple(SPEC["models"])
NAMES = {"en": "English", "hi": "Hindi", "gu": "Gujarati"}
SEQUENCE = {"cnn-mfcc", "cnn-bilstm-attention"}


def relative(path):
    return path.relative_to(PROJECT).as_posix()


def prepare():
    original = read_json(COLLECTION / "verified_manifest.json")
    receipt = read_json(COLLECTION / "verification/final_consistency.json")
    if (
        not original["complete"]
        or not receipt["passed"]
        or receipt["manifest_sha256"] != sha256(COLLECTION / "verified_manifest.json")
    ):
        raise ValueError("The collection verification is incomplete or changed")
    if fingerprint(original["records"]) != original["manifest_id"]:
        raise ValueError("Collection recording identity differs")
    doc = {
        "collection_manifest_id": original["manifest_id"],
        "configuration_sha256": sha256(SPEC_PATH),
        "records": original["records"],
        "languages": original["languages"],
        "models": list(MODELS),
        "seeds": SPEC["seeds"],
        "expected_full_collection_runs": 72,
    }
    path = ROOT / "manifest.json"
    previous = read_json(path)
    if previous and previous != doc:
        raise ValueError("Final study inputs are already frozen")
    write_json(path, doc)
    for language in NAMES:
        rows = [
            r
            for r in doc["records"]
            if r["language"] == language and r["split"] in {"train", "validation"}
        ]
        train = {r["speaker_id"] for r in rows if r["split"] == "train"}
        validation = {r["speaker_id"] for r in rows if r["split"] == "validation"}
        if train & validation:
            raise ValueError("Development speakers overlap")
        write_json(
            ROOT / "development" / f"{language}.json",
            {
                "language": language,
                "records": rows,
                "manifest_id": fingerprint(rows),
                "training_speakers": len(train),
                "validation_speakers": len(validation),
            },
        )
    return doc


def rows_for(language, heldout=False):
    manifest = read_json(ROOT / "manifest.json")
    if not manifest:
        raise ValueError("Prepare the final study first")
    if heldout:
        seal = read_json(ROOT / "selection.json")
        if (
            not seal
            or seal["collection_manifest_id"] != manifest["collection_manifest_id"]
        ):
            raise ValueError("Freeze all 72 validation runs before final evaluation")
    return [
        r
        for r in manifest["records"]
        if r["language"] == language
        and (
            (r["split"] not in {"train", "validation"})
            if heldout
            else (r["split"] in {"train", "validation"})
        )
    ]


def snapshot_sources(paths):
    hashes = {}
    for path in paths:
        digest = sha256(path)
        target = ROOT / "source_snapshots" / digest / path.name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        if sha256(target) != digest:
            raise ValueError("Source snapshot differs")
        hashes[relative(path)] = digest
    return hashes


def verify_sources(hashes):
    for name, digest in hashes.items():
        current = PROJECT / name
        archived = ROOT / "source_snapshots" / digest / Path(name).name
        if current.exists() and sha256(current) == digest:
            continue
        if archived.exists() and sha256(archived) == digest:
            continue
        raise ValueError(f"Missing recorded source version: {name}")


@contextmanager
def heavy_stage(language, stage):
    # The same lock is used by the already-running WavLM queue.
    from local_resource_guard import ResourceGuard

    lock_path = COLLECTION / ".heavy-job.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ResourceGuard(language, stage):
            yield


def checkpoint(identifier, status, finding, evidence, next_action):
    path = PROJECT / "artifacts/checkpoints.json"
    with (path.parent / ".full-ser-checkpoints.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        doc = read_json(path)
        extension = doc["research_extensions"].setdefault(
            SPEC["experiment"],
            {
                "title": "Complete collection eight-family multilingual study and thesis",
                "status": "in_progress",
                "sub_checkpoints": [],
            },
        )
        row = {
            "id": identifier,
            "status": status,
            "updated_at": now(),
            "finding": finding,
            "evidence": evidence,
            "next_action": next_action,
        }
        old = next(
            (
                i
                for i, r in enumerate(extension["sub_checkpoints"])
                if r["id"] == identifier
            ),
            None,
        )
        if old is None:
            extension["sub_checkpoints"].append(row)
        else:
            extension["sub_checkpoints"][old] = row
        extension["updated_at"] = doc["updated_at"] = now()
        write_json(path, doc)
        map_path = PROJECT / "artifacts/thesis/chapter_evidence.json"
        mapping = read_json(map_path)
        current = mapping.setdefault(
            "current_study", {"experiment": SPEC["experiment"], "chapter_evidence": {}}
        )
        category = (
            "Datasets and methodology"
            if identifier.startswith(("FC0", "FC1"))
            else (
                "Training and selection"
                if identifier.startswith(("FC2", "FC3"))
                else (
                    "Results and verification"
                    if identifier.startswith(("FC4", "FC5"))
                    else "Thesis report"
                )
            )
        )
        target = current["chapter_evidence"].setdefault(category, [])
        for item in evidence:
            if item not in target:
                target.append(item)
        mapping["updated_at"] = now()
        write_json(map_path, mapping)
        if status == "completed":
            progress = PROJECT / "docs/Project_Progress.md"
            label = f"### {identifier} completed"
            text = progress.read_text()
            if label not in text:
                links = " · ".join(
                    f"[Evidence {i+1}](../{value})" for i, value in enumerate(evidence)
                )
                progress.write_text(
                    text
                    + f"\n{label}\n\n{finding}\n\n{links}\n\nNext action: {next_action}\n"
                )
