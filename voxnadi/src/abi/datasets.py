from __future__ import annotations
import collections
import concurrent.futures
import hashlib
import os
import random
import time
import zipfile
from pathlib import Path
import numpy as np
import requests

from .audio import canonical_hash, load_audio
from .common import LABELS, config, fingerprint, location, now, read_json, relative, sha256, write_csv, write_json
from .checkpoints import record

CREMA_LABELS = {"NEU": "neutral", "HAP": "happy", "SAD": "sad", "ANG": "angry"}
RAV_LABELS = {"01": "neutral", "03": "happy", "04": "sad", "05": "angry"}
CREMA_API = "https://api.github.com/repos/CheyneyComputerScience/CREMA-D"
USER_AGENT = "AudioBehaviourIntelligence-NonCommercialResearch/0.1"


def get_json(url: str) -> dict:
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=45)
    response.raise_for_status()
    return response.json()


def download(url: str, path: Path, expected_md5: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 512:
        if expected_md5 is None or hashlib.md5(path.read_bytes()).hexdigest() == expected_md5:
            return
    error = None
    for attempt in range(4):
        temp = path.with_suffix(path.suffix + ".part")
        try:
            with requests.get(url, stream=True, headers={"User-Agent": USER_AGENT}, timeout=(20, 90)) as response:
                response.raise_for_status()
                with temp.open("wb") as f:
                    for chunk in response.iter_content(256 * 1024):
                        f.write(chunk)
            if temp.stat().st_size < 64:
                raise ValueError("Empty download")
            if expected_md5 and hashlib.md5(temp.read_bytes()).hexdigest() != expected_md5:
                raise ValueError("Published checksum mismatch")
            os.replace(temp, path)
            return
        except Exception as exc:
            error = exc
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"Download failed for {path.name}: {error}")


def acquire_cremad(workers: int = 8) -> dict:
    inventory_path = location("data", "sources", "cremad_inventory.json")
    inventory = read_json(inventory_path)
    if inventory is None:
        commit = read_json(location('configs/assets.json'))['cremad']['commit']
        tree = get_json(CREMA_API + f"/git/trees/{commit}?recursive=1")
        if tree.get("truncated"):
            raise ValueError("Incomplete repository inventory")
        entries = []
        for item in tree["tree"]:
            p = item["path"]
            if not p.startswith("AudioWAV/") or not p.endswith(".wav"):
                continue
            parts = Path(p).stem.split("_")
            entries.append({"path": p, "clip_id": Path(p).stem, "actor_id": parts[0],
                            "label_code": parts[2], "label": CREMA_LABELS.get(parts[2]), "git_blob": item["sha"]})
        if len(entries) != 7442 or len({r["actor_id"] for r in entries}) != 91:
            raise ValueError("Unexpected CREMA-D inventory; review before changing the protocol")
        inventory = {"dataset": "cremad", "commit": commit, "source": CREMA_API, "created_at": now(), "entries": entries}
        write_json(inventory_path, inventory)
        for name in ("LICENSE.txt", "README.md"):
            download(f"https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/{commit}/{name}", location("data", "sources", f"cremad_{name}"))
    selected = [row for row in inventory["entries"] if row["label"] in LABELS]
    record("1.1", "in_progress", f"Acquiring {len(selected)} selected CREMA-D recordings at {inventory['commit']}.")

    def fetch(row: dict) -> None:
        target = location("data", "raw", "cremad", row["path"])
        download(f"https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/{inventory['commit']}/{row['path']}", target)

    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch, row): row for row in selected}
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                future.result()
            except Exception as exc:
                failures.append({"clip_id": futures[future]["clip_id"], "error": str(exc)})
            if n % 100 == 0 or n == len(selected):
                print(f"CREMA-D {n}/{len(selected)} checked; {len(failures)} failures", flush=True)
    write_json(location("data", "sources", "cremad_acquisition.json"), {"completed_at": now(), "selected": len(selected), "failures": failures, "commit": inventory["commit"]})
    if failures:
        raise RuntimeError(f"{len(failures)} files missing; rerun acquisition to resume")
    return {"selected": len(selected), "commit": inventory["commit"]}


def acquire_ravdess() -> dict:
    archive = location("data", "downloads", "Audio_Speech_Actors_01-24.zip")
    checksum = "bc696df654c87fed845eb13823edef8a"
    url = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
    download(url, archive, checksum)
    base = location("data", "raw", "ravdess")
    count = 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.endswith(".wav"):
                continue
            dest = (base / info.filename).resolve()
            if not dest.is_relative_to(base.resolve()) or info.file_size > 25 * 1024 * 1024:
                raise ValueError("Invalid archive member")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or dest.stat().st_size != info.file_size:
                with z.open(info) as src, dest.open("wb") as out:
                    import shutil
                    shutil.copyfileobj(src, out)
            count += 1
    if count != 1440:
        raise ValueError(f"Expected 1440 audio speech files; found {count}")
    result = {"source": url, "license": "CC-BY-NC-SA-4.0", "published_md5": checksum, "sha256": sha256(archive), "raw_count": count, "completed_at": now()}
    write_json(location("data", "sources", "ravdess_acquisition.json"), result)
    return result


def make_actor_split(actor_ids: list[str]) -> dict:
    ids = sorted(set(actor_ids))
    if len(ids) != 91:
        raise ValueError(f"Expected 91 distinct CREMA-D actors, found {len(ids)}")
    spec = config()["split"]
    random.Random(spec["seed"]).shuffle(ids)
    a, b = spec["train_actors"], spec["train_actors"] + spec["validation_actors"]
    assignment = {actor: "train" if n < a else "validation" if n < b else "test" for n, actor in enumerate(ids)}
    result = {"spec": spec, "assignments": assignment}
    result["split_id"] = fingerprint(result)
    path = location("data", "manifests", "actor_split.json")
    previous = read_json(path)
    if previous and previous != result:
        raise ValueError("Refusing to replace the frozen actor split")
    write_json(path, result)
    return result


def audit() -> dict:
    inventory = read_json(location("data", "sources", "cremad_inventory.json"))
    if not inventory:
        raise ValueError("Acquire CREMA-D first")
    split = make_actor_split([row["actor_id"] for row in inventory["entries"]])
    candidates, excluded = [], []
    for row in inventory["entries"]:
        if row["label"] not in LABELS:
            excluded.append({"dataset": "cremad", "clip_id": row["clip_id"], "reason": "outside_four_class_taxonomy", "stage": "metadata_selection"})
            continue
        candidates.append({"dataset": "cremad", "clip_id": "cremad_" + row["clip_id"], "actor_id": row["actor_id"],
                           "speaker_id": "cremad_" + row["actor_id"], "label": row["label"], "split": split["assignments"][row["actor_id"]],
                           "language": "en", "path": relative(location("data", "raw", "cremad", row["path"]))})
    rav_paths = sorted(location("data", "raw", "ravdess").rglob("*.wav"))
    if len(rav_paths) != 1440:
        raise ValueError("Acquire all 1440 RAVDESS speech recordings before the audit")
    for path in rav_paths:
        parts = path.stem.split("-")
        if len(parts) != 7 or parts[0] != "03" or parts[1] != "01":
            raise ValueError("Unexpected RAVDESS filename")
        label = RAV_LABELS.get(parts[2])
        if label is None:
            excluded.append({"dataset": "ravdess", "clip_id": path.stem, "reason": "outside_four_class_taxonomy", "stage": "metadata_selection"})
            continue
        candidates.append({"dataset": "ravdess", "clip_id": "ravdess_" + path.stem, "actor_id": parts[6],
                           "speaker_id": "ravdess_" + parts[6], "label": label, "split": "external_test", "language": "en", "path": relative(path)})
    records, failed = [], []
    for n, row in enumerate(candidates, 1):
        try:
            path = location(row["path"])
            if not path.exists() or path.stat().st_size < 512:
                raise ValueError("missing_or_lfs_pointer")
            audio, source = load_audio(path)
            if not np.any(np.abs(audio) > 1e-7):
                raise ValueError("silent_audio")
            row.update(source, sha256=sha256(path), decoded_sha256=canonical_hash(audio))
            records.append(row)
        except Exception as exc:
            failed.append({"dataset": row["dataset"], "clip_id": row["clip_id"], "reason": str(exc), "stage": "audio_audit"})
        if n % 500 == 0:
            print(f"Audit {n}/{len(candidates)}", flush=True)
    if failed:
        write_json(location("artifacts", "dataset_audit_failures.json"), failed)
        repairable = [r for r in failed if r["reason"] != "silent_audio"]
        if repairable:
            raise ValueError(f"{len(repairable)} audio files failed; repair acquisition before freezing the manifest")
        excluded.extend(failed)
    groups = collections.defaultdict(list)
    for row in records:
        groups[row["decoded_sha256"]].append(row)
    kept = []
    for rows in groups.values():
        if len({r["split"] for r in rows}) > 1:
            excluded.extend({"dataset": r["dataset"], "clip_id": r["clip_id"], "reason": "cross_partition_duplicate_quarantined", "stage": "audio_audit"} for r in rows)
        else:
            ordered = sorted(rows, key=lambda r: r["clip_id"])
            kept.append(ordered[0])
            excluded.extend({"dataset": r["dataset"], "clip_id": r["clip_id"], "reason": "exact_decoded_duplicate", "stage": "audio_audit"} for r in ordered[1:])
    kept.sort(key=lambda r: r["clip_id"])
    for partition in ("train", "validation", "test", "external_test"):
        if set(r["label"] for r in kept if r["split"] == partition) != set(LABELS):
            raise ValueError(f"Missing classes in {partition}")
    manifest = {"schema_version": 1, "split_id": split["split_id"], "cremad_commit": inventory["commit"], "records": kept}
    manifest["manifest_id"] = fingerprint(manifest)
    output = location("data", "manifests", "corpus.json")
    old = read_json(output)
    if old and old["manifest_id"] != manifest["manifest_id"]:
        raise ValueError("Frozen corpus changed; use a new experiment root rather than mutating a sealed split")
    write_json(output, manifest)
    write_csv(location("artifacts", "datasets", "inventory.csv"), kept)
    write_csv(location("artifacts", "datasets", "exclusions.csv"), excluded, ["dataset", "clip_id", "reason", "stage"])
    counts = [{"split": split_name, "label": label, "clips": sum(r["split"] == split_name and r["label"] == label for r in kept)}
              for split_name in ("train", "validation", "test", "external_test") for label in LABELS]
    summary = {"created_at": now(), "manifest_id": manifest["manifest_id"], "split_id": split["split_id"], "selected_valid_clips": len(kept),
               "audited_clips": len(candidates), "raw_inventory_counts": {"cremad": len(inventory["entries"]), "ravdess": len(rav_paths)},
               "counts": counts, "exclusions": len(excluded), "actors": {s: sum(v == s for v in split["assignments"].values()) for s in ("train", "validation", "test")}}
    write_json(location("artifacts", "datasets", "audit.json"), summary)
    write_csv(location("artifacts", "datasets", "class_counts.csv"), counts)
    from .figures import dataset_figure
    dataset_figure(counts)
    for sub in ("1.1", "1.2", "1.3"):
        record(sub, "completed", f"Audited {len(candidates)} selected recordings. Corpus {manifest['manifest_id'][:12]}.", ["artifacts/datasets/audit.json", "data/manifests/corpus.json", "data/manifests/actor_split.json"])
    return summary
