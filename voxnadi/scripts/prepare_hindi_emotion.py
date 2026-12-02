"""Audit the Hindi speech release in its own ABI_ROOT."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import zipfile

import numpy as np

from abi.audio import canonical_hash, load_audio
from abi.checkpoints import record
from abi.common import LABELS, fingerprint, location, now, read_json, sha256, write_json


PROJECT = Path(__file__).resolve().parents[1]
EXPERIMENT = PROJECT / "artifacts/experiments/hindi-emotion-v1"
DATASET = "vishlb_hindi_v1"
SOURCE = "https://www.kaggle.com/datasets/vishlb/speech-emotion-recognition-hindi"
RELEASE = "vishlb/speech-emotion-recognition-hindi"
LICENSE = "Database: Open Database, Contents: © Original Authors"
CODES = {"neutral": "neutral", "happy": "happy", "sad": "sad", "anger": "angry"}
MEMBER = re.compile(
    r"my Dataset/([1-8])/session([1-5])/(\w+)/([1-8])\.([1-5])\.\s*(\w+)[- ](0[1-9]|10)\.wav",
    re.IGNORECASE,
)


def audit(archive: Path, metadata: Path) -> None:
    if location() != EXPERIMENT:
        raise ValueError(f"Set ABI_ROOT to {EXPERIMENT} before preparing this experiment")
    card = read_json(metadata)
    if (card["ref"], card["currentVersionNumber"], card["licenseName"]) != (RELEASE, 1, LICENSE):
        raise ValueError("The dataset release or licence differs from the audited source")
    archive_sha = sha256(archive)
    manifest_path = location("data/manifests/corpus.json")
    existing = read_json(manifest_path)
    if existing:
        if existing["source"]["archive_sha256"] != archive_sha:
            raise ValueError("This experiment already has a frozen manifest for another archive")
        from abi.features import manifest
        manifest()
        for row in existing["records"]:
            if sha256(location(row["path"])) != row["sha256"]:
                raise ValueError(f"Frozen source audio changed for {row['clip_id']}")
        return

    actors = [f"{DATASET}_{number:02}" for number in range(1, 9)]
    random.Random(42).shuffle(actors)
    assignments = dict(zip(actors, ["train"] * 4 + ["validation"] * 2 + ["test"] * 2))
    split = {"algorithm": "seeded shuffle of sorted speaker IDs", "seed": 42,
             "assignments": assignments}
    split["split_id"] = fingerprint(split)

    source = {"url": SOURCE, "author": card["creatorName"], "release": 1, "license": LICENSE,
              "last_updated": card["lastUpdated"], "archive_sha256": archive_sha}
    rows, excluded, naming_variants = [], [], []
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Archive CRC check failed")
        files = sorted(name for name in bundle.namelist() if name.lower().endswith(".wav"))
        if len(files) != 3200 or len(set(files)) != 3200:
            raise ValueError("Unexpected recording inventory")
        for name in files:
            match = MEMBER.fullmatch(name)
            if not match:
                raise ValueError(f"Unrecognised recording path {name}")
            actor, session, code, file_actor, file_session, file_code, sentence = match.groups()
            clip_id = f"{DATASET}_{actor}_{session}_{code}_{sentence}"
            label = CODES.get(code)
            if label is None:
                excluded.append({"clip_id": clip_id, "reason": "outside_four_class_taxonomy"})
                continue
            file_label = {"happpy": "happy"}.get(file_code.lower(), file_code.lower())
            if (actor, session, code) != (file_actor, file_session, file_label):
                excluded.append({"clip_id": clip_id, "reason": "inconsistent_recording_path", "member": name})
                continue
            if Path(name).name != f"{actor}.{session}.{code}-{sentence}.wav":
                naming_variants.append(name)
            speaker = f"{DATASET}_{int(actor):02}"
            path = f"data/raw/{DATASET}/{clip_id}.wav"
            target = location(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(name))
            audio, info = load_audio(target)
            if not np.any(np.abs(audio) > 1e-7):
                excluded.append({"clip_id": clip_id, "reason": "silent_audio"})
                continue
            rows.append({"dataset": DATASET, "language": "hi", "clip_id": clip_id, "path": path,
                         "speaker_id": speaker, "split": assignments[speaker], "label": label,
                         "session": int(session), "sentence_id": sentence, "archive_member": name,
                         "sha256": sha256(target), "decoded_sha256": canonical_hash(audio),
                         "duration_seconds": len(audio) / 16000, "source_audio": info})

    by_audio = defaultdict(list)
    for row in rows:
        by_audio[row["decoded_sha256"]].append(row)
    retained = []
    for group in by_audio.values():
        if len({(row["speaker_id"], row["label"]) for row in group}) > 1:
            excluded.extend({"clip_id": row["clip_id"], "reason": "ambiguous_duplicate_audio"} for row in group)
        else:
            retained.append(group[0])
            excluded.extend({"clip_id": row["clip_id"], "reason": "duplicate_audio"} for row in group[1:])
    counts = Counter((row["split"], row["label"]) for row in retained)
    if len(counts) != 3 * len(LABELS) or {row["speaker_id"] for row in retained} != set(actors):
        raise ValueError("Each partition needs all four classes and the complete speaker assignment")
    english = read_json(PROJECT / "data/manifests/corpus.json")
    english_hashes = {row["decoded_sha256"] for row in english["records"]}
    if english_hashes.intersection(row["decoded_sha256"] for row in retained):
        raise ValueError("Exact audio match with the original English corpus")

    result = {"schema_version": 1, "experiment_id": "hindi-emotion-v1", "source": source,
              "split_id": split["split_id"], "records": retained}
    result["manifest_id"] = fingerprint(result)
    summary = {"source": source, "created_at": now(), "archive_wav_count": len(files),
               "selected_clips": len(retained), "minutes": sum(r["duration_seconds"] for r in retained) / 60,
               "manifest_id": result["manifest_id"], "split_id": split["split_id"],
               "excluded": dict(Counter(row["reason"] for row in excluded)), "naming_variants": naming_variants,
               "counts": {partition: {label: counts[partition, label] for label in LABELS}
                          for partition in ("train", "validation", "test")}}
    write_json(location("data/manifests/speaker_split.json"), split)
    write_json(location("artifacts/datasets/audit.json"), summary)
    write_json(location("artifacts/datasets/exclusions.json"), excluded)
    record("1.1", "completed", "Downloaded the publisher's Hindi speech archive and verified archive CRC.",
           ["artifacts/datasets/audit.json"])
    record("1.2", "completed", f"Decoded, hashed and retained {len(retained)} unique four-class recordings.",
           ["artifacts/datasets/audit.json", "artifacts/datasets/exclusions.json"])
    record("1.3", "completed", "Froze a speaker-disjoint 4/2/2 partition with every label in each partition.",
           ["data/manifests/speaker_split.json", "data/manifests/corpus.json"])
    write_json(manifest_path, result)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("metadata", type=Path)
    args = parser.parse_args()
    audit(args.archive, args.metadata)
