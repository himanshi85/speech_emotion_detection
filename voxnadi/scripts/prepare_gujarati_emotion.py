"""Audit authorised Basis gu-IN shards and freeze the Gujarati study partition."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import io
from pathlib import Path
import random
import unicodedata

import numpy as np
import pyarrow.parquet as parquet
import soundfile as sf

from abi.audio import RATE, canonical_hash, load_audio
from abi.checkpoints import record
from abi.common import LABELS, fingerprint, location, now, read_json, sha256, write_json


PROJECT = Path(__file__).resolve().parents[1]
EXPERIMENT = PROJECT / "artifacts/experiments/gujarati-emotion-v1"
DATASET = "basis_gu_in"
SOURCE = "https://huggingface.co/datasets/basis-ai/basis-global-emotions"
REVISION = "b349ea62c1b5cae0e350b677984228aa24562772"
SHARD_SIZES = (445568558, 442507429, 438556430, 10926655)
PARTITIONS = ("train", "validation", "test")
RATIOS = (0.70, 0.15, 0.15)
SEED = 42


def label_for(intensity: str, steer: str) -> str | None:
    if intensity == "neutral":
        return "neutral"
    if intensity not in {"medium", "full"}:
        raise ValueError(f"Unknown source intensity {intensity!r}")
    return steer if steer in {"angry", "happy", "sad"} else None


def speaker_split(rows: list[dict]) -> dict:
    by_speaker = defaultdict(Counter)
    for row in rows:
        by_speaker[row["speaker_id"]][row["label"]] += 1
    speakers = sorted(by_speaker)
    label_counts = np.array([[by_speaker[speaker][label] for label in LABELS] for speaker in speakers])
    if (np.count_nonzero(label_counts, axis=0) < 6).any():
        raise ValueError("Require six or more speakers per class to reserve two per partition")
    holdout_size = round(len(speakers) * RATIOS[1])
    limits = [len(speakers) - 2 * holdout_size, len(speakers) - holdout_size]
    targets = np.array(RATIOS)[:, None] * label_counts.sum(axis=0)
    rng = random.Random(SEED)
    order = list(range(len(speakers)))
    best_score = float("inf")
    best = None
    # Balance class support using labels and speaker IDs before extracting any features.
    for _ in range(4096):
        rng.shuffle(order)
        groups = np.split(order, limits)
        if any((np.count_nonzero(label_counts[group], axis=0) < 2).any() for group in groups):
            continue
        counts = np.array([label_counts[group].sum(axis=0) for group in groups])
        score = float(np.square((counts - targets) / targets).sum())
        if score < best_score:
            best_score = score
            best = {speakers[index]: split for split, group in zip(PARTITIONS, groups) for index in group}
    if best is None:
        raise ValueError("No valid class-balanced speaker partition found in the seeded search")
    split = {"algorithm": "lowest class-count relative squared error among 4096 seeded speaker shuffles",
             "seed": SEED, "target_ratios": list(RATIOS), "minimum_speakers_per_class_per_partition": 2,
             "assignments": best}
    split["split_id"] = fingerprint(split)
    return split


def audit(folder: Path) -> None:
    if location() != EXPERIMENT:
        raise ValueError(f"Set ABI_ROOT to {EXPERIMENT}")
    shards = [folder / f"train-{index:05d}-of-00004.parquet" for index in range(len(SHARD_SIZES))]
    if tuple(path.stat().st_size for path in shards) != SHARD_SIZES:
        raise ValueError("Gujarati shard sizes differ from the published revision")
    source = {"url": SOURCE, "publisher": "Basis", "revision": REVISION, "locale": "gu-IN",
              "license": "Basis Data License 1.0", "source_materials_local_only": True,
              "shards": [{"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)} for path in shards]}
    manifest_path = location("data/manifests/corpus.json")
    if manifest_path.is_file():
        from abi.features import manifest
        frozen = manifest()
        if frozen["source"] != source:
            raise ValueError("The frozen corpus uses different source bytes")
        for row in frozen["records"]:
            if sha256(location(row["path"])) != row["sha256"]:
                raise ValueError(f"Frozen audio changed for {row['clip_id']}")
        return

    recording_ids, series, source_speakers = set(), {}, set()
    candidates, exclusions, steers, prompt_hashes = [], Counter(), Counter(), {}
    columns = ["recording_id", "series_id", "speaker_id", "locale", "intensity",
               "steer", "given_line", "duration_s", "audio"]
    for path in shards:
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
            for entry in batch.to_pylist():
                recording, series_id, speaker = (entry[key] for key in ("recording_id", "series_id", "speaker_id"))
                if entry["locale"] != "gu-IN" or not all(isinstance(v, str) and v for v in (recording, series_id, speaker)):
                    raise ValueError("Invalid Gujarati locale or identifier")
                if recording in recording_ids:
                    raise ValueError("Duplicate source recording identifier")
                recording_ids.add(recording)
                source_speakers.add(speaker)
                intensity, steer = entry["intensity"], entry["steer"]
                if series.setdefault(series_id, (speaker, steer)) != (speaker, steer):
                    raise ValueError("Speaker or steer changed within a source series")
                steers[intensity, steer] += 1
                label = label_for(intensity, steer)
                if label is None:
                    exclusions["outside_four_class_taxonomy"] += 1
                    continue
                clip_id = DATASET + "_" + fingerprint(recording)[:24]
                audio_bytes = entry["audio"]["bytes"]
                info = sf.info(io.BytesIO(audio_bytes))
                if (info.samplerate, info.channels, info.subtype) != (48000, 1, "PCM_16"):
                    raise ValueError(f"Unexpected audio format for {clip_id}")
                if abs(info.duration - entry["duration_s"]) > 0.02:
                    raise ValueError(f"Audio duration differs from the release for {clip_id}")
                rel = f"data/raw/{DATASET}/{clip_id}.wav"
                target = location(rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(audio_bytes)
                audio, source_audio = load_audio(target)
                if not np.any(np.abs(audio) > 1e-7):
                    exclusions["silent_audio"] += 1
                    continue
                line = entry["given_line"] or ""
                if line.strip():
                    prompt_hashes[clip_id] = fingerprint(" ".join(unicodedata.normalize("NFKC", line).casefold().split()))
                candidates.append({"dataset": DATASET, "language": "gu", "clip_id": clip_id, "path": rel,
                                   "speaker_id": "gu_" + fingerprint(speaker)[:20],
                                   "series_id": fingerprint(series_id)[:24], "label": label, "intensity": intensity,
                                   "sha256": sha256(target), "decoded_sha256": canonical_hash(audio),
                                   "duration_seconds": len(audio) / RATE, "source_audio": source_audio})
    if (len(recording_ids), len(series), len(source_speakers)) != (1060, 417, 122):
        raise ValueError("The shard inventory differs from the published Gujarati locale totals")

    by_hash = defaultdict(list)
    for row in candidates:
        by_hash[row["decoded_sha256"]].append(row)
    rows = []
    for group in by_hash.values():
        if len({(r["speaker_id"], r["label"]) for r in group}) > 1:
            exclusions["conflicting_duplicate_audio"] += len(group)
            continue
        rows.append(group[0])
        exclusions["duplicate_audio"] += len(group) - 1
    for prior in (PROJECT / "data/manifests/corpus.json",
                  PROJECT / "artifacts/experiments/hindi-emotion-v1/data/manifests/corpus.json"):
        earlier = {row["decoded_sha256"] for row in read_json(prior)["records"]}
        if earlier.intersection(row["decoded_sha256"] for row in rows):
            raise ValueError("Exact audio overlap with an earlier experiment")

    split = speaker_split(rows)
    for row in rows:
        row["split"] = split["assignments"][row["speaker_id"]]
    by_partition = {name: [row for row in rows if row["split"] == name] for name in PARTITIONS}
    prompt_sets = {name: {prompt_hashes[row["clip_id"]] for row in group if row["clip_id"] in prompt_hashes}
                   for name, group in by_partition.items()}
    result = {"schema_version": 1, "experiment_id": "gujarati-emotion-v1", "source": source,
              "split_id": split["split_id"], "records": rows}
    result["manifest_id"] = fingerprint(result)
    summary = {"created_at": now(), "source": source, "source_recordings": len(recording_ids),
               "source_series": len(series), "source_speakers": len(source_speakers),
               "selected_clips": len(rows), "minutes": sum(row["duration_seconds"] for row in rows) / 60,
               "exclusions": {reason: count for reason, count in exclusions.items() if count},
               "source_target_steers_by_intensity": {
                   label: {i: steers[i, label] for i in ("neutral", "medium", "full")} for label in LABELS[1:]
               },
               "counts": {
                   name: {"speakers": len({r["speaker_id"] for r in group}), "clips": len(group),
                          "classes": {label: sum(r["label"] == label for r in group) for label in LABELS},
                          "speakers_by_class": {label: len({r["speaker_id"] for r in group if r["label"] == label})
                                                for label in LABELS}}
                   for name, group in by_partition.items()
               },
               "prompts_in_multiple_partitions": {
                   f"{a}_and_{b}": len(prompt_sets[a] & prompt_sets[b])
                   for i, a in enumerate(PARTITIONS) for b in PARTITIONS[i+1:]
               },
               "manifest_id": result["manifest_id"], "split_id": split["split_id"]}
    spec = read_json(PROJECT / "configs/research.json")
    spec["split"] = {"seed": SEED, "algorithm": split["algorithm"],
                     **{name + "_actors": summary["counts"][name]["speakers"] for name in PARTITIONS}}
    write_json(location("configs/research.json"), spec)
    write_json(location("data/manifests/speaker_split.json"), split)
    write_json(location("artifacts/datasets/audit.json"), summary)
    record("1.1", "completed", "Downloaded the four authorised Gujarati shards; sizes match the published revision.",
           ["artifacts/datasets/audit.json"])
    record("1.2", "completed", f"Decoded and retained {len(rows)} unique four-class Gujarati recordings.",
           ["artifacts/datasets/audit.json"])
    record("1.3", "completed", "Froze a speaker-disjoint split with every class represented in each partition.",
           ["data/manifests/speaker_split.json", "data/manifests/corpus.json"])
    write_json(manifest_path, result)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing the four authorised Gujarati shards")
    audit(parser.parse_args().folder)
