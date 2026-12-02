"""Verify the official TESS release and train a matched English development comparison."""

import argparse
from collections import Counter
from hashlib import md5
from pathlib import PurePosixPath
from statistics import mean, stdev
from zipfile import ZipFile

import numpy as np
from scipy.special import logsumexp
import torch

from abi.audio import canonical_hash, load_audio
from abi.common import LABELS, config, fingerprint, read_json, sha256, write_csv, write_json
from abi.training import metrics
from expanded_ser_data import PROJECT, historic_rows, near_duplicates
from expanded_ser_models import FeatureExtractor
from run_expanded_ser import ArchivedFeatures, SCRIPT_HASHES, SEEDS, plot_history, read_or_make_features, saved_logits, train, y_for


STUDY = PROJECT / "artifacts/experiments/tess-development-v1"
SOURCE = STUDY / "source"
MANIFEST = STUDY / "manifest.json"
DOI = "https://doi.org/10.5683/SP2/E8H2MF"
MODELS = ("mfcc", "wavlm")


def verify_manifest(study):
    if fingerprint(study["records"]) != study["manifest_id"]:
        raise ValueError("TESS study manifest changed")
    for row in study["records"]:
        if sha256(PROJECT / row["audio_path"]) != row["raw_sha256"]:
            raise ValueError(f"Study audio changed: {row['clip_id']}")
    return study


def intake():
    if MANIFEST.exists():
        return verify_manifest(read_json(MANIFEST))

    metadata_path = SOURCE / "borealis-v1.json"
    original = SOURCE / "TESS.zip"
    release = read_json(metadata_path)["data"]["latestVersion"]
    licence = release["license"]["name"]
    if (release["versionNumber"], release["versionMinorNumber"], licence) != (1, 0, "CC BY-NC 4.0"):
        raise ValueError("The dataset does not match the reviewed TESS version and licence")
    english = [row for row in historic_rows() if row["language"] == "en"]
    known = {row["decoded_sha256"] for row in english}
    published = {}
    for entry in release["files"]:
        item = entry["dataFile"]
        filename = item["filename"]
        prefix, prompt, emotion = filename.removesuffix(".wav").split("_", 2)
        if prefix == "OA" and entry["description"].strip() == "Older Talker Neutral":
            prefix = "OAF"
        if prefix in {"OAF", "YAF"} and emotion in LABELS:
            if filename in published or entry["restricted"] or item["checksum"]["type"] != "MD5":
                raise ValueError(f"Unexpected published metadata for {filename}")
            published[filename] = item["checksum"]["value"], prefix, prompt, emotion
    if len(published) != 1600:
        raise ValueError("The four-class TESS inventory must contain 1,600 files")

    raw = STUDY / "audio"
    raw.mkdir(exist_ok=True)
    candidates, exclusions = [], []
    with ZipFile(original) as archive:
        members = {}
        for name in archive.namelist():
            filename = PurePosixPath(name).name
            if filename == "OAF_bite_neutral.wav":
                filename = "OA_bite_neutral.wav"
            if filename in published:
                if filename in members:
                    raise ValueError(f"Repeated archive entry for {filename}")
                members[filename] = name
        if set(members) != set(published):
            raise ValueError(f"Downloaded archive lacks {len(set(published) - set(members))} eligible files")
        for filename, (checksum, speaker, prompt, emotion) in sorted(published.items()):
            data = archive.read(members[filename])
            if md5(data, usedforsecurity=False).hexdigest() != checksum:
                raise ValueError(f"Publisher checksum mismatch for {filename}")
            path = raw / filename
            path.write_bytes(data)
            samples, _ = load_audio(path)
            digest = canonical_hash(samples)
            if digest in known or samples.size < 400 or not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-5:
                exclusions.append({"clip_id": filename, "reason": "Duplicate or invalid decoded audio"})
                continue
            known.add(digest)
            candidates.append({
                "clip_id": f"tess_{path.stem}", "source_id": "tess", "language": "en", "split": "train",
                "speaker_id": f"tess_{speaker}", "prompt_id": f"tess_{prompt.casefold()}", "label": emotion,
                "raw_sha256": sha256(path), "decoded_sha256": digest, "origin": "intake",
                "audio_path": path.relative_to(PROJECT).as_posix(),
            })
    print(f"Verified {len(candidates)} TESS candidates against the publisher's file checksums", flush=True)
    near = near_duplicates(english + candidates, candidates)
    flagged = {pair["clip_id"]: pair for pair in near}
    added = [row for row in candidates if row["clip_id"] not in flagged]
    if any(not any(row["label"] == label for row in added) for label in LABELS):
        raise ValueError("The accepted TESS intake lacks a target class")
    legacy = [row for row in english if row["split"] in {"train", "validation"}]
    records = legacy + added
    if {r["speaker_id"] for r in records if r["split"] == "train"} & {
        r["speaker_id"] for r in records if r["split"] == "validation"
    }:
        raise ValueError("Speaker overlaps training and validation")
    result = {
        "manifest_id": fingerprint(records), "records": records,
        "source": {"doi": DOI, "version": "1.0", "license": licence, "archive_sha256": sha256(original),
                   "publisher_metadata_sha256": sha256(metadata_path),
                   "label_basis": "Published TESS acted emotion categories",
                   "label_study": "https://jcaa.caa-aca.ca/index.php/jcaa/article/view/2471"},
        "exact_or_invalid_exclusions": exclusions, "near_duplicate_candidates_excluded": near,
        "tess_clips": len(added), "tess_speakers": len({r["speaker_id"] for r in added}),
        "tess_by_class": dict(Counter(row["label"] for row in added)),
        "scope": "English historical CREMA-D validation. TESS supplies training examples.",
    }
    verify_manifest(result)
    write_json(MANIFEST, result)
    print(f"Accepted {len(added)} TESS training clips, after excluding {len(flagged)} near matches", flush=True)
    return result


def run_kind(study, kind):
    torch.set_num_threads(4)
    records = study["records"]
    legacy = [row for row in records if row["origin"] == "historical"]
    added = [row for row in records if row["origin"] == "intake"]
    validation_indexes = [i for i, row in enumerate(legacy) if row["split"] == "validation"]
    validation = [legacy[i] for i in validation_indexes]
    archived = ArchivedFeatures(kind, "en")
    old_values = archived.read(legacy)
    extractor = FeatureExtractor(kind)
    print(f"{kind}: extracting or reusing features for {len(added)} added clips", flush=True)
    new_values, _ = read_or_make_features(added, extractor)
    base_features = {"historical": archived.identity, "new": extractor.identity}
    script = sha256(PROJECT / "scripts/run_tess_development.py")
    comparison = []
    for condition, rows, values in (
        ("original-data", legacy, old_values),
        ("tess-expanded", records, old_values + new_values),
    ):
        for seed in SEEDS:
            identity = {
                "experiment": STUDY.name, "language": "en", "kind": kind, "seed": seed, "condition": condition,
                "manifest_id": study["manifest_id"], "training_inputs": fingerprint(rows),
                "features": base_features, "specification": config()["training"],
                "implementation": {**SCRIPT_HASHES, "run_tess_development.py": script},
            }
            folder = STUDY / "runs" / kind / condition / f"{seed}-{fingerprint(identity)[:12]}"
            run = train(kind, seed, rows, values, folder, identity, epochs=config()["training"]["max_epochs"])
            logits, _ = saved_logits(kind, folder, [values[i] for i in validation_indexes])
            labels = y_for(validation)
            predictions = logits.argmax(1)
            result = metrics(labels, predictions)
            checkpoint = next(row for row in run["history"] if row["epoch"] == run["best_epoch"])
            if not np.isclose(result["macro_f1"], run["validation_macro_f1"], atol=1e-8, rtol=0):
                raise ValueError("Saved checkpoint does not reproduce validation macro F1")
            result_row = {
                "model": kind, "condition": condition, "seed": seed, "epoch": run["best_epoch"],
                "training_clips": sum(row["split"] == "train" for row in rows),
                "validation_clips": len(labels), "accuracy": result["accuracy"], "macro_f1": result["macro_f1"],
                "uar": result["uar"], "weighted_loss": checkpoint["validation"]["loss"],
                "unweighted_loss": float((logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels]).mean()),
                "run": folder.relative_to(STUDY).as_posix(), "checkpoint_sha256": run["best_checkpoint_sha256"],
            }
            plot_history(run["history"], run["best_epoch"], folder / "learning_curves")
            write_csv(folder / "validation_predictions.csv", [{
                "clip_id": r["clip_id"], "speaker_id": r["speaker_id"], "reference": r["label"],
                "prediction": LABELS[p],
            } for r, p in zip(validation, predictions)])
            comparison.append(result_row)
            print(f"{kind} {condition} seed {seed}, validation F1 {result_row['macro_f1']:.4f}", flush=True)
    write_csv(STUDY / f"{kind}_validation_comparison.csv", comparison)
    groups = {}
    for condition in ("original-data", "tess-expanded"):
        rows = [row for row in comparison if row["condition"] == condition]
        groups[condition] = {key: {"mean": mean(r[key] for r in rows), "sd": stdev(r[key] for r in rows)}
                             for key in ("macro_f1", "accuracy", "uar", "weighted_loss", "unweighted_loss")}
    write_json(STUDY / f"{kind}_summary.json", {"manifest_id": study["manifest_id"], "validation": groups})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append", default=[])
    args = parser.parse_args()
    corpus = intake()
    for model in args.model:
        run_kind(corpus, model)
