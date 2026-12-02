"""Compare frozen original and TESS-expanded English heads on the open JL-Corpus."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import re
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.special import softmax

from abi.audio import canonical_hash, load_audio
from abi.common import LABELS, fingerprint, read_json, sha256, write_csv, write_json
from abi.evaluation import validate_selection
from abi.features import WavLMFeatures, mfcc_features
from abi.figures import confusion_figure
from abi.training import load_model, metrics
from expanded_ser_data import PROJECT, historic_rows, near_duplicates, prior_development_rows
from run_expanded_ser import saved_logits


OUTPUT = PROJECT / "artifacts/experiments/open-jl-evaluation-v1"
TESS = PROJECT / "artifacts/experiments/tess-development-v1"
REVISION = "38e9e968deb4636377e76b28bbb2062f92b898ab"
SOURCE = f"https://huggingface.co/datasets/amu-cai/CAMEO/resolve/{REVISION}/data/jl_corpus-00000-of-00001.parquet"
MAPPING = {"anger": "angry", "happiness": "happy", "neutral": "neutral", "sadness": "sad"}


def freeze():
    selection = validate_selection()
    models = []
    for architecture in selection["architectures"]:
        kind = architecture["kind"]
        for seed, run in zip((42, 43, 44), architecture["run_ids"], strict=True):
            checkpoint = PROJECT / "artifacts/runs" / run / "best.pt"
            models.append({"kind": kind, "seed": seed, "condition": "original",
                           "run": run, "checkpoint": str(checkpoint.relative_to(PROJECT)),
                           "sha256": sha256(checkpoint)})
        with (TESS / f"{kind}_validation_comparison.csv").open(encoding="utf-8", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["condition"] == "tess-expanded"]
        if sorted(int(row["seed"]) for row in rows) != [42, 43, 44]:
            raise ValueError("Three verified TESS expansion runs are required")
        for row in rows:
            checkpoint = TESS / row["run"] / "best.pt"
            if sha256(checkpoint) != row["checkpoint_sha256"]:
                raise ValueError(f"TESS checkpoint changed: {checkpoint}")
            models.append({"kind": kind, "seed": int(row["seed"]), "condition": "TESS-expanded",
                           "run": row["run"], "checkpoint": str(checkpoint.relative_to(PROJECT)),
                           "sha256": row["checkpoint_sha256"]})
    plan = {"publication": "https://www.isca-archive.org/interspeech_2018/james18_interspeech.html", "source": SOURCE,
            "source_revision": REVISION, "model_selection_id": selection["selection_id"],
            "mapping": MAPPING, "decision_rule": "Four-way argmax, no threshold fitting or retraining",
            "scope": "Exploratory English external corpus comparison", "models": models}
    path = OUTPUT / "protocol.json"
    existing = read_json(path)
    if existing is not None and existing != plan:
        raise ValueError("The frozen evaluation protocol differs")
    if existing is None:
        write_json(path, plan)
    return plan


def intake(archive):
    path = OUTPUT / "manifest.json"
    previous = read_json(path)
    source_digest = sha256(archive)
    if previous is not None:
        rows = previous["records"]
        if (previous["source_sha256"] != source_digest or previous["manifest_id"] != fingerprint(rows)
                or any(sha256(PROJECT / r["audio_path"]) != r["raw_sha256"] for r in rows)):
            raise ValueError("The sealed JL-Corpus audio or manifest changed")
        return previous

    prior = [row for row in historic_rows() + prior_development_rows() if row["language"] == "en"]
    seen = {row["decoded_sha256"] for row in prior}
    identities = {row["speaker_id"] for row in prior}
    folder = OUTPUT / "audio"
    folder.mkdir(parents=True, exist_ok=True)
    candidates, exclusions = [], []
    release = pq.ParquetFile(archive)
    if release.metadata.num_rows != 2400:
        raise ValueError("Unexpected size of the JL-Corpus release")
    columns = ("file_id", "audio", "emotion", "speaker_id", "transcription", "language", "license")
    source_rows = release.read(columns=columns).to_pylist()
    for row in sorted(source_rows, key=lambda r: r["file_id"]):
        if row["emotion"] not in MAPPING:
            continue
        if (row["language"], row["license"]) != ("English", "CC0: Public Domain"):
            raise ValueError("A clip does not match the reviewed corpus metadata")
        name = row["file_id"]
        audio = row["audio"]["bytes"]
        if not re.fullmatch(r"[a-f0-9]{64}\.flac", name):
            raise ValueError(f"Invalid CAMEO recording ID {name}")
        target = folder / name
        target.write_bytes(audio)
        samples, info = load_audio(target)
        digest = canonical_hash(samples)
        if len(samples) < 400 or np.max(np.abs(samples)) < 1e-5 or digest in seen:
            exclusions.append({"file_id": name, "reason": "Duplicate or invalid decoded audio"})
            continue
        seen.add(digest)
        if row["speaker_id"] in identities:
            raise ValueError("Speaker ID overlaps archived English data")
        candidates.append({"clip_id": name, "speaker_id": row["speaker_id"],
                           "prompt_id": fingerprint(" ".join(row["transcription"].casefold().split())),
                           "label": MAPPING[row["emotion"]], "raw_sha256": sha256(target),
                           "decoded_sha256": digest, "duration_seconds": info["duration_seconds"],
                           "audio_path": str(target.relative_to(PROJECT))})
    print(f"Checking waveform similarity for {len(candidates)} recordings against {len(prior)} English archive clips", flush=True)
    matches = near_duplicates(prior + candidates, candidates)
    flagged = {row["clip_id"] for row in matches}
    rows = [row for row in candidates if row["clip_id"] not in flagged]
    support = Counter((row["speaker_id"], row["label"]) for row in rows)
    if len(support) != 16:
        raise ValueError("The comparison requires all four classes from each of the four JL-Corpus voices")
    result = {"records": rows, "manifest_id": fingerprint(rows), "source_sha256": source_digest,
              "release_rows": len(source_rows), "excluded_other_classes": len(source_rows) - len(candidates) - len(exclusions),
              "exact_or_invalid_exclusions": exclusions, "near_duplicate_exclusions": matches,
              "clips": len(rows), "speakers": len({r["speaker_id"] for r in rows}),
              "counts": dict(Counter(r["label"] for r in rows))}
    write_json(path, result)
    return result


def evaluate(plan, document):
    rows = document["records"]
    labels = np.array([LABELS.index(row["label"]) for row in rows])
    clips = [r["clip_id"] for r in rows]
    results, predictions = [], []
    for kind in ("mfcc", "wavlm"):
        cache = OUTPUT / f"{kind}-{document['manifest_id'][:16]}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                if list(saved["clips"]) != clips:
                    raise ValueError("Cached features do not match the test manifest")
                features = saved["features"]
        else:
            extractor = WavLMFeatures(local_only=True) if kind == "wavlm" else mfcc_features
            values = []
            started = perf_counter()
            for index, row in enumerate(rows, start=1):
                audio, _ = load_audio(PROJECT / row["audio_path"])
                values.append(extractor(audio))
                if index % 120 == 0 or index == len(rows):
                    print(f"{kind}: {index}/{len(rows)} features ({perf_counter() - started:.1f} s)", flush=True)
            features = np.stack(values)
            np.savez_compressed(cache, features=features, clips=clips)
        if features.shape != (len(rows), 80 if kind == "mfcc" else 768) or not np.isfinite(features).all():
            raise ValueError(f"Invalid {kind} test feature matrix")
        for entry in (item for item in plan["models"] if item["kind"] == kind):
            if entry["condition"] == "original":
                model, saved = load_model(entry["run"])
                with torch.inference_mode():
                    logits = model((torch.from_numpy(features) - saved["mean"]) / saved["scale"]).numpy()
            else:
                logits, _ = saved_logits(kind, (PROJECT / entry["checkpoint"]).parent, features)
            guessed = logits.argmax(axis=1)
            score = metrics(labels, guessed)
            cm = np.asarray(score["confusion_matrix"])
            if cm.sum() != len(rows) or not np.isclose(cm.trace() / len(rows), score["accuracy"]):
                raise ValueError("Confusion counts failed metric reconciliation")
            results.append({**entry, **score})
            fig = OUTPUT / "figures" / f"{kind}-{entry['condition']}-{entry['seed']}"
            if entry["seed"] == 42:
                confusion_figure(cm, fig)
                confusion_figure(cm, fig.with_name(fig.name + "-normalised"), True)
            predictions.extend({"clip_id": row["clip_id"], "speaker_id": row["speaker_id"], "reference": row["label"],
                                "model": kind, "condition": entry["condition"], "seed": entry["seed"],
                                "prediction": LABELS[pred], "max_score": float(prob.max())}
                               for row, pred, prob in zip(rows, guessed, softmax(logits, axis=1), strict=True))
    summary = []
    for kind in ("mfcc", "wavlm"):
        for condition in ("original", "TESS-expanded"):
            group = [row for row in results if (row["kind"], row["condition"]) == (kind, condition)]
            summary.append({"model": kind, "condition": condition, **{
                f"{key}_{suffix}": fn(row[key] for row in group)
                for key in ("accuracy", "macro_f1", "uar")
                for suffix, fn in (("mean", mean), ("sd", stdev))}})
    write_csv(OUTPUT / "predictions.csv", predictions)
    write_csv(OUTPUT / "comparison.csv", summary)
    write_json(OUTPUT / "evaluation.json", {"manifest_id": document["manifest_id"], "clips": len(rows),
                                          "speakers": document["speakers"], "counts": document["counts"],
                                          "model_runs": results, "summary": summary})
    for row in summary:
        print(f"{row['model']} {row['condition']}: macro F1 {row['macro_f1_mean']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    protocol = freeze()
    evaluate(protocol, intake(args.archive))
