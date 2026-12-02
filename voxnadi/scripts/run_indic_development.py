"""Audit authorised Indic publisher audio and train on the archived validation splits."""

import argparse
from collections import Counter
from pathlib import Path
import re
from statistics import mean, stdev

import numpy as np
import pyarrow.parquet as parquet
from scipy.special import logsumexp
import torch

from abi.audio import canonical_hash, load_audio
from abi.common import LABELS, fingerprint, read_json, sha256, write_csv, write_json
from expanded_ser_data import PROJECT, historic_rows, near_duplicates
from expanded_ser_models import FeatureExtractor
from prepare_gujarati_emotion import label_for
from run_expanded_ser import ArchivedFeatures, SEEDS, model_runs, read_or_make_features, saved_logits, y_for


SOURCES = {
    "hi": {
        "study": "basis-hindi-development-v1", "dataset": "basis_hi_in",
        "revision": "b349ea62c1b5cae0e350b677984228aa24562772",
        "url": "https://huggingface.co/datasets/basis-ai/basis-global-emotions",
        "licence": "Basis Data License 1.0",
        "parts": tuple(f"train-{i:05d}-of-00003.parquet" for i in range(3)),
    },
    "gu": {
        "study": "rasa-gujarati-development-v1", "dataset": "rasa_gu",
        "revision": "632f55c7ac590219d41cd7adffce5b440e4604f5",
        "url": "https://huggingface.co/datasets/ai4bharat/Rasa",
        "licence": "CC BY 4.0",
        "parts": tuple(f"train-{i:05d}-of-00048.parquet" for i in (0, 25, 40)),
    },
}
RASA_LABELS = {
    "ANGER": "angry", "ANGRY": "angry", "HAPPY": "happy", "HAPPINESS": "happy",
    "SAD": "sad", "SADNESS": "sad", "WIKI": "neutral", "NEUTRAL": "neutral",
}
RASA_PER_CLASS_PER_VOICE = 40


def sources_for(root, source):
    listing = {Path(item["path"]).name: item for item in read_json(root / "source/publisher-files.json")}
    shards = []
    for name in source["parts"]:
        path = root / "source" / name
        expected = listing[name]
        upstream_digest = expected["lfs"]["oid"]
        if path.stat().st_size != expected["size"]:
            raise ValueError(f"Publisher size mismatch for {name}")
        if re.fullmatch(r"[0-9a-f]{64}", upstream_digest) and sha256(path) != upstream_digest:
            raise ValueError(f"Publisher checksum or size mismatch for {name}")
        shards.append(path)
    return shards


def basis_record(entry, historical_gujarati):
    if entry["locale"] != "hi-IN":
        raise ValueError("Unexpected locale in the Hindi source")
    label = label_for(entry["intensity"], entry["steer"])
    if label is None:
        return None, "outside_four_class_taxonomy"
    identity = fingerprint(entry["speaker_id"])[:20]
    known_speaker = f"gu_{identity}"
    if known_speaker in historical_gujarati and historical_gujarati[known_speaker] != "train":
        return None, "speaker_reserved_for_gujarati_validation_or_test"
    speaker = known_speaker if known_speaker in historical_gujarati else f"basis_{identity}"
    return (entry["recording_id"], speaker, label, entry["given_line"], entry["audio"]), None


def rasa_record(entry, path_field):
    path = Path(entry[path_field])
    match = re.fullmatch(r"GUJ_([MF])_([A-Z][A-Z0-9]*)_(\d+)", path.stem.upper())
    if match is None:
        return None, "unmapped_recording_name"
    speaker, tag, _ = match.groups()
    label = RASA_LABELS.get(tag)
    if label is None:
        return None, "outside_four_class_taxonomy"
    return (path.stem, f"rasa_gu_{speaker.lower()}", label, entry["text"], entry["audio"]), None


def intake(root, language):
    path = root / "manifest.json"
    if path.exists():
        document = read_json(path)
        if fingerprint(document["records"]) != document["manifest_id"]:
            raise ValueError("The study manifest was modified")
        for row in document["records"]:
            if sha256(PROJECT / row["audio_path"]) != row["raw_sha256"]:
                raise ValueError(f"Audio changed: {row['clip_id']}")
        return document
    source = SOURCES[language]
    shards = sources_for(root, source)
    all_history = historic_rows()
    history = [r for r in all_history if r["language"] == language]
    old_gujarati = {r["speaker_id"]: r["split"] for r in all_history if r["language"] == "gu"}
    digests = {r["decoded_sha256"] for r in all_history}
    records, source_counts, exclusions = [], Counter(), Counter()
    seen = set()
    audio_folder = root / "audio"
    audio_folder.mkdir(exist_ok=True)
    for shard in shards:
        data = parquet.ParquetFile(shard)
        if language == "hi":
            columns = ("recording_id", "speaker_id", "locale", "intensity", "steer", "given_line", "audio")
        else:
            path_field = next(field for field in ("filename", "audio_path", "file_path", "path", "audio_filepath")
                              if field in data.schema_arrow.names)
            columns = (path_field, "audio", "text")
        for batch in data.iter_batches(batch_size=8, columns=columns):
            for entry in batch.to_pylist():
                selected, excluded = (basis_record(entry, old_gujarati) if language == "hi"
                                      else rasa_record(entry, path_field))
                if excluded:
                    exclusions[excluded] += 1
                    continue
                recording, speaker, label, text, audio = selected
                if recording in seen:
                    raise ValueError(f"Source reused the recording ID {recording}")
                seen.add(recording)
                if language == "gu" and source_counts[speaker, label] >= RASA_PER_CLASS_PER_VOICE:
                    exclusions["rasa_voice_cap"] += 1
                    continue
                clip_id = f"{source['dataset']}_{fingerprint(recording)[:24]}"
                target = audio_folder / f"{clip_id}.wav"
                target.write_bytes(audio["bytes"])
                signal, _ = load_audio(target)
                digest = canonical_hash(signal)
                if digest in digests or signal.size < 400 or not np.isfinite(signal).all() or np.max(np.abs(signal)) < 1e-5:
                    exclusions["duplicate_or_invalid_audio"] += 1
                    continue
                digests.add(digest)
                source_counts[speaker, label] += 1
                records.append({
                    "clip_id": clip_id, "speaker_id": speaker, "split": "train", "language": language,
                    "source_id": source["dataset"], "label": label, "origin": "intake",
                    "audio_path": str(target.relative_to(PROJECT)), "raw_sha256": sha256(target),
                    "decoded_sha256": digest, "prompt_id": fingerprint(" ".join(text.casefold().split()))[:20],
                })
    near = near_duplicates(history + records, records)
    flagged = {row["clip_id"] for row in near}
    accepted = [row for row in records if row["clip_id"] not in flagged]
    if not accepted:
        raise ValueError("No new audio passed the audit")
    development = [row for row in history if row["split"] in {"train", "validation"}] + accepted
    train_speakers = {r["speaker_id"] for r in development if r["split"] == "train"}
    validation_speakers = {r["speaker_id"] for r in development if r["split"] == "validation"}
    if train_speakers & validation_speakers:
        raise ValueError("Speaker overlap between train and validation")
    result = {
        "scope": "Publisher recordings added to training; archived language-specific validation",
        "source": {**source, "sha256": {file.name: sha256(file) for file in shards}},
        "label_basis": "Published recording prompts and classes",
        "added_clips": len(accepted), "added_speakers": len({r["speaker_id"] for r in accepted}),
        "added_by_class": dict(Counter(row["label"] for row in accepted)),
        "exclusions": dict(exclusions), "near_duplicate_candidates_excluded": near,
        "records": development, "manifest_id": fingerprint(development),
    }
    write_json(path, result)
    return result


class CombinedFeatures(ArchivedFeatures):
    def __init__(self, kind, language):
        super().__init__(kind, language)
        self.extractor = FeatureExtractor(kind)
        self.identity["new_audio"] = self.extractor.identity
        self.identity["intake_runner_sha256"] = sha256(Path(__file__))

    def read(self, rows):
        historical = [row for row in rows if row["origin"] == "historical"]
        added = [row for row in rows if row["origin"] == "intake"]
        old_features = super().read(historical)
        new_features, _ = read_or_make_features(added, self.extractor)
        features = {row["clip_id"]: value for row, value in zip(historical + added, old_features + new_features)}
        return [features[row["clip_id"]] for row in rows]


def run(root, language, study, kind):
    records = study["records"]
    historical = [row for row in records if row["origin"] == "historical"]
    extractor = CombinedFeatures(kind, language)
    results = []
    for condition, rows in (("original-data", historical), ("expanded-data", records)):
        print(f"{language} {kind} {condition}", flush=True)
        entries = model_runs(language, study["manifest_id"], rows, extractor, condition, study=root)
        validation = [row for row in rows if row["split"] == "validation"]
        validation_features = extractor.read(validation)
        labels = y_for(validation)
        for entry in entries:
            logits, _ = saved_logits(kind, root / entry["run"], validation_features)
            history = read_json(root / entry["run"] / "run.json")["history"]
            point = next(row["validation"] for row in history if row["epoch"] == entry["best_epoch"])
            results.append({
                **entry, "accuracy": point["accuracy"], "uar": point["uar"],
                "weighted_loss": point["loss"],
                "unweighted_loss": float((logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels]).mean()),
            })
    if len(results) != 2 * len(SEEDS):
        raise ValueError("Incomplete paired comparison")
    write_csv(root / f"{kind}_validation_comparison.csv", results)
    grouped = {}
    for condition in ("original-data", "expanded-data"):
        subset = [row for row in results if row["condition"] == condition]
        grouped[condition] = {
            key: {"mean": mean(r[key] for r in subset), "sd": stdev(r[key] for r in subset)}
            for key in ("validation_macro_f1", "accuracy", "uar", "weighted_loss", "unweighted_loss")
        }
    write_json(root / f"{kind}_summary.json", {"manifest_id": study["manifest_id"], "validation": grouped})
    print({condition: values["validation_macro_f1"]["mean"] for condition, values in grouped.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=SOURCES)
    parser.add_argument("--model", action="append", choices=("mfcc", "wavlm"), default=[])
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = PROJECT / "artifacts/experiments" / SOURCES[args.language]["study"]
    corpus = intake(output, args.language)
    print(f"{args.language}: {corpus['added_clips']} added clips from {corpus['added_speakers']} speakers "
          f"{corpus['added_by_class']}", flush=True)
    for model in args.model:
        run(output, args.language, corpus, model)
