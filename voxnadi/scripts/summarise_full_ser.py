"""Reconcile and summarise only the complete-collection eight-family study."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from abi.common import (
    LABELS,
    fingerprint,
    now,
    read_json,
    sha256,
    write_csv,
    write_json,
)
from abi.training import metrics
from abi.evaluation import actor_bootstrap
from full_ser_common import (
    MODELS,
    NAMES,
    PROJECT,
    ROOT,
    SEQUENCE,
    SPEC,
    checkpoint,
    relative,
    rows_for,
    snapshot_sources,
    verify_sources,
)
from summarise_language_10k import read_predictions, reconcile

MODEL_NAMES = {
    "mfcc": "MFCC baseline",
    "cnn-mfcc": "CNN–MFCC",
    "cnn-bilstm-attention": "CNN–BiLSTM attention",
    "hubert": "HuBERT Base",
    "xls-r": "XLS-R 300M",
    "wavlm": "WavLM Base Plus",
    "beats": "BEATs Iter3",
    "emotion2vec": "emotion2vec+ Base",
    "majority": "Majority reference",
}
SOURCE_NAMES = {
    "cremad": "CREMA-D",
    "ravdess": "RAVDESS",
    "jl_corpus": "JL-Corpus",
    "vishlb_hindi_v1": "Hindi benchmark",
    "basis_gu_in": "Basis Gujarati",
    "rasa_hi": "Rasa Hindi",
    "rasa_gu": "Rasa Gujarati",
}


def verify():
    seal = read_json(ROOT / "selection.json")
    if not seal or len(seal["runs"]) != 72:
        raise ValueError("Seal all 72 full-collection runs first")
    recording_manifest = read_json(ROOT / "manifest.json")
    if seal["collection_manifest_id"] != recording_manifest["collection_manifest_id"]:
        raise ValueError("Selection data differs")
    validation_count, evaluation_count = 0, 0
    hashes = {}
    evaluations = []
    training_costs = []
    source_versions = {}
    for language in NAMES:
        development = rows_for(language)
        reference = [r for r in development if r["split"] == "validation"]
        reserved = rows_for(language, True)
        for kind in MODELS:
            document = read_json(ROOT / "validation" / language / f"{kind}.json")
            if not document or not document["replayed"] or len(document["runs"]) != 3:
                raise ValueError("A full development family is missing its replay")
            for run in document["runs"]:
                identity = run["identity"]
                path = PROJECT / run["run"]
                if (
                    identity["records_id"] != fingerprint(development)
                    or identity["training"] != SPEC["training"]
                ):
                    raise ValueError("A training recipe or full input cohort differs")
                if run["status"] != "completed":
                    raise ValueError("Technical smoke output cannot enter the study")
                verify_sources(identity["scripts"])
                for name, digest in identity["scripts"].items():
                    source_versions.setdefault(name, set()).add(digest)
                best = torch.load(
                    path / "best.pt", map_location="cpu", weights_only=True
                )
                last = torch.load(
                    path / "last.pt", map_location="cpu", weights_only=True
                )
                if best["identity"] != identity or last["identity"] != identity:
                    raise ValueError("Saved checkpoint identity differs from its run")
                for filename, key in (
                    ("best.pt", "best_checkpoint_sha256"),
                    ("last.pt", "last_checkpoint_sha256"),
                ):
                    if sha256(path / filename) != run[key]:
                        raise ValueError("Saved weight checksum differs")
                history = run["history"]
                chosen = max(history, key=lambda r: r["validation"]["macro_f1"])
                if (
                    chosen["epoch"] != best["epoch"]
                    or run["best_epoch"] != chosen["epoch"]
                ):
                    raise ValueError(
                        "Checkpoint is not the earliest highest validation-F1 epoch"
                    )
                if last["epoch"] != history[-1]["epoch"] or (
                    last["stale"] < SPEC["training"]["patience"]
                    and last["epoch"] < SPEC["training"]["max_epochs"]
                ):
                    raise ValueError(
                        "Run stopped before early stopping or the epoch limit"
                    )
                prediction_file = path / "validation_predictions.csv"
                validation_count += reconcile(
                    read_predictions(prediction_file), reference, run["metrics"]
                )
                hashes[relative(prediction_file)] = sha256(prediction_file)
                training_costs.append(
                    {
                        "language": language,
                        "model": kind,
                        "seed": identity["seed"],
                        "training_clips": run["training_clips"],
                        "validation_clips": run["validation_clips"],
                        "epochs": last["epoch"],
                        "best_epoch": run["best_epoch"],
                        "optimizer_steps": last["epoch"]
                        * ((run["training_clips"] + 31) // 32),
                        "training_seconds": run["training_seconds"],
                        "training_device": identity.get("execution", {}).get(
                            "device", "cpu"
                        ),
                        "run": run["run"],
                        "best_checkpoint_sha256": run["best_checkpoint_sha256"],
                    }
                )
            output = read_json(ROOT / "evaluation" / language / f"{kind}.json")
            expected = {(r["source_id"], r["split"]) for r in reserved}
            if not output or len(output["results"]) != len(expected) * 3:
                raise ValueError("Incomplete reserved source grid")
            expected_grid = {
                (source, split, seed)
                for source, split in expected
                for seed in SPEC["seeds"]
            }
            actual_grid = [
                (r["source"], r["split"], r["seed"]) for r in output["results"]
            ]
            if (
                len(actual_grid) != len(expected_grid)
                or set(actual_grid) != expected_grid
            ):
                raise ValueError(
                    "Reserved source/seed combinations are missing or duplicated"
                )
            for result in output["results"]:
                cohort = [
                    r
                    for r in reserved
                    if (r["source_id"], r["split"])
                    == (result["source"], result["split"])
                ]
                path = PROJECT / result["predictions"]
                predictions = read_predictions(path)
                evaluation_count += reconcile(predictions, cohort, result["metrics"])
                if (
                    sha256(PROJECT / result["run"] / "best.pt")
                    != result["checkpoint_sha256"]
                ):
                    raise ValueError("Evaluation used a changed checkpoint")
                hashes[relative(path)] = sha256(path)
                evaluations.append(result)
    if len(evaluations) != 168:
        raise ValueError("Expected 168 model/seed/source evaluations")
    manifest_rows = recording_manifest["records"]
    multiplier = len(MODELS) * len(SPEC["seeds"])
    expected_validation = (
        sum(r["split"] == "validation" for r in manifest_rows) * multiplier
    )
    expected_reserved = (
        sum(r["split"] not in {"train", "validation"} for r in manifest_rows)
        * multiplier
    )
    if (validation_count, evaluation_count) != (expected_validation, expected_reserved):
        raise ValueError(
            "Prediction totals differ from the complete fixed experiment matrix"
        )
    receipt = {
        "verified_at": now(),
        "passed": True,
        "training_runs": 72,
        "corpus_evaluations": 168,
        "validation_predictions_checked": validation_count,
        "evaluation_predictions_checked": evaluation_count,
        "selection_sha256": sha256(ROOT / "selection.json"),
        "prediction_file_sha256": hashes,
        "training_source_versions": {k: sorted(v) for k, v in source_versions.items()},
        "checks": [
            "Full development recording identities and fixed recipes",
            "Saved best/last weights and stopping policy",
            "Per-family training-statistics and best-checkpoint replay receipts",
            "Prediction-derived per-emotion and aggregate metrics",
            "Source-wise reserved cohorts and frozen weights",
        ],
        "analysis_sources": snapshot_sources(
            [Path(__file__), PROJECT / "scripts/summarise_language_10k.py"]
        ),
    }
    write_json(ROOT / "verification.json", receipt)
    write_csv(ROOT / "summary/training_costs.csv", training_costs)
    return seal, evaluations, receipt


def aggregate(evaluations):
    summaries, classes = [], []
    for language, source, kind in sorted(
        {(r["language"], r["source"], r["kind"]) for r in evaluations}
    ):
        group = [
            r
            for r in evaluations
            if (r["language"], r["source"], r["kind"]) == (language, source, kind)
        ]
        if {r["seed"] for r in group} != set(SPEC["seeds"]):
            raise ValueError("A seed is missing")
        row = {
            "language": language,
            "corpus": source,
            "model": kind,
            "split": group[0]["split"],
            "clips": group[0]["clips"],
            "speakers": group[0]["speakers"],
        }
        for metric in ("accuracy", "macro_f1", "uar", "unweighted_loss"):
            row[f"{metric}_mean"] = mean(r["metrics"][metric] for r in group)
            row[f"{metric}_sd"] = stdev(r["metrics"][metric] for r in group)
        summaries.append(row)
        for label in LABELS:
            cls = {k: row[k] for k in ("language", "corpus", "model", "split")}
            cls.update(
                emotion=label,
                support=group[0]["metrics"]["classification_report"][label]["support"],
            )
            for metric in ("precision", "recall", "f1-score"):
                cls[f"{metric}_mean"] = mean(
                    r["metrics"]["classification_report"][label][metric] for r in group
                )
                cls[f"{metric}_sd"] = stdev(
                    r["metrics"]["classification_report"][label][metric] for r in group
                )
            classes.append(cls)
    # One deterministic majority reference per language and evaluation source.
    for language in NAMES:
        training = [r for r in rows_for(language) if r["split"] == "train"]
        counts = Counter(r["label"] for r in training)
        label = max(LABELS, key=lambda x: counts[x])
        reserved = rows_for(language, True)
        for source, split in sorted({(r["source_id"], r["split"]) for r in reserved}):
            cohort = [
                r for r in reserved if (r["source_id"], r["split"]) == (source, split)
            ]
            result = metrics(
                [LABELS.index(r["label"]) for r in cohort],
                [LABELS.index(label)] * len(cohort),
            )
            row = {
                "language": language,
                "corpus": source,
                "model": "majority",
                "split": split,
                "clips": len(cohort),
                "speakers": len({r["speaker_id"] for r in cohort}),
            }
            for metric in ("accuracy", "macro_f1", "uar"):
                row[f"{metric}_mean"] = result[metric]
                row[f"{metric}_sd"] = 0.0
            row.update(unweighted_loss_mean=None, unweighted_loss_sd=None)
            summaries.append(row)
            for emotion in LABELS:
                cls = {
                    "language": language,
                    "corpus": source,
                    "model": "majority",
                    "split": split,
                    "emotion": emotion,
                    "support": result["classification_report"][emotion]["support"],
                }
                for metric in ("precision", "recall", "f1-score"):
                    cls[f"{metric}_mean"] = result["classification_report"][emotion][
                        metric
                    ]
                    cls[f"{metric}_sd"] = 0.0
                classes.append(cls)
    write_csv(ROOT / "summary/model_comparison.csv", summaries)
    write_csv(ROOT / "summary/emotion_wise_performance.csv", classes)
    return summaries, classes


def bootstrap_selected(seal, evaluations):
    output = []
    for language in NAMES:
        selected = seal["selected"][language]["kind"]
        rows = rows_for(language, True)
        for result in [
            r
            for r in evaluations
            if r["language"] == language and r["kind"] == selected and r["seed"] == 42
        ]:
            cohort = [r for r in rows if r["source_id"] == result["source"]]
            support = {
                label: len({r["speaker_id"] for r in cohort if r["label"] == label})
                for label in LABELS
            }
            if min(support.values()) >= 8:
                predictions = read_predictions(PROJECT / result["predictions"])
                interval = actor_bootstrap(
                    [LABELS.index(r["reference"]) for r in predictions],
                    [LABELS.index(r["prediction"]) for r in predictions],
                    [r["speaker_id"] for r in predictions],
                )
            else:
                interval = {
                    "available": False,
                    "reason": "Fewer than eight source speakers in at least one emotion class",
                }
            output.append(
                {
                    "language": language,
                    "corpus": result["source"],
                    "model": selected,
                    "seed": 42,
                    "macro_f1": result["metrics"]["macro_f1"],
                    "speaker_support": support,
                    "bootstrap": interval,
                }
            )
    write_json(ROOT / "summary/selected_speaker_uncertainty.json", output)


def dataset_tables():
    rows = read_json(ROOT / "manifest.json")["records"]
    records = []
    for language in NAMES:
        for source in sorted(
            {r["source_id"] for r in rows if r["language"] == language}
        ):
            selected = [
                r
                for r in rows
                if r["language"] == language and r["source_id"] == source
            ]
            records.append(
                {
                    "language": language,
                    "source": source,
                    "clips": len(selected),
                    "speakers": len({r["speaker_id"] for r in selected}),
                    **{
                        label: sum(r["label"] == label for r in selected)
                        for label in LABELS
                    },
                    **{
                        split: sum(r["split"] == split for r in selected)
                        for split in (
                            "train",
                            "validation",
                            "test",
                            "external_test",
                            "source_holdout",
                        )
                    },
                }
            )
    write_csv(ROOT / "summary/dataset_sources.csv", records)
    distributions = []
    for language in NAMES:
        for split, label in sorted(
            {(r["split"], r["label"]) for r in rows if r["language"] == language}
        ):
            group = [
                r
                for r in rows
                if (r["language"], r["split"], r["label"]) == (language, split, label)
            ]
            distributions.append(
                {
                    "language": language,
                    "split": split,
                    "emotion": label,
                    "clips": len(group),
                    "speakers": len({r["speaker_id"] for r in group}),
                }
            )
    write_csv(ROOT / "summary/dataset_partitions.csv", distributions)


def main():
    torch.set_num_threads(2)
    selection, evaluations, receipt = verify()
    summary, classes = aggregate(evaluations)
    dataset_tables()
    bootstrap_selected(selection, evaluations)
    write_json(
        ROOT / "summary/summary.json",
        {
            "complete": True,
            "collection_manifest_id": selection["collection_manifest_id"],
            "models": list(MODELS),
            "runs": 72,
            "evaluations": 168,
            "selected": selection["selected"],
            "model_comparison": summary,
            "emotion_wise": classes,
        },
    )
    receipt["summary_files_sha256"] = {
        relative(path): sha256(path)
        for path in sorted((ROOT / "summary").glob("*"))
        if path.is_file()
    }
    write_json(ROOT / "verification.json", receipt)
    checkpoint(
        "FC5",
        "completed",
        f"Reconciled 72 full-collection runs, {receipt['validation_predictions_checked']:,} validation predictions and {receipt['evaluation_predictions_checked']:,} reserved predictions.",
        [relative(ROOT / "verification.json"), relative(ROOT / "summary/summary.json")],
        "Build the unified thesis from these current-study outputs and inspect its final render.",
    )
    print(
        {
            k: v
            for k, v in receipt.items()
            if k
            not in {
                "prediction_file_sha256",
                "training_source_versions",
                "analysis_sources",
                "checks",
                "summary_files_sha256",
            }
        }
    )


if __name__ == "__main__":
    main()
