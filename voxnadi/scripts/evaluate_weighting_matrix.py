"""Evaluate every sealed condition on validation and the original benchmarks."""
from collections import defaultdict
from statistics import mean, stdev
import os

import numpy as np
import torch

from abi.common import LABELS, fingerprint, now, read_json, sha256, write_csv, write_json
from abi.evaluation import actor_bootstrap, validate_selection
from abi.features import load_cache
from abi.figures import confusion_figure
from abi.training import load_model, metrics
from train_weighting_matrix import CONDITIONS, OUTPUT, SOURCES


def score(y: np.ndarray, predicted: np.ndarray, rows: list[dict], probabilities=None) -> dict:
    report = metrics(y, predicted)
    speakers = [row["speaker_id"] for row in rows]
    counts = [len({speaker for speaker, label in zip(speakers, y) if label == i}) for i in range(len(LABELS))]
    report["speaker_bootstrap"] = (
        actor_bootstrap(y, predicted, speakers) if min(counts) >= 3 else
        {"available": False, "reason": "Fewer than three speakers in at least one reference class"}
    )
    report["nll"] = report["balanced_nll"] = None
    if probabilities is not None:
        losses = -np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-12, 1.0))
        report["nll"] = float(losses.mean())
        report["balanced_nll"] = mean(float(losses[y == i].mean()) for i in range(len(LABELS)))
    return report


def score_run(run: dict, split: str, features: np.ndarray, rows: list[dict], info: dict) -> dict:
    directory = OUTPUT / run["run_dir"]
    os.environ["ABI_ROOT"] = str(directory.parents[2])
    model, checkpoint = load_model(run["run_id"])
    if any(checkpoint["identity"][key] != info[key] for key in ("manifest_id", "definition_id")):
        raise ValueError(f"Feature identity differs for {directory}")
    if checkpoint["split_id"] != info["split_id"] or checkpoint["epoch"] != run["best_epoch"]:
        raise ValueError(f"Wrong split or checkpoint epoch for {directory}")
    values = (torch.from_numpy(features) - checkpoint["mean"]) / checkpoint["scale"]
    with torch.inference_mode():
        probabilities = model(values).softmax(dim=1).numpy()
    predicted = probabilities.argmax(axis=1)
    y = np.array([LABELS.index(row["label"]) for row in rows])
    result = score(y, predicted, rows, probabilities)
    if split == "validation" and not np.isclose(result["macro_f1"], run["validation_macro_f1"], atol=1e-12, rtol=0):
        raise ValueError(f"Validation score differs from the sealed score for {directory}")
    if split != "validation":
        write_json(directory / "benchmark" / split / "predictions.json", [
            {"clip_id": row["clip_id"], "speaker_id": row["speaker_id"], "reference": row["label"],
             "prediction": LABELS[int(p.argmax())], "probabilities": p.tolist()}
            for row, p in zip(rows, probabilities)
        ])
    return {"split": split, **run, **result}


def evaluate_language(language: str, source, plan: dict, seal: dict) -> list[dict]:
    result = []
    expected = plan["inputs"][language]
    for path, checksum in expected.items():
        if sha256(source / path) != checksum:
            raise ValueError(f"Frozen source changed: {source / path}")
    for kind in ("mfcc", "wavlm"):
        os.environ["ABI_ROOT"] = str(source)
        validate_selection()
        validation, development = load_cache(kind)
        benchmark, heldout = load_cache(kind, heldout=True)
        partitions = [("validation", validation, development)]
        partitions += [(split, benchmark, heldout) for split in ("test", "external_test")
                       if split in plan["counts"][language]]
        for split, features, info in partitions:
            mask = np.array([row["split"] == split for row in info["records"]])
            rows = [row for row, include in zip(info["records"], mask) if include]
            if len(rows) != plan["counts"][language][split]["clips"]:
                raise ValueError(f"Unexpected number of clips in {language} {split}")
            for run in seal["runs"]:
                if run["language"] == language and run["kind"] == kind:
                    result.append(score_run(run, split, features[mask], rows, info))
            if kind == "wavlm":
                majority = max(LABELS, key=plan["counts"][language]["train"]["classes"].get)
                y = np.array([LABELS.index(row["label"]) for row in rows])
                result.append({
                    "language": language, "split": split, "condition": "training_majority",
                    "seed": None, "prediction": majority,
                    **score(y, np.full(len(y), LABELS.index(majority)), rows),
                })
    return result


def export_tables(results: list[dict], plan: dict, seal: dict) -> None:
    groups = defaultdict(list)
    classes = []
    confusions = []
    for row in results:
        language, split, condition = (row[key] for key in ("language", "split", "condition"))
        groups[language, split, condition].append(row)
        context = {"language": language, "split": split, "condition": condition, "seed": row["seed"]}
        for i, label in enumerate(LABELS):
            summary = row["classification_report"][label]
            classes.append({**context, "label": label, **summary,
                            "speakers": plan["counts"][language][split]["speakers_per_class"][label]})
            for j, predicted in enumerate(LABELS):
                count = row["confusion_matrix"][i][j]
                confusions.append({**context, "reference": label, "prediction": predicted,
                                   "count": count, "reference_fraction": count / summary["support"]})
        if row["seed"] == 42 and condition == seal["selected"][language]["condition"]:
            folder = OUTPUT / "figures" / language / split
            confusion_figure(row["confusion_matrix"], folder / "confusion")
            confusion_figure(row["confusion_matrix"], folder / "confusion_normalised", normalised=True)
    matrix = []
    for (language, split, condition), group in groups.items():
        row = {"language": language, "partition": split, "condition": condition,
               "selected_on_validation": condition == seal["selected"][language]["condition"],
               "clips": plan["counts"][language][split]["clips"], "speakers": plan["counts"][language][split]["speakers"],
               "seeds": sum(result["seed"] is not None for result in group)}
        for metric in ("macro_f1", "uar", "accuracy", "nll", "balanced_nll"):
            values = [result[metric] for result in group if result[metric] is not None]
            row[f"{metric}_mean"] = mean(values) if values else None
            row[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
        matrix.append(row)
    write_csv(OUTPUT / "evaluation_matrix.csv", matrix)
    write_csv(OUTPUT / "per_class.csv", classes)
    write_csv(OUTPUT / "confusion_matrix.csv", confusions)


def main() -> None:
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    plan = read_json(OUTPUT / "plan.json")
    seal = read_json(OUTPUT / "seal.json")
    if not seal or seal["plan_id"] != fingerprint(plan) or seal["seal_id"] != fingerprint(
        {key: value for key, value in seal.items() if key != "seal_id"}
    ):
        raise ValueError("Complete and seal validation selection before evaluating.")
    expected = {(language, condition, seed)
                for language in SOURCES for condition in CONDITIONS for seed in (42, 43, 44)}
    actual = [(run["language"], run["condition"], run["seed"]) for run in seal["runs"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Incomplete sealed run matrix")
    for run in seal["runs"]:
        if sha256(OUTPUT / run["run_dir"] / "best.pt") != run["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {run['run_dir']}")
    cache_hashes = {
        language: {f"{kind}/heldout.{ext}": sha256(source / f"data/features/{kind}/heldout.{ext}")
                   for kind in ("mfcc", "wavlm") for ext in ("json", "npz")}
        for language, source in SOURCES.items()
    }
    previous = read_json(OUTPUT / "evaluation.json")
    if previous:
        if previous["seal_id"] != seal["seal_id"] or previous["heldout_cache_sha256"] != cache_hashes:
            raise ValueError("The evaluated seal or held-out cache changed.")
        return
    results = [row for language, source in SOURCES.items()
               for row in evaluate_language(language, source, plan, seal)]
    export_tables(results, plan, seal)
    write_json(OUTPUT / "evaluation.json", {
        "created_at": now(), "seal_id": seal["seal_id"], "heldout_cache_sha256": cache_hashes,
        "scope": "Replay of existing benchmark partitions with four-class argmax scoring.",
        "balanced_nll": "Mean negative log probability of the reference class, averaged equally over classes.",
        "nll": "Mean negative log probability of the reference class across clips.",
        "results": results,
    })
    print(f"Scored {len(results)} run and reference rows.", flush=True)


if __name__ == "__main__":
    main()
