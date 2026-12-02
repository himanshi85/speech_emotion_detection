"""Run the gated expanded SER study or technical smoke tests."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from contextlib import contextmanager
import fcntl
from itertools import product
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from abi.audio import load_audio
from abi.common import LABELS, config, fingerprint, now, read_json, sha256, write_csv, write_json
from abi.evaluation import actor_bootstrap
from abi.figures import confusion_figure, save
from abi.features import load_cache
from abi.training import fit_statistics, metrics, save_weights
from expanded_ser_data import EXPERIMENT, HISTORY, PROJECT, historic_rows, load_manifest
from expanded_ser_models import FeatureExtractor, KINDS, SEQUENTIAL, build_model


SEEDS = (42, 43, 44)
AVAILABLE = PROJECT / "artifacts/experiments/available-ser-v1"
SCRIPT_HASHES = {name: sha256(Path(__file__).with_name(name)) for name in
                 ("expanded_ser_data.py", "expanded_ser_models.py", "run_expanded_ser.py")}
POLICY = {"selection": "validation macro F1 across seeds; ties use fixed model order",
          "min_validation_coverage": 0.90, "reporting_classes": LABELS}
PRIOR_CACHE_WRITER = "5603af3eed676a375cbe7aa16bd877802064488319f988b0242e8c8b6988f88d"


def read_or_make_features(rows, extractor, *, smoke=False):
    if isinstance(extractor, ArchivedFeatures):
        return extractor.read(rows), [None] * len(rows)
    folder = EXPERIMENT / ("smoke/features" if smoke else "features") / extractor.kind / fingerprint(extractor.identity)[:16]
    folder.mkdir(parents=True, exist_ok=True)
    values, seconds = [], []
    for row in rows:
        source = PROJECT / row["audio_path"]
        if sha256(source) != row["raw_sha256"]:
            raise ValueError(f"Source bytes changed for {row['clip_id']}")
        cache = folder / f"{row['raw_sha256']}.npy"
        started = time.perf_counter()
        if cache.exists() and not smoke:
            features = np.load(cache, allow_pickle=False)
            seconds.append(None)
        else:
            features = extractor(load_audio(source)[0])
            seconds.append(time.perf_counter() - started)
            with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    np.save(stream, features, allow_pickle=False)
                    stream.flush()
                    temporary.replace(cache)
                finally:
                    temporary.unlink(missing_ok=True)
        width = 2 if extractor.kind in SEQUENTIAL else 1
        if not features.size or features.ndim != width or not np.isfinite(features).all():
            raise ValueError(f"Invalid features for {row['clip_id']}")
        values.append(features)
    return values, seconds


@contextmanager
def archived_root(path):
    previous = os.environ.get("ABI_ROOT")
    os.environ["ABI_ROOT"] = str(path)
    try:
        yield
    finally:
        if previous is None:
            del os.environ["ABI_ROOT"]
        else:
            os.environ["ABI_ROOT"] = previous


class ArchivedFeatures:
    def __init__(self, kind, language):
        self.kind, self.root = kind, HISTORY[language]
        directory = self.root / "data/features" / kind
        meta = read_json(directory / "development.json")
        self.identity = {"mode": "verified historical feature cache", "definition": meta["definition"],
                         "definition_id": meta["definition_id"],
                         "development_sha256": sha256(directory / "development.npz"),
                         "heldout_sha256": sha256(directory / "heldout.npz")}

    def read(self, rows):
        heldout = all(row["split"] in {"test", "external_test"} for row in rows)
        with archived_root(self.root):
            matrix, info = load_cache(self.kind, heldout=heldout)
        if info["definition_id"] != self.identity["definition_id"]:
            raise ValueError("Historical held-out feature definition differs from development")
        indexes = {row["clip_id"]: i for i, row in enumerate(info["records"])}
        return [matrix[indexes[row["clip_id"]]] for row in rows]


def y_for(rows):
    return np.array([LABELS.index(r["label"]) for r in rows], dtype=np.int64)


def forward(model, values, indexes):
    samples = [values[int(i)] for i in indexes]
    if samples[0].ndim == 2:
        return model(pad_sequence(samples, batch_first=True), torch.tensor([len(x) for x in samples]))
    return model(torch.stack(samples))


@torch.inference_mode()
def predict(model, values, batch_size):
    model.eval()
    started = time.perf_counter()
    logits = torch.cat([forward(model, values, range(i, min(i + batch_size, len(values))))
                        for i in range(0, len(values), batch_size)])
    return logits, time.perf_counter() - started


def transform(values, mean, scale):
    return [torch.from_numpy((x - mean) / scale) for x in values]


def train(kind, seed, rows, features, folder, identity, *, epochs=50, until=None, initial=None):
    spec = config()["training"]
    random.seed(seed)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    folder.mkdir(parents=True, exist_ok=True)
    best_path, last_path = folder / "best.pt", folder / "last.pt"
    previous = read_json(folder / "run.json")
    if previous:
        if previous["identity"] != identity:
            raise ValueError("Run inputs changed. Use a new run identity.")
        if previous["status"] == "completed":
            if sha256(best_path) != previous["best_checkpoint_sha256"]:
                raise ValueError("Best checkpoint changed")
            return previous
    training = [i for i, row in enumerate(rows) if row["split"] == "train"]
    validation = [i for i, row in enumerate(rows) if row["split"] == "validation"]
    if len(training) + len(validation) != len(rows) or not validation:
        raise ValueError("Expected development partitions only")
    y = y_for(rows)
    if kind in SEQUENTIAL:
        frames = np.concatenate([features[i] for i in training], axis=0)
        mean, scale = frames.mean(axis=0), frames.std(axis=0)
        scale[scale < 1e-6] = 1
        counts = np.bincount(y[training], minlength=len(LABELS))
        if not counts.all():
            raise ValueError("A training class is absent")
        weights = (len(training) / (len(LABELS) * counts)).astype(np.float32)
    else:
        mask = np.array([r["split"] == "train" for r in rows])
        mean, scale, weights = fit_statistics(np.stack(features), y, mask)
    values = transform(features, mean, scale)
    inputs = ([values[i] for i in training], [values[i] for i in validation])
    targets = (torch.from_numpy(y[training]), torch.from_numpy(y[validation]))
    weight = torch.from_numpy(weights)
    model = build_model(kind, features[0].shape[-1])
    if initial:
        source = torch.load(initial, map_location="cpu", weights_only=True)
        state = source["model_state"].copy()
        # Convert the first affine layer so source weights receive the same raw feature coordinates.
        state["0.bias"] = state["0.bias"] + state["0.weight"] @ (
            (torch.from_numpy(mean) - source["mean"]) / source["scale"])
        state["0.weight"] = state["0.weight"] * (torch.from_numpy(scale) / source["scale"])
        model.load_state_dict(state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    history, best, best_epoch, stale, first_epoch, elapsed = [], -1.0, 0, 0, 1, 0.0
    if last_path.exists():
        last = torch.load(last_path, map_location="cpu", weights_only=True)
        if last["identity"] != identity:
            raise ValueError("Resume inputs changed")
        model.load_state_dict(last["model_state"])
        optimizer.load_state_dict(last["optimizer_state"])
        torch.set_rng_state(last["torch_rng"])
        rng.set_state(last["loader_rng"])
        random.setstate(last["python_rng"])
        history, best, best_epoch, stale = (last[key] for key in ("history", "best", "best_epoch", "stale"))
        first_epoch, elapsed = last["epoch"] + 1, last["elapsed_seconds"]
        if last["epoch"] == best_epoch:
            save_weights(best_path, last)
    started = time.perf_counter()
    batch_size = spec["batch_size"]
    for epoch in range(first_epoch, (until or epochs) + 1):
        if stale >= spec["patience"]:
            break
        model.train()
        for indexes in torch.randperm(len(training), generator=rng).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(forward(model, inputs[0], indexes), targets[0][indexes])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        epoch_metrics = {}
        for split, values_split, targets_split in zip(("train", "validation"), inputs, targets):
            logits, _ = predict(model, values_split, batch_size)
            epoch_metrics[split] = metrics(targets_split.numpy(), logits.argmax(1).numpy(),
                                           loss_fn(logits, targets_split).item())
        history.append({"epoch": epoch, **epoch_metrics})
        score = epoch_metrics["validation"]["macro_f1"]
        improved = score > best
        if improved:
            best, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        checkpoint = {"identity": identity, "epoch": epoch, "best": best, "best_epoch": best_epoch,
                      "stale": stale, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                      "torch_rng": torch.get_rng_state(), "loader_rng": rng.get_state(),
                      "python_rng": random.getstate(), "history": history, "mean": torch.from_numpy(mean),
                      "scale": torch.from_numpy(scale), "input_size": features[0].shape[-1],
                      "class_weights": weight, "elapsed_seconds": elapsed + time.perf_counter() - started}
        save_weights(last_path, checkpoint)
        if improved:
            save_weights(best_path, checkpoint)
    result = {"identity": identity, "kind": kind, "seed": seed, "best_epoch": best_epoch,
              "validation_macro_f1": best, "history": history, "elapsed_seconds": elapsed + time.perf_counter() - started,
              "status": "completed" if until is None or until == epochs else "paused",
              "best_checkpoint_sha256": sha256(best_path)}
    write_json(folder / "run.json", result)
    write_csv(folder / "history.csv", [{"epoch": row["epoch"], **{
        f"{s}_{m}": row[s][m] for s in ("train", "validation") for m in ("loss", "accuracy", "macro_f1", "uar")
    }} for row in history])
    return result


def saved_logits(kind, folder, values):
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = build_model(kind, saved["input_size"])
    model.load_state_dict(saved["model_state"])
    logits, duration = predict(model, transform(values, saved["mean"].numpy(), saved["scale"].numpy()), 32)
    return logits.numpy(), duration


def calibration(y, logits):
    def error(temp):
        scaled = logits / temp
        return float((logsumexp(scaled, axis=1) - scaled[np.arange(len(y)), y]).mean())
    fit = minimize_scalar(error, bounds=(0.05, 10), method="bounded")
    if not fit.success:
        raise ValueError("Temperature calibration failed")
    probabilities = softmax(logits / fit.x, axis=1)
    confidence = probabilities.max(axis=1)
    winning = probabilities.argmax(axis=1)
    candidates = [t for t in np.unique(np.r_[0., confidence]) if (confidence >= t).mean() >= POLICY["min_validation_coverage"]]
    threshold = max(candidates, key=lambda t: (metrics(y, np.where(confidence >= t, winning, 4))["macro_f1"], -t))
    return {"temperature": float(fit.x), "threshold": float(threshold), "validation_nll": float(fit.fun)}


def replay_archive():
    output = EXPERIMENT / "archive_replay.json"
    archived = PROJECT / "artifacts/experiments/weighting-matrix-v1"
    checks = []
    recorded = [row for row in read_json(archived / "evaluation.json")["results"] if "run_dir" in row]
    for row in recorded:
        run = archived / row["run_dir"]
        path = (run / "validation_predictions.json" if row["split"] == "validation" else
                run / "benchmark" / row["split"] / "predictions.json")
        saved = read_json(path)
        score = metrics([LABELS.index(v.get("true_label", v.get("reference"))) for v in saved],
                        [LABELS.index(v.get("predicted_label", v.get("prediction"))) for v in saved])
        for key in ("macro_f1", "uar", "accuracy", "confusion_matrix"):
            if score[key] != row[key]:
                raise ValueError(f"Archived result differs: {row['run_id']} {key}")
        checks.append({"run_id": row["run_id"], "language": row["language"], "split": row["split"],
                       "clips": len(saved), "prediction_sha256": sha256(path), "macro_f1": score["macro_f1"]})
    write_json(output, {"verified_at": now(), "scope": "metrics recalculated from saved predictions", "checks": checks})
    return len(checks)


def plot_history(history, best_epoch, stem):
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    for ax, (metric, label) in zip(axes, (("loss", "Loss"), ("accuracy", "Accuracy"), ("macro_f1", "Macro F1"))):
        for split in ("train", "validation"):
            ax.plot([row["epoch"] for row in history], [row[split][metric] for row in history], label=split.capitalize())
        ax.axvline(best_epoch, color="gray", linestyle="--", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    save(fig, stem)


def model_runs(language, manifest_id, rows, extractor, condition="primary", initial_paths=None, study=EXPERIMENT):
    kind = extractor.kind
    values, _ = read_or_make_features(rows, extractor)
    validation = [i for i, row in enumerate(rows) if row["split"] == "validation"]
    entries = []
    for seed in SEEDS:
        initial = initial_paths[seed] if initial_paths else None
        identity = {"experiment": study.name, "kind": kind, "language": language, "seed": seed,
                    "condition": condition, "manifest_id": manifest_id, "development_inputs": fingerprint(rows),
                    "feature_identity": extractor.identity, "training_spec": config()["training"],
                    "initial_checkpoint_sha256": sha256(initial) if initial else None, "scripts": SCRIPT_HASHES}
        folder = study / "runs" / language / condition / kind / f"{seed}-{fingerprint(identity)[:12]}"
        result = train(kind, seed, rows, values, folder, identity, epochs=config()["training"]["max_epochs"], initial=initial)
        logits, _ = saved_logits(kind, folder, [values[i] for i in validation])
        settings = calibration(y_for([rows[i] for i in validation]), logits)
        plot_history(result["history"], result["best_epoch"], folder / "learning_curves")
        entries.append({"kind": kind, "seed": seed, "validation_macro_f1": result["validation_macro_f1"],
                        "run": folder.relative_to(study).as_posix(), "condition": condition,
                        "checkpoint_sha256": result["best_checkpoint_sha256"],
                        "best_epoch": result["best_epoch"], "training_seconds": result["elapsed_seconds"],
                        "feature_identity": extractor.identity, **settings})
    return entries


def train_language(manifest, kinds):
    language = manifest["language"]
    rows = [row for row in manifest["records"] if row["split"] in {"train", "validation"}]
    records = EXPERIMENT / "validation" / language
    for kind in kinds:
        extractor = FeatureExtractor(kind)
        entries = model_runs(language, manifest["manifest_id"], rows, extractor)
        write_json(records / f"{kind}.json", {"manifest_id": manifest["manifest_id"], "runs": entries})
        print(f"{language}: {kind} completed three seeds", flush=True)
    files = [read_json(records / f"{kind}.json") for kind in KINDS]
    if not all(file and file["manifest_id"] == manifest["manifest_id"] for file in files):
        print("Primary runs remain open")
        return
    entries = [entry for file in files for entry in file["runs"]]
    for entry in entries:
        checkpoint = EXPERIMENT / entry["run"] / "best.pt"
        run = read_json(checkpoint.parent / "run.json")
        if sha256(checkpoint) != entry["checkpoint_sha256"] or run["identity"]["scripts"] != SCRIPT_HASHES:
            raise ValueError(f"Run is missing or belongs to a different implementation: {entry['run']}")
    scores = {kind: float(np.mean([r["validation_macro_f1"] for r in entries if r["kind"] == kind])) for kind in KINDS}
    sealed = {"manifest_id": manifest["manifest_id"], "policy": {**POLICY, "reporting_classes": list(LABELS)},
              "selected_kind": max(scores, key=scores.get), "model_scores": scores, "runs": entries}
    seal_path = records / "seal.json"
    if seal_path.exists() and read_json(seal_path) != sealed:
        raise ValueError("Validation selection is already sealed")
    write_json(seal_path, sealed)


def sealed_runs(manifest):
    seal = read_json(EXPERIMENT / "validation" / manifest["language"] / "seal.json")
    if not seal or seal["manifest_id"] != manifest["manifest_id"] or len(seal["runs"]) != len(KINDS) * len(SEEDS):
        raise ValueError("Complete and seal every primary model and seed before scoring fresh test audio")
    return seal


def score_predictions(predictions, *, selective=False):
    predictions_key = "calibrated" if selective else "prediction"
    labels = (*LABELS, "unknown")
    y = [LABELS.index(row["reference"]) for row in predictions]
    p = [labels.index(row[predictions_key]) for row in predictions]
    result = metrics(y, p)
    matrix = np.zeros((4, 5), dtype=int)
    np.add.at(matrix, (y, p), 1)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)[:4]
    diagonal = np.diag(matrix)
    f1 = np.divide(2 * diagonal, predicted + support, out=np.zeros(4), where=(predicted + support) > 0)
    recall = np.divide(diagonal, support, out=np.zeros(4), where=support > 0)
    if (matrix.sum() != len(predictions) or not np.isclose(diagonal.sum() / len(predictions), result["accuracy"])
            or not np.isclose(f1.mean(), result["macro_f1"]) or not np.isclose(recall.mean(), result["uar"])):
        raise ValueError("Independent metric reconciliation failed")
    result["confusion_matrix"] = matrix[:, :5 if selective else 4].tolist()
    result["coverage"] = float(1 - matrix[:, -1].sum() / len(predictions))
    if not selective:
        result["speaker_bootstrap"] = actor_bootstrap(y, p, [row["speaker_id"] for row in predictions])
    return result


def evaluate_runs(manifest, entries, output, *, include_majority=False, study=EXPERIMENT):
    rows = [r for r in manifest["records"] if r["split"] == "test"]
    if not rows:
        raise ValueError("Fresh test manifest is empty")
    results = []
    for kind in dict.fromkeys(entry["kind"] for entry in entries):
        extractor = study_extractor(kind, manifest["language"], study)
        selected = [e for e in entries if e["kind"] == kind]
        for entry in selected:
            if entry["feature_identity"] != extractor.identity:
                raise ValueError("Feature encoder changed after validation selection")
            if sha256(study / entry["run"] / "best.pt") != entry["checkpoint_sha256"]:
                raise ValueError("A sealed checkpoint changed")
        values, timings = read_or_make_features(rows, extractor)
        for entry in selected:
            logits, head_seconds = saved_logits(kind, study / entry["run"], values)
            decoded = softmax(logits / entry["temperature"], axis=1)
            predictions = []
            for row, probabilities in zip(rows, decoded):
                label = LABELS[int(probabilities.argmax())]
                predictions.append({"clip_id": row["clip_id"], "speaker_id": row["speaker_id"],
                                    "reference": row["label"], "prediction": label,
                                    "calibrated": label if probabilities.max() >= entry["threshold"] else "unknown",
                                    **{f"p_{name}": float(p) for name, p in zip(LABELS, probabilities)}})
            destination = output / entry["condition"] / kind / str(entry["seed"])
            write_csv(destination / "predictions.csv", predictions)
            with (destination / "predictions.csv").open(newline="") as stream:
                saved = list(csv.DictReader(stream))
            result = {**entry, "examples": len(saved), **score_predictions(saved),
                      "selective": score_predictions(saved, selective=True),
                      "head_seconds": head_seconds,
                      "new_decode_feature_seconds": sum(t for t in timings if t is not None),
                      "clips_with_new_feature_timing": sum(t is not None for t in timings)}
            write_json(destination / "metrics.json", result)
            confusion_figure(result["confusion_matrix"], destination / "confusion")
            confusion_figure(result["confusion_matrix"], destination / "confusion_normalised", True)
            results.append(result)
    if include_majority:
        counts = Counter(row["label"] for row in manifest["records"] if row["split"] == "train")
        majority = max(LABELS, key=counts.get)
        predictions = [{"clip_id": row["clip_id"], "speaker_id": row["speaker_id"],
                        "reference": row["label"], "prediction": majority} for row in rows]
        write_csv(output / "majority/predictions.csv", predictions)
        results.append({"kind": "majority", "condition": "primary", "seed": None, **score_predictions(predictions)})
    write_json(output / "evaluation.json", {"test_manifest": manifest["manifest_id"], "results": results})
    write_csv(output / "evaluation.csv", [{key: r[key] for key in ("kind", "condition", "seed", "macro_f1", "uar",
                                                                   "accuracy", "coverage")} for r in results])
    write_csv(output / "per_class.csv", [{"kind": r["kind"], "condition": r["condition"], "seed": r["seed"],
              "class": label, **r["classification_report"][label]} for r in results for label in LABELS])
    grouped = []
    for kind, condition in dict.fromkeys((r["kind"], r["condition"]) for r in results):
        group = [r for r in results if (r["kind"], r["condition"]) == (kind, condition)]
        grouped.append({"model": kind, "condition": condition, "seeds": len(group), **{
            f"{metric}_{stat}": float(np.mean([r[metric] for r in group]) if stat == "mean" else
                                      np.std([r[metric] for r in group], ddof=1)) if stat == "mean" or len(group) > 1 else None
            for metric in ("accuracy", "macro_f1", "uar") for stat in ("mean", "sd")
        }})
    write_csv(output / "model_comparison.csv", grouped)
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4))
    offsets = np.arange(len(grouped))
    for i, metric in enumerate(("accuracy", "macro_f1", "uar")):
        ax.bar(offsets + (i - 1) * .25, [r[f"{metric}_mean"] for r in grouped], .25, label=metric)
    ax.set_xticks(offsets, [f"{r['model']}\n{r['condition']}" for r in grouped], rotation=20, ha="right")
    ax.set(ylim=(0, 1), ylabel="Mean score")
    ax.legend()
    save(fig, output / "model_comparison")


def run_comparisons():
    manifests = {language: load_manifest(language) for language in HISTORY}
    seals = {language: sealed_runs(corpus) for language, corpus in manifests.items()}
    development = {language: [r for r in corpus["records"] if r["split"] != "test"]
                   for language, corpus in manifests.items()}
    primary = {language: [r for r in seal["runs"] if r["kind"] == "wavlm"] for language, seal in seals.items()}
    english = {r["seed"]: EXPERIMENT / r["run"] / "best.pt" for r in primary["en"]}
    extractor = FeatureExtractor("wavlm")
    comparisons = {}
    for language, rows in development.items():
        identity = manifests[language]["manifest_id"]
        original = [r for r in rows if r["origin"] == "historical" or r["split"] == "validation"]
        comparisons[language] = [*model_runs(language, identity, original, extractor, "original-data"),
                                 *[{**r, "condition": "expanded-data"} for r in primary[language]]]
        if language != "en":
            comparisons[language].extend({**r, "condition": "english-zero-shot"} for r in primary["en"])
            comparisons[language].extend(model_runs(language, identity, rows, extractor, "english-adapted", english))
    pool = [r for rows in development.values() for r in rows]
    unique_id = fingerprint({lang: m["manifest_id"] for lang, m in manifests.items()})
    pooled = model_runs("all", unique_id, pool, extractor, "pooled")
    seal = EXPERIMENT / "validation/comparison_seal.json"
    fixed = {"manifest_id": unique_id, "comparisons": comparisons, "pooled": pooled}
    if seal.exists() and read_json(seal) != fixed:
        raise ValueError("Comparison selection is already sealed")
    write_json(seal, fixed)
    for language, entries in comparisons.items():
        evaluate_runs(manifests[language], entries + pooled, EXPERIMENT / "comparisons" / language)


def study_extractor(kind, language, study):
    if study == AVAILABLE and kind in {"mfcc", "wavlm"}:
        return ArchivedFeatures(kind, language)
    return FeatureExtractor(kind)


def compatible_archive(record, manifest_id):
    if not record or record["manifest_id"] != manifest_id:
        return False
    compatible = (SCRIPT_HASHES, {**SCRIPT_HASHES, "run_expanded_ser.py": PRIOR_CACHE_WRITER})
    return record["scripts"] in compatible


def run_available(languages, kinds):
    scope = ("Exploratory comparison on the archived speaker splits. The test splits were scored in prior "
             "studies. Fresh-speaker and expanded-data results are pending.")
    historical = historic_rows()
    by_language = {language: [row for row in historical if row["language"] == language] for language in languages}
    problems = {}
    # Process one representation at a time; model-download and feature work is shared across seeds.
    for kind in kinds:
        for language, rows in by_language.items():
            destination = AVAILABLE / "validation" / language / f"{kind}.json"
            old = read_json(destination)
            manifest_id = fingerprint(rows)
            if compatible_archive(old, manifest_id):
                print(f"{language} {kind}: three saved runs", flush=True)
                continue
            development = [row for row in rows if row["split"] in {"train", "validation"}]
            try:
                extractor = study_extractor(kind, language, AVAILABLE)
                entries = model_runs(language, manifest_id, development, extractor, "existing-data", study=AVAILABLE)
                write_json(destination, {"scope": scope, "manifest_id": manifest_id, "runs": entries, "scripts": SCRIPT_HASHES})
                print(f"{language} {kind}: completed three exploratory runs", flush=True)
            except Exception as error:
                problems[f"{language}:{kind}"] = str(error)
                print(f"{language} {kind}: {error}", flush=True)
    for language, rows in by_language.items():
        manifest_id = fingerprint(rows)
        files = [read_json(AVAILABLE / "validation" / language / f"{kind}.json") for kind in KINDS]
        entries = [run for file in files if compatible_archive(file, manifest_id)
                   for run in file["runs"]]
        if not entries:
            continue
        # Seal all available checkpoints before reading the benchmark features.
        write_json(AVAILABLE / "validation" / language / "archive_seal.json",
                   {"scope": scope, "manifest_id": manifest_id, "runs": entries})
        for partition in ("test", "external_test"):
            if not any(row["split"] == partition for row in rows):
                continue
            chosen = [{**row, "split": "test"} if row["split"] == partition else row for row in rows
                      if row["split"] in {"train", "validation", partition}]
            manifest = {"language": language, "manifest_id": fingerprint(chosen), "records": chosen}
            evaluate_runs(manifest, entries, AVAILABLE / "evaluation" / language / partition,
                          include_majority=True, study=AVAILABLE)
        print(f"{language}: scored {len(entries)} exploratory runs", flush=True)
    write_json(AVAILABLE / "status.json", {"checked_at": now(), "scope": scope, "open_models": problems})


def check_model(kind):
    historical = historic_rows()
    rows = [next(row for row in historical if row["language"] == "en" and row["split"] == split and row["label"] == label)
            for split, label in product(("train", "validation"), LABELS)]
    for split, label in product(("train", "validation"), LABELS):
        first = next(row["speaker_id"] for row in rows if row["split"] == split and row["label"] == label)
        rows.append(next(row for row in historical if row["language"] == "en" and row["split"] == split
                         and row["label"] == label and row["speaker_id"] != first))
    extractor = FeatureExtractor(kind)
    values, extraction = read_or_make_features(rows, extractor, smoke=True)
    identity = {"scope": "technical smoke on historical development audio", "kind": kind, "seed": 42,
                "inputs": fingerprint(rows), "feature": fingerprint(extractor.identity), "scripts": SCRIPT_HASHES}
    folder = EXPERIMENT / "smoke" / kind / fingerprint(identity)[:12]
    first = train(kind, 42, rows, values, folder, identity, epochs=2, until=1)
    if first["status"] not in {"paused", "completed"} or not (folder / "last.pt").exists():
        raise ValueError("Smoke checkpoint not resumable")
    second = train(kind, 42, rows, values, folder, identity, epochs=2)
    validation = [i for i, row in enumerate(rows) if row["split"] == "validation"]
    logits, seconds = saved_logits(kind, folder, [values[i] for i in validation])
    if len(second["history"]) != 2 or not np.isfinite(logits).all() or logits.shape != (len(validation), 4):
        raise ValueError("Smoke predictions do not match the expected shape")
    return {"status": "passed", "clips": len(rows), "epochs": len(second["history"]),
            "feature_shape_example": list(values[0].shape), "checkpoint_resume": True,
            "extraction_seconds": sum(extraction), "head_scoring_seconds": seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "smoke", "train", "evaluate", "compare", "local"))
    parser.add_argument("--language", choices=HISTORY)
    parser.add_argument("--model", choices=KINDS, action="append")
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if args.stage == "replay":
        print(f"Verified {replay_archive()} archived model and split results")
        return
    kinds = args.model or KINDS
    if args.stage == "local":
        run_available([args.language] if args.language else HISTORY, kinds)
        return
    if args.stage == "smoke":
        output = EXPERIMENT / "smoke/verification.json"
        summary = read_json(output, {})
        for kind in kinds:
            try:
                summary[kind] = check_model(kind)
            except Exception as exc:
                summary[kind] = {"status": "pending_or_failed", "reason": str(exc)}
            print(kind, summary[kind], flush=True)
            write_json(output, summary)
        return
    if args.stage == "compare":
        run_comparisons()
        return
    if not args.language:
        parser.error("--language is required for training and evaluation")
    manifest = load_manifest(args.language)
    if args.stage == "train":
        train_language(manifest, kinds)
    else:
        if not (EXPERIMENT / "validation/comparison_seal.json").exists():
            raise ValueError("Freeze the planned WavLM comparisons before opening fresh test audio. Run compare.")
        seal = sealed_runs(manifest)
        evaluate_runs(manifest, seal["runs"], EXPERIMENT / "evaluation" / args.language, include_majority=True)


if __name__ == "__main__":
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    with (EXPERIMENT / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
