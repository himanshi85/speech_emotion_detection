"""Isolated matched development and exploratory evaluation of the enlarged collections."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import fcntl
from pathlib import Path
import random
from statistics import mean, stdev
import time

import numpy as np
from scipy.special import softmax
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from abi.audio import load_audio
from abi.common import LABELS, config, fingerprint, now, read_json, sha256, write_csv, write_json
from abi.figures import confusion_figure, save
from abi.training import EmotionHead, fit_statistics, metrics, save_weights
from expanded_ser_data import PROJECT, EXPERIMENT
from expanded_ser_models import FeatureExtractor
from run_expanded_ser import ArchivedFeatures

ROOT = PROJECT / "artifacts/experiments/language-10k-v1"
SPEC_PATH = PROJECT / "configs/training_10k.json"
SPEC = read_json(SPEC_PATH)
NAMES = {"en": "English", "hi": "Hindi", "gu": "Gujarati"}
CONDITIONS = tuple(SPEC["conditions"])
MODELS = tuple(SPEC["models"])
SOURCE_FILES = (Path(__file__), PROJECT / "src/abi/features.py", PROJECT / "src/abi/training.py",
                PROJECT / "scripts/expanded_ser_models.py")


def relative(path):
    return path.relative_to(PROJECT).as_posix()


def collection():
    doc = read_json(ROOT / "verified_manifest.json")
    receipt = read_json(ROOT / "verification/final_consistency.json")
    if not doc["complete"] or not receipt["passed"]:
        raise ValueError("Complete the acquisition and consistency checks first")
    if receipt["manifest_sha256"] != sha256(ROOT / "verified_manifest.json"):
        raise ValueError("Verified collection bytes changed")
    if doc["manifest_id"] != fingerprint(doc["records"]):
        raise ValueError("Verified collection identity differs")
    return doc


def prepare():
    doc = collection()
    languages = {}
    for language in NAMES:
        rows = [r for r in doc["records"] if r["language"] == language]
        development = [r for r in rows if r["split"] in {"train", "validation"}]
        train = [r for r in development if r["split"] == "train"]
        validation = [r for r in development if r["split"] == "validation"]
        old = [r for r in development if r.get("origin") != "new"]
        overlap = {r["speaker_id"] for r in train} & {r["speaker_id"] for r in validation}
        if overlap or any(not any(r["label"] == label for r in train) for label in LABELS):
            raise ValueError(f"Invalid development partitions for {language}")
        prompts = lambda group: {r["prompt_id"] for r in group if r.get("prompt_id")}
        language_doc = {
            "language": language, "records": development, "manifest_id": fingerprint(development),
            "prior_expanded_manifest_id": fingerprint(old),
            "training_clips": len(train), "prior_expanded_training_clips": sum(r["split"] == "train" for r in old),
            "validation_clips": len(validation), "validation_speakers": len({r["speaker_id"] for r in validation}),
            "training_classes": dict(Counter(r["label"] for r in train)),
            "training_source_counts": dict(Counter(r["source_id"] for r in train)),
            "training_speakers_by_class": {label: len({r["speaker_id"] for r in train if r["label"] == label}) for label in LABELS},
            "validation_speakers_by_class": {label: len({r["speaker_id"] for r in validation if r["label"] == label}) for label in LABELS},
            "train_validation_speaker_overlap": sorted(overlap),
            "train_validation_shared_known_prompt_ids": len(prompts(train) & prompts(validation)),
            "prompt_coverage": {split: sum(bool(r.get("prompt_id")) for r in development if r["split"] == split)
                                for split in ("train", "validation")},
            "reserved_rows": sum(r["split"] not in {"train", "validation"} for r in rows),
        }
        path = ROOT / "development" / f"{language}.json"
        previous = read_json(path)
        if previous and previous != language_doc:
            raise ValueError("Development inputs are already frozen; use a new experiment")
        write_json(path, language_doc)
        languages[language] = {k: v for k, v in language_doc.items() if k != "records"}
    review = {
        "prepared_at": now(), "collection_manifest_id": doc["manifest_id"],
        "configuration_sha256": sha256(SPEC_PATH), "languages": languages,
        "checks": {"development_speakers_disjoint": True, "reserved_evaluation_excluded": True,
                   "all_training_classes_present": True, "matched_validation_records": True},
        "limitations": [
            "Rasa has two source voices per language; its source holdout shares these voices with training.",
            "Hindi and Gujarati additions are concentrated in neutral readings.",
            "Gujarati validation has 76 clips, with four clips and two speakers per minority class.",
            "Known prompt IDs are checked where available; missing historical transcripts prevent a complete prompt-disjoint claim.",
            "Historical test corpora were evaluated in prior studies. New results are exploratory, pending fresh-speaker confirmation.",
        ],
    }
    path = ROOT / "development/review.json"
    previous = read_json(path)
    if previous:
        if any(previous[k] != review[k] for k in review if k != "prepared_at"):
            raise ValueError("Source balance review differs from the frozen study")
        return previous
    write_json(path, review)
    return review


def feature_identity(kind):
    return {"kind": kind, "configuration": config()["features"],
            "wavlm": read_json(PROJECT / "data/models/wavlm_manifest.json") if kind == "wavlm" else None,
            "implementation": {relative(p): sha256(p) for p in SOURCE_FILES[1:2]},
            "pooling": "unpad_per_utterance_mean" if kind == "wavlm" else "mfcc_mean_population_std",
            "device": "cpu", "dtype": "float32"}


def feature_set(language, kind, heldout=False):
    doc = collection()
    if heldout:
        seal = read_json(ROOT / "validation/selection.json")
        if not seal or seal["collection_manifest_id"] != doc["manifest_id"]:
            raise ValueError("Seal all validation runs before held-out extraction")
        rows = [r for r in doc["records"] if r["language"] == language and r["split"] not in {"train", "validation"}]
    else:
        rows = read_json(ROOT / "development" / f"{language}.json")["records"]
    suffix = "heldout" if heldout else "development"
    folder = ROOT / "features" / language / kind
    folder.mkdir(parents=True, exist_ok=True)
    info_path, data_path = folder / f"{suffix}.json", folder / f"{suffix}.npz"
    identity = feature_identity(kind)
    old_info = read_json(info_path)
    if old_info:
        if (old_info["identity"] != identity or old_info["records_id"] != fingerprint(rows)
                or old_info["matrix_sha256"] != sha256(data_path)):
            raise ValueError("Feature cache identity differs")
        with np.load(data_path, allow_pickle=False) as archive:
            if list(archive["clip_ids"]) != [r["clip_id"] for r in rows]:
                raise ValueError("Feature row order differs")
            values = archive["features"].copy()
        return rows, values, old_info
    extractor = None
    archived = [r for r in rows if r.get("origin") == "historical"]
    values_by_id = {}
    if archived:
        values_by_id.update(zip([r["clip_id"] for r in archived], ArchivedFeatures(kind, language).read(archived)))
    prior_identity = (read_json(PROJECT / "data/models/wavlm_manifest.json") if kind == "wavlm"
                      else {"definition": "40 MFCC mean/std", "config": config()["features"]})
    prior_cache = EXPERIMENT / "features" / kind / fingerprint(prior_identity)[:16]
    cache = ROOT / "feature_clips" / kind / fingerprint(identity)[:16]
    cache.mkdir(parents=True, exist_ok=True)
    progress_path = folder / f"{suffix}_progress.json"
    expected = 80 if kind == "mfcc" else 768
    features, timed, reused, started = [], [], 0, time.perf_counter()
    for index, row in enumerate(rows, 1):
        value = values_by_id.get(row["clip_id"])
        target = cache / f"{row['raw_sha256']}.npy"
        if value is not None:
            reused += 1
        elif (prior_cache / target.name).exists():
            value = np.load(prior_cache / target.name, allow_pickle=False)
            reused += 1
        elif target.exists():
            value = np.load(target, allow_pickle=False)
            reused += 1
        else:
            source = PROJECT / row["audio_path"]
            if sha256(source) != row["raw_sha256"]:
                raise ValueError(f"Source changed: {source}")
            if extractor is None:
                extractor = FeatureExtractor(kind)
                torch.set_num_threads(2)
            audio, _ = load_audio(source)
            begin = time.perf_counter()
            value = extractor(audio)
            timed.append({"clip_id": row["clip_id"], "audio_seconds": len(audio) / 16000,
                          "feature_seconds": time.perf_counter() - begin})
            temporary = target.with_suffix(".tmp.npy")
            np.save(temporary, value, allow_pickle=False)
            temporary.replace(target)
        if value.shape != (expected,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid feature vector: {row['clip_id']}")
        features.append(value)
        if index % 100 == 0 or index == len(rows):
            progress = {"updated_at": now(), "language": language, "kind": kind, "scope": suffix,
                        "completed": index, "total": len(rows), "elapsed_seconds": time.perf_counter() - started}
            write_json(progress_path, progress)
            print(f"{language} {kind} {suffix}: {index}/{len(rows)}", flush=True)
    matrix = np.stack(features)
    temporary = data_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, features=matrix, clip_ids=np.array([r["clip_id"] for r in rows]))
    temporary.replace(data_path)
    info = {"created_at": now(), "identity": identity, "records_id": fingerprint(rows),
            "matrix_sha256": sha256(data_path), "shape": list(matrix.shape),
            "reused_vectors": reused, "new_vectors": len(timed),
            "elapsed_seconds": time.perf_counter() - started, "timings": timed}
    write_json(info_path, info)
    return rows, matrix, info


@torch.inference_mode()
def score(model, x, y, weights):
    model.eval()
    begin = time.perf_counter()
    logits = torch.cat([model(batch) for batch in x.split(32)])
    seconds = time.perf_counter() - begin
    individual = nn.functional.cross_entropy(logits, y, reduction="none")
    result = metrics(y.numpy(), logits.argmax(1).numpy(),
                     nn.functional.cross_entropy(logits, y, weight=weights).item())
    result["unweighted_loss"] = individual.mean().item()
    result["class_unweighted_loss"] = {label: individual[y == i].mean().item() if (y == i).any() else None
                                       for i, label in enumerate(LABELS)}
    return result, logits.numpy(), seconds


def history_figure(history, best_epoch, stem):
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), layout="constrained")
    for ax, metric, title in zip(axes, ("loss", "unweighted_loss", "accuracy", "macro_f1"),
                                 ("Weighted cross-entropy", "Unweighted cross-entropy", "Accuracy", "Macro F1")):
        for split, colour in (("train", "#1f629b"), ("validation", "#dc7c2b")):
            ax.plot([r["epoch"] for r in history], [r[split][metric] for r in history], color=colour, label=split)
        ax.axvline(best_epoch, color="#6c7f91", linestyle=":", linewidth=1)
        ax.set_xlabel("Epoch"); ax.set_title(title)
        if metric in {"accuracy", "macro_f1"}: ax.set_ylim(0, 1)
    axes[0].legend(frameon=False)
    save(fig, stem)


def train_one(language, kind, condition, seed, rows, matrix, feature_info):
    keep = [i for i, row in enumerate(rows) if condition == "above-10k" or row.get("origin") != "new"]
    selected, x = [rows[i] for i in keep], matrix[keep]
    y = np.array([LABELS.index(r["label"]) for r in selected], dtype=np.int64)
    mask = np.array([r["split"] == "train" for r in selected])
    assert all(r["split"] in {"train", "validation"} for r in selected)
    identity = {"experiment": SPEC["experiment"], "language": language, "kind": kind,
                "condition": condition, "seed": seed, "records_id": fingerprint(selected),
                "configuration_sha256": sha256(SPEC_PATH), "features_sha256": feature_info["matrix_sha256"],
                "feature_identity": feature_info["identity"],
                "scripts": {relative(p): sha256(p) for p in SOURCE_FILES}, "training": SPEC["training"]}
    folder = ROOT / "runs" / language / condition / kind / f"{seed}-{fingerprint(identity)[:12]}"
    folder.mkdir(parents=True, exist_ok=True)
    previous = read_json(folder / "run.json")
    if previous and previous["status"] == "completed":
        if previous["identity"] != identity or sha256(folder / "best.pt") != previous["best_checkpoint_sha256"]:
            raise ValueError("Completed run differs")
        return previous
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    mu, scale, weight = fit_statistics(x, y, mask)
    transformed = torch.from_numpy((x - mu) / scale)
    tx, vx = transformed[mask], transformed[~mask]
    ty, vy = torch.from_numpy(y[mask]), torch.from_numpy(y[~mask])
    weights = torch.from_numpy(weight)
    model = EmotionHead(x.shape[1])
    recipe = SPEC["training"]
    if any(recipe[k] != config()["training"][k] for k in ("hidden_size", "dropout")):
        raise ValueError("Shared head architecture disagrees with the frozen recipe")
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
    history, best, best_epoch, stale, first, elapsed = [], -1., 0, 0, 1, 0.
    if (folder / "last.pt").exists():
        last = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        if last["identity"] != identity: raise ValueError("Resume inputs changed")
        model.load_state_dict(last["model_state"]); optimizer.load_state_dict(last["optimizer_state"])
        torch.set_rng_state(last["torch_rng"]); generator.set_state(last["loader_rng"])
        random.setstate(last["python_rng"])
        history, best, best_epoch, stale = (last[k] for k in ("history", "best", "best_epoch", "stale"))
        first, elapsed = last["epoch"] + 1, last["elapsed_seconds"]
        if last["epoch"] == best_epoch: save_weights(folder / "best.pt", last)
    started = time.perf_counter()
    for epoch in range(first, recipe["max_epochs"] + 1):
        if stale >= recipe["patience"]: break
        model.train()
        for indexes in torch.randperm(len(tx), generator=generator).split(recipe["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(tx[indexes]), ty[indexes], weight=weights)
            if not torch.isfinite(loss): raise ValueError("Non-finite training loss")
            loss.backward(); optimizer.step()
        training, _, _ = score(model, tx, ty, weights)
        validation, _, _ = score(model, vx, vy, weights)
        history.append({"epoch": epoch, "train": training, "validation": validation})
        if validation["macro_f1"] > best:
            best, best_epoch, stale = validation["macro_f1"], epoch, 0
        else: stale += 1
        checkpoint = {"identity": identity, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                      "mean": torch.from_numpy(mu), "scale": torch.from_numpy(scale), "class_weights": weights,
                      "input_size": x.shape[1], "epoch": epoch, "best": best, "best_epoch": best_epoch, "stale": stale,
                      "torch_rng": torch.get_rng_state(), "loader_rng": generator.get_state(), "python_rng": random.getstate(),
                      "history": history, "elapsed_seconds": elapsed + time.perf_counter() - started}
        save_weights(folder / "last.pt", checkpoint)
        if epoch == best_epoch: save_weights(folder / "best.pt", checkpoint)
        write_json(folder / "progress.json", {"updated_at": now(), "epoch": epoch, "best_epoch": best_epoch,
                                              "validation_macro_f1": best})
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    training_seconds = elapsed + time.perf_counter() - started
    model.load_state_dict(saved["model_state"])
    best_metrics, logits, seconds = score(model, vx, vy, weights)
    probabilities = softmax(logits, axis=1)
    predictions = [{"clip_id": r["clip_id"], "speaker_id": r["speaker_id"], "source": r["source_id"],
                    "reference": r["label"], "prediction": LABELS[int(p.argmax())],
                    **{f"p_{label}": float(v) for label, v in zip(LABELS, p)}}
                   for r, p in zip([r for r in selected if r["split"] == "validation"], probabilities)]
    write_csv(folder / "validation_predictions.csv", predictions)
    write_csv(folder / "history.csv", [{"epoch": r["epoch"], **{f"{s}_{m}": r[s][m]
        for s in ("train", "validation") for m in ("loss", "unweighted_loss", "accuracy", "macro_f1", "uar")}} for r in history])
    history_figure(history, best_epoch, folder / "learning_curves")
    confusion_figure(best_metrics["confusion_matrix"], folder / "validation_confusion")
    confusion_figure(best_metrics["confusion_matrix"], folder / "validation_confusion_normalised", True)
    result = {"identity": identity, "status": "completed", "finished_at": now(), "history": history,
              "best_epoch": best_epoch, "selection_reason": "Earliest epoch achieving the highest validation macro F1",
              "metrics": best_metrics, "training_clips": int(mask.sum()), "validation_clips": int((~mask).sum()),
              "training_seconds": training_seconds, "head_inference_seconds": seconds,
              "best_checkpoint_sha256": sha256(folder / "best.pt"), "last_checkpoint_sha256": sha256(folder / "last.pt"),
              "run": relative(folder)}
    write_json(folder / "run.json", result)
    print(f"{language} {condition} {kind} seed {seed}: F1 {best:.4f}, epoch {best_epoch}", flush=True)
    return result


def run_language(language, kinds):
    output = []
    for kind in kinds:
        rows, values, info = feature_set(language, kind)
        for condition in CONDITIONS:
            for seed in SPEC["seeds"]:
                output.append(train_one(language, kind, condition, seed, rows, values, info))
        write_json(ROOT / "validation" / language / f"{kind}.json", {"runs": [r for r in output if r["identity"]["kind"] == kind]})
    return output


def seal():
    runs = []
    for language in NAMES:
        for kind in MODELS:
            doc = read_json(ROOT / "validation" / language / f"{kind}.json")
            if not doc or len(doc["runs"]) != 6: raise ValueError("Finish all 36 matched runs before sealing")
            runs.extend(doc["runs"])
    summaries, selected = [], {}
    for language in NAMES:
        language_scores = []
        for condition in CONDITIONS:
            for kind in MODELS:
                group = [r for r in runs if (r["identity"]["language"], r["identity"]["condition"], r["identity"]["kind"]) == (language, condition, kind)]
                row = {"language": language, "condition": condition, "model": kind, "seeds": len(group)}
                for metric in ("accuracy", "macro_f1", "uar", "loss", "unweighted_loss"):
                    row[f"{metric}_mean"] = mean(r["metrics"][metric] for r in group)
                    row[f"{metric}_sd"] = stdev(r["metrics"][metric] for r in group)
                summaries.append(row); language_scores.append(row)
        winner = max(language_scores, key=lambda r: r["macro_f1_mean"])
        chosen = next(r for r in runs if (r["identity"]["language"], r["identity"]["condition"], r["identity"]["kind"], r["identity"]["seed"]) == (language, winner["condition"], winner["model"], 42))
        selected[language] = {**winner, "run": chosen["run"], "checkpoint_sha256": chosen["best_checkpoint_sha256"]}
    for run in runs:
        if sha256(PROJECT / run["run"] / "best.pt") != run["best_checkpoint_sha256"]:
            raise ValueError("Best checkpoint differs before sealing")
    result = {"collection_manifest_id": collection()["manifest_id"], "configuration_sha256": sha256(SPEC_PATH),
              "policy": SPEC["selection"], "selected": selected, "summaries": summaries,
              "runs": [{k: v for k, v in r.items() if k != "history"} for r in runs]}
    old = read_json(ROOT / "validation/selection.json")
    if old and old != result: raise ValueError("Existing validation selection differs")
    write_json(ROOT / "validation/selection.json", result)
    write_csv(ROOT / "validation/model_comparison.csv", summaries)
    return result


def evaluate(language, kind):
    seal_doc = read_json(ROOT / "validation/selection.json")
    rows, x, _ = feature_set(language, kind, heldout=True)
    entries = [r for r in seal_doc["runs"] if r["identity"]["language"] == language and r["identity"]["kind"] == kind]
    results = []
    for entry in entries:
        folder = PROJECT / entry["run"]
        if sha256(folder / "best.pt") != entry["best_checkpoint_sha256"]:
            raise ValueError("Sealed checkpoint differs")
        checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        model = EmotionHead(checkpoint["input_size"]); model.load_state_dict(checkpoint["model_state"])
        values = torch.from_numpy((x - checkpoint["mean"].numpy()) / checkpoint["scale"].numpy())
        for source, split in sorted({(r["source_id"], r["split"]) for r in rows}):
            indexes = [i for i, row in enumerate(rows) if (row["source_id"], row["split"]) == (source, split)]
            cohort = [rows[i] for i in indexes]
            y = torch.tensor([LABELS.index(r["label"]) for r in cohort])
            scores, logits, seconds = score(model, values[indexes], y, checkpoint["class_weights"])
            probabilities = softmax(logits, axis=1)
            predictions = [{"clip_id": r["clip_id"], "speaker_id": r["speaker_id"], "reference": r["label"],
                            "prediction": LABELS[int(p.argmax())], **{f"p_{label}": float(v) for label, v in zip(LABELS, p)}}
                           for r, p in zip(cohort, probabilities)]
            identity = entry["identity"]
            dest = ROOT / "evaluation" / language / source / identity["condition"] / kind / str(identity["seed"])
            write_csv(dest / "predictions.csv", predictions)
            confusion_figure(scores["confusion_matrix"], dest / "confusion")
            confusion_figure(scores["confusion_matrix"], dest / "confusion_normalised", True)
            result = {"language": language, "source": source, "split": split, "condition": identity["condition"],
                      "model": kind, "seed": identity["seed"], "clips": len(cohort),
                      "speakers": len({r["speaker_id"] for r in cohort}), "metrics": scores,
                      "head_inference_seconds": seconds, "run": entry["run"],
                      "checkpoint_sha256": entry["best_checkpoint_sha256"], "predictions": relative(dest / "predictions.csv")}
            write_json(dest / "metrics.json", result); results.append(result)
    write_json(ROOT / "evaluation" / language / f"{kind}.json", {"results": results})
    print(f"{language} {kind}: {len(results)} exploratory evaluations complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "features", "train", "seal", "evaluate"))
    parser.add_argument("--language", choices=NAMES)
    parser.add_argument("--model", action="append", choices=MODELS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    # Each language/model has one writer; different languages can extract independently.
    lock_path = ROOT / f".{args.command}-{args.language or 'all'}.lock"
    with lock_path.open("w") as lock, threadpool_limits(limits=2):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "prepare": prepare()
        elif args.command == "seal": seal()
        else:
            if not args.language: parser.error("--language is required")
            if args.command == "train": run_language(args.language, args.model or MODELS)
            else:
                for kind in args.model or MODELS:
                    if args.command == "features": feature_set(args.language, kind)
                    else: evaluate(args.language, kind)


if __name__ == "__main__":
    main()
