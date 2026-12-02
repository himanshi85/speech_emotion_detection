"""Independent, resumable development experiments; never mutates the Phase I archive."""
from __future__ import annotations

from collections import Counter
import csv
import gc
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from abi.common import LABELS, fingerprint, now, read_json, sha256, write_csv, write_json
from abi.training import EmotionHead, fit_statistics, metrics, save_weights

PROJECT = Path(__file__).resolve().parents[1]
OLD = PROJECT / "artifacts/experiments/full-ser-32k-v1"
ROOT = PROJECT / "artifacts/experiments/generalisation-improvement-v3"
CONFIG = PROJECT / "configs/generalisation_improvement.json"


def relative(path):
    return Path(path).resolve().relative_to(PROJECT).as_posix()


def study_config():
    return read_json(CONFIG)


def event(message, **fields):
    ROOT.mkdir(parents=True, exist_ok=True)
    row = {"at": now(), "message": message, **fields}
    with (ROOT / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    print(f"[{row['at'][11:19]}] {message}", flush=True)


def update_status(**fields):
    state = read_json(ROOT / "status.json", {})
    state.update(fields, updated_at=now(), pid=os.getpid(), study_id=study_config()["study_id"])
    write_json(ROOT / "status.json", state)
    return state


def checkpoint(identifier, finding, evidence, next_action):
    import fcntl
    path = PROJECT / "artifacts/checkpoints.json"
    with (path.parent / ".generalisation-checkpoints.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        doc = read_json(path)
        extension = doc["research_extensions"].setdefault(study_config()["study_id"], {
            "title": "Approved branch-informed generalisation improvement study",
            "status": "in_progress", "sub_checkpoints": []})
        extension["status"] = "in_progress"
        record = {"id": identifier, "status": "completed", "updated_at": now(),
                  "finding": finding, "evidence": evidence, "next_action": next_action}
        extension["sub_checkpoints"] = [r for r in extension["sub_checkpoints"] if r["id"] != identifier] + [record]
        extension["updated_at"] = doc["updated_at"] = now()
        write_json(path, doc)
        mapping_path = PROJECT / "artifacts/thesis/chapter_evidence.json"
        mapping = read_json(mapping_path)
        studies = mapping.setdefault("supplementary_studies", {})
        study = studies.setdefault(study_config()["study_id"], {"status": "in_progress", "evidence": []})
        study["evidence"] = list(dict.fromkeys(study["evidence"] + evidence))
        study["note"] = "New development evidence; prior report results and deployed model remain preserved."
        mapping["updated_at"] = now()
        write_json(mapping_path, mapping)
        progress = PROJECT / "docs/Project_Progress.md"
        marker = f"### {study_config()['study_id']} / {identifier} completed"
        text = progress.read_text()
        if marker not in text:
            links = " · ".join(f"[Evidence {i+1}](../{p})" for i, p in enumerate(evidence))
            progress.write_text(text + f"\n{marker}\n\n{finding}\n\n{links}\n\nNext action: {next_action}\n")


def rows_for(language):
    manifest = read_json(ROOT / "manifest.json")
    return [r for r in manifest["development_records"] if r["language"] == language]


def prepare():
    spec = study_config()
    if spec.get("execution_status") != "ready":
        raise ValueError("Unlaunched draft: reconcile the v3 protocol and pass runner/dashboard checks before training")
    source = read_json(OLD / "manifest.json")
    original = read_json(PROJECT / "artifacts/experiments/language-10k-v1/verified_manifest.json")
    if fingerprint(source["records"]) != source["collection_manifest_id"] or source["records"] != original["records"]:
        raise ValueError("Frozen collection identity differs")
    rows = [r for r in source["records"] if r["split"] in {"train", "validation"}]
    source_files = [Path(__file__), PROJECT / "scripts/run_generalisation_study.py",
                    PROJECT / "scripts/generalisation_layers.py", CONFIG,
                    PROJECT / "scripts/expanded_ser_models.py", PROJECT / "scripts/local_resource_guard.py",
                    PROJECT / "src/abi/training.py", PROJECT / "src/abi/common.py",
                    PROJECT / "src/abi/audio.py", PROJECT / "src/abi/figures.py",
                    PROJECT / "configs/research.json", PROJECT / "configs/local_training_resources.json"]
    head_config = read_json(PROJECT / "configs/research.json")["training"]
    if any(head_config[k] != spec["training"][k] for k in ("hidden_size", "dropout")):
        raise ValueError("The shared classification head differs from the registered architecture")
    frozen = {relative(p): sha256(p) for p in source_files}
    doc = {"study_id": spec["study_id"], "configuration": spec,
           "configuration_sha256": sha256(CONFIG), "implementation": frozen,
           "collection_manifest_id": source["collection_manifest_id"],
           "original_manifest_sha256": sha256(PROJECT / "artifacts/experiments/language-10k-v1/verified_manifest.json"),
           "prior_selection_sha256": sha256(OLD / "selection.json"),
           "deployed_selection_sha256": sha256(PROJECT / "artifacts/selection.json"),
           "development_records": rows, "development_id": fingerprint(rows),
           "no_reserved_evaluation_records_in_training": True}
    protected = [PROJECT / "artifacts/selection.json", OLD / "selection.json",
                 PROJECT / "artifacts/thesis/MTech_Thesis_Report.docx",
                 PROJECT / "artifacts/thesis/MTech_Thesis_Report.pdf"]
    doc["protected_artifacts"] = {relative(p): sha256(p) for p in protected if p.exists()}
    old = read_json(ROOT / "manifest.json")
    if old and old != doc:
        raise ValueError("Study inputs/code changed; preserve this study and use a new identity")
    for language in spec["languages"]:
        group = [r for r in rows if r["language"] == language]
        train_ids = {r["speaker_id"] for r in group if r["split"] == "train"}
        val_ids = {r["speaker_id"] for r in group if r["split"] == "validation"}
        if train_ids & val_ids:
            raise ValueError("Development speaker groups overlap")
    write_json(ROOT / "manifest.json", doc)
    for name, digest in frozen.items():
        destination = ROOT / "source_snapshots" / digest / Path(name).name
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((PROJECT / name).read_bytes())
    return doc


def sampling_probabilities(rows, condition):
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Sampler accepts training records only")
    if condition not in {"uniform", "uniform-replacement", "class-balanced", "speaker-source-balanced"}:
        raise ValueError("Unknown sampling condition")
    classes = Counter(r["label"] for r in rows)
    if set(classes) != set(LABELS):
        raise ValueError("All four training classes are required")
    if condition in {"uniform", "uniform-replacement"}:
        return np.full(len(rows), 1 / len(rows), dtype=np.float64)
    sources = {label: {r["source_id"] for r in rows if r["label"] == label} for label in LABELS}
    speakers = {}
    counts = Counter((r["label"], r["source_id"], r["speaker_id"]) for r in rows)
    for label, source, speaker in counts:
        speakers.setdefault((label, source), set()).add(speaker)
    values = []
    for r in rows:
        label, source, speaker = r["label"], r["source_id"], r["speaker_id"]
        if condition == "class-balanced":
            p = 1 / (4 * classes[label])
        else:
            p = 1 / (4 * len(sources[label]) * len(speakers[label, source]) * counts[label, source, speaker])
        values.append(p)
    values = np.asarray(values, dtype=np.float64)
    if not np.isclose(values.sum(), 1) or not np.all(values > 0):
        raise ValueError("Invalid sampling mass")
    return values


def draw_epoch(rows, condition, generator):
    if condition == "uniform":
        return torch.randperm(len(rows), generator=generator).numpy()
    probabilities = sampling_probabilities(rows, condition)
    return torch.multinomial(torch.from_numpy(probabilities), len(rows), replacement=True, generator=generator).numpy()


def exposure_counts(rows, order):
    return {field: dict(Counter(rows[int(i)][field] for i in order))
            for field in ("label", "source_id", "speaker_id")}


def expected_exposure(rows, probabilities):
    totals = {field: {} for field in ("label", "source_id", "speaker_id")}
    for row, probability in zip(rows, probabilities):
        for field in totals:
            key = row[field]
            totals[field][key] = totals[field].get(key, 0.) + float(probability)
    return totals


def load_dense(language, kind):
    folder = OLD / "features" / language / kind
    info = read_json(folder / "matrix.json")
    path = folder / "development.npz"
    index = read_json(folder / "development.json")
    if not info or sha256(path) != info["matrix_sha256"] or info["index_id"] != index["feature_index_id"]:
        raise ValueError("Archived feature checksum differs")
    rows = rows_for(language)
    if fingerprint(rows) != index["records_id"]:
        raise ValueError("Feature/recording ordering differs")
    with np.load(path, allow_pickle=False) as cached:
        if list(cached["clip_ids"]) != [r["clip_id"] for r in rows]:
            raise ValueError("Feature row identities differ")
        matrix = cached["features"].copy()
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Invalid archived features")
    return rows, matrix[:, None, :], {"matrix_sha256": info["matrix_sha256"], "definition": index["definition"]}


class PooledHead(nn.Module):
    def __init__(self, width, layers=1, pooling="last", initial_layer_logits=None):
        super().__init__()
        self.pooling = pooling
        self.layer_logits = nn.Parameter(torch.zeros(layers), requires_grad=pooling == "learned-layers")
        if initial_layer_logits is not None:
            self.layer_logits.data.copy_(initial_layer_logits)
        self.head = EmotionHead(width)

    def forward(self, x):
        if self.pooling == "last":
            pooled = x[:, -1]
        elif self.pooling == "uniform-layers":
            pooled = x.mean(dim=1)
        else:
            pooled = torch.einsum("nld,l->nd", x, self.layer_logits.softmax(0))
        return self.head(pooled)


def history_figure(history, best_epoch, stem):
    from matplotlib import pyplot as plt
    from abi.figures import save
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), layout="constrained")
    for ax, metric, title in zip(axes, ("unweighted_loss", "weighted_loss", "accuracy", "macro_f1"),
                                 ("Objective: unweighted CE", "Weighted CE diagnostic", "Accuracy", "Macro F1")):
        for split, colour in (("train", "#1f629b"), ("validation", "#dc7c2b")):
            ax.plot([r["epoch"] for r in history], [r[split][metric] for r in history], color=colour, label=split)
        ax.axvline(best_epoch, color="#6c7f91", linestyle=":")
        ax.set_xlabel("Epoch"); ax.set_title(title)
        if metric in {"accuracy", "macro_f1"}: ax.set_ylim(0, 1)
    axes[0].legend(frameon=False)
    save(fig, stem)


def normalisation(values, labels, mask):
    if values.shape[1] == 1:
        mean, scale, weights = fit_statistics(values[:, 0], labels, mask)
        return mean[None], scale[None], weights
    indices = np.flatnonzero(mask)
    total = np.zeros(values.shape[1:], dtype=np.float64)
    squared = np.zeros_like(total)
    for part in np.array_split(indices, max(1, (len(indices) + 255) // 256)):
        block = np.asarray(values[part], dtype=np.float64)
        total += block.sum(0)
        squared += (block * block).sum(0)
    mean = total / len(indices)
    scale = np.sqrt(np.maximum(squared / len(indices) - mean * mean, 0))
    scale[scale < 1e-6] = 1
    counts = np.bincount(labels[mask], minlength=4)
    if np.any(counts == 0):
        raise ValueError("Missing training class")
    return mean.astype(np.float32), scale.astype(np.float32), (len(indices) / (4 * counts)).astype(np.float32)


def evaluate(model, values, labels, indices, mean, scale, class_weights):
    model.eval()
    logits = []
    started = time.perf_counter()
    with torch.inference_mode():
        for part in np.array_split(indices, max(1, (len(indices) + 255) // 256)):
            x = torch.from_numpy((np.asarray(values[part]) - mean) / scale)
            logits.append(model(x))
        logits = torch.cat(logits)
        truth = torch.from_numpy(labels[indices])
        loss = nn.functional.cross_entropy(logits, truth).item()
        weighted = nn.functional.cross_entropy(logits, truth, weight=torch.from_numpy(class_weights)).item()
        probabilities = logits.softmax(1).numpy()
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid prediction probabilities")
    result = metrics(labels[indices], probabilities.argmax(1), loss)
    result.update(unweighted_loss=loss, weighted_loss=weighted,
                  inference_seconds=time.perf_counter() - started)
    return result, probabilities


def run_path(identity):
    name = f"{identity['kind']}_{identity['pooling']}_{identity['condition']}_{identity['initialisation']}_lr{identity['learning_rate']}_s{identity['seed']}"
    return ROOT / "runs" / identity["language"] / f"{name}_{fingerprint(identity)[:10]}"


def train_run(language, kind, condition, *, pooling="last", seed=42, learning_rate=.001, initialisation="target-only", source_run=None):
    spec = study_config()["training"]
    if pooling == "last":
        rows, values, feature_identity = load_dense(language, kind)
    else:
        rows = rows_for(language)
        meta = read_json(ROOT / "layers" / kind / language / "index.json")
        if not meta or meta["records_id"] != fingerprint(rows):
            raise ValueError("Complete layer extraction first")
        path = PROJECT / meta["path"]
        if sha256(path) != meta["sha256"]:
            raise ValueError("Layer feature checksum changed")
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        feature_identity = {"layer_index_sha256": sha256(ROOT / "layers" / kind / language / "index.json")}
    identity = {"study_id": study_config()["study_id"], "language": language, "kind": kind,
                "condition": condition, "pooling": pooling, "seed": seed,
                "learning_rate": learning_rate, "initialisation": initialisation,
                "source_checkpoint_sha256": None if source_run is None else source_run["best_checkpoint_sha256"],
                "source_run": None if source_run is None else source_run["run"],
                "records_id": fingerprint(rows), "feature_identity": feature_identity,
                "configuration_sha256": sha256(CONFIG),
                "implementation": read_json(ROOT / "manifest.json")["implementation"]}
    folder = run_path(identity)
    old = read_json(folder / "run.json")
    if old and old["status"] == "completed":
        if old["identity"] != identity or sha256(folder / "best.pt") != old["best_checkpoint_sha256"]:
            raise ValueError("Completed run changed")
        event("Reusing verified completed run", run=relative(folder))
        return old
    folder.mkdir(parents=True, exist_ok=True)
    labels = np.array([LABELS.index(r["label"]) for r in rows], dtype=np.int64)
    mask = np.array([r["split"] == "train" for r in rows])
    train_indices, val_indices = np.flatnonzero(mask), np.flatnonzero(~mask)
    if not len(val_indices) or any(r["split"] not in {"train", "validation"} for r in rows):
        raise ValueError("Development partitions are invalid")
    training_rows = [r for r in rows if r["split"] == "train"]
    probability = sampling_probabilities(training_rows, condition)
    mean, scale, weights = normalisation(values, labels, mask)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    initial_logits = None
    if source_run is not None:
        source_path = PROJECT / source_run["run"] / "best.pt"
        if sha256(source_path) != source_run["best_checkpoint_sha256"]:
            raise ValueError("Transfer source changed")
        initial_logits = torch.load(source_path, map_location="cpu", weights_only=True)["model_state"]["layer_logits"]
    model = PooledHead(values.shape[-1], values.shape[1], pooling, initial_logits)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=spec["weight_decay"])
    history, best, best_epoch, stale, first, elapsed = [], -1., 0, 0, 1, 0.
    last_path = folder / "last.pt"
    if last_path.exists():
        last = torch.load(last_path, map_location="cpu", weights_only=True)
        if last["identity"] != identity:
            raise ValueError("Resume configuration differs")
        model.load_state_dict(last["model_state"]); optimizer.load_state_dict(last["optimizer_state"])
        torch.set_rng_state(last["torch_rng"]); generator.set_state(last["loader_rng"])
        random.setstate(last["python_rng"])
        numpy_state = last["numpy_rng"]
        np.random.set_state((numpy_state["kind"], numpy_state["keys"].numpy().astype(np.uint32), numpy_state["position"], numpy_state["has_gauss"], numpy_state["cached_gaussian"]))
        history, best, best_epoch, stale = (last[k] for k in ("history", "best", "best_epoch", "stale"))
        first, elapsed = last["epoch"] + 1, last["elapsed_seconds"]
        if last["epoch"] == best_epoch:
            save_weights(folder / "best.pt", last)
    start = time.perf_counter()
    event(f"Training {language} {kind} {pooling} {condition} seed {seed}", run=relative(folder))
    update_status(current_run=relative(folder), language=language, encoder=kind, pooling=pooling, condition=condition, seed=seed)
    write_json(folder / "run.json", {"identity": identity, "status": "running", "run": relative(folder), "updated_at": now()})
    try:
        for epoch in range(first, spec["max_epochs"] + 1):
            if stale >= spec["patience"]:
                break
            model.train()
            order = draw_epoch(training_rows, condition, generator)
            sampled_speakers = Counter(training_rows[int(i)]["speaker_id"] for i in order)
            for offset in range(0, len(order), spec["batch_size"]):
                picked = train_indices[order[offset:offset + spec["batch_size"]]]
                x = torch.from_numpy((np.asarray(values[picked]) - mean) / scale)
                target = torch.from_numpy(labels[picked])
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(x), target)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training objective")
                loss.backward()
                optimizer.step()
            training, _ = evaluate(model, values, labels, train_indices, mean, scale, weights)
            validation, _ = evaluate(model, values, labels, val_indices, mean, scale, weights)
            history.append({"epoch": epoch, "train": training, "validation": validation,
                            "sampling_counts": exposure_counts(training_rows, order),
                            "sampled_top_two_speaker_share": sum(n for _, n in sampled_speakers.most_common(2)) / len(order)})
            if validation["macro_f1"] > best:
                best, best_epoch, stale = validation["macro_f1"], epoch, 0
            else:
                stale += 1
            numpy_state = np.random.get_state()
            saved = {"identity": identity, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                     "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale), "class_weights": torch.from_numpy(weights),
                     "epoch": epoch, "best": best, "best_epoch": best_epoch, "stale": stale,
                     "torch_rng": torch.get_rng_state(), "loader_rng": generator.get_state(), "python_rng": random.getstate(),
                     "numpy_rng": {"kind": numpy_state[0], "keys": torch.from_numpy(numpy_state[1].astype(np.int64)), "position": numpy_state[2], "has_gauss": numpy_state[3], "cached_gaussian": numpy_state[4]},
                     "history": history, "elapsed_seconds": elapsed + time.perf_counter() - start,
                     "labels": list(LABELS), "training_examples": len(train_indices), "validation_examples": len(val_indices)}
            save_weights(last_path, saved)
            if epoch == best_epoch:
                save_weights(folder / "best.pt", saved)
            progress = {"updated_at": now(), "epoch": epoch, "max_epochs": spec["max_epochs"], "best_epoch": best_epoch,
                        "validation_macro_f1": validation["macro_f1"], "best_validation_macro_f1": best,
                        "train_loss": training["loss"], "validation_loss": validation["loss"], "stale_epochs": stale,
                        "train_accuracy": training["accuracy"], "validation_accuracy": validation["accuracy"],
                        "train_macro_f1": training["macro_f1"], "validation_uar": validation["uar"],
                        "sampled_top_two_speaker_share": history[-1]["sampled_top_two_speaker_share"]}
            write_json(folder / "progress.json", progress)
            event(f"{language} {kind} epoch {epoch:02d}/{spec['max_epochs']} train F1 {training['macro_f1']:.4f} val F1 {validation['macro_f1']:.4f} best {best:.4f} ({best_epoch})", **progress)
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model_state"])
        result, probabilities = evaluate(model, values, labels, val_indices, mean, scale, weights)
        predictions = [{"clip_id": rows[int(i)]["clip_id"], "speaker_id": rows[int(i)]["speaker_id"], "source_id": rows[int(i)]["source_id"],
                        "reference": rows[int(i)]["label"], "prediction": LABELS[int(prob.argmax())],
                        **{f"p_{label}": float(v) for label, v in zip(LABELS, prob)}} for i, prob in zip(val_indices, probabilities)]
        write_csv(folder / "validation_predictions.csv", predictions)
        predicted = np.array([LABELS.index(r["prediction"]) for r in predictions])
        replayed = metrics(labels[val_indices], predicted)
        if any(abs(replayed[k] - result[k]) > 1e-12 for k in ("accuracy", "macro_f1", "uar")):
            raise ValueError("Saved prediction reconciliation failed")
        write_csv(folder / "history.csv", [{"epoch": h["epoch"], **{f"{split}_{metric}": h[split][metric] for split in ("train", "validation") for metric in ("loss", "weighted_loss", "unweighted_loss", "accuracy", "macro_f1", "uar")}, "sampled_top_two_speaker_share": h["sampled_top_two_speaker_share"]} for h in history])
        from abi.figures import confusion_figure
        history_figure(history, best_epoch, folder / "learning_curves")
        confusion_figure(result["confusion_matrix"], folder / "validation_confusion")
        confusion_figure(result["confusion_matrix"], folder / "validation_confusion_normalised", True)
        exposure = {"condition": condition, "all_training_recordings_retained": True,
                    "expected_mass": expected_exposure(training_rows, probability),
                    "draws_per_epoch": len(training_rows),
                    "realised_by_epoch": [{"epoch": h["epoch"], **h["sampling_counts"]} for h in history]}
        write_json(folder / "sampling_exposure.json", exposure)
        output = {"identity": identity, "status": "completed", "run": relative(folder), "finished_at": now(),
                  "best_epoch": best_epoch, "metrics": result, "history": history,
                  "training_seconds": elapsed + time.perf_counter() - start,
                  "selection_reason": "Earliest best validation macro F1; no test evaluation",
                  "best_checkpoint_sha256": sha256(folder / "best.pt"), "last_checkpoint_sha256": sha256(last_path)}
        write_json(folder / "run.json", output)
        if pooling == "learned-layers":
            write_csv(folder / "layer_weights.csv", [{"encoder_block": i + 1, "weight": float(w)} for i, w in enumerate(model.layer_logits.softmax(0).detach())])
        event(f"Completed {language} {kind} {pooling}: validation macro F1 {result['macro_f1']:.4f}", run=relative(folder))
        return output
    except BaseException as error:
        write_json(folder / "run.json", {"identity": identity, "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed", "error": str(error), "updated_at": now(), "run": relative(folder)})
        raise
    finally:
        del model, optimizer, values
        gc.collect()


def completed_runs():
    return [r for p in (ROOT / "runs").glob("*/*/run.json") if (r := read_json(p)).get("status") == "completed"]


def best_run(runs):
    if not runs:
        raise ValueError("No candidate runs")
    # Fixed ordering for equal scores, independent of test data or wall clock.
    conditions = study_config()["selection_tie_order"]
    pools = ["last", "uniform-layers", "learned-layers"]
    return sorted(runs, key=lambda r: (-r["metrics"]["macro_f1"], -r["metrics"]["uar"],
                 conditions.index(r["identity"]["condition"]), pools.index(r["identity"]["pooling"]),
                 r["identity"]["initialisation"] != "target-only", r["run"]))[0]
