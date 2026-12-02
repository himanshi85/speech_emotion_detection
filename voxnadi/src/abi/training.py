from __future__ import annotations
import copy
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from .common import LABELS, config, fingerprint, location, now, read_json, relative, sha256, write_csv, write_json
from .features import load_cache, manifest
from .figures import confusion_figure, learning_curves
from .checkpoints import record


class EmotionHead(nn.Sequential):
    def __init__(self, size: int):
        spec = config()["training"]
        super().__init__(nn.Linear(size, spec["hidden_size"]), nn.ReLU(), nn.Dropout(spec["dropout"]), nn.Linear(spec["hidden_size"], len(LABELS)))


def metrics(y, predictions, loss=None) -> dict:
    result = {"accuracy": float(accuracy_score(y, predictions)),
              "macro_f1": float(f1_score(y, predictions, labels=range(4), average="macro", zero_division=0)),
              "uar": float(recall_score(y, predictions, labels=range(4), average="macro", zero_division=0)),
              "confusion_matrix": confusion_matrix(y, predictions, labels=range(4)).tolist(),
              "classification_report": classification_report(y, predictions, labels=range(4), target_names=LABELS, output_dict=True, zero_division=0)}
    if loss is not None:
        result["loss"] = float(loss)
    return result


def fit_statistics(x: np.ndarray, y: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not train_mask.any():
        raise ValueError("No training examples")
    mean = x[train_mask].mean(axis=0).astype(np.float32)
    scale = x[train_mask].std(axis=0).astype(np.float32)
    scale[scale < 1e-6] = 1
    counts = np.bincount(y[train_mask], minlength=4)
    if np.any(counts == 0):
        raise ValueError("A training class is absent")
    weights = (int(train_mask.sum()) / (4 * counts)).astype(np.float32)
    return mean, scale, weights


def evaluate_head(model, x, y, weights) -> tuple[dict, np.ndarray]:
    model.eval()
    with torch.inference_mode():
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y, weight=weights)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    return metrics(y.cpu().numpy(), probabilities.argmax(axis=1), loss.item()), probabilities


def save_weights(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp.pt")
    torch.save(data, temp)
    os.replace(temp, path)


def train(kind: str, seed: int, resume=False, max_epochs: int | None = None) -> dict:
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    x, info = load_cache(kind)
    if any(row["split"] not in {"train", "validation"} for row in info["records"]):
        raise ValueError("Training cache contains held-out data")
    spec = copy.deepcopy(config()["training"])
    weight_power = spec.get("class_weight_power", 1.0)
    if not 0 <= weight_power <= 1:
        raise ValueError("Class weight power must be between zero and one")
    smoke = max_epochs is not None and max_epochs != spec["max_epochs"]
    if max_epochs is not None:
        spec["max_epochs"] = max_epochs
    if seed not in config()["training"]["seeds"]:
        raise ValueError("Seed is outside the frozen protocol")
    identity = {"kind": kind, "seed": seed, "spec": spec, "manifest_id": info["manifest_id"], "definition_id": info["definition_id"]}
    run_id = f"{kind}_seed{seed}_{fingerprint(identity)[:10]}" + ("_smoke" if smoke else "")
    output = location("artifacts", "runs", run_id)
    output.mkdir(parents=True, exist_ok=True)
    previous = read_json(output / "run.json")
    if previous and previous["status"] == "completed":
        return previous
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    y = np.array([LABELS.index(r["label"]) for r in info["records"]], dtype=np.int64)
    train_mask = np.array([r["split"] == "train" for r in info["records"]])
    val_mask = np.array([r["split"] == "validation" for r in info["records"]])
    if not val_mask.any():
        raise ValueError("No validation examples")
    mean, scale, weights = fit_statistics(x, y, train_mask)
    transformed = (x - mean) / scale
    tx, ty = torch.from_numpy(transformed[train_mask]), torch.from_numpy(y[train_mask])
    vx, vy = torch.from_numpy(transformed[val_mask]), torch.from_numpy(y[val_mask])
    evaluation_weights = torch.from_numpy(weights)
    weight_tensor = evaluation_weights if weight_power == 1 else evaluation_weights.pow(weight_power)
    model = EmotionHead(x.shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    history, best, best_epoch, stale, first_epoch = [], -1., 0, 0, 1
    elapsed_before = 0.
    if resume and (output / "last.pt").exists():
        last = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        if last["identity"] != identity:
            raise ValueError("Resume configuration does not match")
        model.load_state_dict(last["model_state"]); optimiser.load_state_dict(last["optimiser_state"])
        torch.set_rng_state(last["torch_rng"]); random.setstate(last["python_rng"])
        generator.set_state(last["loader_rng"])
        history = last.get('history',read_json(output / "history.json", []))
        if not history or history[-1]['epoch']!=last['epoch']:
            raise ValueError('Checkpoint and metric history do not agree; preserve artifacts before recovering')
        best, best_epoch, stale, first_epoch = last["best_score"], last["best_epoch"], last["stale_epochs"], last["epoch"] + 1
        elapsed_before = last["elapsed_seconds"]
        if last['best_epoch']==last['epoch']:
            # last.pt is the commit point, including a newly improved epoch that
            # may have been interrupted before best.pt/history.json were written.
            save_weights(output/'best.pt',last)
    run = {**identity, "run_id": run_id, "status": "running", "purpose": "smoke" if smoke else "research", "created_at": (previous or {}).get("created_at", now()),
           "split_id": info["split_id"], "labels": list(LABELS), "training_examples": int(train_mask.sum()), "validation_examples": int(val_mask.sum()),
           "encoder_frozen": kind == "wavlm", "feature_definition": info["definition"], "input_size": int(x.shape[1]), "history": history}
    write_json(output / "run.json", run)
    started = time.perf_counter()
    try:
        for epoch in range(first_epoch, spec["max_epochs"] + 1):
            if stale >= spec["patience"]:
                break
            model.train()
            order = torch.randperm(len(tx), generator=generator)
            for start in range(0, len(order), spec["batch_size"]):
                idx = order[start:start+spec["batch_size"]]
                optimiser.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(tx[idx]), ty[idx], weight=weight_tensor)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                loss.backward(); optimiser.step()
            train_metrics, _ = evaluate_head(model, tx, ty, evaluation_weights)
            val_metrics, _ = evaluate_head(model, vx, vy, evaluation_weights)
            history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
            improved = val_metrics["macro_f1"] > best
            if improved:
                best, best_epoch, stale = val_metrics["macro_f1"], epoch, 0
            else:
                stale += 1
            checkpoint = {"schema_version": 1, "identity": identity, "run_id": run_id, "kind": kind,
                          "model_state": model.state_dict(), "optimiser_state": optimiser.state_dict(), "input_size": x.shape[1],
                          "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale), "class_weights": weight_tensor,
                          "epoch": epoch, "best_score": best, "best_epoch": best_epoch, "stale_epochs": stale,
                          "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(), "loader_rng": generator.get_state(),
                          "elapsed_seconds": elapsed_before + time.perf_counter()-started,
                          "history": history,
                          "labels": list(LABELS), "split_id": info["split_id"], "feature_definition": info["definition"], "spec": spec}
            save_weights(output / "last.pt", checkpoint)
            if improved:
                save_weights(output / "best.pt", checkpoint)
            write_json(output / "history.json", history)
            run.update(history=history, best_validation_macro_f1=best, best_epoch=best_epoch, updated_at=now())
            write_json(output / "run.json", run)
            print(f"{run_id}: epoch {epoch} train F1 {train_metrics['macro_f1']:.4f} val F1 {val_metrics['macro_f1']:.4f} best epoch {best_epoch}", flush=True)
        saved = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model_state"])
        best_metrics, probabilities = evaluate_head(model, vx, vy, evaluation_weights)
        rows = [r for r in info["records"] if r["split"] == "validation"]
        predictions = [{"clip_id": r["clip_id"], "speaker_id": r["speaker_id"], "true_label": r["label"],
                        "predicted_label": LABELS[int(p.argmax())], "score": float(p.max()), "scores": p.tolist()} for r, p in zip(rows, probabilities)]
        write_json(output / "validation_metrics.json", best_metrics)
        write_json(output / "validation_predictions.json", predictions)
        write_csv(output / "validation_predictions.csv", [{**r, "scores": json.dumps(r["scores"])} for r in predictions])
        learning_curves(history, output)
        confusion_figure(best_metrics["confusion_matrix"], output / "validation_confusion")
        confusion_figure(best_metrics["confusion_matrix"], output / "validation_confusion_normalised", True)
        flat = [{"epoch": r["epoch"], **{f"{p}_{m}": r[p][m] for p in ("train", "validation") for m in ("loss", "accuracy", "macro_f1", "uar")}} for r in history]
        write_csv(output / "history.csv", flat)
        run.update(status="completed", history=history, best_epoch=best_epoch, best_validation_macro_f1=best,
                   best_validation_metrics=best_metrics, elapsed_seconds=elapsed_before+time.perf_counter()-started,
                   best_checkpoint_sha256=sha256(output / "best.pt"), completed_at=now(),
                   selection_reason="Earliest epoch with highest validation macro F1; no test scores used")
        write_json(output / "run.json", run)
        return run
    except BaseException as exc:
        run.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc), updated_at=now())
        write_json(output / "run.json", run)
        raise


def runs(experiment_root: Path | None = None) -> list[dict]:
    folder = (experiment_root or location()) / "artifacts/runs"
    return [read_json(p) for p in sorted(folder.glob("*/run.json"))]


def select_model() -> dict:
    path = location("artifacts", "selection.json")
    if path.exists():
        return read_json(path)
    corpus = manifest()
    eligible = [r for r in runs() if r["status"] == "completed" and r["purpose"] == "research" and r["manifest_id"] == corpus["manifest_id"] and r["spec"] == config()["training"]]
    by_kind, summary = {}, []
    for kind in ("mfcc", "wavlm"):
        selected = [r for r in eligible if r["kind"] == kind]
        if len(selected) != 3 or sorted(r["seed"] for r in selected) != [42, 43, 44]:
            raise ValueError(f"Require exactly three completed protocol runs for {kind}")
        by_kind[kind] = selected
        scores = [r["best_validation_macro_f1"] for r in selected]
        summary.append({"kind": kind, "mean_validation_macro_f1": float(np.mean(scores)), "std_validation_macro_f1": float(np.std(scores, ddof=1)), "run_ids": [r["run_id"] for r in selected]})
        record("3.1" if kind == "mfcc" else "3.2", "completed", f"Three {kind} protocol runs completed.", [f"artifacts/runs/{r['run_id']}/run.json" for r in selected])
    winner = max(summary, key=lambda r: (r["mean_validation_macro_f1"], r["kind"] == "mfcc"))["kind"]
    deployment = next(r for r in by_kind[winner] if r["seed"] == 42)
    data = {"schema_version": 1, "frozen_at": now(), "manifest_id": corpus["manifest_id"], "split_id": corpus["split_id"],
            "architectures": summary, "selected_kind": winner, "deployment_run_id": deployment["run_id"],
            "checkpoint_sha256": deployment["best_checkpoint_sha256"], "inference": config()["inference"],
            "selection_basis": "mean validation macro F1 across three seeds; seed 42 deployment; held-out tests not consulted"}
    data["selection_id"] = fingerprint(data)
    write_json(path, data)
    write_csv(location("artifacts", "validation_comparison.csv"), summary)
    record("3.3", "completed", "Six completed research runs; three fixed seeds per architecture.", ["artifacts/validation_comparison.csv"])
    record("3.4", "completed", f"Frozen validation-only selection: {winner} seed 42.", ["artifacts/selection.json"])
    return data


def load_model(run_id: str):
    if not run_id or "/" in run_id or ".." in run_id:
        raise ValueError("Invalid run ID")
    path = location("artifacts", "runs", run_id, "best.pt")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = EmotionHead(saved["input_size"])
    model.load_state_dict(saved["model_state"]); model.eval()
    return model, saved
