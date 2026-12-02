from __future__ import annotations
import json
import time
import numpy as np
import torch
from .common import LABELS, fingerprint, location, now, read_json, sha256, write_csv, write_json
from .features import load_cache, manifest, prepare
from .training import load_model, metrics, runs
from .figures import confusion_figure
from .checkpoints import record


def actor_bootstrap(y, predicted, speakers, repeats=1000, seed=42) -> dict:
    speakers = np.asarray(speakers)
    unique = np.unique(speakers)
    if len(unique) < 3:
        return {"available": False, "reason": "Fewer than three independent speakers", "speakers": len(unique)}
    matrices = []
    for speaker in unique:
        cm = np.zeros((4, 4), dtype=np.int64)
        for a, b in zip(np.asarray(y)[speakers == speaker], np.asarray(predicted)[speakers == speaker]):
            cm[int(a), int(b)] += 1
        matrices.append(cm)
    draws = np.random.default_rng(seed).integers(0, len(unique), size=(repeats, len(unique)))
    sampled = np.asarray(matrices)[draws].sum(axis=1)
    tp = np.diagonal(sampled, axis1=1, axis2=2)
    denom = sampled.sum(axis=1) + sampled.sum(axis=2)
    f1 = np.divide(2*tp, denom, out=np.zeros_like(tp, dtype=float), where=denom != 0).mean(axis=1)
    return {"available": True, "method": "actor_cluster_percentile_bootstrap", "resamples": repeats, "seed": seed,
            "speakers": len(unique), "macro_f1_95_ci": [float(np.quantile(f1, .025)), float(np.quantile(f1, .975))]}


def validate_selection() -> dict:
    selection = read_json(location("artifacts", "selection.json"))
    if not selection:
        raise ValueError("Freeze validation-only model selection before accessing held-out evaluation")
    if selection["manifest_id"] != manifest()["manifest_id"]:
        raise ValueError("Selection belongs to another corpus")
    from .common import config
    if selection['inference']!=config()['inference']:
        raise ValueError('Frozen inference parameters changed')
    for arch in selection["architectures"]:
        for run_id in arch["run_ids"]:
            run = read_json(location("artifacts", "runs", run_id, "run.json"))
            if not run or run["status"] != "completed" or sha256(location("artifacts", "runs", run_id, "best.pt")) != run["best_checkpoint_sha256"]:
                raise ValueError("A selected training artifact is missing or changed")
    chosen = location("artifacts", "runs", selection["deployment_run_id"], "best.pt")
    if sha256(chosen) != selection["checkpoint_sha256"]:
        raise ValueError("Deployment checkpoint changed after selection")
    return selection


def sealed_evaluation() -> dict:
    selection = validate_selection()
    output = location("artifacts", "evaluations", selection["selection_id"][:16])
    previous = read_json(output / "evaluation.json")
    if previous:
        return previous
    partitions = {row["split"] for row in manifest()["records"]}
    splits = [split for split in ("test", "external_test") if split in partitions]
    if not splits:
        raise ValueError("The corpus has no held-out test partition")
    results = []
    for kind in ("mfcc", "wavlm"):
        prepare(kind, heldout=True)
        x, info = load_cache(kind, heldout=True)
        arch = next(a for a in selection["architectures"] if a["kind"] == kind)
        for run_id in arch["run_ids"]:
            model, saved = load_model(run_id)
            for split in splits:
                mask = np.array([r["split"] == split for r in info["records"]])
                rows = [r for r in info["records"] if r["split"] == split]
                values = (torch.from_numpy(x[mask]) - saved["mean"]) / saved["scale"]
                start = time.perf_counter()
                with torch.inference_mode():
                    probabilities = model(values).softmax(dim=1).numpy()
                seconds = time.perf_counter()-start
                y = np.array([LABELS.index(r["label"]) for r in rows])
                predicted = probabilities.argmax(axis=1)
                score = metrics(y, predicted)
                item = {"run_id": run_id, "kind": kind, "seed": saved["identity"]["seed"], "split": split,
                        "examples": len(rows), **score, "head_inference_seconds": seconds,
                        "head_seconds_per_example": seconds / len(rows), "timing_scope": "cached features to head; excludes encoder and decoding",
                        "uncertainty": actor_bootstrap(y, predicted, [r["speaker_id"] for r in rows])}
                results.append(item)
                folder = output / run_id / split
                predictions = [{"clip_id": r["clip_id"], "speaker_id": r["speaker_id"], "true_label": r["label"],
                                "predicted_label": LABELS[int(p.argmax())], "score": float(p.max()), "scores": p.tolist()} for r, p in zip(rows, probabilities)]
                write_json(folder / "metrics.json", item)
                write_json(folder / "predictions.json", predictions)
                write_csv(folder / "predictions.csv", [{**r, "scores": json.dumps(r["scores"])} for r in predictions])
                confusion_figure(score["confusion_matrix"], folder / "confusion")
                confusion_figure(score["confusion_matrix"], folder / "confusion_normalised", True)
    aggregate = []
    for kind in ("mfcc", "wavlm"):
        for split in splits:
            rows = [r for r in results if r["kind"] == kind and r["split"] == split]
            aggregate.append({"kind": kind, "split": split, "seeds": len(rows), **{
                key: float(function([r[metric] for r in rows]))
                for metric in ("macro_f1", "uar", "accuracy")
                for key, function in ((f"{metric}_mean", np.mean), (f"{metric}_std", lambda v: np.std(v, ddof=1)))}})
    result = {"schema_version": 1, "created_at": now(), "selection_id": selection["selection_id"],
              "manifest_id": selection["manifest_id"], "model_selection_frozen_at": selection["frozen_at"],
              "results": results, "aggregate": aggregate, "note": "Four-class utterance argmax scores; no threshold tuning on held-out data"}
    write_json(output / "evaluation.json", result)
    write_json(location("artifacts", "evaluations", "latest.json"), {"path": str((output / "evaluation.json").relative_to(location())), "selection_id": selection["selection_id"]})
    write_csv(output / "aggregate.csv", aggregate)
    record("6.1", "completed", "Frozen six-run models evaluated on untouched corpus partitions; reported regardless of score.", [str((output / "evaluation.json").relative_to(location()))])
    return result
