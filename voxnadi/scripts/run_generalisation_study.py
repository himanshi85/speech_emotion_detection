"""Run the approved 43-fit development study sequentially, with durable progress."""
from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import json
import os
from pathlib import Path
import signal
import threading
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from abi.common import LABELS, now, read_json, sha256, write_csv, write_json
import generalisation_study as study
from generalisation_study import PROJECT, OLD, ROOT, best_run, checkpoint, completed_runs, event, load_dense, prepare, relative, rows_for, study_config, train_run, update_status


def resource_preflight():
    import local_resource_guard as resources
    sample = resources.snapshot()
    blockers = resources.reasons(sample, startup=True)
    write_json(ROOT / "resources/preflight.json", {"checked_at": now(), "snapshot": sample, "blockers": blockers})
    if blockers:
        raise RuntimeError("Resource preflight prevents launch: " + ", ".join(blockers))
    return sample


def verify_test_receipt():
    receipt = read_json(ROOT / "verification/implementation_tests.json")
    if not receipt or not receipt.get("passed"):
        raise ValueError("Pass and record the implementation checks before launching scientific jobs")
    for name, digest in receipt["sources"].items():
        if sha256(PROJECT / name) != digest:
            raise ValueError("Implementation changed since its tests: " + name)


def reference_replays():
    from abi.training import EmotionHead, metrics
    references = []
    archive = read_json(OLD / "selection.json")
    for language in study_config()["languages"]:
        rows, values, features = load_dense(language, "xls-r")
        candidates = [r for r in archive["runs"] if r["identity"]["language"] == language and r["identity"]["kind"] == "xls-r" and r["identity"]["seed"] == 42]
        if len(candidates) != 1:
            raise ValueError("Expected one preserved XLS-R reference")
        previous = candidates[0]
        path = PROJECT / previous["run"] / "best.pt"
        if sha256(path) != previous["best_checkpoint_sha256"]:
            raise ValueError("Reference checkpoint changed")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = EmotionHead(values.shape[-1]).eval()
        model.load_state_dict(saved["model_state"])
        indices = np.array([i for i, r in enumerate(rows) if r["split"] == "validation"])
        x = torch.from_numpy(values[indices, 0])
        with torch.inference_mode():
            probability = model((x - saved["mean"]) / saved["scale"]).softmax(1).numpy()
        measured = metrics(np.array([LABELS.index(rows[int(i)]["label"]) for i in indices]), probability.argmax(1))
        if any(abs(measured[k] - previous["metrics"][k]) > 1e-10 for k in ("accuracy", "macro_f1", "uar")):
            raise ValueError("Preserved reference does not replay")
        references.append({"language": language, "condition": "T0 weighted historical reference", "run": previous["run"],
                           "best_checkpoint_sha256": previous["best_checkpoint_sha256"], "metrics": measured, "features": features})
    write_json(ROOT / "verification/reference_replay.json", {"checked_at": now(), "passed": True, "references": references})
    checkpoint("R3.1", "Replayed the three preserved seed-42 XLS-R validation references from unchanged weights and features; all classification metrics reconcile.",
               [relative(ROOT / "verification/reference_replay.json")], "Run the four controlled sampling conditions without touching reserved evaluation data.")


def sampling_stage():
    winners = {}
    for language in study_config()["languages"]:
        runs = []
        for condition in study_config()["sampling_conditions"]:
            runs.append(train_run(language, "xls-r", condition))
            refresh_counts()
        winners[language] = best_run(runs)
        write_json(ROOT / "selection/sampling.json", winners)
    checkpoint("R3.2-R3.4", "Completed 12 sampling fits with replacement, class-balancing and source/speaker controls. Recipes were selected using validation Macro F1 and UAR only; exposure logs and recording-linked predictions are saved.",
               [relative(ROOT / "selection/sampling.json"), relative(ROOT / "validation_comparison.csv")], "Extract verified frozen layer means and compare pooling conditions.")
    return winners


def pooling_stage(sampling):
    from generalisation_layers import ensure_layers
    results = {}
    for kind in study_config()["pooling_encoders"]:
        ensure_layers(kind)
        for language in study_config()["languages"]:
            condition = sampling[language]["identity"]["condition"]
            group = []
            update_status(current_stage=f"Pooling comparison: {language} {kind}", feature_progress=None)
            for pooling in study_config()["pooling_conditions"]:
                group.append(train_run(language, kind, condition, pooling=pooling))
                refresh_counts()
            results[f"{language}/{kind}"] = group
            write_json(ROOT / "selection/pooling.json", results)
            refresh_counts()
    checkpoint("R4.1-R4.5", "Validated frozen layer extraction and completed final-layer, uniform-layer and learned-layer comparisons for HuBERT/XLS-R in three languages, reusing exact last-layer XLS-R inputs. Layer weights and feature/cache identities are saved.",
               [relative(ROOT / "selection/pooling.json"), relative(ROOT / "resources/hubert_layer_backend.json"), relative(ROOT / "resources/xls-r_layer_backend.json")], "Compare English-initialised layer mixtures, lower learning rates and training seeds.")
    return results


def transfer_and_optimisation(sampling, pooling):
    for kind in study_config()["pooling_encoders"]:
        source = next(r for r in pooling[f"en/{kind}"] if r["identity"]["pooling"] == "learned-layers")
        for language in ("hi", "gu"):
            train_run(language, kind, sampling[language]["identity"]["condition"], pooling="learned-layers", initialisation="english-layer-weights", source_run=source)
            refresh_counts()
    selected = {}
    for language in study_config()["languages"]:
        screened = [r for r in completed_runs() if r["identity"]["language"] == language and r["identity"]["seed"] == 42]
        winner = best_run(screened)
        ident = winner["identity"]
        source = read_json(PROJECT / ident["source_run"] / "run.json") if ident["source_run"] else None
        for rate in study_config()["lower_learning_rates"]:
            train_run(language, ident["kind"], ident["condition"], pooling=ident["pooling"], learning_rate=rate,
                      initialisation=ident["initialisation"], source_run=source)
            refresh_counts()
        winner = best_run([r for r in completed_runs() if r["identity"]["language"] == language and r["identity"]["seed"] == 42])
        selected[language] = winner
        write_json(ROOT / "selection/screened_recipes.json", selected)
    for language, winner in selected.items():
        ident = winner["identity"]
        source = read_json(PROJECT / ident["source_run"] / "run.json") if ident["source_run"] else None
        for seed in (43, 44):
            train_run(language, ident["kind"], ident["condition"], pooling=ident["pooling"], seed=seed,
                      learning_rate=ident["learning_rate"], initialisation=ident["initialisation"], source_run=source)
            refresh_counts()
    checkpoint("R5.1-R5.3", "Completed English layer-initialisation, lower-learning-rate and selected-recipe seed replications. Source layer weights are fixed from the English seed-42 run; target heads and training statistics are independent.",
               [relative(ROOT / "selection/screened_recipes.json"), relative(ROOT / "validation_comparison.csv")], "Seal the development archive and leave independent conversation/fresh-speaker confirmation open.")


def refresh_counts():
    runs = completed_runs()
    limit = study_config()["maximum_new_training_runs"]
    if len(runs) > limit:
        raise ValueError("Approved training-fit ceiling exceeded")
    write_csv(ROOT / "validation_comparison.csv", [{"language": r["identity"]["language"], "encoder": r["identity"]["kind"],
        "condition": r["identity"]["condition"], "pooling": r["identity"]["pooling"], "initialisation": r["identity"]["initialisation"],
        "learning_rate": r["identity"]["learning_rate"], "seed": r["identity"]["seed"], "best_epoch": r["best_epoch"],
        "accuracy": r["metrics"]["accuracy"], "macro_f1": r["metrics"]["macro_f1"], "uar": r["metrics"]["uar"], "run": r["run"]} for r in runs])
    update_status(completed_runs=len(runs), maximum_runs=limit, by_language={l: sum(r["identity"]["language"] == l for r in runs) for l in study_config()["languages"]})


def read_aligned_probabilities(path, rows):
    with path.open() as stream:
        saved = list(csv.DictReader(stream))
    mapped = {r["clip_id"]: r for r in saved}
    if len(mapped) != len(saved) or set(mapped) != {r["clip_id"] for r in rows}:
        raise ValueError("Ensemble prediction recording identities differ")
    ordered = [mapped[r["clip_id"]] for r in rows]
    if any((a.get("reference") or a.get("true_label")) != b["label"] for a, b in zip(ordered, rows)):
        raise ValueError("Prediction references differ")
    probabilities = np.array([[float(r[f"p_{label}"]) for label in LABELS] for r in ordered], dtype=np.float64)
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid canonical-class probabilities")
    return probabilities


def ensemble_stage():
    from abi.training import metrics
    from abi.figures import confusion_figure
    archive = read_json(OLD / "selection.json")
    selected = read_json(ROOT / "selection/screened_recipes.json")
    summary = []
    for language in study_config()["languages"]:
        rows = [r for r in rows_for(language) if r["split"] == "validation"]
        truth = np.array([LABELS.index(r["label"]) for r in rows])
        recipe = selected[language]["identity"]
        keys = ["kind", "condition", "pooling", "initialisation", "learning_rate", "source_checkpoint_sha256"]
        for seed in study_config()["seeds"]:
            candidates = [r for r in completed_runs() if r["identity"]["language"] == language and r["identity"]["seed"] == seed
                          and all(r["identity"][k] == recipe[k] for k in keys)]
            prior = [r for r in archive["runs"] if r["identity"]["language"] == language and r["identity"]["seed"] == seed
                     and r["identity"]["kind"] == archive["selected"][language]["kind"]]
            if len(candidates) != 1 or len(prior) != 1:
                raise ValueError("Expected one candidate and prior selected-family run per seed")
            current, previous = candidates[0], prior[0]
            for run in (current, previous):
                if sha256(PROJECT / run["run"] / "best.pt") != run["best_checkpoint_sha256"]:
                    raise ValueError("Ensemble member checkpoint changed")
            a = read_aligned_probabilities(PROJECT / current["run"] / "validation_predictions.csv", rows)
            b = read_aligned_probabilities(PROJECT / previous["run"] / "validation_predictions.csv", rows)
            combined = .5 * (a + b)
            folder = ROOT / "ensembles" / language / str(seed)
            result = metrics(truth, combined.argmax(1))
            write_json(folder / "metrics.json", {"scope": "validation only; uncalibrated fixed 50:50 fusion", "seed": seed,
                       "language": language, "candidate": current["run"], "baseline": previous["run"], "metrics": result})
            write_csv(folder / "predictions.csv", [{"clip_id": r["clip_id"], "speaker_id": r["speaker_id"], "reference": r["label"],
                        "prediction": LABELS[int(prob.argmax())], **{f"p_{label}": float(v) for label, v in zip(LABELS, prob)}} for r, prob in zip(rows, combined)])
            confusion_figure(result["confusion_matrix"], folder / "confusion")
            confusion_figure(result["confusion_matrix"], folder / "confusion_normalised", True)
            for name, probability in (("preserved selected family", b), ("new trained candidate", a), ("fixed 50:50 ensemble", combined)):
                values = metrics(truth, probability.argmax(1))
                summary.append({"language": language, "seed": seed, "condition": name,
                    **{k: values[k] for k in ("accuracy", "macro_f1", "uar")}})
    write_csv(ROOT / "ensemble_comparison.csv", summary)
    aggregates = []
    for language in study_config()["languages"]:
        for condition in sorted({r["condition"] for r in summary}):
            group = [r for r in summary if r["language"] == language and r["condition"] == condition]
            aggregates.append({"language": language, "condition": condition, "seeds": len(group),
                **{f"{k}_{stat}": float(np.mean([r[k] for r in group]) if stat == "mean" else np.std([r[k] for r in group], ddof=1))
                   for k in ("accuracy", "macro_f1", "uar") for stat in ("mean", "sd")}})
    write_csv(ROOT / "ensemble_summary.csv", aggregates)
    checkpoint("R5.4", "Compared preserved selected families, new trained candidates and fixed 50:50 ensembles over identical validation IDs and class order for all three seeds/languages. No test or calibration tuning was performed.",
               [relative(ROOT / "ensemble_comparison.csv"), relative(ROOT / "ensemble_summary.csv")],
               "Use matched fresh-speaker and continuous-conversation evaluation before any deployment or stronger generalisation claim.")


def heartbeat(stop):
    while not stop.wait(5):
        write_json(ROOT / "heartbeat.json", {"updated_at": now(), "pid": os.getpid()})


def consume_stop_request():
    request = ROOT / "stop_after_stage.json"
    if not request.exists():
        return False
    archive = ROOT / "stop_requests" / f"{time.time_ns()}.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    request.replace(archive)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify-preflight", "run", "status", "stop-after-stage"])
    parser.add_argument("--until", choices=["sampling", "all"], default="all")
    args = parser.parse_args()
    if args.action == "status":
        print(json.dumps(read_json(ROOT / "status.json", {}), indent=2)); return
    if args.action == "stop-after-stage":
        write_json(ROOT / "stop_after_stage.json", {"requested_at": now()}); return
    verify_test_receipt()
    prepare()
    if args.action == "prepare":
        print("Protocol sealed: " + relative(ROOT / "manifest.json")); return
    import local_resource_guard as resources
    # The guard implementation and global heavy-job lock are shared; evidence is separate.
    resources.EVIDENCE = ROOT / "resources/samples"
    torch.set_num_threads(2)
    stop = threading.Event()
    with (ROOT / ".controller.lock").open("a") as controller_lock, (PROJECT / "artifacts/experiments/language-10k-v1/.heavy-job.lock").open("a") as heavy_lock:
        fcntl.flock(controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(heavy_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            resource_preflight()
            update_status(status="running", error=None, started_at=now(), current_stage="Reference replay", current_run=None,
                          feature_progress=None, independent_confirmation="open", external_benchmarks="separate access/feasibility gates")
            write_json(ROOT / "heartbeat.json", {"updated_at": now(), "pid": os.getpid()})
            thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True); thread.start()
            with threadpool_limits(limits=2), resources.ResourceGuard("all", "generalisation-v3"):
                reference_replays()
                if args.action == "verify-preflight":
                    from generalisation_layers import LayerExtractor, choose_backend
                    for kind in study_config()["pooling_encoders"]:
                        update_status(current_stage=f"Numerical layer preflight: {kind}")
                        extractor = LayerExtractor(kind)
                        try:
                            choose_backend(extractor, kind)
                        finally:
                            extractor.release()
                    update_status(status="preflight_passed", current_stage="Reference and layer backend preflight passed", current_run=None)
                    return
                update_status(current_stage="Sampling: T1, T1R, T2, T3")
                sampling = sampling_stage()
                stop_requested = consume_stop_request()
                if args.until == "sampling" or stop_requested:
                    update_status(status="stopped_at_stage_boundary", current_stage="Sampling complete", current_run=None); return
                update_status(current_stage="Layer extraction and pooling", current_run=None)
                pooling = pooling_stage(sampling)
                if consume_stop_request():
                    update_status(status="stopped_at_stage_boundary", current_stage="Pooling complete", current_run=None); return
                update_status(current_stage="Transfer, optimisation and seed replication", current_run=None)
                transfer_and_optimisation(sampling, pooling)
                update_status(current_stage="Validation ensembles and reconciliation", current_run=None, feature_progress=None)
                ensemble_stage()
                refresh_counts()
                if len(completed_runs()) != study_config()["maximum_new_training_runs"]:
                    raise ValueError("Completed fit count does not reconcile with the approved matrix")
                write_json(ROOT / "selection/frozen_training.json", {"frozen_at": now(), "runs": completed_runs(),
                    "policy": "Development selection only; no application promotion or fresh-speaker claim", "independent_confirmation": "open"})
                update_status(status="training_validation_complete", current_stage="43 fits complete; confirmation and external benchmarks remain open", current_run=None)
                event("Core training and validation complete. Application and thesis release are not automatically changed.")
        except BaseException as error:
            update_status(status="interrupted" if isinstance(error, KeyboardInterrupt) else "stopped_on_error",
                          error=f"{type(error).__name__}: {error}")
            event("Queue stopped safely", error=str(error))
            raise
        finally:
            stop.set()


if __name__ == "__main__":
    main()
