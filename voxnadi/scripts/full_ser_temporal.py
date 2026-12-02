"""Stream temporal SER training without retaining all frame sequences in RAM."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from abi.common import (
    LABELS,
    fingerprint,
    now,
    read_json,
    sha256,
    write_csv,
    write_json,
)
from abi.training import metrics, save_weights
from abi.figures import confusion_figure
from expanded_ser_models import build_model
from full_ser_common import PROJECT, ROOT, SPEC, relative, snapshot_sources
from full_ser_temporal_model import FusedTemporalHead
from train_language_10k import history_figure


def statistics(rows, index):
    total, mean, m2 = 0, np.zeros(40, dtype=np.float64), np.zeros(40, dtype=np.float64)
    counts = np.zeros(4, dtype=np.int64)
    for row, feature in zip(rows, index["features"]):
        if row["split"] != "train":
            continue
        values = np.load(
            PROJECT / feature["feature_path"], mmap_mode="r", allow_pickle=False
        )
        n = len(values)
        local_mean = values.mean(axis=0, dtype=np.float64)
        local_m2 = values.var(axis=0, dtype=np.float64) * n
        delta = local_mean - mean
        m2 += local_m2 + delta * delta * total * n / (total + n)
        mean += delta * n / (total + n)
        total += n
        counts[LABELS.index(row["label"])] += 1
    if not total or not counts.all():
        raise ValueError("Insufficient training statistics")
    scale = np.sqrt(m2 / total).astype(np.float32)
    scale[scale < 1e-6] = 1
    weights = (counts.sum() / (4 * counts)).astype(np.float32)
    return mean.astype(np.float32), scale, weights


def batch_values(index, indexes, mean, scale, device=None):
    values = []
    for i in indexes:
        value = np.load(
            PROJECT / index["features"][int(i)]["feature_path"],
            allow_pickle=False,
            mmap_mode="r",
        )
        values.append(torch.from_numpy((value - mean) / scale))
    padded = pad_sequence(values, batch_first=True)
    if device is not None and device.type == "mps":
        width = 1 << (padded.shape[1] - 1).bit_length()
        bucket = torch.zeros(len(values), width, padded.shape[2])
        bucket[:, : padded.shape[1]] = padded
        padded = bucket.to(device)
    return padded, torch.tensor([len(v) for v in values])


def bounded_microbatch_count(index, indexes, budget=8192, maximum=8):
    """Largest consecutive prefix whose power-of-two padded frames fit."""
    count, longest = 0, 0
    for item in indexes[:maximum]:
        longest = max(longest, index["features"][int(item)]["shape"][0])
        width = 1 << (longest - 1).bit_length()
        if (count + 1) * width > budget:
            break
        count += 1
    if not count:
        raise RuntimeError("A single sequence exceeds the verified padded-frame budget")
    return count


def execution_for(kind):
    path = ROOT / "resources/temporal_execution.json"
    receipt = read_json(path)
    if (
        not receipt
        or not receipt["passed"]
        or receipt["implementation_sha256"]
        != sha256(PROJECT / "scripts/full_ser_temporal_model.py")
    ):
        raise ValueError("Verify equivalent temporal execution before training")
    device = receipt["models"][kind]["chosen_device"]
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    return {
        "device": device,
        "mathematics": "Padding-safe dense recurrence with canonical bidirectional weights",
        "backend_check_sha256": sha256(path),
        "maximum_mps_frames_per_microbatch": 8192,
        "validation_backend": "canonical_cpu_packed_sequence",
        "within_effective_batch_order": "descending_frame_length",
        "gradient_microbatch_policy": "largest_prefix_under_padded_frame_budget",
    }


@torch.inference_mode()
def score(model, rows, index, indexes, mean, scale, weights):
    model.eval()
    started = time.perf_counter()
    logits = []
    device = next(model.parameters()).device
    start = 0
    while start < len(indexes):
        size = 8
        if device.type == "mps":
            size = bounded_microbatch_count(index, indexes[start:], maximum=size)
        ids = indexes[start : start + size]
        values, lengths = batch_values(index, ids, mean, scale, device)
        logits.append(model(values, lengths).cpu())
        start += len(ids)
    logits = torch.cat(logits)
    elapsed = time.perf_counter() - started
    targets = torch.tensor([LABELS.index(rows[int(i)]["label"]) for i in indexes])
    losses = nn.functional.cross_entropy(logits, targets, reduction="none")
    result = metrics(
        targets.numpy(),
        logits.argmax(1).numpy(),
        nn.functional.cross_entropy(logits, targets, weight=weights.cpu()).item(),
    )
    result["unweighted_loss"] = losses.mean().item()
    result["class_unweighted_loss"] = {
        label: losses[targets == i].mean().item() if (targets == i).any() else None
        for i, label in enumerate(LABELS)
    }
    return result, logits.numpy(), elapsed


def train(
    language, kind, seed, rows, index, sources, *, epoch_limit=None, purpose="research"
):
    if purpose == "research":
        receipt = read_json(ROOT / "resources/temporal_training_smoke.json")
        if (
            not receipt
            or not receipt.get("passed")
            or receipt.get("training_implementation_sha256") != sha256(Path(__file__))
        ):
            raise ValueError(
                "Verify temporal training and resume for this implementation first"
            )
    recipe = SPEC["training"]
    execution = execution_for(kind)
    identity = {
        "experiment": SPEC["experiment"],
        "kind": kind,
        "language": language,
        "seed": seed,
        "records_id": fingerprint(rows),
        "feature_index_id": index["feature_index_id"],
        "feature_definition": index["definition"],
        "training": recipe,
        "gradient_microbatch_size": SPEC["sequence_gradient_microbatch_size"],
        "scripts": snapshot_sources(sources),
        "purpose": purpose,
        "execution": execution,
    }
    folder = (
        ROOT
        / ("runs" if purpose == "research" else "smoke")
        / language
        / kind
        / f"{seed}-{fingerprint(identity)[:12]}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    previous = read_json(folder / "run.json")
    if previous and previous["status"] == "completed":
        if sha256(folder / "best.pt") != previous["best_checkpoint_sha256"]:
            raise ValueError("Completed checkpoint changed")
        return previous
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    mean, scale, weight = statistics(rows, index)
    weights = torch.from_numpy(weight)
    training = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    validation = np.array([i for i, r in enumerate(rows) if r["split"] == "validation"])
    labels = torch.tensor([LABELS.index(r["label"]) for r in rows])
    device = torch.device(execution["device"])
    if device.type == "mps":
        from local_resource_guard import POLICY

        torch.mps.set_per_process_memory_fraction(
            POLICY["mps_recommended_memory_fraction"]
        )
        torch.mps.manual_seed(seed)
    model = FusedTemporalHead(40, kind == "cnn-bilstm-attention").to(device)
    state = torch.get_rng_state()
    evaluator = build_model(kind, 40)
    torch.set_rng_state(state)
    training_weights = weights.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=recipe["learning_rate"],
        weight_decay=recipe["weight_decay"],
    )
    history, best, best_epoch, stale, first, elapsed = [], -1.0, 0, 0, 1, 0.0
    if (folder / "last.pt").exists():
        last = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        if last["identity"] != identity:
            raise ValueError("Resume inputs differ")
        model.load_state_dict(last["model_state"])
        optimizer.load_state_dict(last["optimizer_state"])
        torch.set_rng_state(last["torch_rng"])
        generator.set_state(last["loader_rng"])
        random.setstate(last["python_rng"])
        if device.type == "mps":
            torch.mps.set_rng_state(last["mps_rng"])
        history, best, best_epoch, stale = (
            last[k] for k in ("history", "best", "best_epoch", "stale")
        )
        first, elapsed = last["epoch"] + 1, last["elapsed_seconds"]
        if last["epoch"] == best_epoch:
            save_weights(folder / "best.pt", last)
    started = time.perf_counter()
    maximum = epoch_limit or recipe["max_epochs"]
    for epoch in range(first, maximum + 1):
        if stale >= recipe["patience"]:
            break
        model.train()
        order = training[torch.randperm(len(training), generator=generator).numpy()]
        for start in range(0, len(order), recipe["batch_size"]):
            effective = order[start : start + recipe["batch_size"]]
            effective = np.asarray(
                sorted(
                    effective,
                    key=lambda i: index["features"][int(i)]["shape"][0],
                    reverse=True,
                ),
                dtype=np.int64,
            )
            denominator = weights[labels[effective]].sum().item()
            optimizer.zero_grad(set_to_none=True)
            small = 0
            while small < len(effective):
                size = SPEC["sequence_gradient_microbatch_size"]
                if device.type == "mps":
                    size = bounded_microbatch_count(
                        index,
                        effective[small:],
                        budget=execution["maximum_mps_frames_per_microbatch"],
                        maximum=size,
                    )
                ids = effective[small : small + size]
                values, lengths = batch_values(index, ids, mean, scale, device)
                loss = (
                    nn.functional.cross_entropy(
                        model(values, lengths),
                        labels[ids].to(device),
                        weight=training_weights,
                        reduction="sum",
                    )
                    / denominator
                )
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite temporal loss")
                loss.backward()
                small += len(ids)
            optimizer.step()
            if device.type == "mps":
                del loss, values, lengths
                torch.mps.empty_cache()
        tm, _, _ = score(model, rows, index, training, mean, scale, weights)
        evaluator.load_state_dict(
            {key: value.detach().cpu() for key, value in model.state_dict().items()}
        )
        vm, _, _ = score(evaluator, rows, index, validation, mean, scale, weights)
        history.append({"epoch": epoch, "train": tm, "validation": vm})
        if vm["macro_f1"] > best:
            best, best_epoch, stale = vm["macro_f1"], epoch, 0
        else:
            stale += 1
        checkpoint = {
            "identity": identity,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "mean": torch.from_numpy(mean),
            "scale": torch.from_numpy(scale),
            "class_weights": weights,
            "input_size": 40,
            "epoch": epoch,
            "best": best,
            "best_epoch": best_epoch,
            "stale": stale,
            "torch_rng": torch.get_rng_state(),
            "loader_rng": generator.get_state(),
            "python_rng": random.getstate(),
            "history": history,
            "elapsed_seconds": elapsed + time.perf_counter() - started,
        }
        if device.type == "mps":
            checkpoint["mps_rng"] = torch.mps.get_rng_state()
        save_weights(folder / "last.pt", checkpoint)
        if epoch == best_epoch:
            save_weights(folder / "best.pt", checkpoint)
        write_json(
            folder / "progress.json",
            {
                "updated_at": now(),
                "epoch": epoch,
                "best_epoch": best_epoch,
                "validation_macro_f1": best,
            },
        )
        print(
            f'{language} {kind} seed {seed} epoch {epoch}: validation F1 {vm["macro_f1"]:.4f}',
            flush=True,
        )
    training_seconds = elapsed + time.perf_counter() - started
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    evaluator.load_state_dict(saved["model_state"])
    measured, logits, seconds = score(
        evaluator, rows, index, validation, mean, scale, weights
    )
    probabilities = torch.softmax(torch.from_numpy(logits), 1).numpy()
    predictions = [
        {
            "clip_id": rows[int(i)]["clip_id"],
            "speaker_id": rows[int(i)]["speaker_id"],
            "reference": rows[int(i)]["label"],
            "prediction": LABELS[int(p.argmax())],
            **{f"p_{label}": float(v) for label, v in zip(LABELS, p)},
        }
        for i, p in zip(validation, probabilities)
    ]
    write_csv(folder / "validation_predictions.csv", predictions)
    write_csv(
        folder / "history.csv",
        [
            {
                "epoch": r["epoch"],
                **{
                    f"{s}_{m}": r[s][m]
                    for s in ("train", "validation")
                    for m in ("loss", "unweighted_loss", "accuracy", "macro_f1", "uar")
                },
            }
            for r in history
        ],
    )
    history_figure(history, best_epoch, folder / "learning_curves")
    confusion_figure(measured["confusion_matrix"], folder / "validation_confusion")
    confusion_figure(
        measured["confusion_matrix"], folder / "validation_confusion_normalised", True
    )
    result = {
        "identity": identity,
        "status": "completed" if epoch_limit is None else "technical_smoke",
        "finished_at": now(),
        "history": history,
        "best_epoch": best_epoch,
        "metrics": measured,
        "training_clips": len(training),
        "validation_clips": len(validation),
        "training_seconds": training_seconds,
        "head_inference_seconds": seconds,
        "best_checkpoint_sha256": sha256(folder / "best.pt"),
        "last_checkpoint_sha256": sha256(folder / "last.pt"),
        "run": relative(folder),
    }
    write_json(folder / "run.json", result)
    return result
