"""Train and evaluate eight model families on the complete accepted collection."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from abi.common import (
    LABELS,
    fingerprint,
    now,
    read_json,
    sha256,
    write_csv,
    write_json,
)
from full_ser_common import (
    COLLECTION,
    MODELS,
    NAMES,
    PROJECT,
    ROOT,
    SEQUENCE,
    SPEC,
    SPEC_PATH,
    checkpoint,
    heavy_stage,
    prepare,
    relative,
    rows_for,
    snapshot_sources,
    verify_sources,
)

SOURCES = [
    Path(__file__),
    SPEC_PATH,
    PROJECT / "scripts/full_ser_common.py",
    PROJECT / "scripts/full_ser_features.py",
    PROJECT / "scripts/full_ser_hf_runtime.py",
    PROJECT / "scripts/full_ser_temporal.py",
    PROJECT / "scripts/full_ser_temporal_model.py",
    ROOT / "resources/temporal_execution.json",
    PROJECT / "scripts/train_language_10k.py",
    PROJECT / "scripts/expanded_ser_models.py",
    PROJECT / "src/abi/features.py",
    PROJECT / "src/abi/training.py",
    PROJECT / "configs/research.json",
]


def prediction_check(path, rows, result):
    from summarise_language_10k import read_predictions, reconcile

    return reconcile(read_predictions(path), rows, result)


def validation_file(language, kind):
    return ROOT / "validation" / language / f"{kind}.json"


def import_completed(language, kind):
    if kind not in {"mfcc", "wavlm"}:
        raise ValueError("Only exact full-collection runs may be imported")
    rows = rows_for(language)
    candidates = []
    for path in (COLLECTION / "runs" / language / "above-10k" / kind).glob(
        "*/run.json"
    ):
        run = read_json(path)
        if run["status"] != "completed" or run["identity"]["records_id"] != fingerprint(
            rows
        ):
            continue
        if sha256(path.parent / "best.pt") != run["best_checkpoint_sha256"]:
            raise ValueError("Imported weight hash differs")
        prediction_check(
            path.parent / "validation_predictions.csv",
            [r for r in rows if r["split"] == "validation"],
            run["metrics"],
        )
        candidates.append(run)
    if len(candidates) != 3 or {r["identity"]["seed"] for r in candidates} != set(
        SPEC["seeds"]
    ):
        raise ValueError(f"Complete the full-input {language} {kind} runs first")
    meta = COLLECTION / "features" / language / kind / "development.json"
    info = read_json(meta)
    if info["records_id"] != fingerprint(rows):
        raise ValueError("Imported feature rows differ")
    matrix = meta.with_suffix(".npz")
    if sha256(matrix) != info["matrix_sha256"]:
        raise ValueError("Imported feature matrix differs")
    result = {
        "language": language,
        "kind": kind,
        "records_id": fingerprint(rows),
        "runs": sorted(candidates, key=lambda r: r["identity"]["seed"]),
        "feature_source": {
            "format": "dense_npz",
            "metadata": relative(meta),
            "matrix": relative(matrix),
            "matrix_sha256": info["matrix_sha256"],
        },
        "replayed": False,
        "provenance": "Previously completed runs on these exact full-collection development inputs",
    }
    write_json(validation_file(language, kind), result)
    replay_validation(language, kind)


def dense_features(language, kind, index):
    import numpy as np
    from full_ser_features import dense_matrix

    folder = ROOT / "features" / language / kind
    matrix = folder / "development.npz"
    meta = folder / "matrix.json"
    existing = read_json(meta)
    if existing:
        if (
            existing["index_id"] != index["feature_index_id"]
            or sha256(matrix) != existing["matrix_sha256"]
        ):
            raise ValueError("Dense matrix identity differs")
        with np.load(matrix, allow_pickle=False) as saved:
            values = saved["features"].copy()
        return values, existing
    values = dense_matrix(index)
    np.savez_compressed(
        matrix,
        features=values,
        clip_ids=np.array([r["clip_id"] for r in index["features"]]),
    )
    info = {
        "index_id": index["feature_index_id"],
        "identity": index["definition"],
        "matrix_sha256": sha256(matrix),
        "matrix_path": relative(matrix),
        "shape": list(values.shape),
    }
    write_json(meta, info)
    return values, info


def train_family(language, kind):
    import torch
    from full_ser_features import ensure

    rows = rows_for(language)
    completed = read_json(validation_file(language, kind))
    if (
        completed
        and completed.get("replayed")
        and completed["records_id"] == fingerprint(rows)
    ):
        if all(
            sha256(PROJECT / r["run"] / "best.pt") == r["best_checkpoint_sha256"]
            for r in completed["runs"]
        ):
            print(f"{language} {kind}: verified completed family retained", flush=True)
            return
    index = ensure(language, kind)
    torch.set_num_threads(2)
    runs = []
    if kind in SEQUENCE:
        from full_ser_temporal import train

        for seed in SPEC["seeds"]:
            runs.append(train(language, kind, seed, rows, index, SOURCES))
        source = {
            "format": "sequence_index",
            "index": relative(
                ROOT / "features" / language / "mfcc-sequence/development.json"
            ),
        }
    else:
        import train_language_10k as trainer

        values, info = dense_features(language, kind, index)
        snapshot_sources(SOURCES)
        trainer.ROOT = ROOT
        trainer.SPEC = SPEC
        trainer.SPEC_PATH = SPEC_PATH
        trainer.SOURCE_FILES = tuple(SOURCES)
        for seed in SPEC["seeds"]:
            runs.append(
                trainer.train_one(language, kind, "above-10k", seed, rows, values, info)
            )
        source = {
            "format": "dense_npz",
            "metadata": relative(ROOT / "features" / language / kind / "matrix.json"),
            "matrix": info["matrix_path"],
            "matrix_sha256": info["matrix_sha256"],
        }
    write_json(
        validation_file(language, kind),
        {
            "language": language,
            "kind": kind,
            "records_id": fingerprint(rows),
            "runs": runs,
            "feature_source": source,
            "replayed": False,
        },
    )
    replay_validation(language, kind)


def load_values(document, rows):
    import numpy as np

    source = document["feature_source"]
    if source["format"] == "dense_npz":
        path = PROJECT / source["matrix"]
        if sha256(path) != source["matrix_sha256"]:
            raise ValueError("Frozen feature matrix changed")
        with np.load(path, allow_pickle=False) as saved:
            if list(saved["clip_ids"]) != [r["clip_id"] for r in rows]:
                raise ValueError("Feature order changed")
            return saved["features"].copy()
    return read_json(PROJECT / source["index"])


def replay_validation(language, kind):
    import numpy as np
    import torch
    from expanded_ser_models import build_model

    document = read_json(validation_file(language, kind))
    rows = rows_for(language)
    values = load_values(document, rows)
    mask = np.array([r["split"] == "validation" for r in rows])
    indexes = np.flatnonzero(mask)
    references = [r for r in rows if r["split"] == "validation"]
    replays = []
    if kind in SEQUENCE:
        from full_ser_temporal import statistics

        expected_stats = statistics(rows, values)
    else:
        from abi.training import fit_statistics

        labels = np.array([LABELS.index(r["label"]) for r in rows])
        expected_stats = fit_statistics(values, labels, ~mask)
    for run in document["runs"]:
        folder = PROJECT / run["run"]
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if sha256(folder / "best.pt") != run["best_checkpoint_sha256"]:
            raise ValueError("Best weight hash differs")
        if saved["identity"]["records_id"] != fingerprint(rows):
            raise ValueError("Training inputs differ")
        for name, expected in zip(("mean", "scale", "class_weights"), expected_stats):
            if not np.array_equal(saved[name].numpy(), expected):
                raise ValueError("Training-only normalisation or class weights differ")
        model = build_model(kind, saved["input_size"])
        model.load_state_dict(saved["model_state"])
        if kind in SEQUENCE:
            from full_ser_temporal import score

            measured, logits, _ = score(
                model,
                rows,
                values,
                indexes,
                saved["mean"].numpy(),
                saved["scale"].numpy(),
                saved["class_weights"],
            )
        else:
            from train_language_10k import score

            transformed = torch.from_numpy(
                (values[mask] - saved["mean"].numpy()) / saved["scale"].numpy()
            )
            measured, logits, _ = score(
                model,
                transformed,
                torch.tensor([LABELS.index(r["label"]) for r in references]),
                saved["class_weights"],
            )
        for metric in ("accuracy", "macro_f1", "uar", "loss", "unweighted_loss"):
            if not np.isclose(measured[metric], run["metrics"][metric], atol=1e-6):
                raise ValueError("Best-epoch replay differs")
        count = prediction_check(
            folder / "validation_predictions.csv", references, run["metrics"]
        )
        from summarise_language_10k import read_predictions

        predictions = read_predictions(folder / "validation_predictions.csv")
        actual = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        saved_probabilities = np.asarray(
            [[float(p[f"p_{label}"]) for label in LABELS] for p in predictions]
        )
        difference = float(np.abs(actual - saved_probabilities).max())
        if not np.allclose(actual, saved_probabilities, atol=1e-6, rtol=1e-6):
            raise ValueError("Replayed per-recording class scores differ")
        if [LABELS[int(i)] for i in actual.argmax(1)] != [
            p["prediction"] for p in predictions
        ]:
            raise ValueError("Replayed per-recording decisions differ")
        replays.append(
            {
                "seed": run["identity"]["seed"],
                "predictions_checked": count,
                "checkpoint_sha256": sha256(folder / "best.pt"),
                "maximum_probability_difference": difference,
                "per_recording_decisions_match": True,
            }
        )
    document["replayed"] = True
    document["replay"] = {"verified_at": now(), "runs": replays}
    write_json(validation_file(language, kind), document)
    checkpoint(
        f"FC2.{language}.{kind}",
        "completed",
        f"Completed and replayed three {kind} seeds on the full {language} development inputs.",
        [relative(validation_file(language, kind))],
        "Complete the remaining families, then seal validation selection.",
    )


def seal():
    summaries = []
    selected = {}
    runs = []
    for language in NAMES:
        group = []
        for kind in MODELS:
            doc = read_json(validation_file(language, kind))
            if not doc or not doc["replayed"] or len(doc["runs"]) != 3:
                raise ValueError("All 72 current-study runs are required")
            for run in doc["runs"]:
                if (
                    sha256(PROJECT / run["run"] / "best.pt")
                    != run["best_checkpoint_sha256"]
                ):
                    raise ValueError("Checkpoint changed")
            row = {"language": language, "model": kind, "seeds": 3}
            for metric in ("accuracy", "macro_f1", "uar", "loss", "unweighted_loss"):
                row[f"{metric}_mean"] = mean(r["metrics"][metric] for r in doc["runs"])
                row[f"{metric}_sd"] = stdev(r["metrics"][metric] for r in doc["runs"])
            summaries.append(row)
            group.append(row)
            runs.extend(
                {
                    "language": language,
                    "kind": kind,
                    **{k: v for k, v in r.items() if k != "history"},
                }
                for r in doc["runs"]
            )
        winner = max(group, key=lambda r: r["macro_f1_mean"])
        chosen = next(
            r
            for r in runs
            if r["language"] == language
            and r["kind"] == winner["model"]
            and r["identity"]["seed"] == 42
        )
        selected[language] = {
            "kind": winner["model"],
            "run": chosen["run"],
            "checkpoint_sha256": chosen["best_checkpoint_sha256"],
            "mean_validation_macro_f1": winner["macro_f1_mean"],
        }
    doc = {
        "collection_manifest_id": read_json(ROOT / "manifest.json")[
            "collection_manifest_id"
        ],
        "configuration_sha256": sha256(SPEC_PATH),
        "policy": SPEC["selection"],
        "summaries": summaries,
        "runs": runs,
        "selected": selected,
    }
    old = read_json(ROOT / "selection.json")
    if old and old != doc:
        raise ValueError("Final model selection is sealed")
    write_json(ROOT / "selection.json", doc)
    write_csv(ROOT / "validation/model_comparison.csv", summaries)
    checkpoint(
        "FC3",
        "completed",
        "Sealed all eight full-collection model families across all three languages and three seeds.",
        [
            relative(ROOT / "selection.json"),
            relative(ROOT / "validation/model_comparison.csv"),
        ],
        "Score reserved corpora separately using the frozen checkpoints.",
    )


def evaluate(language, kind):
    import numpy as np
    import torch
    from expanded_ser_models import build_model
    from full_ser_features import ensure, dense_matrix
    from abi.figures import confusion_figure

    rows = rows_for(language, True)
    previous = read_json(ROOT / "evaluation" / language / f"{kind}.json")
    if previous:
        expected_count = len({(r["source_id"], r["split"]) for r in rows}) * 3
        if len(previous["results"]) != expected_count:
            raise ValueError("Incomplete existing source evaluation")
        for result in previous["results"]:
            if (
                sha256(PROJECT / result["run"] / "best.pt")
                != result["checkpoint_sha256"]
            ):
                raise ValueError("Existing evaluation weight changed")
            cohort = [
                r
                for r in rows
                if (r["source_id"], r["split"]) == (result["source"], result["split"])
            ]
            prediction_check(PROJECT / result["predictions"], cohort, result["metrics"])
        print(
            f"{language} {kind}: reconciled existing evaluations retained", flush=True
        )
        return
    if kind in {"mfcc", "wavlm"}:
        metadata = COLLECTION / "features" / language / kind / "heldout.json"
        info = read_json(metadata)
        matrix = metadata.with_suffix(".npz")
        if (
            not info
            or info["records_id"] != fingerprint(rows)
            or sha256(matrix) != info["matrix_sha256"]
        ):
            raise ValueError(
                "Complete the existing full-collection reserved feature cache first"
            )
        with np.load(matrix, allow_pickle=False) as cached:
            if list(cached["clip_ids"]) != [r["clip_id"] for r in rows]:
                raise ValueError("Reserved feature order differs")
            values = cached["features"].copy()
    else:
        index = ensure(language, kind, True)
        values = index if kind in SEQUENCE else dense_matrix(index)
    entries = read_json(validation_file(language, kind))["runs"]
    results = []
    for entry in entries:
        folder = PROJECT / entry["run"]
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if sha256(folder / "best.pt") != entry["best_checkpoint_sha256"]:
            raise ValueError("Sealed weight changed")
        model = build_model(kind, saved["input_size"])
        model.load_state_dict(saved["model_state"])
        for source, split in sorted({(r["source_id"], r["split"]) for r in rows}):
            indexes = np.array(
                [
                    i
                    for i, r in enumerate(rows)
                    if (r["source_id"], r["split"]) == (source, split)
                ]
            )
            cohort = [rows[int(i)] for i in indexes]
            if kind in SEQUENCE:
                from full_ser_temporal import score

                scores, logits, seconds = score(
                    model,
                    rows,
                    values,
                    indexes,
                    saved["mean"].numpy(),
                    saved["scale"].numpy(),
                    saved["class_weights"],
                )
            else:
                from train_language_10k import score

                x = torch.from_numpy(
                    (values[indexes] - saved["mean"].numpy()) / saved["scale"].numpy()
                )
                scores, logits, seconds = score(
                    model,
                    x,
                    torch.tensor([LABELS.index(r["label"]) for r in cohort]),
                    saved["class_weights"],
                )
            probabilities = torch.softmax(torch.from_numpy(logits), 1).numpy()
            predictions = [
                {
                    "clip_id": r["clip_id"],
                    "speaker_id": r["speaker_id"],
                    "reference": r["label"],
                    "prediction": LABELS[int(p.argmax())],
                    **{f"p_{label}": float(v) for label, v in zip(LABELS, p)},
                }
                for r, p in zip(cohort, probabilities)
            ]
            dest = (
                ROOT
                / "evaluation"
                / language
                / source
                / kind
                / str(entry["identity"]["seed"])
            )
            write_csv(dest / "predictions.csv", predictions)
            prediction_check(dest / "predictions.csv", cohort, scores)
            confusion_figure(scores["confusion_matrix"], dest / "confusion")
            confusion_figure(
                scores["confusion_matrix"], dest / "confusion_normalised", True
            )
            result = {
                "language": language,
                "kind": kind,
                "seed": entry["identity"]["seed"],
                "source": source,
                "split": split,
                "clips": len(cohort),
                "speakers": len({r["speaker_id"] for r in cohort}),
                "metrics": scores,
                "head_inference_seconds": seconds,
                "timing_scope": (
                    "MFCC sequence retrieval, normalisation and classification; excludes audio decoding and feature extraction"
                    if kind in SEQUENCE
                    else "Classification on cached normalised features; excludes normalisation, audio decoding and frozen encoder"
                ),
                "run": entry["run"],
                "checkpoint_sha256": entry["best_checkpoint_sha256"],
                "predictions": relative(dest / "predictions.csv"),
            }
            write_json(dest / "metrics.json", result)
            results.append(result)
    write_json(ROOT / "evaluation" / language / f"{kind}.json", {"results": results})
    checkpoint(
        f"FC4.{language}.{kind}",
        "completed",
        f"Scored and reconciled {len(results)} {kind} source/seed evaluations in {language}.",
        [relative(ROOT / "evaluation" / language / f"{kind}.json")],
        "Complete the remaining source evaluations and aggregate final-study results.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "prepare",
            "import",
            "train",
            "train-pair",
            "seal",
            "evaluate",
            "evict",
        ),
    )
    parser.add_argument("--language", choices=NAMES)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--heldout", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
        return
    if args.command == "seal":
        seal()
        return
    if not args.language:
        parser.error("--language is required")
    if args.command == "train-pair":
        with heavy_stage(args.language, "full_collection_temporal_pair"):
            import torch
            from threadpoolctl import threadpool_limits
            from full_ser_features import evict_sequence

            torch.set_num_threads(2)
            with threadpool_limits(limits=4):
                for kind in ("cnn-mfcc", "cnn-bilstm-attention"):
                    train_family(args.language, kind)
                evict_sequence(args.language)
        return
    if args.command == "evict":
        from full_ser_features import evict_sequence

        evict_sequence(args.language, args.heldout)
        return
    if not args.model:
        parser.error("--model is required")
    with heavy_stage(args.language, f"full_collection_{args.command}_{args.model}"):
        import torch
        from threadpoolctl import threadpool_limits

        torch.set_num_threads(2)
        with threadpool_limits(limits=4):
            if args.command == "import":
                import_completed(args.language, args.model)
            elif args.command == "train":
                train_family(args.language, args.model)
            else:
                evaluate(args.language, args.model)


if __name__ == "__main__":
    main()
