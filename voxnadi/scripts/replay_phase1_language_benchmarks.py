"""Verify the original Hindi and Gujarati heads for the Phase I evidence pack."""
import argparse
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from abi.common import LABELS, now, read_json, sha256, write_csv, write_json
from abi.features import load_cache
from abi.training import load_model, metrics

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "artifacts/experiments/weighting-matrix-v1/evaluation.json"


def run_language(language, published):
    root = ROOT / f"artifacts/experiments/{language}-emotion-v1"
    os.environ["ABI_ROOT"] = str(root)
    selection = read_json(root / "artifacts/selection.json")
    for name, digest in published["heldout_cache_sha256"][language].items():
        if sha256(root / "data/features" / name) != digest:
            raise ValueError(f"Held-out cache checksum differs: {language} {name}")
    results, examples = [], []
    for family in selection["architectures"]:
        kind = family["kind"]
        values, info = load_cache(kind, heldout=True)
        rows = info["records"]
        if any(row["split"] != "test" for row in rows):
            raise ValueError("Only the original test partition is expected")
        target = np.array([LABELS.index(row["label"]) for row in rows])
        for run_id in family["run_ids"]:
            path = root / "artifacts/runs" / run_id
            metadata = read_json(path / "run.json")
            model, checkpoint = load_model(run_id)
            digest = sha256(path / "best.pt")
            if (digest != metadata["best_checkpoint_sha256"]
                    or checkpoint["epoch"] != metadata["best_epoch"]
                    or checkpoint["split_id"] != info["split_id"]
                    or any(checkpoint["identity"][k] != info[k] for k in ("manifest_id", "definition_id"))):
                raise ValueError(f"Run identity mismatch: {run_id}")
            with torch.inference_mode():
                x = (torch.from_numpy(values) - checkpoint["mean"]) / checkpoint["scale"]
                scores = model(x).softmax(dim=1).numpy()
            pred = scores.argmax(axis=1)
            result = metrics(target, pred)
            sealed = next(row for row in published["results"] if row["language"] == language
                          and row.get("run_id") == run_id and row["split"] == "test"
                          and row["condition"] == f"{kind}_inverse")
            if any(result[k] != sealed[k] for k in ("accuracy", "macro_f1", "uar", "confusion_matrix", "classification_report")):
                raise ValueError(f"Replay does not match the sealed scores: {run_id}")
            results.append({"language": language, "kind": kind, "seed": metadata["seed"],
                            "best_epoch": metadata["best_epoch"], "run_id": run_id, "checkpoint_sha256": digest,
                            "test_speakers": len({row["speaker_id"] for row in rows}), "test_clips": len(rows), **result})
            if run_id == selection["deployment_run_id"] and kind == "wavlm":
                if digest != selection["checkpoint_sha256"]:
                    raise ValueError("Language study selection checksum differs")
                # First matching case in frozen cache order; anonymous identifiers
                # disclose neither corpus clip IDs nor any speech content.
                for case, mask in (("first_correct", pred == target), ("first_error", pred != target)):
                    index = int(np.flatnonzero(mask)[0])
                    examples.append({"language": language, "case": case, "run_id": run_id,
                                     "reference": LABELS[target[index]], "prediction": LABELS[pred[index]],
                                     **{label: float(scores[index, j]) for j, label in enumerate(LABELS)}})
    return results, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    published = read_json(MATRIX)
    results, examples = [], []
    for language in ("hindi", "gujarati"):
        checked, cases = run_language(language, published)
        results.extend(checked)
        examples.extend(cases)
    assert len(results) == 12 and len(examples) == 4
    aggregates, classes = [], []
    for language in ("hindi", "gujarati"):
        for kind in ("mfcc", "wavlm"):
            group = [r for r in results if (r["language"], r["kind"]) == (language, kind)]
            assert sorted(r["seed"] for r in group) == [42, 43, 44]
            row = {k: group[0][k] for k in ("language", "kind", "test_clips", "test_speakers")}
            for key in ("macro_f1", "uar", "accuracy"):
                vals = [r[key] for r in group]
                row.update({f"{key}_mean": mean(vals), f"{key}_sd": stdev(vals)})
            aggregates.append(row)
    for r in results:
        for label in LABELS:
            classes.append({**{k: r[k] for k in ("language", "kind", "seed")}, "label": label, **r["classification_report"][label]})
    write_csv(out / "language_replay_summary.csv", aggregates)
    write_csv(out / "language_replay_per_class.csv", classes)
    write_csv(out / "anonymous_clip_examples.csv", examples)
    write_json(out / "language_replay.json", {"checked_at": now(), "scope": "Replay of original held-out clip benchmarks using frozen features; no training or selection",
                                             "comparison_sha256": sha256(MATRIX), "results": results})
    print("Replayed 12 checkpoints: all aggregate metrics, class metrics and confusion counts matched.")


if __name__ == "__main__":
    main()
