"""Train the predeclared multilingual class-weight comparison on cached features."""
from collections import Counter
from pathlib import Path
from statistics import mean
import os

import torch

from abi.common import LABELS, fingerprint, now, read_json, sha256, write_json
from abi.features import manifest
from abi.training import train


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "artifacts/experiments/weighting-matrix-v1"
SOURCES = {
    "english": PROJECT,
    "hindi": PROJECT / "artifacts/experiments/hindi-emotion-v1",
    "gujarati": PROJECT / "artifacts/experiments/gujarati-emotion-v1",
}
# Order also specifies the tie-break in favour of the original policy.
CONDITIONS = {
    "mfcc_inverse": ("mfcc", 1.0),
    "wavlm_inverse": ("wavlm", 1.0),
    "wavlm_sqrt": ("wavlm", 0.5),
    "wavlm_uniform": ("wavlm", 0.0),
}


def audit(source: Path) -> dict:
    os.environ["ABI_ROOT"] = str(source)
    corpus = manifest()
    records = corpus["records"]
    counts = {}
    for split in sorted({row["split"] for row in records}):
        rows = [row for row in records if row["split"] == split]
        counts[split] = {
            "clips": len(rows),
            "speakers": len({row["speaker_id"] for row in rows}),
            "classes": dict(Counter(row["label"] for row in rows)),
            "speakers_per_class": {
                label: len({row["speaker_id"] for row in rows if row["label"] == label})
                for label in LABELS
            },
        }
        if set(counts[split]["classes"]) != set(LABELS):
            raise ValueError(f"Missing class in {source.name} {split}")
    for key in ("speaker_id", "decoded_sha256"):
        split_by_id = {}
        for row in records:
            if split_by_id.setdefault(row[key], row["split"]) != row["split"]:
                raise ValueError(f"{key} leakage across partitions in {source.name}")
    return counts


def input_paths(kind: str) -> tuple[str, ...]:
    return (
        "data/manifests/corpus.json",
        f"data/features/{kind}/development.json",
        f"data/features/{kind}/development.npz",
    )


def original_runs(source: Path) -> dict:
    selection = read_json(source / "artifacts/selection.json")
    return {
        (run["kind"], run["seed"]): run
        for row in selection["architectures"]
        for run_id in row["run_ids"]
        for run in [read_json(source / "artifacts/runs" / run_id / "run.json")]
    }


def verify_reproduction(source: Path, baseline: dict, candidate_root: Path, candidate: dict) -> None:
    original = source / "artifacts/runs" / baseline["run_id"] / "best.pt"
    new = candidate_root / "artifacts/runs" / candidate["run_id"] / "best.pt"
    if sha256(original) != baseline["best_checkpoint_sha256"] or candidate["history"] != baseline["history"]:
        raise ValueError(f"Baseline history or checkpoint differs for {baseline['run_id']}")
    before = torch.load(original, map_location="cpu", weights_only=True)["model_state"]
    after = torch.load(new, map_location="cpu", weights_only=True)["model_state"]
    if before.keys() != after.keys() or not all(torch.equal(before[key], after[key]) for key in before):
        raise ValueError(f"Baseline model weights differ for {baseline['run_id']}")


def train_language(language: str, source: Path, plan: dict) -> list[dict]:
    baseline = original_runs(source)
    results = []
    for condition, (kind, power) in CONDITIONS.items():
        target = OUTPUT / language / condition
        spec = read_json(source / "configs/research.json")
        if power != 1:
            spec["training"]["class_weight_power"] = power
            spec["training"]["class_weighting"] = "inverse-frequency weights raised to class_weight_power"
        write_json(target / "configs/research.json", spec)
        for name in input_paths(kind):
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_symlink():
                path.symlink_to(os.path.relpath(source / name, path.parent))
            if path.resolve() != source / name or sha256(path) != plan["inputs"][language][name]:
                raise ValueError(f"Changed input {path}")
        os.environ["ABI_ROOT"] = str(target)
        for seed in spec["training"]["seeds"]:
            run = train(kind, seed, resume=True)
            if power == 1:
                verify_reproduction(source, baseline[kind, seed], target, run)
            results.append({
                "language": language, "condition": condition, "kind": kind, "seed": seed,
                "run_id": run["run_id"], "run_dir": str((target / "artifacts/runs" / run["run_id"]).relative_to(OUTPUT)),
                "manifest_id": run["manifest_id"], "split_id": run["split_id"],
                "definition_id": run["definition_id"], "best_epoch": run["best_epoch"],
                "checkpoint_sha256": run["best_checkpoint_sha256"],
                "validation_macro_f1": run["best_validation_macro_f1"],
                "baseline_reproduced": power == 1,
            })
        print(f"{language} {condition} completed", flush=True)
    return results


def main() -> None:
    plan = {
        "experiment_id": OUTPUT.name,
        "conditions": {name: {"model": kind, "weight_power": power} for name, (kind, power) in CONDITIONS.items()},
        "selection_metric": "mean validation macro F1 across seeds, comparing WavLM weighting policies",
        "tie_break_order": [name for name in CONDITIONS if name.startswith("wavlm")],
        "scope": "Use the original speaker partitions. Evaluate every condition after sealing validation selection. Published benchmark partitions are replayed.",
        "counts": {language: audit(source) for language, source in SOURCES.items()},
        "inputs": {
            language: {name: sha256(source / name) for name in sorted(set(
                (*input_paths("mfcc"), *input_paths("wavlm"), "configs/research.json", "artifacts/selection.json")
            ))}
            for language, source in SOURCES.items()
        },
    }
    existing = read_json(OUTPUT / "plan.json")
    if existing and existing != plan:
        raise ValueError("Experiment plan or inputs changed. Use a new experiment ID.")
    write_json(OUTPUT / "plan.json", plan)
    if (OUTPUT / "seal.json").exists():
        print("Validation selection already sealed.", flush=True)
        return
    runs = [row for language, source in SOURCES.items() for row in train_language(language, source, plan)]
    selected = {}
    for language in SOURCES:
        scores = {
            condition: mean(row["validation_macro_f1"] for row in runs
                            if row["language"] == language and row["condition"] == condition)
            for condition in plan["tie_break_order"]
        }
        selected[language] = {"condition": max(scores, key=scores.get), "validation_macro_f1": scores}
    seal = {"sealed_at": now(), "plan_id": fingerprint(plan), "selected": selected, "runs": runs}
    write_json(OUTPUT / "seal.json", {**seal, "seal_id": fingerprint(seal)})
    print(selected, flush=True)


if __name__ == "__main__":
    main()
