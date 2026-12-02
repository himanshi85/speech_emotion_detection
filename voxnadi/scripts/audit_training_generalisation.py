"""Replay the saved best and final WavLM heads on validation only."""
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from abi.common import LABELS, now, read_json, sha256, write_json
from abi.features import load_cache
from abi.training import EmotionHead, metrics


PROJECT = Path(__file__).resolve().parents[1]
MATRIX = PROJECT / "artifacts/experiments/weighting-matrix-v1"
REPORT = PROJECT / "artifacts/verification/training_generalisation_review.json"
ORIGINAL = {
    "english": PROJECT,
    "hindi": PROJECT / "artifacts/experiments/hindi-emotion-v1",
    "gujarati": PROJECT / "artifacts/experiments/gujarati-emotion-v1",
}


def replay(path, expected_epoch, run, x, y, info):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if (saved["epoch"] != expected_epoch or saved["run_id"] != run["run_id"]
            or saved["split_id"] != info["split_id"]
            or any(saved["identity"][k] != info[k] for k in ("manifest_id", "definition_id"))):
        raise ValueError(f"Checkpoint identity differs for {path}")
    model = EmotionHead(saved["input_size"])
    model.load_state_dict(saved["model_state"])
    model.eval()
    with torch.inference_mode():
        logits = model((x - saved["mean"]) / saved["scale"])
        scores = logits.softmax(dim=1)
        nll = F.cross_entropy(logits, y, reduction="none")
        weighted_loss = F.cross_entropy(logits, y, weight=saved["class_weights"]).item()
    confidence, predicted = scores.max(dim=1)
    measured = metrics(y.numpy(), predicted.numpy(), weighted_loss)
    row = next(row for row in run["history"] if row["epoch"] == expected_epoch)
    keys = ("loss", "accuracy", "macro_f1")
    if any(not np.isclose(measured[k], row["validation"][k], rtol=0, atol=1e-6) for k in keys):
        raise ValueError(f"Replay does not match saved validation history for {path}")
    return {
        "epoch": expected_epoch,
        "checkpoint_sha256": sha256(path),
        "train": {k: row["train"][k] for k in keys},
        "validation": {k: measured[k] for k in keys},
        "validation_unweighted_nll": nll.mean().item(),
        "validation_class_balanced_nll": torch.stack([nll[y == i].mean() for i in range(len(LABELS))]).mean().item(),
    }, predicted, confidence, nll


def main():
    torch.set_num_threads(4)
    seal = read_json(MATRIX / "seal.json")
    plan = read_json(MATRIX / "plan.json")
    selection = read_json(PROJECT / "artifacts/selection.json")
    runs = []
    for language in ("english", "hindi", "gujarati"):
        root = MATRIX / language / "wavlm_inverse"
        os.environ["ABI_ROOT"] = str(root)
        inputs = {p: digest for p, digest in plan["inputs"][language].items()
                  if p.startswith("data/features/wavlm/") or p == "data/manifests/corpus.json"}
        if len(inputs) != 3 or any(sha256(root / p) != digest for p, digest in inputs.items()):
            raise ValueError(f"Frozen development inputs differ for {language}")
        features, info = load_cache("wavlm")
        validation = [row for row in info["records"] if row["split"] == "validation"]
        x = torch.from_numpy(features[np.array([row["split"] == "validation" for row in info["records"]])])
        y = torch.tensor([LABELS.index(row["label"]) for row in validation])
        for run_record in seal["runs"]:
            if run_record["language"] != language or run_record["condition"] != "wavlm_inverse":
                continue
            folder = MATRIX / run_record["run_dir"]
            run = read_json(folder / "run.json")
            best, best_pred, best_conf, best_nll = replay(folder / "best.pt", run["best_epoch"], run, x, y, info)
            last, last_pred, last_conf, last_nll = replay(folder / "last.pt", run["history"][-1]["epoch"], run, x, y, info)
            if best["checkpoint_sha256"] != run_record["checkpoint_sha256"]:
                raise ValueError(f"Best checkpoint does not match the experiment seal for {folder}")
            original = ORIGINAL[language] / "artifacts/runs" / run["run_id"]
            original_meta = read_json(original / "run.json")
            original_hash = sha256(original / "best.pt")
            is_deployed = language == "english" and run["run_id"] == selection["deployment_run_id"]
            if (original_meta["history"] != run["history"]
                    or original_hash != original_meta["best_checkpoint_sha256"]
                    or (is_deployed and original_hash != selection["checkpoint_sha256"])):
                raise ValueError(f"Original baseline does not match for {original}")
            original_best = torch.load(original / "best.pt", weights_only=True, map_location="cpu")
            replay_best = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
            for key in ("mean", "scale", "class_weights"):
                if not torch.equal(original_best[key], replay_best[key]):
                    raise ValueError(f"Baseline {key} differs for {original}")
            before, after = original_best["model_state"], replay_best["model_state"]
            if before.keys() != after.keys() or any(not torch.equal(before[k], after[k]) for k in before):
                raise ValueError(f"Best model tensors differ for {original}")
            both_wrong = best_pred.ne(y) & last_pred.ne(y)
            runs.append({
                "language": language,
                "seed": run["seed"],
                "run": str(folder.relative_to(PROJECT)),
                "validation_clips": len(validation),
                "validation_speakers": len({row["speaker_id"] for row in validation}),
                "original_best_checkpoint_sha256": original_hash,
                "original_best_tensors_and_epoch_history_matched": True,
                "selected_for_local_app": is_deployed,
                "best": best,
                "last": last,
                "wrong_at_both_epochs": {
                    "clips": int(both_wrong.sum().item()),
                    "best_mean_top_score": best_conf[both_wrong].mean().item() if both_wrong.any() else None,
                    "last_mean_top_score": last_conf[both_wrong].mean().item() if both_wrong.any() else None,
                    "best_mean_reference_nll": best_nll[both_wrong].mean().item() if both_wrong.any() else None,
                    "last_mean_reference_nll": last_nll[both_wrong].mean().item() if both_wrong.any() else None,
                },
            })
    if len(runs) != 9:
        raise ValueError("Expected three saved runs in each language")
    write_json(REPORT, {
        "checked_at": now(),
        "scope": "Replay on existing validation features only; no fitting, model selection, or benchmark inference.",
        "sealed_experiment": str((MATRIX / "seal.json").relative_to(PROJECT)),
        "seal_sha256": sha256(MATRIX / "seal.json"),
        "runs": runs,
    })
    print(f"Matched both epochs to saved validation metrics in all {len(runs)} runs: {REPORT}")


if __name__ == "__main__":
    main()
