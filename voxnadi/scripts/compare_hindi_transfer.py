"""Score the frozen English and Hindi WavLM heads on the same sealed Hindi test."""
from pathlib import Path

import numpy as np
import torch

from abi.common import LABELS, location, now, read_json, sha256, write_csv, write_json
from abi.evaluation import validate_selection
from abi.features import load_cache
from abi.training import EmotionHead, metrics


def compare() -> None:
    project = Path(__file__).resolve().parents[1]
    if location() != project / "artifacts/experiments/hindi-emotion-v1":
        raise ValueError("Set ABI_ROOT to the Hindi experiment")
    selection = validate_selection()
    latest = read_json(location("artifacts/evaluations/latest.json"))
    if not latest or latest["selection_id"] != selection["selection_id"]:
        raise ValueError("Complete the sealed Hindi evaluation first")
    output = location(latest["path"]).parent
    if (output / "english_transfer_comparison.json").exists():
        return

    x, info = load_cache("wavlm", heldout=True)
    rows = info["records"]
    if {row["split"] for row in rows} != {"test"}:
        raise ValueError("Expected only the Hindi test partition")
    english = read_json(project / "artifacts/selection.json")
    hindi_wavlm = next(arch for arch in selection["architectures"] if arch["kind"] == "wavlm")
    hindi_run = next(run for run in hindi_wavlm["run_ids"] if run.startswith("wavlm_seed42_"))
    y = np.array([LABELS.index(row["label"]) for row in rows])
    comparisons = {}
    predictions = [{"clip_id": row["clip_id"], "speaker_id": row["speaker_id"],
                    "true_label": row["label"]} for row in rows]
    for language, root, run_id in (
        ("english", project, english["deployment_run_id"]),
        ("hindi", location(), hindi_run),
    ):
        path = root / "artifacts/runs" / run_id / "best.pt"
        digest = sha256(path)
        expected = (english["checkpoint_sha256"] if language == "english"
                    else read_json(path.parent / "run.json")["best_checkpoint_sha256"])
        if digest != expected:
            raise ValueError("A frozen comparison checkpoint changed")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["kind"] != "wavlm" or saved["labels"] != list(LABELS)
                or saved["feature_definition"] != info["definition"]):
            raise ValueError("The test features and comparison checkpoint disagree")
        model = EmotionHead(saved["input_size"])
        model.load_state_dict(saved["model_state"])
        model.eval()
        with torch.inference_mode():
            scores = model((torch.from_numpy(x) - saved["mean"]) / saved["scale"])
            predicted = scores.argmax(dim=1).numpy()
        comparisons[language] = {"run_id": run_id, "checkpoint_sha256": digest,
                                 **metrics(y, predicted)}
        for item, label in zip(predictions, predicted):
            item[f"{language}_prediction"] = LABELS[int(label)]

    write_csv(output / "english_transfer_predictions.csv", predictions)
    write_json(output / "english_transfer_comparison.json", {
        "created_at": now(), "manifest_id": info["manifest_id"], "selection_id": selection["selection_id"],
        "split": "test", "examples": len(rows), "speakers": len({row["speaker_id"] for row in rows}),
        "decision_rule": "four-class argmax", "results": comparisons,
    })
    print({language: result["macro_f1"] for language, result in comparisons.items()})


if __name__ == "__main__":
    compare()
