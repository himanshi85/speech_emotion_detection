"""Score the neutral-only reference on the sealed Gujarati test."""
import numpy as np

from abi.common import LABELS, location, now, read_json, write_json
from abi.evaluation import validate_selection
from abi.features import manifest
from abi.training import metrics


def main() -> None:
    corpus = manifest()
    if corpus.get("experiment_id") != "gujarati-emotion-v1":
        raise ValueError("Set ABI_ROOT to the Gujarati experiment")
    selection = validate_selection()
    latest = read_json(location("artifacts/evaluations/latest.json"))
    if not latest or latest["selection_id"] != selection["selection_id"]:
        raise ValueError("Complete the frozen Gujarati evaluation first")
    output = location(latest["path"]).with_name("neutral_baseline.json")
    if output.is_file():
        return
    rows = [row for row in corpus["records"] if row["split"] == "test"]
    expected = np.array([LABELS.index(row["label"]) for row in rows])
    score = metrics(expected, np.full(len(rows), LABELS.index("neutral")))
    write_json(output, {
        "created_at": now(), "selection_id": selection["selection_id"], "manifest_id": corpus["manifest_id"],
        "decision_rule": "Predict neutral for every test clip", "examples": len(rows),
        "speakers": len({row["speaker_id"] for row in rows}), **score,
    })
    print({key: score[key] for key in ("macro_f1", "uar", "accuracy")}, flush=True)


if __name__ == "__main__":
    main()
