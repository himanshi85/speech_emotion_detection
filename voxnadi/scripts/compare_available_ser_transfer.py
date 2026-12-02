"""Compare WavLM transfer protocols on the available historical splits."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from abi.common import LABELS, fingerprint, now, read_json, sha256, write_csv, write_json
from abi.figures import save
from expanded_ser_data import HISTORY, historic_rows
from run_expanded_ser import AVAILABLE, ArchivedFeatures, model_runs, saved_logits, score_predictions


class PooledCache(ArchivedFeatures):
    def __init__(self, extractors):
        self.kind = "wavlm"
        self.extractors = extractors
        self.identity = {"pooled_archived_features": {key: extractor.identity for key, extractor in extractors.items()}}

    def read(self, rows):
        by_language = {language: [row for row in rows if row["language"] == language]
                       for language in self.extractors}
        features = {row["clip_id"]: item for language, group in by_language.items() if group
                    for row, item in zip(group, self.extractors[language].read(group))}
        return [features[r["clip_id"]] for r in rows]


def compare() -> dict:
    extractors = {language: ArchivedFeatures("wavlm", language) for language in HISTORY}
    if len({item.identity["definition_id"] for item in extractors.values()}) != 1:
        raise ValueError("The archived language caches use different encoder definitions")
    all_rows = historic_rows()
    rows = {lang: [row for row in all_rows if row["language"] == lang] for lang in HISTORY}
    primary = {lang: read_json(AVAILABLE / "validation" / lang / "wavlm.json")["runs"] for lang in HISTORY}
    torch.set_num_threads(2)
    scope = "Exploratory WavLM comparisons on previously scored archives"
    directory = AVAILABLE / "transfer"
    pooled_rows = [row for row in all_rows if row["split"] in {"train", "validation"}]
    method_id = sha256(Path(__file__))
    pooled = model_runs("all", fingerprint([pooled_rows, method_id]), pooled_rows, PooledCache(extractors),
                        condition="pooled-available", study=AVAILABLE)
    en_initial = {entry["seed"]: AVAILABLE / entry["run"] / "best.pt" for entry in primary["en"]}
    adapted = {}
    for language in ("hi", "gu"):
        development = [row for row in rows[language] if row["split"] in {"train", "validation"}]
        adapted[language] = model_runs(language, fingerprint([rows[language], method_id]), development,
                                       extractors[language], condition="english-adapted-available",
                                       initial_paths=en_initial, study=AVAILABLE)
    seal = {"scope": scope, "source_only": primary, "adapted": adapted, "pooled": pooled}
    seal_path = directory / "validation_seal.json"
    if seal_path.exists() and read_json(seal_path) != seal:
        raise ValueError("The exploratory transfer study is sealed")
    write_json(seal_path, seal)
    summary = []
    for target in HISTORY:
        test = [row for row in rows[target] if row["split"] == "test"]
        features = extractors[target].read(test)
        conditions = {f"{source}-only": records for source, records in primary.items()}
        conditions["pooled"] = pooled
        if target in adapted:
            conditions["english-adapted"] = adapted[target]
        for method, entries in conditions.items():
            for run in entries:
                folder = AVAILABLE / run["run"]
                if sha256(folder / "best.pt") != run["checkpoint_sha256"]:
                    raise ValueError(f"Transfer weight checksum changed for {folder}")
                logits, seconds = saved_logits("wavlm", folder, features)
                scores = softmax(logits / run["temperature"], axis=1)
                predictions = []
                for clip, values in zip(test, scores):
                    label = LABELS[values.argmax()]
                    predictions.append({"clip_id": clip["clip_id"], "speaker_id": clip["speaker_id"],
                                        "reference": clip["label"], "prediction": label,
                                        "calibrated": label if values.max() >= run["threshold"] else "unknown",
                                        **{f"p_{name}": float(p) for name, p in zip(LABELS, values)}})
                output = directory / target / method / str(run["seed"])
                score = score_predictions(predictions)
                selective = score_predictions(predictions, selective=True)
                write_csv(output / "predictions.csv", predictions)
                write_json(output / "metrics.json", {"argmax": score, "selective": selective, "head_seconds": seconds,
                                                      "run": run["run"]})
                summary.append({"target": target, "method": method, "seed": run["seed"], "macro_f1": score["macro_f1"],
                                "uar": score["uar"], "accuracy": score["accuracy"], "coverage": selective["coverage"]})
    write_csv(directory / "per_seed.csv", summary)
    grouped = defaultdict(list)
    for row in summary:
        grouped[row["target"], row["method"]].append(row["macro_f1"])
    aggregate = [{"target": target, "method": method, "macro_f1_mean": float(np.mean(values)),
                  "macro_f1_sd": float(np.std(values, ddof=1))} for (target, method), values in grouped.items()]
    write_csv(directory / "comparison.csv", aggregate)
    from matplotlib import pyplot as plt
    matrix = np.array([[np.mean(grouped[target, f"{source}-only"]) for target in HISTORY] for source in HISTORY])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white" if value > .55 else "black")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=HISTORY, yticklabels=HISTORY,
           xlabel="Historical test language", ylabel="Training language")
    fig.colorbar(im, ax=ax, label="Mean macro F1")
    save(fig, directory / "train_test_language")
    report = {"checked_at": now(), "scope": scope, "comparisons": aggregate, "scored_seed_runs": len(summary)}
    write_json(directory / "transfer.json", report)
    return report


if __name__ == "__main__":
    print(f"Recorded {compare()['scored_seed_runs']} exploratory transfer scores")
