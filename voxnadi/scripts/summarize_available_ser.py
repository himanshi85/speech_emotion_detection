"""Assemble measured evidence from the eight-family available-data study."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from abi.common import read_json, sha256, write_csv, write_json
from abi.figures import save
from expanded_ser_data import EXPERIMENT, LABELS, PROJECT, historic_rows
from expanded_ser_models import KINDS
from run_expanded_ser import AVAILABLE, score_predictions


LANGUAGES = {"en": "English", "hi": "Hindi", "gu": "Gujarati"}


def read_table(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def build_summary() -> dict:
    history = historic_rows()
    datasets = []
    for lang, language in LANGUAGES.items():
        for split in ("train", "validation", "test", "external_test"):
            for label in LABELS:
                matching = [r for r in history if r["language"] == lang and r["split"] == split and r["label"] == label]
                if matching or split != "external_test":
                    datasets.append({"language": language, "split": split, "class": label,
                                     "clips": len(matching), "speakers": len({r["speaker_id"] for r in matching})})
    comparisons, runs = [], []
    for lang, language in LANGUAGES.items():
        for split in ("test", "external_test"):
            folder = AVAILABLE / "evaluation" / lang / split
            result = read_json(folder / "evaluation.json")
            if result is None:
                continue
            for entry in result["results"]:
                if entry["kind"] == "majority":
                    predictions = folder / "majority/predictions.csv"
                else:
                    predictions = folder / entry["condition"] / entry["kind"] / str(entry["seed"]) / "predictions.csv"
                    if sha256(AVAILABLE / entry["run"] / "best.pt") != entry["checkpoint_sha256"]:
                        raise ValueError(f"Checkpoint changed: {entry['run']}")
                    runs.append({"language": lang, "split": split, "kind": entry["kind"], "seed": entry["seed"],
                                 "validation_macro_f1": entry["validation_macro_f1"], "macro_f1": entry["macro_f1"],
                                 "best_epoch": entry["best_epoch"], "training_seconds": entry["training_seconds"],
                                 "test_examples": entry["examples"], "coverage": entry["selective"]["coverage"],
                                 "predictions": predictions.relative_to(PROJECT).as_posix(),
                                 "predictions_sha256": sha256(predictions)})
                recalculated = score_predictions(read_table(predictions))
                for key in ("accuracy", "macro_f1", "uar", "confusion_matrix"):
                    if recalculated[key] != entry[key]:
                        raise ValueError(f"Independent file read did not reconcile {key}: {predictions}")
            comparisons.extend({"language": language, "split": split, **r}
                               for r in read_table(folder / "model_comparison.csv"))
    test_runs = [r for r in runs if r["split"] == "test"]
    counts = {lang: sum(r["language"] == lang for r in test_runs) for lang in LANGUAGES}
    ready = all({(r["kind"], r["seed"]) for r in test_runs if r["language"] == lang} ==
                {(model, seed) for model in KINDS for seed in (42, 43, 44)} and counts[lang] == 24
                for lang in LANGUAGES)
    summary = {"scope": "Exploratory comparison on archived actor-disjoint datasets and historical tests",
               "completed_primary_runs": sum(counts.values()), "runs_per_language": counts,
               "complete": ready, "datasets": datasets, "comparisons": comparisons, "runs": runs}
    output = AVAILABLE / "summary"
    write_json(output / "summary.json", summary)
    write_csv(output / "dataset_distribution.csv", datasets)
    write_csv(output / "model_comparison.csv", comparisons)
    write_csv(output / "run_index.csv", runs)
    plot(summary, output)
    return summary


def plot(summary, output):
    from matplotlib import pyplot as plt

    colors = ("#194b89", "#527aaa", "#91abc7")
    for measure, label, filename in (("clips", "Clips", "dataset_distribution"),
                                      ("speakers", "Distinct speakers per class", "speaker_distribution")):
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), layout="constrained")
        for ax, language in zip(axes, LANGUAGES.values()):
            for i, split in enumerate(("train", "validation", "test")):
                entries = [r for r in summary["datasets"] if r["language"] == language and r["split"] == split]
                ax.bar(np.arange(4) + (i - 1) * .25, [r[measure] for r in entries], .25,
                       label=split, color=colors[i])
            ax.set(xticks=np.arange(4), xticklabels=LABELS, title=language, ylabel=label)
            ax.tick_params(axis="x", rotation=28)
        axes[-1].legend()
        save(fig, output / filename)

    if not summary["comparisons"]:
        return
    models = [model for model in (*KINDS, "majority")
              if any(row["model"] == model for row in summary["comparisons"])]
    fig, ax = plt.subplots(figsize=(11, 4.1), layout="constrained")
    x = np.arange(len(models))
    for i, language in enumerate(LANGUAGES.values()):
        measured = {r["model"]: r for r in summary["comparisons"] if r["language"] == language and r["split"] == "test"}
        means = [float(measured[m]["macro_f1_mean"]) if m in measured else np.nan for m in models]
        deviations = [float(measured[m]["macro_f1_sd"] or 0) if m in measured else 0 for m in models]
        ax.bar(x + (i - 1) * .25, means, .25, yerr=deviations, capsize=2, color=colors[i], label=language)
    names = {"mfcc": "MFCC", "cnn-mfcc": "CNN\nMFCC", "cnn-bilstm-attention": "CNN–BiLSTM\nattention",
             "hubert": "HuBERT", "xls-r": "XLS-R", "wavlm": "WavLM", "beats": "BEATs", "emotion2vec": "emotion2vec+",
             "majority": "Majority"}
    ax.set(ylabel="Macro F1 on historical test", ylim=(0, 1), xticks=x, xticklabels=[names[m] for m in models])
    ax.legend()
    save(fig, output / "model_comparison")


if __name__ == "__main__":
    result = build_summary()
    print(f"Verified {result['completed_primary_runs']} of 72 exploratory primary results")
