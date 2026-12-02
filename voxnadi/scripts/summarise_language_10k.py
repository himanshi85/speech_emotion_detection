"""Reconcile enlarged-study predictions and produce thesis-ready comparison evidence."""
from __future__ import annotations

from collections import Counter
import csv
from math import ceil
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from abi.common import LABELS, fingerprint, now, read_json, sha256, write_csv, write_json
from abi.figures import save
from abi.training import EmotionHead, fit_statistics
from train_language_10k import ROOT, PROJECT, SPEC, SPEC_PATH, NAMES, CONDITIONS, MODELS, score


def read_predictions(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def fixed_features(language, kind):
    rows = read_json(ROOT / "development" / f"{language}.json")["records"]
    folder = ROOT / "features" / language / kind
    info = read_json(folder / "development.json")
    path = folder / "development.npz"
    if info["records_id"] != fingerprint(rows) or info["matrix_sha256"] != sha256(path):
        raise ValueError("Frozen feature matrix differs")
    with np.load(path, allow_pickle=False) as archive:
        if list(archive["clip_ids"]) != [r["clip_id"] for r in rows]:
            raise ValueError("Feature recording order differs")
        values = archive["features"].copy()
    if values.shape != (len(rows), 80 if kind == "mfcc" else 768) or not np.isfinite(values).all():
        raise ValueError("Invalid fixed feature matrix")
    return rows, values, info


def reconcile(predictions, expected_rows, reported):
    if [r["clip_id"] for r in predictions] != [r["clip_id"] for r in expected_rows]:
        raise ValueError("Saved predictions differ from the expected recording cohort")
    matrix = np.zeros((4, 4), dtype=np.int64)
    for p, r in zip(predictions, expected_rows):
        if (p["reference"], p["speaker_id"]) != (r["label"], r["speaker_id"]):
            raise ValueError("Reference label or speaker differs")
        probabilities = np.array([float(p[f"p_{label}"]) for label in LABELS])
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1, atol=1e-6):
            raise ValueError("Invalid saved probability vector")
        if LABELS[probabilities.argmax()] != p["prediction"]:
            raise ValueError("Probability vector and hard prediction differ")
        matrix[LABELS.index(p["reference"]), LABELS.index(p["prediction"])] += 1
    support, predicted, diagonal = matrix.sum(axis=1), matrix.sum(axis=0), matrix.diagonal()
    precision = np.divide(diagonal, predicted, out=np.zeros(4), where=predicted > 0)
    recall = np.divide(diagonal, support, out=np.zeros(4), where=support > 0)
    f1 = np.divide(2 * diagonal, predicted + support, out=np.zeros(4), where=predicted + support > 0)
    for metric, value in (("accuracy", diagonal.sum() / matrix.sum()), ("macro_f1", f1.mean()), ("uar", recall.mean())):
        if not np.isclose(value, reported[metric], atol=1e-12):
            raise ValueError(f"Prediction reconciliation failed for {metric}")
    if matrix.tolist() != reported["confusion_matrix"]:
        raise ValueError("Prediction reconciliation failed for the confusion matrix")
    for i, label in enumerate(LABELS):
        report = reported["classification_report"][label]
        if not all(np.isclose(report[key], value) for key, value in
                   (("precision", precision[i]), ("recall", recall[i]), ("f1-score", f1[i]), ("support", support[i]))):
            raise ValueError("Per-emotion results differ from saved predictions")
    return len(predictions)


def verify():
    seal = read_json(ROOT / "validation/selection.json")
    if not seal or len(seal["runs"]) != 36 or seal["configuration_sha256"] != sha256(SPEC_PATH):
        raise ValueError("A complete frozen validation selection is required")
    all_rows = read_json(ROOT / "verified_manifest.json")["records"]
    counts, evidence, feature_cache = Counter(), {}, {}
    replay_max_difference = 0.
    for entry in seal["runs"]:
        identity = entry["identity"]
        language, kind, condition = (identity[k] for k in ("language", "kind", "condition"))
        key = language, kind
        if key not in feature_cache: feature_cache[key] = fixed_features(language, kind)
        rows, full, info = feature_cache[key]
        keep = [i for i, r in enumerate(rows) if condition == "above-10k" or r.get("origin") != "new"]
        cohort, x = [rows[i] for i in keep], full[keep]
        y = np.array([LABELS.index(r["label"]) for r in cohort], dtype=np.int64)
        mask = np.array([r["split"] == "train" for r in cohort])
        path = PROJECT / entry["run"]
        run = read_json(path / "run.json")
        for filename, key_name in (("best.pt", "best_checkpoint_sha256"), ("last.pt", "last_checkpoint_sha256")):
            if sha256(path / filename) != run[key_name]: raise ValueError("A training checkpoint checksum differs")
        if identity != run["identity"] or identity["records_id"] != fingerprint(cohort):
            raise ValueError("Training cohort identity differs")
        if info["matrix_sha256"] != identity["features_sha256"]:
            raise ValueError("Feature identity differs from the training run")
        if info["identity"] != identity["feature_identity"]:
            raise ValueError("Feature backend identity differs from the training run")
        for source, checksum in identity["scripts"].items():
            if sha256(PROJECT / source) != checksum: raise ValueError("Training source changed")
        saved = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        last = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
        expected_mean, expected_scale, expected_weights = fit_statistics(x, y, mask)
        for name, expected in (("mean", expected_mean), ("scale", expected_scale), ("class_weights", expected_weights)):
            if not np.array_equal(saved[name].numpy(), expected):
                raise ValueError("Normalisation or weights do not match training-only statistics")
        history = run["history"]
        chosen = max(history, key=lambda r: r["validation"]["macro_f1"])
        if chosen["epoch"] != run["best_epoch"] or saved["epoch"] != run["best_epoch"]:
            raise ValueError("Best checkpoint does not implement the selection policy")
        if last["epoch"] != history[-1]["epoch"] or (last["stale"] < SPEC["training"]["patience"] and last["epoch"] < SPEC["training"]["max_epochs"]):
            raise ValueError("Run ended before its early-stopping or epoch limit")
        model = EmotionHead(saved["input_size"]); model.load_state_dict(saved["model_state"])
        vx = torch.from_numpy((x[~mask] - expected_mean) / expected_scale)
        replay, logits, _ = score(model, vx, torch.from_numpy(y[~mask]), saved["class_weights"])
        probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        predictions_path = path / "validation_predictions.csv"
        predictions = read_predictions(predictions_path)
        expected_rows = [r for r in cohort if r["split"] == "validation"]
        counts["validation_predictions"] += reconcile(predictions, expected_rows, run["metrics"])
        actual = np.array([[float(p[f"p_{label}"]) for label in LABELS] for p in predictions])
        difference = float(np.max(np.abs(actual - probabilities)))
        replay_max_difference = max(replay_max_difference, difference)
        if difference > 1e-6: raise ValueError("Best-checkpoint probability replay differs")
        for metric in ("loss", "unweighted_loss", "accuracy", "macro_f1", "uar"):
            if not np.isclose(replay[metric], run["metrics"][metric], atol=1e-6):
                raise ValueError("Best-checkpoint metric replay differs")
        counts["training_runs"] += 1
        evidence[str(predictions_path.relative_to(PROJECT))] = sha256(predictions_path)
    evaluations = []
    for language in NAMES:
        for kind in MODELS:
            document = read_json(ROOT / "evaluation" / language / f"{kind}.json")
            if not document: raise ValueError("Finish all reserved evaluations before verification")
            results = document["results"]
            expected_groups = {(r["source_id"], r["split"]) for r in all_rows if r["language"] == language and r["split"] not in {"train", "validation"}}
            if len(results) != len(expected_groups) * 6: raise ValueError("Incomplete corpus evaluation grid")
            for result in results:
                cohort = [r for r in all_rows if r["language"] == language and (r["source_id"], r["split"]) == (result["source"], result["split"])]
                predictions = read_predictions(PROJECT / result["predictions"])
                counts["evaluation_predictions"] += reconcile(predictions, cohort, result["metrics"])
                if sha256(PROJECT / result["run"] / "best.pt") != result["checkpoint_sha256"]:
                    raise ValueError("Evaluation checkpoint differs from its seal")
                evidence[result["predictions"]] = sha256(PROJECT / result["predictions"])
                evaluations.append(result)
    baseline = read_json(ROOT / "source/pre_expansion_model_and_report.json")
    if not all(sha256(PROJECT / path) == checksum for path, checksum in baseline["files"].items()):
        raise ValueError("Pre-expansion selection or thesis changed")
    result = {"verified_at": now(), "passed": True, **dict(counts), "corpus_evaluations": len(evaluations),
              "maximum_validation_replay_probability_difference": replay_max_difference,
              "selection_sha256": sha256(ROOT / "validation/selection.json"),
              "baseline_hashes_preserved": len(baseline["files"]), "prediction_file_sha256": evidence,
              "checks": ["Training-only normalisation and weights replay", "Best/last checkpoint and source hashes",
                         "Earliest maximum validation macro F1 and stopping rule", "36 best-checkpoint validation replays",
                         "Saved predictions, confusion matrices and per-emotion scores", "Reserved source cohort membership"]}
    write_json(ROOT / "verification/training_and_results.json", result)
    return seal, evaluations, result


def aggregate(evaluations):
    summaries, emotions = [], []
    for language, source, split, condition, kind in sorted({(r["language"], r["source"], r["split"], r["condition"], r["model"]) for r in evaluations}):
        group = [r for r in evaluations if (r["language"], r["source"], r["split"], r["condition"], r["model"]) == (language, source, split, condition, kind)]
        row = {"language": language, "corpus": source, "split": split, "condition": condition, "model": kind,
               "clips": group[0]["clips"], "speakers": group[0]["speakers"]}
        for metric in ("accuracy", "macro_f1", "uar", "unweighted_loss"):
            row[f"{metric}_mean"] = mean(r["metrics"][metric] for r in group)
            row[f"{metric}_sd"] = stdev(r["metrics"][metric] for r in group)
        summaries.append(row)
        for label in LABELS:
            emotion = {k: v for k, v in row.items() if k in {"language", "corpus", "split", "condition", "model"}}
            emotion.update(emotion=label, support=group[0]["metrics"]["classification_report"][label]["support"])
            for metric in ("precision", "recall", "f1-score"):
                emotion[f"{metric}_mean"] = mean(r["metrics"]["classification_report"][label][metric] for r in group)
                emotion[f"{metric}_sd"] = stdev(r["metrics"]["classification_report"][label][metric] for r in group)
            emotions.append(emotion)
    write_csv(ROOT / "results/corpus_model_comparison.csv", summaries)
    write_csv(ROOT / "results/emotion_wise_performance.csv", emotions)
    return summaries, emotions


def figures(seal, summaries):
    from matplotlib import pyplot as plt
    colours = ("#8baecb", "#1d537e")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, layout="constrained")
    for ax, language in zip(axes, NAMES):
        for index, condition in enumerate(CONDITIONS):
            group = [next(r for r in seal["summaries"] if (r["language"], r["condition"], r["model"]) == (language, condition, kind)) for kind in MODELS]
            ax.bar(np.arange(2) + (index - .5) * .33, [r["macro_f1_mean"] for r in group], .33,
                   yerr=[r["macro_f1_sd"] for r in group], capsize=3, color=colours[index],
                   label="Previous expansion" if index == 0 else "Enlarged collection")
        ax.set_xticks(range(2), ("MFCC", "WavLM")); ax.set_title(NAMES[language]); ax.set_ylim(0, 1)
    axes[0].set_ylabel("Validation macro F1 (mean ± SD, three seeds)")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=9)
    save(fig, ROOT / "results/validation_comparison")
    for language in NAMES:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
        for row_index, kind in enumerate(MODELS):
            for condition, colour in zip(CONDITIONS, colours):
                entry = next(r for r in seal["runs"] if (r["identity"]["language"], r["identity"]["condition"], r["identity"]["kind"], r["identity"]["seed"]) == (language, condition, kind, 42))
                run = read_json(PROJECT / entry["run"] / "run.json")
                for ax, metric in zip(axes[row_index], ("unweighted_loss", "macro_f1", "uar")):
                    for split, style in (("train", "-"), ("validation", "--")):
                        ax.plot([r["epoch"] for r in run["history"]], [r[split][metric] for r in run["history"]],
                                color=colour, linestyle=style,
                                label=("Previous" if condition == CONDITIONS[0] else "Enlarged") + f" {split}")
                    ax.set_xlabel("Epoch"); ax.set_title(f"{kind.upper()} · {metric.replace('_', ' ')}", fontsize=10)
                    if metric != "unweighted_loss": ax.set_ylim(0, 1)
            axes[row_index, 0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"{NAMES[language]} · measured seed-42 histories")
        save(fig, ROOT / f"results/{language}_learning_comparison")
    corpora = list(dict.fromkeys((r["language"], r["corpus"]) for r in summaries))
    fig, axes = plt.subplots(len(corpora), 1, figsize=(9, 2.5 * len(corpora)), sharex=True, layout="constrained")
    for ax, (language, corpus) in zip(axes, corpora):
        for index, condition in enumerate(CONDITIONS):
            group = [next(r for r in summaries if (r["language"], r["corpus"], r["condition"], r["model"]) == (language, corpus, condition, kind)) for kind in MODELS]
            ax.barh(np.arange(2) + (index - .5) * .32, [r["macro_f1_mean"] for r in group], .32,
                    xerr=[r["macro_f1_sd"] for r in group], capsize=3, color=colours[index],
                    label="Previous expansion" if index == 0 else "Enlarged collection")
        ax.set_yticks(range(2), ("MFCC", "WavLM")); ax.set_title(f"{NAMES[language]} · {corpus}", fontsize=10); ax.set_xlim(0, 1)
    axes[0].legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("Exploratory corpus macro F1 (mean ± SD, three seeds)")
    save(fig, ROOT / "results/corpus_comparison")


def report(seal, summaries, verification):
    read = read_json(ROOT / "development/review.json")
    lines = ["# Enlarged three-language speech emotion study", "", "## Study design", "",
             "The accepted collection contains 10,964 English, 10,736 Hindi and 10,742 Gujarati recordings across training, validation and reserved evaluation. "
             "A matched comparison measures the effect of adding EmoV-DB English recordings and the full eligible Rasa Hindi/Gujarati supplement to the previous expanded training sets. "
             "MFCC and frozen WavLM representations each feed an independently trained 128-unit classification head for neutral, happy, sad and angry. "
             "The WavLM encoder remains pretrained; its emotion head is trained in this study.", "",
             "Both conditions retain the same speaker-disjoint validation recordings. Three seeds (42, 43, 44), inverse-frequency training class weights, "
             "AdamW learning rate 0.001, dropout 0.3, batch size 32, a 50-epoch limit and patience of eight epochs apply throughout. "
             "Standardisation and class weights use only each condition's training data. Selection uses mean validation macro F1, with the seed-42 best epoch retained as the candidate. "
             "Validation selection precedes reserved-corpus extraction and scoring.", "",
             "| Language | Previous training clips | Enlarged training clips | Fixed validation clips | Validation speaker IDs |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for language, name in NAMES.items():
        d = read["languages"][language]
        lines.append(f"| {name} | {d['prior_expanded_training_clips']:,} | {d['training_clips']:,} | {d['validation_clips']:,} | {d['validation_speakers']} |")
    lines += ["", "## Model performance comparison", "",
              "Values are means ± sample standard deviations across three training seeds on the same validation recordings. Variation describes training seeds; it is not a population confidence interval.", "",
              "| Language | Model | Data condition | Accuracy | Macro F1 | UAR | Unweighted loss |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in seal["summaries"]:
        cells = [f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_sd']:.3f}" for m in ("accuracy", "macro_f1", "uar", "unweighted_loss")]
        lines.append("| " + " | ".join([NAMES[r["language"]], r["model"], r["condition"], *cells]) + " |")
    lines += ["", "![Matched validation comparison](../experiments/language-10k-v1/results/validation_comparison.png)", "",
              "## Effect of the additional recordings", ""]
    for language, name in NAMES.items():
        changes = []
        for model in MODELS:
            old = next(r for r in seal["summaries"] if (r["language"], r["model"], r["condition"]) == (language, model, CONDITIONS[0]))
            new = next(r for r in seal["summaries"] if (r["language"], r["model"], r["condition"]) == (language, model, CONDITIONS[1]))
            changes.append(f"{model.upper()} validation macro F1 changed from {old['macro_f1_mean']:.3f} to {new['macro_f1_mean']:.3f} ({new['macro_f1_mean'] - old['macro_f1_mean']:+.3f})")
        lines += [f"**{name}.** " + "; ".join(changes) + ".", ""]
    lines += ["## Corpus-specific exploratory evaluation", "",
              "Historical test corpora have been examined in earlier experiments, so these comparisons are exploratory. "
              "Rasa source holdouts contain different recordings by the same two source performers used in training. "
              "Each source is reported separately to expose the effect of corpus and speaker differences.", "",
              "| Language | Corpus | Model | Data condition | Clips | Accuracy | Macro F1 | UAR |",
              "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in summaries:
        cells = [f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_sd']:.3f}" for m in ("accuracy", "macro_f1", "uar")]
        lines.append("| " + " | ".join([NAMES[r["language"]], r["corpus"], r["model"], r["condition"], str(r["clips"]), *cells]) + " |")
    lines += ["", "## Emotion-wise classification performance", "",
              "The accompanying emotion table reports precision, recall, F1 and support for each model, condition and corpus. "
              "Raw and row-normalised confusion matrices and recording-linked predictions accompany every evaluated seed. "
              "Loss histories include weighted and unweighted cross-entropy and per-class validation loss. "
              "The weighted curves use each condition's own training weights, while the unweighted curves use a shared loss definition.", "",
              "## Interpretation and limitations", "",
              "Hindi and Gujarati have large neutral proportions. Most added recordings come from two Rasa voices per language, "
              "so recording volume substantially exceeds independent performer diversity. Gujarati validation has four clips per minority emotion; "
              "one changed prediction moves that class's recall by 25 percentage points. Hindi validation represents two speakers. "
              "Published emotion categories describe intended delivery and have not become independent conversational annotations. "
              "Missing historical transcripts prevent a complete prompt-disjointness claim. These conditions limit broad claims of language-wide performance.", "",
              "Improvement should be judged using per-class and cross-corpus performance alongside macro F1 and UAR. "
              "Training and validation curves need not converge to the same value. Additional independent minority-emotion speakers, stronger validation support "
              "and the existing fresh-speaker and conversation protocols remain the priorities for confirmation.", "",
              "## Reproducibility evidence", "",
              f"Verified {verification['training_runs']} completed runs, {verification['validation_predictions']:,} validation predictions and "
              f"{verification['evaluation_predictions']:,} reserved-corpus predictions across {verification['corpus_evaluations']} evaluations. "
              "Best-checkpoint replay, training-only statistics, early-stopping selection, prediction-derived scores and original baseline hashes pass the saved checks.", "",
              "[Model comparison CSV](../experiments/language-10k-v1/validation/model_comparison.csv) · "
              "[Corpus comparison CSV](../experiments/language-10k-v1/results/corpus_model_comparison.csv) · "
              "[Emotion-wise CSV](../experiments/language-10k-v1/results/emotion_wise_performance.csv) · "
              "[Verification](../experiments/language-10k-v1/verification/training_and_results.json)", ""]
    target = PROJECT / "artifacts/thesis/Language_10k_Training_Results.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    write_csv(ROOT / "results/training_costs.csv", [{"language": r["identity"]["language"], "model": r["identity"]["kind"],
              "condition": r["identity"]["condition"], "seed": r["identity"]["seed"], "training_clips": r["training_clips"],
              "epochs": read_json(PROJECT / r["run"] / "run.json")["history"][-1]["epoch"],
              "optimizer_steps": read_json(PROJECT / r["run"] / "run.json")["history"][-1]["epoch"] * ceil(r["training_clips"] / 32),
              "training_seconds": r["training_seconds"], "best_epoch": r["best_epoch"]} for r in seal["runs"]])


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        selection, evaluations, receipt = verify()
        summaries, _ = aggregate(evaluations)
        figures(selection, summaries)
        report(selection, summaries, receipt)
        print({k: v for k, v in receipt.items() if k not in {"prediction_file_sha256", "checks"}})
