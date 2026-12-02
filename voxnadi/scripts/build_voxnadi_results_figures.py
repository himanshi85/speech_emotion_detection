"""Verify the archived clip scores and export results figures for the thesis."""

from collections import Counter
import argparse
import csv
from math import isclose, nan
from statistics import mean, stdev

import matplotlib

from build_voxnadi_thesis import (
    BENCHMARKS, CORPORA, LABELS, MODELS, RESULTS_FIGURES, STUDY,
    inventory, read_csv, read_json, validation_leader,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


OUTPUT = RESULTS_FIGURES
SEEDS = (42, 43, 44)
PANEL_NAMES = dict(zip((item[0] for item in BENCHMARKS),
                       ("CREMA-D", "RAVDESS speech", "SER Hindi", "Basis gu-IN")))
METRICS = {"accuracy": "Accuracy", "macro_f1": "Macro F1", "uar": "UAR"}
CLASS_METRICS = ("precision", "recall", "f1-score")
SHORT_MODELS = dict(zip(MODELS, (
    "MFCC baseline", "CNN–MFCC", "CNN–BiLSTM + attn.", "HuBERT Base",
    "XLS-R 300M", "WavLM Base Plus", "BEATs Iter3", "emotion2vec+ Base", "Training-set majority",
)))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": "white",
    "axes.labelcolor": "#162c40", "text.color": "#162c40",
    "xtick.color": "#334a60", "ytick.color": "#334a60", "svg.fonttype": "none",
})


def assert_score(measured, saved, context):
    if not isclose(measured, float(saved), abs_tol=1e-12, rel_tol=0):
        raise ValueError(f"Score mismatch for {context}: {measured} != {saved}")


def per_class_scores(predictions, labels):
    """Compute precision, recall, and F1 directly from reference and predicted labels."""
    totals = Counter((row["reference"], row["prediction"]) for row in predictions)
    counts = Counter(row["reference"] for row in predictions)
    predicted = Counter(row["prediction"] for row in predictions)
    scores = {}
    for label in labels:
        tp = totals[label, label]
        scores[label] = {
            "support": counts[label],
            "precision": tp / predicted[label] if predicted[label] else 0,
            "recall": tp / counts[label],
            "f1-score": 2 * tp / (counts[label] + predicted[label]),
        }
    accuracy = sum(totals[label, label] for label in labels) / len(predictions)
    return scores, {
        "accuracy": accuracy,
        "macro_f1": mean(row["f1-score"] for row in scores.values()),
        "uar": mean(row["recall"] for row in scores.values()),
    }


def verified_tables():
    distributions = {(r["language"], r["split"], r["class"]): r
                     for r in read_csv(STUDY / "summary/dataset_distribution.csv")}
    comparison = {(r["language"], r["split"], r["model"]): r
                  for r in read_csv(STUDY / "summary/model_comparison.csv")}
    manifests = inventory()
    model_rows, class_rows, test_support = {}, {}, {}
    for corpus, code, split, name, scope in BENCHMARKS:
        language = CORPORA[corpus][1]
        cohort = [r for r in manifests[corpus] if r["split"] == split]
        references = {r["clip_id"]: (r["speaker_id"], r["label"]) for r in cohort}
        test_support[corpus] = len(cohort), len({r["speaker_id"] for r in cohort})
        evaluation = STUDY / "evaluation" / code / split
        class_archive = {(r["kind"], r["seed"], r["class"]): r
                         for r in read_csv(evaluation / "per_class.csv")}
        support = {}
        for label in LABELS:
            speakers = [speaker for speaker, emotion in references.values() if emotion == label]
            expected = distributions[language, split, label]
            support[label] = len(speakers), len(set(speakers))
            if support[label] != (int(expected["clips"]), int(expected["speakers"])):
                raise ValueError(f"Support mismatch for {corpus}/{label}")

        for model, model_name in MODELS.items():
            aggregate = comparison[language, split, model]
            seeds = SEEDS if model != "majority" else (None,)
            if len(seeds) != int(aggregate["seeds"]):
                raise ValueError(f"Seed count mismatch for {corpus}/{model}")
            scored, scored_classes = [], []
            for seed in seeds:
                run = evaluation / aggregate["condition"] / model / str(seed) if seed is not None else evaluation / model
                predictions = read_csv(run / "predictions.csv")
                observed = {r["clip_id"]: (r["speaker_id"], r["reference"]) for r in predictions}
                if observed != references or len(predictions) != len(references):
                    raise ValueError(f"Cohort mismatch in {run}")
                if {r["prediction"] for r in predictions} - set(LABELS):
                    raise ValueError(f"Unexpected predicted emotion in {run}")
                scores, overall = per_class_scores(predictions, LABELS)
                scored_classes.append(scores)
                scored.append(overall)
                for label in LABELS:
                    saved = class_archive[model, str(seed) if seed is not None else "", label]
                    for field in (*CLASS_METRICS, "support"):
                        assert_score(scores[label][field], saved[field], (corpus, model, seed, label, field))

            identifiers = dict(corpus=name, language=language, evaluation=scope, model=model_name)
            model_rows[corpus, model] = {
                **identifiers, "clips": test_support[corpus][0], "speakers": test_support[corpus][1],
                "training_seeds": " ".join(map(str, seeds)) if seed is not None else "",
            }
            for metric in METRICS:
                values = [row[metric] for row in scored]
                central, spread = mean(values), stdev(values) if len(values) > 1 else None
                assert_score(central, aggregate[f"{metric}_mean"], (corpus, model, metric))
                if spread is not None:
                    assert_score(spread, aggregate[f"{metric}_sd"], (corpus, model, metric, "SD"))
                model_rows[corpus, model].update({f"{metric}_mean": central, f"{metric}_sd": spread})
            for label in LABELS:
                clips, speakers = support[label]
                row = {**identifiers, "emotion": label.title(), "clips": clips, "speakers": speakers,
                       "training_seeds": model_rows[corpus, model]["training_seeds"]}
                for field in CLASS_METRICS:
                    values = [scores[label][field] for scores in scored_classes]
                    metric = field.replace("-", "_")
                    row[f"{metric}_mean"] = mean(values)
                    row[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
                class_rows[corpus, model, label] = row
    return model_rows, class_rows, test_support


def start_figure(title, subtitle, footnote):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.6))
    fig.text(.045, .963, title, fontsize=23, weight="bold", va="top")
    fig.text(.045, .921, subtitle, fontsize=11, color="#42576d", va="top")
    fig.text(.045, .035, footnote, fontsize=9, color="#42576d", va="bottom", linespacing=1.45)
    return fig, axes


def panel_title(axis, corpus, display_name, scope, support, compact=False):
    language = CORPORA[corpus][1]
    clips, speakers = support
    name = PANEL_NAMES[corpus] if compact else display_name
    axis.set_title(f"{language} · {name}", loc="left", fontsize=10 if compact else 12,
                   weight="bold", pad=16 if compact else 23)
    stats = f"{clips:,} clips · {speakers} speakers"
    axis.text(0, 1.021, stats if compact else f"{scope} · {stats}",
              transform=axis.transAxes, fontsize=8.5 if compact else 9, color="#42576d")


def model_figure(rows, support, compact=False):
    if compact:
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9), sharey="row")
        fig.subplots_adjust(left=.205, right=.963, top=.913, bottom=.14, wspace=.14, hspace=.56)
    else:
        fig, axes = start_figure(
            "Model Performance Comparison",
            "Four-class speech emotion recognition by language and evaluation corpus",
            "Bars show the mean across seeds 42, 43 and 44. Whiskers are ±1 sample SD. The training-set majority reference is deterministic.\n"
            "UAR is unweighted average recall. Possible prior exposure in the emotion2vec+ lineage limits interpretation of its English scores.",
        )
        fig.subplots_adjust(left=.185, right=.974, top=.825, bottom=.119, wspace=.49, hspace=.50)
    colours = ("#93abc0", "#174a7e", "#147b73")
    for axis, (corpus, _, _, display_name, scope) in zip(axes.flat, BENCHMARKS):
        panel_title(axis, corpus, display_name, scope, support[corpus], compact)
        positions = list(range(len(MODELS)))
        for offset, (metric, label), colour in zip((-.23, 0, .23), METRICS.items(), colours):
            scores = [rows[corpus, model] for model in MODELS]
            axis.barh([i + offset for i in positions], [100 * r[f"{metric}_mean"] for r in scores],
                      xerr=[100 * r[f"{metric}_sd"] if r[f"{metric}_sd"] is not None else nan for r in scores],
                      color=colour, height=.19, label=label,
                      error_kw={"elinewidth": .7, "capsize": 1.45, "ecolor": "#152f46"})
        size = 9 if compact else 10
        axis.set_yticks(positions, SHORT_MODELS.values(), fontsize=size)
        axis.set_ylim(8.55, -.55)
        axis.set_xlim(0, 100)
        axis.set_xticks(range(0, 101, 25))
        axis.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dde5ed", linewidth=.7)
        axis.axhline(7.5, color="#a9bacc", linewidth=.7)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#a9bacc")
        axis.tick_params(axis="y", length=0, pad=6)
        axis.tick_params(axis="x", color="#a9bacc", labelsize=size)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center" if compact else "upper right",
               bbox_to_anchor=(.59, .012) if compact else (.98, .961),
               ncol=3, frameon=False, fontsize=9 if compact else 10)
    return fig


def emotion_figure(rows, support, compact=False):
    if compact:
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9), sharey="row")
        fig.subplots_adjust(left=.205, right=.877, top=.913, bottom=.109, wspace=.15, hspace=.70)
    else:
        fig, axes = start_figure(
            "Emotion-Wise Classification Performance",
            "Per-emotion F1 scores for every model and evaluation corpus",
            "Each cell shows mean class F1 across seeds 42, 43 and 44, except the deterministic majority reference.\n"
            "Column labels give unique test clips and distinct speakers in each emotion. The same test clips are used across seeds.\n"
            "Possible prior exposure in the emotion2vec+ lineage limits interpretation of its English scores.",
        )
        fig.subplots_adjust(left=.185, right=.887, top=.823, bottom=.16, wspace=.56, hspace=.57)
    cmap = plt.get_cmap("Blues")
    for axis, (corpus, _, _, display_name, scope) in zip(axes.flat, BENCHMARKS):
        panel_title(axis, corpus, display_name, scope, support[corpus], compact)
        values = [[rows[corpus, model, label]["f1_score_mean"] for label in LABELS] for model in MODELS]
        image = axis.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        column_labels = []
        for label in LABELS:
            row = rows[corpus, "majority", label]
            count = f"{row['clips']} / {row['speakers']}" if compact else f"{row['clips']} clips\n{row['speakers']} spk"
            column_labels.append(f"{label.title()}\n{count}")
        axis.set_xticks(range(len(LABELS)), column_labels, fontsize=9)
        axis.set_yticks(range(len(MODELS)), SHORT_MODELS.values(), fontsize=9 if compact else 10)
        for i, row in enumerate(values):
            for j, score in enumerate(row):
                axis.text(j, i, f"{score:.2f}", ha="center", va="center", fontsize=9 if compact else 10,
                          color="white" if score >= .715 else "black")
        axis.set_xticks([.5, 1.5, 2.5], minor=True)
        axis.set_yticks([i + .5 for i in range(len(MODELS) - 1)], minor=True)
        axis.grid(which="minor", color="white", linewidth=.7)
        axis.axhline(7.5, color="#8aa2b9", linewidth=1)
        axis.spines[:].set_visible(False)
        axis.tick_params(which="both", length=0, pad=6)
    legend_axis = fig.add_axes((.905, .285, .016, .445) if compact else (.913, .244, .015, .492))
    fig.colorbar(image, cax=legend_axis, ticks=[0, .25, .5, .75, 1], label="Class F1")
    return fig


def confusion_figure():
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8))
    fig.subplots_adjust(left=.112, right=.875, top=.913, bottom=.106, wspace=.31, hspace=.55)
    leaders = {code: validation_leader(code) for code in ("en", "hi", "gu")}
    for axis, (corpus, code, split, _, _) in zip(axes.flat, BENCHMARKS):
        model = leaders[code]
        run = STUDY / "evaluation" / code / split / "existing-data" / model / "42"
        predictions = read_csv(run / "predictions.csv")
        pairs = Counter((r["reference"], r["prediction"]) for r in predictions)
        counts = [[pairs[ref, pred] for pred in LABELS] for ref in LABELS]
        if counts != read_json(run / "metrics.json")["confusion_matrix"] or sum(map(sum, counts)) != len(predictions):
            raise ValueError(f"Confusion matrix mismatch for {corpus}")
        proportions = [[cell / sum(row) for cell in row] for row in counts]
        axis.set_title(PANEL_NAMES[corpus], loc="left", fontsize=10, weight="bold", pad=16)
        axis.text(0, 1.02, MODELS[model], transform=axis.transAxes, fontsize=9)
        image = axis.imshow(proportions, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for row, values in enumerate(proportions):
            for col, value in enumerate(values):
                axis.text(col, row, f"{counts[row][col]}\n{value:.1%}", ha="center", va="center", fontsize=9,
                          color="white" if value >= .715 else "black", linespacing=1.03)
        ticks = [name.title() for name in LABELS]
        axis.set_xticks(range(4), ticks, fontsize=9)
        axis.set_yticks(range(4), ticks, fontsize=9)
        axis.set_xticks([.5, 1.5, 2.5], minor=True)
        axis.set_yticks([.5, 1.5, 2.5], minor=True)
        axis.grid(which="minor", color="white", linewidth=.8)
        axis.spines[:].set_visible(False)
        axis.tick_params(which="both", length=0, pad=5)
    fig.supxlabel("Predicted emotion", x=.495, y=.014, fontsize=10)
    fig.supylabel("Reference emotion", x=.008, fontsize=10)
    legend_axis = fig.add_axes((.908, .278, .016, .45))
    fig.colorbar(image, cax=legend_axis, ticks=[0, .25, .5, .75, 1], format=PercentFormatter(1, decimals=0))
    return fig


def export_table(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(report=False):
    model_rows, class_rows, test_support = verified_tables()
    OUTPUT.mkdir(exist_ok=True)
    if report:
        figures = (
            ("Thesis_Model_Performance_Comparison", model_figure(model_rows, test_support, compact=True)),
            ("Thesis_Emotion_Wise_Performance", emotion_figure(class_rows, test_support, compact=True)),
            ("Thesis_Confusion_Matrices", confusion_figure()),
        )
    else:
        export_table(OUTPUT / "Model_Performance_Comparison.csv", model_rows.values())
        export_table(OUTPUT / "Emotion_Wise_Classification_Performance.csv", class_rows.values())
        figures = (
            ("Model_Performance_Comparison", model_figure(model_rows, test_support)),
            ("Emotion_Wise_Classification_Performance", emotion_figure(class_rows, test_support)),
        )
    for name, figure in figures:
        for extension in ("png", "svg"):
            figure.savefig(OUTPUT / f"{name}.{extension}", dpi=300)
        plt.close(figure)
    print(f"Verified {len(model_rows)} model summaries and {len(class_rows)} class summaries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Write the portrait thesis figures")
    main(parser.parse_args().report)
