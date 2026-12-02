"""Publication figures for the single complete-collection study.

Dataset figures can be built during training. Result figures require the sealed,
reconciled 72-run study; earlier experiments never supply numerical results.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(
        Path(__file__).resolve().parents[1]
        / "artifacts/thesis/report-build-20261123-v2/matplotlib"
    ),
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
STUDY = PROJECT / "artifacts/experiments/full-ser-32k-v1"
OUT = PROJECT / "artifacts/thesis/report-build-20261123-v2"
FIG = OUT / "figures"
NAMES = {"en": "English", "hi": "Hindi", "gu": "Gujarati"}
LABELS = ("neutral", "happy", "sad", "angry")
MODELS = json.loads((PROJECT / "configs/full_collection_ser.json").read_text())[
    "models"
]
MODELS = [kind for kind in MODELS if kind != "cnn-mfcc"]

SHORT = {
    "mfcc": "MFCC",
    "cnn-mfcc": "CNN MFCC",
    "cnn-bilstm-attention": "CNN BiLSTM",
    "hubert": "HuBERT",
    "xls-r": "XLS R",
    "wavlm": "WavLM",
    "beats": "BEATs",
    "emotion2vec": "emotion2vec+",
    "majority": "Majority",
}
PRIMARY = {"en": "cremad", "hi": "vishlb_hindi_v1", "gu": "basis_gu_in"}
COLORS = ("#a9c5de", "#278db5", "#5262a7", "#173c67")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
    }
)


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def datasets():
    rows = load(STUDY / "manifest.json")["records"]
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.7), layout="constrained")
    for ax, (language, name) in zip(axes, NAMES.items()):
        counts = Counter(r["label"] for r in rows if r["language"] == language)
        bars = ax.bar(range(4), [counts[x] for x in LABELS], color=COLORS)
        ax.set_xticks(range(4), [x.title() for x in LABELS], rotation=35, ha="right")
        ax.set_title(f"{name}  n = {sum(counts.values()):,}")
        ax.set_ylim(0, 9300)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 180,
                f"{int(bar.get_height()):,}",
                ha="center",
                fontsize=7.5,
            )
    axes[0].set_ylabel("Accepted recordings")
    save(fig, "dataset_classes")

    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.8), layout="constrained")
    for ax, (language, name) in zip(axes, NAMES.items()):
        group = [r for r in rows if r["language"] == language and r["split"] == "train"]
        counts = [
            len({r["speaker_id"] for r in group if r["label"] == c}) for c in LABELS
        ]
        bars = ax.bar(range(4), counts, color=COLORS)
        ax.set_xticks(range(4), [x.title() for x in LABELS], rotation=35, ha="right")
        ax.set_title(name)
        ax.set_ylim(0, 110)
        for bar, value in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(counts) * 0.03,
                str(value),
                ha="center",
                fontsize=8,
            )
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Training speaker IDs per class")
    save(fig, "training_speaker_support")

    fig, ax = plt.subplots(figsize=(6.2, 2.6), layout="constrained")
    roles = (
        ("train", "Training"),
        ("validation", "Validation"),
        ("reserved", "Reserved evaluation"),
    )
    bottom = np.zeros(3)
    for (key, title), color in zip(roles, ("#173c67", "#66a6d2", "#d1e0ee")):
        values = np.array(
            [
                sum(
                    r["language"] == l
                    and (
                        r["split"] == key
                        if key != "reserved"
                        else r["split"] not in {"train", "validation"}
                    )
                    for r in rows
                )
                for l in NAMES
            ]
        )
        ax.barh(list(NAMES.values()), values, left=bottom, color=color, label=title)
        for i, (n, start) in enumerate(zip(values, bottom)):
            if n > 600:
                ax.text(
                    start + n / 2,
                    i,
                    f"{n:,}",
                    va="center",
                    ha="center",
                    color="white" if key == "train" else "#173c67",
                    fontsize=8,
                )
            else:
                ax.annotate(
                    f"{n:,}",
                    (start + n / 2, i),
                    xytext=(0, 18),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    arrowprops={"arrowstyle": "-", "lw": 0.6},
                )
        bottom += values
    ax.set_xlabel("Accepted recordings")
    ax.set_xlim(0, 11500)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.25), frameon=False)
    ax.invert_yaxis()
    save(fig, "dataset_partitions")


def diagram(name, title, nodes, edges, width=620, height=380):
    """Same node geometry yields a native editable draw.io and vector figure."""
    folder = OUT / "diagrams"
    folder.mkdir(parents=True, exist_ok=True)
    mx = ET.Element("mxfile", host="app.diagrams.net", type="device")
    d = ET.SubElement(mx, "diagram", name=title, id=name)
    graph = ET.SubElement(
        d,
        "mxGraphModel",
        dx=str(width),
        dy=str(height),
        grid="1",
        gridSize="10",
        page="1",
        pageWidth=str(width),
        pageHeight=str(height),
    )
    root = ET.SubElement(graph, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")
    fig, ax = plt.subplots(figsize=(6.2, height / 100))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    for ident, text, x, y, w, h in nodes:
        cell = ET.SubElement(
            root,
            "mxCell",
            id=ident,
            value=text,
            style="rounded=1;whiteSpace=wrap;html=0;fillColor=#EDF4FA;strokeColor=#2B5B85;fontColor=#142D4A;fontFamily=Arial;fontSize=13;",
            vertex="1",
            parent="1",
        )
        ET.SubElement(
            cell,
            "mxGeometry",
            x=str(x),
            y=str(y),
            width=str(w),
            height=str(h),
            **{"as": "geometry"},
        )
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=6",
                linewidth=1,
                edgecolor="#2B5B85",
                facecolor="#EDF4FA",
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            color="#142D4A",
            fontsize=min(9, 1.25 * w / max(map(len, text.splitlines()))),
        )
    lookup = {n[0]: n for n in nodes}
    for i, (a, b) in enumerate(edges):
        cell = ET.SubElement(
            root,
            "mxCell",
            id=f"edge{i}",
            edge="1",
            parent="1",
            source=a,
            target=b,
            style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;strokeColor=#2B5B85;",
        )
        geometry = ET.SubElement(cell, "mxGeometry", relative="1", **{"as": "geometry"})
        _, _, x, y, w, h = lookup[a]
        _, _, xx, yy, ww, hh = lookup[b]
        if abs((y + h / 2) - (yy + hh / 2)) < 5:
            start = (x + w if xx > x else x, y + h / 2)
            end = (xx if xx > x else xx + ww, yy + hh / 2)
        else:
            start = (x + w / 2, y + h)
            end = (xx + ww / 2, yy)
        if a == "text" and b == "final":
            start = (x + w, y + h / 2)
            end = (xx + ww, yy + hh / 2)
            points = [(615, start[1]), (615, end[1])]
            array = ET.SubElement(geometry, "Array", **{"as": "points"})
            for px, py in points:
                ET.SubElement(array, "mxPoint", x=str(px), y=str(py))
            coordinates = [start, *points]
            ax.plot(
                [p[0] for p in coordinates],
                [p[1] for p in coordinates],
                color="#2B5B85",
                lw=1,
            )
            start = points[-1]
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "-|>", "color": "#2B5B85", "lw": 1},
        )
    ET.ElementTree(mx).write(
        folder / f"{name}.drawio", encoding="utf-8", xml_declaration=True
    )
    save(fig, name)


def diagrams():
    diagram(
        "study_design",
        "VoxNadi training and evaluation",
        [
            (
                "data",
                "Audited four class collection\n32,442 recordings  |  3 languages",
                150,
                5,
                320,
                46,
            ),
            ("train", "Training\n26,491 recordings", 15, 84, 180, 50),
            ("val", "Validation\n1,178 recordings", 220, 84, 180, 50),
            ("test", "Reserved evaluation\n4,773 recordings", 425, 84, 180, 50),
            (
                "models",
                "Fit 7 model families\n3 seeds per language\nTraining only statistics",
                15,
                205,
                180,
                80,
            ),
            (
                "select",
                "Select by validation\nmean macro F1\nFreeze model choice",
                220,
                205,
                180,
                80,
            ),
            (
                "eval",
                "Source wise scoring\nSpeaker held out tests\nExternal corpus tests\nShared voice diagnostics",
                425,
                205,
                180,
                80,
            ),
            (
                "out",
                "Accuracy  |  Macro F1  |  UAR  |  Per emotion scores\nConfusion matrices, learning curves and measured timing",
                110,
                352,
                490,
                50,
            ),
        ],
        [
            ("data", "train"),
            ("data", "val"),
            ("data", "test"),
            ("train", "models"),
            ("models", "select"),
            ("val", "select"),
            ("test", "eval"),
            ("select", "eval"),
            ("eval", "out"),
        ],
        height=420,
    )
    diagram(
        "architecture",
        "VoxNadi conversation analysis",
        [
            (
                "input",
                "Select English, Hindi or Gujarati\nUpload audio or record microphone",
                140,
                5,
                340,
                48,
            ),
            (
                "audio",
                "Playback source and shared 16 kHz mono analysis clock",
                70,
                88,
                480,
                44,
            ),
            ("vad", "Speech detection\nSilero VAD", 15, 172, 175, 46),
            ("speaker", "Speaker activity\nNemotron diarization", 222, 172, 175, 46),
            ("text", "Transcription\nFaster Whisper", 430, 172, 175, 46),
            (
                "emotion",
                "Eligible speech windows\nFrozen encoder and trained emotion head",
                15,
                259,
                300,
                50,
            ),
            ("acoustic", "Pitch, energy, turns\nPauses and overlap", 355, 259, 250, 50),
            (
                "final",
                "Reconcile timelines and speaker context\nFinal labels remain distinct from provisional estimates",
                80,
                349,
                460,
                50,
            ),
            (
                "view",
                "Synchronised playback, transcript and results\nSession report  |  CSV and JSON exports",
                110,
                439,
                400,
                50,
            ),
        ],
        [
            ("input", "audio"),
            ("audio", "vad"),
            ("audio", "speaker"),
            ("audio", "text"),
            ("vad", "emotion"),
            ("speaker", "acoustic"),
            ("emotion", "final"),
            ("acoustic", "final"),
            ("text", "final"),
            ("final", "view"),
        ],
        height=510,
    )


def result_figures():
    receipt = load(STUDY / "verification.json")
    if not receipt.get("summary_files_sha256"):
        raise ValueError("Seal the reconciled numerical tables first")
    for name, expected in receipt["summary_files_sha256"].items():
        if digest(PROJECT / name) != expected:
            raise ValueError("A reconciled figure input changed: " + name)
    summary = load(STUDY / "summary/summary.json")
    if (
        not receipt["passed"]
        or receipt["training_runs"] != 72
        or not summary["complete"]
    ):
        raise ValueError("Complete and reconcile the current 72-run study first")
    selection = load(STUDY / "selection.json")
    if digest(STUDY / "selection.json") != receipt["selection_sha256"]:
        raise ValueError("Selection changed after reconciliation")
    fig, ax = plt.subplots(figsize=(6.2, 3.4), layout="constrained")
    matrix = np.array(
        [
            [
                next(
                    r["macro_f1_mean"]
                    for r in summary["model_comparison"]
                    if (r["language"], r["corpus"], r["model"])
                    == (language, PRIMARY[language], kind)
                )
                for language in NAMES
            ]
            for kind in MODELS
        ]
    )
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(MODELS)), [SHORT[k] for k in MODELS])
    ax.set_xticks(
        range(3),
        ["English\nCREMA-D  n=754", "Hindi\nBenchmark  n=399", "Gujarati\nBasis  n=90"],
    )
    for i in range(len(MODELS)):
        for j in range(3):
            ax.text(
                j,
                i,
                f"{matrix[i,j]:.3f}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] > 0.6 else "#173c67",
                fontsize=9,
            )
    ax.set_title("Mean macro F1 on each language's primary corpus")
    save(fig, "model_language_overview")
    for language, name in NAMES.items():
        selected = selection["selected"][language]["kind"]
        scores = [
            next(
                r
                for r in summary["model_comparison"]
                if (r["language"], r["corpus"], r["model"])
                == (language, PRIMARY[language], m)
            )
            for m in [*MODELS, "majority"]
        ]
        fig, axes = plt.subplots(
            1, 2, figsize=(6.2, 3.1), layout="constrained", sharey=True
        )
        for ax, metric, title in zip(
            axes, ("macro_f1", "accuracy"), ("Macro F1", "Accuracy")
        ):
            vals = [r[f"{metric}_mean"] for r in scores]
            err = [r[f"{metric}_sd"] for r in scores]
            colors = [
                (
                    "#145b98"
                    if r["model"] == selected
                    else "#8caecb" if r["model"] != "majority" else "#d4d9df"
                )
                for r in scores
            ]
            ax.barh(
                range(len(scores)),
                vals,
                xerr=err,
                color=colors,
                error_kw={"lw": 0.7, "capsize": 2},
            )
            ax.set_yticks(range(len(scores)), [SHORT[r["model"]] for r in scores])
            ax.invert_yaxis()
            ax.set_xlim(0, 1.05)
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
        save(fig, f"{language}_model_comparison")

        classes = [
            next(
                r
                for r in summary["emotion_wise"]
                if (r["language"], r["corpus"], r["model"], r["emotion"])
                == (language, PRIMARY[language], selected, label)
            )
            for label in LABELS
        ]
        fig, ax = plt.subplots(figsize=(6.2, 2.7), layout="constrained")
        for i, (metric, title) in enumerate(
            (("precision", "Precision"), ("recall", "Recall"), ("f1-score", "F1"))
        ):
            ax.bar(
                np.arange(4) + (i - 1) * 0.24,
                [r[f"{metric}_mean"] for r in classes],
                width=0.23,
                yerr=[r[f"{metric}_sd"] for r in classes],
                color=COLORS[i + 1],
                label=title,
                error_kw={"lw": 0.7, "capsize": 2},
            )
        ax.set_xticks(
            range(4),
            [f"{r['emotion'].title()}\nn = {int(r['support'])}" for r in classes],
        )
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        save(fig, f"{language}_emotion_performance")

        evaluation = load(STUDY / "evaluation" / language / f"{selected}.json")
        r = next(
            r
            for r in evaluation["results"]
            if r["source"] == PRIMARY[language] and r["seed"] == 42
        )
        matrix = np.asarray(r["metrics"]["confusion_matrix"])
        norm = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
        fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.9), layout="constrained")
        for ax, values, title in zip(
            axes, (matrix, norm), ("Recording counts", "Within reference class")
        ):
            ax.imshow(
                values,
                cmap="Blues",
                vmin=0,
                vmax=matrix.max() if title == "Recording counts" else 1,
            )
            ax.set_xticks(
                range(4),
                [x.title() for x in LABELS],
                rotation=35,
                ha="right",
                fontsize=8,
            )
            ax.set_yticks(range(4), [x.title() for x in LABELS], fontsize=8)
            for i in range(4):
                for j in range(4):
                    t = (
                        str(int(values[i, j]))
                        if title == "Recording counts"
                        else f"{values[i,j]:.2f}"
                    )
                    ax.text(
                        j,
                        i,
                        t,
                        ha="center",
                        va="center",
                        color=(
                            "white" if values[i, j] > values.max() * 0.55 else "#173c67"
                        ),
                        fontsize=8,
                    )
            ax.set_title(title)
            ax.set_xlabel("Predicted")
        axes[0].set_ylabel("Reference")
        save(fig, f"{language}_confusion")

        for model in MODELS:
            doc = load(STUDY / "validation" / language / f"{model}.json")
            run = next(r for r in doc["runs"] if r["identity"]["seed"] == 42)
            history = run["history"]
            fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.5), layout="constrained")
            for ax, metric, title in zip(
                axes.flat,
                ("loss", "unweighted_loss", "accuracy", "macro_f1"),
                (
                    "Class weighted cross entropy",
                    "Unweighted cross entropy",
                    "Accuracy",
                    "Macro F1",
                ),
            ):
                for partition, color in (
                    ("train", "#145b98"),
                    ("validation", "#df8d31"),
                ):
                    ax.plot(
                        [v["epoch"] for v in history],
                        [v[partition][metric] for v in history],
                        color=color,
                        label=partition.title(),
                        lw=1.3,
                    )
                ax.axvline(
                    run["best_epoch"],
                    ls=":",
                    color="#687786",
                    lw=1,
                    label="Selected epoch",
                )
                if metric in {"accuracy", "macro_f1"}:
                    ax.set_ylim(0, 1.02)
                ax.set_xlabel("Epoch")
                ax.set_title(title)
                ax.grid(alpha=0.15)
            axes[0, 0].legend(fontsize=7, frameon=False)
            save(fig, f"{language}_{model}_learning")
    (OUT / "figure_inputs.json").write_text(
        json.dumps(
            {
                "study_verification_sha256": digest(STUDY / "verification.json"),
                "selection_sha256": digest(STUDY / "selection.json"),
                "summary_sha256": digest(STUDY / "summary/summary.json"),
                "source": str(Path(__file__).relative_to(PROJECT)),
            },
            indent=2,
        )
        + "\n"
    )


def presentation_methodology():
    nodes = [
        (
            "collect",
            "1  Dataset collection\nEnglish 10,964\nHindi 10,736\nGujarati 10,742\nFour expression classes",
            10,
            15,
            185,
            140,
        ),
        (
            "prepare",
            "2  Audio preparation\nIntegrity and duplicates\nMono 16 kHz\nPreserved originals\nFixed speaker partitions",
            218,
            15,
            185,
            140,
        ),
        (
            "features",
            "3  Representations\n40 MFCC coefficients\nStatistics or sequences\nFrozen encoder features\nTraining-only statistics",
            425,
            15,
            185,
            140,
        ),
        (
            "models",
            "4  Seven model families\nMFCC baseline\nCNN BiLSTM attention\nHuBERT and XLS-R\nWavLM and BEATs\nemotion2vec+ Base",
            425,
            195,
            185,
            145,
        ),
        (
            "fit",
            "5  Fit classifiers\n3 seeds per language\n63 fitted classifiers\nAdamW and dropout\nWeighted cross-entropy\nEarly stopping",
            218,
            195,
            185,
            145,
        ),
        (
            "evaluate",
            "6  Select and evaluate\nValidation macro F1\nFreeze model choice\nPrimary speaker tests\nExternal English corpora\nShared-voice diagnostics",
            10,
            195,
            185,
            145,
        ),
        (
            "metrics",
            "7  Performance analysis\n147 source evaluations\nAccuracy, macro F1, UAR\nPer-emotion scores\nConfusion matrices\nRaw learning histories",
            10,
            380,
            185,
            145,
        ),
        (
            "outputs",
            "8  Research outputs\nSelected candidate weights\nGraphs and CSV tables\nRecording-linked decisions\nSource and class analysis\nThesis interpretation",
            218,
            380,
            185,
            145,
        ),
        (
            "behaviour",
            "9  Conversation prototype\nUpload or microphone\nSpeech and speaker tracks\nExpression, pitch, energy\nPlayback and exports\nCandidate integration pending",
            425,
            380,
            185,
            145,
        ),
    ]
    diagram(
        "methodology_from_presentation",
        "VoxNadi methodology",
        nodes,
        list(zip([n[0] for n in nodes][:-1], [n[0] for n in nodes][1:])),
        height=540,
    )


def comparative_figures():
    summary = load(STUDY / "summary/summary.json")
    selection = load(STUDY / "selection.json")
    cohorts = [
        ("en", "cremad", "English · CREMA-D"),
        ("en", "ravdess", "English · RAVDESS"),
        ("hi", "vishlb_hindi_v1", "Hindi · Hindi SER"),
        ("gu", "basis_gu_in", "Gujarati · Basis"),
    ]
    kinds = [*MODELS, "majority"]

    def row(language, corpus, kind):
        return next(
            r
            for r in summary["model_comparison"]
            if (r["language"], r["corpus"], r["model"]) == (language, corpus, kind)
        )

    fig, axes = plt.subplots(
        2, 2, figsize=(6.2, 5.1), layout="constrained", sharex=True, sharey=True
    )
    for index, (ax, (language, corpus, title)) in enumerate(zip(axes.flat, cohorts)):
        for delta, metric, color, label in [
            (-0.23, "accuracy", "#8caecb", "Accuracy"),
            (0, "macro_f1", "#173c67", "Macro F1"),
            (0.23, "uar", "#167d88", "UAR"),
        ]:
            rows = [row(language, corpus, k) for k in kinds]
            ax.barh(
                np.arange(len(kinds)) + delta,
                [r[metric + "_mean"] for r in rows],
                height=0.21,
                xerr=[r[metric + "_sd"] for r in rows],
                color=color,
                label=label,
                error_kw={"lw": 0.5, "capsize": 1},
            )
        example = rows[0]
        ax.set_title(
            f"{title}\n{example['clips']} clips · {example['speakers']} source IDs",
            fontsize=9,
        )
        ax.set_yticks(range(len(kinds)), [SHORT[k] for k in kinds], fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    save(fig, "corpus_metric_comparison")

    data = load(STUDY / "manifest.json")["records"]
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.5), layout="constrained")
    for index, (ax, (language, corpus, title)) in enumerate(zip(axes.flat, cohorts)):
        matrix = np.array(
            [
                [
                    next(
                        r["f1-score_mean"]
                        for r in summary["emotion_wise"]
                        if (r["language"], r["corpus"], r["model"], r["emotion"])
                        == (language, corpus, k, c)
                    )
                    for c in LABELS
                ]
                for k in kinds
            ]
        )
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_title(title, fontsize=9)
        support = []
        for c in LABELS:
            records = [
                r
                for r in data
                if r["language"] == language
                and r["source_id"] == corpus
                and r["split"] not in {"train", "validation"}
                and r["label"] == c
            ]
            support.append(
                f"{c.title()}\n{len(records)} / {len({r['speaker_id'] for r in records})}"
            )
        ax.set_xticks(range(4), support, fontsize=7.5)
        ax.set_yticks(range(len(kinds)), [SHORT[k] for k in kinds], fontsize=8)
        if index % 2:
            ax.tick_params(labelleft=False)
        for i in range(len(kinds)):
            for j in range(4):
                ax.text(
                    j,
                    i,
                    f"{matrix[i,j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if matrix[i, j] > 0.60 else "#173c67",
                )
    colorbar = fig.colorbar(image, ax=list(axes.flat), shrink=0.65, pad=0.02)
    colorbar.set_label("Mean class F1", fontsize=8)
    save(fig, "emotion_corpus_heatmaps")

    def matrix_panel(ax, language, corpus, title):
        kind = selection["selected"][language]["kind"]
        evaluation = load(STUDY / "evaluation" / language / f"{kind}.json")["results"]
        result = next(
            r for r in evaluation if r["source"] == corpus and r["seed"] == 42
        )
        counts = np.array(result["metrics"]["confusion_matrix"])
        norm = counts / np.maximum(counts.sum(1, keepdims=True), 1)
        image = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(title + "\n" + SHORT[kind], fontsize=9)
        ax.set_xticks(range(4), [c.title() for c in LABELS], fontsize=7.5)
        ax.set_yticks(range(4), [c.title() for c in LABELS], fontsize=7.5)
        for i in range(4):
            for j in range(4):
                ax.text(
                    j,
                    i,
                    f"{counts[i,j]}\n{norm[i,j]:.1%}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if norm[i, j] > 0.6 else "#173c67",
                )
        return image

    fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.4), layout="constrained")
    for ax, (language, corpus, title) in zip(axes.flat, cohorts):
        image = matrix_panel(ax, language, corpus, title)
    fig.supxlabel("Predicted emotion", fontsize=9)
    fig.supylabel("Reference emotion", fontsize=9)
    fig.colorbar(
        image, ax=list(axes.flat), shrink=0.65, pad=0.02, label="Within reference class"
    )
    save(fig, "selected_confusion_comparison")
    fig, ax = plt.subplots(figsize=(4.8, 3.8), layout="constrained")
    image = matrix_panel(ax, "en", "jl_corpus", "English · JL-Corpus")
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("Reference emotion")
    fig.colorbar(image, ax=ax, pad=0.03, label="Within reference class")
    save(fig, "jl_selected_confusion")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-only", action="store_true")
    args = parser.parse_args()
    datasets()
    diagrams()
    presentation_methodology()
    if not args.datasets_only:
        result_figures()
        comparative_figures()
    print(FIG)


if __name__ == "__main__":
    main()
