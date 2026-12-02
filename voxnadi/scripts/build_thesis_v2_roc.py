"""Descriptive ROC analysis from saved, frozen seed-42 primary predictions."""

import csv
import hashlib
import json

import numpy as np
from sklearn.metrics import auc, roc_curve

from build_thesis_v2_figures import OUT, STUDY, NAMES, PRIMARY, LABELS, load, plt, save


def main():
    selection = load(STUDY / "selection.json")
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.7), layout="constrained")
    rows = []
    for ax, (language, title) in zip(axes, NAMES.items()):
        kind = selection["selected"][language]["kind"]
        path = (
            STUDY
            / "evaluation"
            / language
            / PRIMARY[language]
            / kind
            / "42/predictions.csv"
        )
        with path.open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        scores = np.array([[float(r["p_" + c]) for c in LABELS] for r in records])
        truth = np.array([r["reference"] for r in records])
        assert np.isfinite(scores).all() and np.allclose(scores.sum(1), 1, atol=1e-6)
        assert all(
            LABELS[int(p.argmax())] == r["prediction"] for p, r in zip(scores, records)
        )
        values = {}
        for index, (label, colour) in enumerate(
            zip(LABELS, ["#145b98", "#168e88", "#a47728", "#8661a1"])
        ):
            fpr, tpr, _ = roc_curve(truth == label, scores[:, index])
            values[label] = float(auc(fpr, tpr))
            ax.plot(fpr, tpr, color=colour, lw=1.2, label=label.title())
        ax.plot([0, 1], [0, 1], ls=":", color="#9099a1", lw=0.8)
        ax.set_title(title)
        ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="False positive rate")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.grid(alpha=0.15)
        rows.append(
            {
                "language": language,
                "corpus": PRIMARY[language],
                "model": kind,
                "seed": 42,
                "clips": len(records),
                "class_auc": values,
                "macro_auc": float(np.mean(list(values.values()))),
                "prediction_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    axes[0].set_ylabel("True positive rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8
    )
    save(fig, "selected_roc")
    (OUT / "selected_roc.json").write_text(
        json.dumps(
            {
                "scope": "One-vs-rest, descriptive selected seed-42 primary tests; no threshold or model selection",
                "results": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print([(r["language"], round(r["macro_auc"], 4)) for r in rows])


if __name__ == "__main__":
    main()
