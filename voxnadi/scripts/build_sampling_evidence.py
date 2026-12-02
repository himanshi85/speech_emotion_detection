"""Reconcile completed sampling predictions and export thesis figures; no model loading."""
from __future__ import annotations

from collections import Counter
import csv
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "2"
cache = Path(__file__).resolve().parents[1] / "artifacts/verification/render_cache"
cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score

from abi.common import LABELS, fingerprint, now, read_json, sha256, write_csv, write_json

PROJECT = Path(__file__).resolve().parents[1]
STUDY = PROJECT / "artifacts/experiments/generalisation-improvement-v3"
OUT = PROJECT / "artifacts/thesis/generalisation-improvement-v3/sampling"
LANGUAGES = {"hi": "Hindi", "gu": "Gujarati", "en": "English"}
CONDITIONS = {"uniform": "T1", "uniform-replacement": "T1R", "class-balanced": "T2", "speaker-source-balanced": "T3"}


def predictions(path, reference):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    mapped = {r["clip_id"]: r for r in rows}
    if len(mapped) != len(rows) or set(mapped) != {r["clip_id"] for r in reference}:
        raise ValueError("Prediction cohort differs: " + str(path))
    truth, guesses = [], []
    for expected in reference:
        row = mapped[expected["clip_id"]]
        if row["reference"] != expected["label"]:
            raise ValueError("Saved reference label differs")
        probabilities = np.array([float(row["p_" + label]) for label in LABELS])
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1, atol=1e-6):
            raise ValueError("Saved probabilities invalid")
        if row["prediction"] != LABELS[probabilities.argmax()]:
            raise ValueError("Saved decision differs from probability argmax")
        truth.append(LABELS.index(row["reference"])); guesses.append(LABELS.index(row["prediction"]))
    return {"accuracy": float(accuracy_score(truth, guesses)),
            "macro_f1": float(f1_score(truth, guesses, labels=range(4), average="macro", zero_division=0)),
            "uar": float(recall_score(truth, guesses, labels=range(4), average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(truth, guesses, labels=range(4)).tolist(),
            "classification_report": classification_report(truth, guesses, labels=range(4), target_names=LABELS, output_dict=True, zero_division=0)}


def compare_metrics(measured, stored):
    for key in ("accuracy", "macro_f1", "uar"):
        if abs(measured[key] - stored[key]) > 1e-10:
            raise ValueError("Saved metric differs: " + key)
    if measured["confusion_matrix"] != stored["confusion_matrix"]:
        raise ValueError("Saved confusion matrix differs")
    for emotion in LABELS:
        for metric in ("precision", "recall", "f1-score", "support"):
            if abs(measured["classification_report"][emotion][metric] - stored["classification_report"][emotion][metric]) > 1e-10:
                raise ValueError("Saved per-emotion metric differs")


def main():
    sealed = read_json(STUDY / "manifest.json")
    protected = {**sealed["implementation"], **sealed["protected_artifacts"]}
    if any(sha256(PROJECT / name) != digest for name, digest in protected.items()):
        raise ValueError("Frozen source or protected report/selection changed")
    references = read_json(STUDY / "verification/reference_replay.json")["references"]
    selected = read_json(STUDY / "selection/sampling.json")
    inputs = {"manifest.json": sha256(STUDY / "manifest.json"),
              "selection/sampling.json": sha256(STUDY / "selection/sampling.json"),
              "verification/reference_replay.json": sha256(STUDY / "verification/reference_replay.json")}
    runs = []
    for ref in references:
        runs.append((ref["language"], "T0", read_json(PROJECT / ref["run"] / "run.json")))
    for path in (STUDY / "runs").glob("*/*/run.json"):
        run = read_json(path); identity = run["identity"]
        if run["status"] == "completed" and identity["kind"] == "xls-r" and identity["pooling"] == "last" and identity["seed"] == 42 and identity["learning_rate"] == .001 and identity["initialisation"] == "target-only":
            runs.append((identity["language"], CONDITIONS[identity["condition"]], run))
    if len(runs) != 15 or len({(language, condition) for language, condition, _ in runs}) != 15:
        raise ValueError("Expected three references and twelve completed sampling fits")
    conditions = ["T0", "T1", "T1R", "T2", "T3"]
    runs.sort(key=lambda r: (list(LANGUAGES).index(r[0]), conditions.index(r[1])))
    table, emotion_table, source_table, exposure, curve_rows = [], [], [], [], []
    lookup, interpretation = {}, {}
    supports = {}
    for language, title in LANGUAGES.items():
        cohort = [r for r in sealed["development_records"] if r["language"] == language and r["split"] == "validation"]
        supports[language] = {label: {"clips": sum(r["label"] == label for r in cohort),
            "source_speaker_ids": len({r["speaker_id"] for r in cohort if r["label"] == label})} for label in LABELS}
    for language, condition, run in runs:
        title = LANGUAGES[language]
        folder = PROJECT / run["run"]
        reference = [r for r in sealed["development_records"] if r["language"] == language and r["split"] == "validation"]
        actual = predictions(folder / "validation_predictions.csv", reference)
        compare_metrics(actual, run["metrics"])
        if sha256(folder / "best.pt") != run["best_checkpoint_sha256"]:
            raise ValueError("Checkpoint changed")
        for name in ("run.json", "validation_predictions.csv", "best.pt"):
            inputs[str((folder / name).relative_to(PROJECT))] = sha256(folder / name)
        lookup[language, condition] = run
        table.append({"language": title, "model": "XLS-R 300M + frozen-feature head", "condition": condition, "seed": 42,
            "partition": "validation", "clips": len(reference), "source_speaker_ids": len({r["speaker_id"] for r in reference}),
            "accuracy": actual["accuracy"], "macro_f1": actual["macro_f1"], "uar": actual["uar"],
            "best_epoch": run["best_epoch"], "training_seconds": run["training_seconds"],
            "run": run["run"], "selection_status": "historical reference" if condition == "T0" else "screening fit"})
        for label in LABELS:
            result = actual["classification_report"][label]
            emotion_table.append({"language": title, "condition": condition, "emotion": label,
                "precision": result["precision"], "recall": result["recall"], "f1": result["f1-score"],
                "clips": int(result["support"]), "source_speaker_ids": supports[language][label]["source_speaker_ids"]})
        for source in sorted({r["source_id"] for r in reference}):
            subset = [r for r in reference if r["source_id"] == source]
            # The full saved prediction map is reconciled above. Subsets are scored by matching IDs.
            with (folder / "validation_predictions.csv").open() as stream:
                mapped = {r["clip_id"]: r for r in csv.DictReader(stream)}
            truth = [LABELS.index(r["label"]) for r in subset]
            guess = [LABELS.index(mapped[r["clip_id"]]["prediction"]) for r in subset]
            source_table.append({"language": title, "source": source, "condition": condition, "clips": len(subset),
                "source_speaker_ids": len({r["speaker_id"] for r in subset}),
                "accuracy": accuracy_score(truth, guess), "macro_f1": f1_score(truth, guess, labels=range(4), average="macro", zero_division=0),
                "uar": recall_score(truth, guess, labels=range(4), average="macro", zero_division=0)})
        if condition != "T0":
            path = folder / "sampling_exposure.json"; mass = read_json(path)
            inputs[str(path.relative_to(PROJECT))] = sha256(path)
            training = [r for r in sealed["development_records"] if r["language"] == language and r["split"] == "train"]
            counts = Counter(r["speaker_id"] for r in training)
            dominant = [speaker for speaker, _ in counts.most_common(2)]
            for field in ("label", "source_id", "speaker_id"):
                if abs(sum(mass["expected_mass"][field].values()) - 1) > 1e-9:
                    raise ValueError("Expected sampling mass does not sum to one")
            for epoch in mass["realised_by_epoch"]:
                if any(sum(epoch[field].values()) != len(training) for field in ("label", "source_id", "speaker_id")):
                    raise ValueError("Sampling draw counts differ")
            realised = [sum(epoch["speaker_id"].get(speaker, 0) for speaker in dominant)/len(training) for epoch in mass["realised_by_epoch"]]
            exposure.append({"language": title, "condition": condition, "fixed_dominant_source_speaker_ids": "|".join(dominant),
                "original_recording_share": sum(counts[s] for s in dominant)/len(training),
                "expected_draw_share": sum(mass["expected_mass"]["speaker_id"][s] for s in dominant),
                "realised_mean_epoch_draw_share": float(np.mean(realised)), "observed_epochs": len(realised),
                "training_recordings": len(training)})
            for h in run["history"]:
                curve_rows.append({"language": title, "condition": condition, "epoch": h["epoch"],
                    "train_loss": h["train"]["unweighted_loss"], "validation_loss": h["validation"]["unweighted_loss"],
                    "train_macro_f1": h["train"]["macro_f1"], "validation_macro_f1": h["validation"]["macro_f1"]})
    identity = {"source_sha256": sha256(Path(__file__)), "inputs": inputs}
    output = OUT / fingerprint(identity)[:12]
    output.mkdir(parents=True, exist_ok=True)
    (output / "build_source.py").write_bytes(Path(__file__).read_bytes())
    write_json(output / "build_state.json", {"status": "building", "started_at": now(), "identity": fingerprint(identity)})
    for name, values in (("model_performance", table), ("emotion_wise_performance", emotion_table),
                         ("source_performance", source_table), ("speaker_exposure", exposure), ("raw_learning_curves", curve_rows)):
        write_csv(output / (name + ".csv"), values)
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    figure_paths = []
    def save(fig, name):
        for extension in ("svg", "png"):
            path = output / (name + "." + extension)
            fig.savefig(path, dpi=300, bbox_inches="tight")
            figure_paths.append(str(path.relative_to(PROJECT)))
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), sharey=True, layout="constrained")
    colours = ["#8db7df", "#18558b", "#338b94"]
    for ax, (language, title) in zip(axes, LANGUAGES.items()):
        for offset, (metric, label, colour) in enumerate(zip(("accuracy", "macro_f1", "uar"), ("Accuracy", "Macro F1", "UAR"), colours)):
            values = [100*lookup[language, condition]["metrics"][metric] for condition in conditions]
            bars = ax.bar(np.arange(5)+(offset-1)*.24, values, .24, label=label, color=colour)
            if metric == "macro_f1": ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        ax.set_xticks(range(5), conditions); ax.set_ylim(0, 107); ax.set_title(title); ax.set_xlabel("Sampling condition")
    axes[0].set_ylabel("Validation performance (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("XLS-R sampling comparison · seed 42 · identical validation recordings")
    save(fig, "model_performance_comparison")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    for ax, (language, title) in zip(axes, LANGUAGES.items()):
        values = np.array([[100*lookup[language, c]["metrics"]["classification_report"][label]["recall"] for c in conditions] for label in LABELS])
        im = ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (i,j), value in np.ndenumerate(values):
            ax.text(j,i,f"{value:.1f}",ha="center",va="center",color="white" if value>60 else "#142c45")
        ax.set_xticks(range(5), conditions); ax.set_title(title)
        ax.set_yticks(range(4), [f"{label.title()} (n={supports[language][label]['clips']}, s={supports[language][label]['source_speaker_ids']})" for label in LABELS])
    fig.colorbar(im, ax=axes, label="Validation recall (%)", shrink=.8)
    fig.suptitle("Emotion-wise recall · n recordings, s source speaker IDs")
    save(fig, "emotion_wise_recall")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True, layout="constrained")
    for ax, (language, title) in zip(axes, LANGUAGES.items()):
        group = [next(r for r in exposure if r["language"] == title and r["condition"] == c) for c in conditions[1:]]
        for offset, field, label, colour in ((-.18,"expected_draw_share","Expected exposure","#8db7df"),(.18,"realised_mean_epoch_draw_share","Observed epoch mean","#18558b")):
            ax.bar(np.arange(4)+offset,[100*r[field] for r in group],.36,label=label,color=colour)
        ax.axhline(100*group[0]["original_recording_share"],color="#bc793c",linestyle="--",label="Original recording share")
        ax.set_xticks(range(4),conditions[1:]);ax.set_ylim(0,103);ax.set_title(title)
    axes[0].set_ylabel("Draws assigned to the same two dominant IDs (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Speaker exposure changes; original recordings and source IDs are preserved")
    save(fig, "speaker_exposure")
    for metric, label, factor in (("unweighted_loss","Unweighted cross-entropy",1),("macro_f1","Macro F1 (%)",100)):
        fig, axes = plt.subplots(3,4,figsize=(16,10),layout="constrained")
        for row, (language,title) in enumerate(LANGUAGES.items()):
            for col,condition in enumerate(conditions[1:]):
                run=lookup[language,condition]; ax=axes[row,col]
                for split, colour in (("train","#18558b"),("validation","#cc803a")):
                    ax.plot([h["epoch"] for h in run["history"]],[factor*h[split][metric] for h in run["history"]],label=split,color=colour,linewidth=1.5)
                ax.axvline(run["best_epoch"],linestyle=":",color="#75869a",label="Best validation F1 epoch")
                ax.set_title(f"{title} · {condition}");ax.set_xlabel("Epoch");ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
                if col==0:ax.set_ylabel(label)
                if metric=="macro_f1":ax.set_ylim(0,103)
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
        fig.suptitle(f"Raw {label} curves · evaluation mode on train and validation")
        save(fig,"learning_curves_"+metric)
    fig, axes=plt.subplots(3,2,figsize=(11,13),layout="constrained")
    for row,(language,title) in enumerate(LANGUAGES.items()):
        winner=CONDITIONS[selected[language]["identity"]["condition"]]
        base, candidate = lookup[language,"T0"]["metrics"], lookup[language,winner]["metrics"]
        interpretation[language]={"selected_condition":winner,"baseline_macro_f1":base["macro_f1"],"candidate_macro_f1":candidate["macro_f1"],
            "macro_f1_change_percentage_points":100*(candidate["macro_f1"]-base["macro_f1"]),
            "uar_change_percentage_points":100*(candidate["uar"]-base["uar"]),
            "new_zero_recall_non_neutral_classes":[label for label in LABELS[1:] if candidate["classification_report"][label]["recall"]==0 and base["classification_report"][label]["recall"]>0],
            "promotion_status":"unqualified: continuous-conversation and independent confirmation gates open"}
        for col,condition in enumerate(("T0",winner)):
            matrix=np.array(lookup[language,condition]["metrics"]["confusion_matrix"])
            norm=matrix/matrix.sum(1,keepdims=True);ax=axes[row,col]
            ax.imshow(norm,cmap="Blues",vmin=0,vmax=1)
            for (i,j),value in np.ndenumerate(matrix):
                ax.text(j,i,f"{norm[i,j]*100:.1f}%\n({value}/{matrix[i].sum()})",ha="center",va="center",fontsize=9,color="white" if norm[i,j]>.6 else "#142c45")
            ax.set_xticks(range(4),LABELS,rotation=20);ax.set_yticks(range(4),LABELS)
            ax.set_title(f"{title} · {condition}"+(" reference" if col==0 else " selected sampling recipe"));ax.set_xlabel("Predicted expression");ax.set_ylabel("Reference expression")
    fig.suptitle("Row-normalised validation confusion · cell counts retained")
    save(fig,"selected_confusion_comparison")
    findings={"generated_at":now(),"study_id":"generalisation-improvement-v3","encoder":"XLS-R 300M","scope":"Seed-42 validation screening only; not new test results or an independent confirmation cohort",
        "conditions":{"T0":"Preserved weighted-loss reference","T1":"Unweighted loss, uniform permutation","T1R":"Unweighted loss, uniform replacement",
            "T2":"Unweighted loss, emotion-balanced replacement","T3":"Unweighted loss, emotion/source/speaker-balanced replacement"},
        "findings":interpretation,"validation_support":supports,
        "limitations":["One seed at sampling screening; no seed-standard-deviation or significance claim",
            "T0 is the preserved XLS-R reference in each language, not the deployed prototype or English emotion2vec candidate",
            "Hindi validation contains only two source speaker IDs; Gujarati has four recordings/two source IDs per non-neutral class",
            "Gujarati's selected Macro-F1 recipe reduces UAR and loses Angry recall; it is not a qualified improvement",
            "Changing sampling exposure does not add independent people or recordings",
            "Raw curves are preserved; train and validation losses are not required to meet",
            "The continued queue is unchanged; sampling selection follows the frozen protocol, not application-promotion rules"],
        "figure_captions":{"model_performance_comparison":"XLS-R frozen-feature heads: accuracy, Macro F1 and UAR on identical development recordings. T0 is the preserved seed-42 XLS-R reference; T1–T3 are newly trained heads on the same features. No test partition was evaluated.",
            "emotion_wise_recall":"Per-emotion recall with recording and source-speaker support. Small minority support makes Gujarati recall sensitive to individual examples.",
            "speaker_exposure":"Expected and observed exposure of the same original top-two source speaker IDs, averaged over each run's actual epochs. The dashed line is original recording share; these are not new speaker-diversity measurements.",
            "learning_curves":"Unsmoothed per-epoch evaluation-mode metrics, with the selected validation-F1 epoch marked. Earlier weighted-loss training curves are not mixed into the new unweighted-loss grid.",
            "selected_confusion_comparison":"Historical reference versus validation-selected sampling recipe. Each cell retains both row percentage and original numerator/denominator; a higher Macro F1 does not guarantee better minority recall."}}
    write_json(output/"findings.json",findings)
    write_json(output/"verification.json",{"checked_at":now(),"passed":True,"reconciled_runs":15,"new_training_runs":12,
        "scope":"Recording IDs, reference labels, probability normalisation, argmax decisions, all aggregate/per-class metrics, confusion counts, weights and sampling counts", "identity":identity,
        "protected_artifacts_unchanged":True,"figure_files":figure_paths})
    if any(sum(r["language"] == language for r in table) != 5 for language in LANGUAGES.values()):
        raise ValueError("Each language must have exactly five comparison rows")
    write_json(output / "build_state.json", {"status": "complete", "finished_at": now(), "identity": fingerprint(identity)})
    write_json(OUT/"latest.json",{"generated_at":now(),"directory":str(output.relative_to(PROJECT)),"identity":fingerprint(identity)})
    print("Verified 15 run/reference results and exported 5 tables plus 6 SVG/PNG figures to "+str(output.relative_to(PROJECT)))
    for language,finding in interpretation.items():
        print(LANGUAGES[language],finding["selected_condition"],f"Macro F1 {finding['candidate_macro_f1']:.4f}; change {finding['macro_f1_change_percentage_points']:+.2f} pp; UAR change {finding['uar_change_percentage_points']:+.2f} pp")


if __name__=="__main__":
    main()
