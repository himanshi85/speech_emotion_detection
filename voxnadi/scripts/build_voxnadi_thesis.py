"""Build the academic VoxNadi report from the manuscript and measured results."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from os.path import relpath
from pathlib import Path
import re
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
THESIS = ROOT / "artifacts/thesis"
STUDY = ROOT / "artifacts/experiments/available-ser-v1"
FIGURES = STUDY / "summary"
RESULTS_FIGURES = THESIS / "results_figures"
OLD = THESIS / "handover/phase1-final"
OPEN_JL = ROOT / "artifacts/experiments/open-jl-evaluation-v1"
LABELS = ("neutral", "happy", "sad", "angry")
# Slides 11 and 13, transcribed from the embedded original charts.
REFERENCE = {"en": (1850, 2050, 1750, 2150), "hi": (363, 76, 158, 105)}
MODELS = {
    "mfcc": "MFCC baseline", "cnn-mfcc": "CNN–MFCC", "cnn-bilstm-attention": "CNN–BiLSTM with attention",
    "hubert": "HuBERT Base", "xls-r": "wav2vec 2.0 XLS-R 300M", "wavlm": "WavLM Base Plus",
    "beats": "BEATs Iter3", "emotion2vec": "emotion2vec+ Base", "majority": "Training-set majority",
}
CORPORA = {
    "cremad": ("CREMA-D", "English", "data/manifests/corpus.json"),
    "ravdess": ("RAVDESS speech", "English", "data/manifests/corpus.json"),
    "vishlb_hindi_v1": ("Speech Emotion Recognition Hindi", "Hindi", "artifacts/experiments/hindi-emotion-v1/data/manifests/corpus.json"),
    "basis_gu_in": ("Basis Global Emotions", "Gujarati", "artifacts/experiments/gujarati-emotion-v1/data/manifests/corpus.json"),
}
BENCHMARKS = (
    ("cremad", "en", "test", "CREMA-D", "Within-corpus test"),
    ("ravdess", "en", "external_test", "RAVDESS speech", "External test of English heads"),
    ("vishlb_hindi_v1", "hi", "test", "Speech Emotion Recognition Hindi", "Within-corpus test"),
    ("basis_gu_in", "gu", "test", "Basis Global Emotions (gu-IN)", "Within-corpus test"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def inventory():
    manifests = {path: read_json(ROOT / path)["records"] for path in {v[2] for v in CORPORA.values()}}
    return {key: [r for r in manifests[path] if r["dataset"] == key] for key, (_, _, path) in CORPORA.items()}


def validation_leader(code):
    runs = read_json(STUDY / "validation" / code / "archive_seal.json")["runs"]
    by_model = {model: [run for run in runs if run["kind"] == model] for model in MODELS if model != "majority"}
    if any({run["seed"] for run in group} != {42, 43, 44} or len(group) != 3 for group in by_model.values()):
        raise ValueError(f"Incomplete validation groups for {code}")
    return max(by_model, key=lambda model: mean(run["validation_macro_f1"] for run in by_model[model]))


def portions(values):
    return [value / sum(values) * 100 for value in values]


def distribution_rows(data):
    english = data["cremad"] + data["ravdess"]
    hindi = data["vishlb_hindi_v1"]
    gujarati = data["basis_gu_in"]
    labelled = lambda rows: tuple(Counter(r["label"] for r in rows)[label] for label in LABELS)
    return [
        ("Deck English", REFERENCE["en"]), ("VoxNadi English", labelled(english)),
        ("Deck Hindi", REFERENCE["hi"]), ("VoxNadi Hindi", labelled(hindi)),
        ("VoxNadi Gujarati", labelled(gujarati)),
    ]


def own_distribution_rows(data):
    rows = []
    for key, label in (("cremad", "CREMA-D"), ("ravdess", "RAVDESS speech"),
                       ("vishlb_hindi_v1", "Hindi benchmark"), ("basis_gu_in", "Basis Gujarati")):
        counts = Counter(row["label"] for row in data[key])
        rows.append((label, tuple(counts[emotion] for emotion in LABELS)))
    return rows


def make_distribution_figure(rows=None, stem=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    rows = rows if rows is not None else distribution_rows(inventory())
    stem = stem or FIGURES / "thesis_common_label_distribution"
    colours = ("#305778", "#517c5e", "#a86d32", "#8d5066")
    fig, ax = plt.subplots(figsize=(9.2, 3.55), layout="constrained")
    for index, (_, counts) in enumerate(rows):
        start = 0.0
        for value, colour in zip(portions(counts), colours):
            ax.barh(index, value, left=start, color=colour, height=.67)
            if value >= 9:
                ax.text(start + value / 2, index, f"{value:.1f}%", color="white", va="center", ha="center", fontsize=11)
            start += value
    ax.set_yticks(range(len(rows)), [label for label, _ in rows], fontsize=11)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel("Share of clips within the four shared labels", fontsize=11)
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=9)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colours],
               [x.title() for x in LABELS], loc="outside lower center", ncol=4, frameon=False, fontsize=11)
    for ext in ("png", "svg"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)


def report_tables(data):
    distribution = read_csv(FIGURES / "dataset_distribution.csv")
    comparison = read_csv(FIGURES / "model_comparison.csv")
    official = read_json(FIGURES / "summary.json")
    assert official["complete"] and official["runs_per_language"] == dict.fromkeys(("en", "hi", "gu"), 24)
    for key, rows in data.items():
        for split, label in {(r["split"], r["label"]) for r in rows}:
            includes = [r for r in rows if r["split"] == split and r["label"] == label]
            count = next(r for r in distribution if (r["language"], r["split"], r["class"]) ==
                         (CORPORA[key][1], split, label))
            assert int(count["clips"]) == len(includes)
            assert int(count["speakers"]) == len({r["speaker_id"] for r in includes})
    assert sum(map(len, data.values())) == 7642

    inventory_table = [["Corpus", "Clips", "Speakers", "Audio", "Role"]]
    partitions = [["Corpus and split", "Clips", "Speakers", *[x.title() for x in LABELS]]]
    for key, (name, _, _) in CORPORA.items():
        rows = data[key]
        role = "External test" if key == "ravdess" else "Train, validation, test"
        inventory_table.append([name, f"{len(rows):,}", str(len({r['speaker_id'] for r in rows})),
                                f"{sum(r['duration_seconds'] for r in rows)/3600:.2f} h", role])
        short = {"cremad":"CREMA-D","ravdess":"RAVDESS","vishlb_hindi_v1":"Hindi","basis_gu_in":"Gujarati"}[key]
        for split in ("train", "validation", "test", "external_test"):
            selected = [r for r in rows if r["split"] == split]
            if selected:
                tallies = Counter(r["label"] for r in selected)
                partitions.append([f"{short} {split.replace('_', ' ')}", f"{len(selected):,}",
                                   str(len({r['speaker_id'] for r in selected})), *[f"{tallies[k]:,}" for k in LABELS]])
    shares = [["Corpus group", "Four-label total", *[x.title() for x in LABELS]]]
    for name, counts in distribution_rows(data):
        shares.append([name, f"{sum(counts):,}", *[f"{count:,} ({share:.1f}%)" for count, share in zip(counts, portions(counts))]])
    own_shares = [shares[0]] + [
        [name, f"{sum(counts):,}", *[f"{count:,} ({share:.1f}%)"
                                    for count, share in zip(counts, portions(counts))]]
        for name, counts in own_distribution_rows(data)
    ]
    by_partition = {(r["language"], r["split"], r["model"]): r for r in comparison}
    short_names = ("CREMA-D", "RAVDESS", "Hindi", "Gujarati")
    results = [["Architecture", *short_names]]
    exact = {}
    per_class = [["Evaluation corpus", "Emotion", "Clips", "Speakers", "Precision", "Recall", "F1"]]
    leaders = {code: validation_leader(code) for code in ("en", "hi", "gu")}
    for (key, code, split, _, _), short in zip(BENCHMARKS, short_names):
        language = CORPORA[key][1]
        exact[key] = [["Architecture", "Accuracy", "Macro F1", "UAR"]]
        for model, name in MODELS.items():
            row = by_partition[language, split, model]
            exact[key].append([name, *[f"{float(row[f'{metric}_mean']):.3f}"
                                      for metric in ("accuracy", "macro_f1", "uar")]])
        measured = read_csv(STUDY / "evaluation" / code / split / "per_class.csv")
        for label in LABELS:
            rows = [r for r in measured if r["kind"] == leaders[code] and r["class"] == label]
            assert {int(r["seed"]) for r in rows} == {42, 43, 44} and len(rows) == 3
            support = next(r for r in distribution if (r["language"], r["split"], r["class"]) ==
                           (language, split, label))
            per_class.append([short, label.title(), support["clips"], support["speakers"],
                              *[f"{mean(float(row[field]) for row in rows):.3f}"
                                for field in ("precision", "recall", "f1-score")]])
    for model, name in MODELS.items():
        cells = []
        for key, _, split, _, _ in BENCHMARKS:
            row = by_partition[CORPORA[key][1], split, model]
            uncertainty = f" ± {float(row['macro_f1_sd']):.3f}" if row["macro_f1_sd"] else ""
            cells.append(f"{float(row['macro_f1_mean']):.3f}{uncertainty}")
        results.append([name, *cells])
    transfer = [["Test language", "English only", "Target only", "Pooled", "English adapted"]]
    transfer_rows = {(r["target"], r["method"]): float(r["macro_f1_mean"])
                     for r in read_csv(STUDY / "transfer/comparison.csv")}
    for code, label in (("hi", "Hindi"), ("gu", "Gujarati")):
        transfer.append([label, *[f"{transfer_rows[code, m]:.3f}" for m in ("en-only", f"{code}-only", "pooled", "english-adapted")]])
    return {
        "inventory": (inventory_table, [.31,.10,.14,.12,.33]),
        "partitions": (partitions, [.30,.11,.12,.12,.12,.11,.12]),
        "shares": (shares, [.23,.15,.17,.15,.15,.15]),
        "own_shares": (own_shares, [.23,.15,.17,.15,.15,.15]),
        "results": (results, [.34,.165,.165,.165,.165]),
        "transfer": (transfer, [.22,.195,.195,.195,.195]),
        "per_class": (per_class, [.22,.15,.10,.13,.15,.13,.12]),
        **{key: (rows, [.43,.19,.19,.19]) for key, rows in exact.items()},
    }


def assets():
    runs = read_json(STUDY / "validation/en/archive_seal.json")["runs"]
    wavlm = next(row for row in runs if (row["kind"], row["seed"]) == ("wavlm", 42))
    return {
        "composition": FIGURES / "thesis_common_label_distribution.png",
        "own_composition": RESULTS_FIGURES / "Thesis_Audited_Corpus_Composition.png",
        "speakers": FIGURES / "speaker_distribution.png",
        "architecture": OLD / "diagrams/voxnadi_system_architecture.png",
        "decision": OLD / "diagrams/voxnadi_emotion_decisions.png",
        "timeline": OLD / "figures/public_demo_timeline.png",
        "playback": OLD / "figures/spectrum_playback.jpg",
        "acoustics": OLD / "figures/public_demo_acoustics.png",
        "results": RESULTS_FIGURES / "Thesis_Model_Performance_Comparison.png",
        "emotion_performance": RESULTS_FIGURES / "Thesis_Emotion_Wise_Performance.png",
        "confusion": RESULTS_FIGURES / "Thesis_Confusion_Matrices.png",
        "curves": STUDY / wavlm["run"] / "learning_curves.png",
        "transfer": STUDY / "transfer/train_test_language.png",
        "expanded_validation": RESULTS_FIGURES / "Expanded_Data_WavLM_Validation.png",
        "open_jl_confusion": RESULTS_FIGURES / "JL_Corpus_WavLM_Confusion.png",
    }


def open_jl_tables(evaluation):
    rows = [["Training condition", "Accuracy", "Macro F1", "UAR"]]
    for row in evaluation["summary"]:
        model = "MFCC" if row["model"] == "mfcc" else "WavLM"
        rows.append([f"{model}, {row['condition']}", *[
            f"{row[key + '_mean']:.3f} ± {row[key + '_sd']:.3f}"
            for key in ("accuracy", "macro_f1", "uar")
        ]])
    seed42 = {row["condition"]: row["classification_report"] for row in evaluation["model_runs"]
              if row["kind"] == "wavlm" and row["seed"] == 42}
    by_class = [["Emotion", "Clips", "Original recall", "TESS-expanded recall"]]
    for label in LABELS:
        by_class.append([label.title(), str(evaluation["counts"][label]),
                         *[f"{seed42[condition][label]['recall']:.1%}"
                           for condition in ("original", "TESS-expanded")]])
    return {"open_jl": (rows, [.34,.22,.22,.22]), "open_jl_recall": (by_class, [.25,.15,.27,.33])}


def make_open_jl_figure(evaluation):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import numpy as np

    runs = {row["condition"]: row for row in evaluation["model_runs"]
            if row["kind"] == "wavlm" and row["seed"] == 42}
    names = [label.title() for label in LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.65), layout="constrained")
    for ax, (condition, title) in zip(axes, (("original", "CREMA-D training"),
                                             ("TESS-expanded", "CREMA-D + TESS training")), strict=True):
        counts = np.array(runs[condition]["confusion_matrix"])
        ratios = counts / counts.sum(axis=1, keepdims=True)
        image = ax.imshow(ratios, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(counts.shape):
            ax.text(j, i, str(counts[i, j]), ha="center", va="center",
                    color="white" if ratios[i, j] > .55 else "#1e293b", fontsize=12)
        ax.set(title=title, xlabel="Predicted expression")
        ax.set_xticks(range(4), names, rotation=25)
        ax.set_yticks(range(4), names)
    axes[0].set_ylabel("Reference expression")
    fig.colorbar(image, ax=list(axes), shrink=.74, label="Fraction of reference row")
    stem = RESULTS_FIGURES / "JL_Corpus_WavLM_Confusion"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=.12)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def build(template, manuscript, output):
    from docx import Document
    from docx.enum.section import WD_SECTION_START
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt
    from build_phase1_final_report import (TEMPLATE_HASH, anchor_for_float, bookmark, index_entries,
                                          paragraph, setup_section, table, xml)

    if hashlib.sha256(template.read_bytes()).hexdigest() != TEMPLATE_HASH:
        raise ValueError("Use the reviewed institutional Phase I outline")
    source = manuscript.read_text(encoding="utf-8")
    pages = [re.split(r"\n\s*\n", page.strip()) for page in source.split("<!-- PAGE -->")]
    catalog = report_tables(inventory())
    figs = assets()
    if "{{TABLE open_jl}}" in source:
        evaluation = read_json(OPEN_JL / "evaluation.json")
        if evaluation["clips"] != 959 or evaluation["speakers"] != 4 or len(evaluation["model_runs"]) != 12:
            raise ValueError("The JL-Corpus results do not match the final report")
        catalog.update(open_jl_tables(evaluation))
    caption_re = re.compile(r"(Figure|Table) (\d+\.\d+|A\.\d+)\. (.+)")
    entries = [(blocks[0][2:], n, f"section_{n}")
               for n, blocks in enumerate(pages, 1) if blocks[0].startswith("# ") and n != 1 and n != 5]
    float_lists = {"Table": [], "Figure": []}
    for n, blocks in enumerate(pages, 1):
        for block in blocks:
            match = caption_re.fullmatch(block)
            if match:
                kind, number, label = match.groups()
                float_lists[kind].append((f"{kind} {number} {label}", n, anchor_for_float(kind, number)))
    doc = Document(template)
    for child in list(doc._element.body):
        if child.tag != qn("w:sectPr"):
            doc._element.body.remove(child)
    doc.core_properties.title = "VoxNadi Speech Emotion Recognition and Conversation Analysis"
    doc.core_properties.subject = "M Tech Data Science Project Phase I"
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.comments = ""
    settings = doc.settings.element
    update = settings.find(qn("w:updateFields"))
    if update is None:
        settings.append(xml("updateFields", val="true"))
    else:
        update.set(qn("w:val"), "true")
    setup_section(doc.sections[0], front=True)
    identifiers = set()
    source_pages = []
    for n, blocks in enumerate(pages, 1):
        if n == 8:
            setup_section(doc.add_section(WD_SECTION_START.NEW_PAGE), front=False)
        source_blocks = []
        for j, block in enumerate(blocks):
            node = None
            if block.startswith("# "):
                node = paragraph(doc, block[2:], 24 if n == 1 else 16, before=35 if n == 1 else 0,
                                 after=16, align=WD_ALIGN_PARAGRAPH.CENTER,
                                 style="Title" if n == 1 else "Heading 1", bold=True, keep=True, line=1.12)
                if any(anchor == f"section_{n}" for _, _, anchor in entries):
                    bookmark(node, f"section_{n}", identifiers)
            elif block.startswith("## "):
                node = paragraph(doc, block[3:], 13, before=8 if j else 0, after=6,
                                 align=WD_ALIGN_PARAGRAPH.LEFT, style="Heading 2", bold=True, keep=True)
            elif block in ("{{CONTENTS}}", "{{FIGURES}}", "{{TABLES}}"):
                index_entries(doc, entries if block == "{{CONTENTS}}" else
                              float_lists["Figure" if block == "{{FIGURES}}" else "Table"])
                source_blocks.append("\n".join(title for title, _, _ in (entries if block == "{{CONTENTS}}" else
                                      float_lists["Figure" if block == "{{FIGURES}}" else "Table"])))
                continue
            elif (match := re.fullmatch(r"\{\{TABLE ([\w_]+)\}\}", block)) or block.startswith("|"):
                if match:
                    rows, widths = catalog[match[1]]
                else:
                    raw = [[field.strip() for field in line.strip("|").split("|")] for line in block.splitlines()]
                    rows = [raw[0], *raw[2:]]
                    widths = {"Language and study": [.27,.44,.15,.14],
                              "Model family": [.35,.65],
                              "Data source": [.28,.12,.12,.12,.12,.12,.12],
                              "System check": [.34,.66],
                              "Research stage": [.28,.72],
                              "Language and model": [.34,.22,.22,.22],
                              "Training condition": [.35,.22,.22,.21],
                              "Emotion": [.19,.15,.22,.22,.22]}.get(rows[0][0])
                table(doc, rows, widths, numeric=bool(match))
                source_blocks.append("\n".join(["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * len(rows[0])) + " |",
                                                *["| " + " | ".join(row) + " |" for row in rows[1:]]]))
                continue
            elif (match := re.fullmatch(r"\{\{FIGURE ([\w_]+) ([\d.]+)\}\}", block)):
                node = paragraph(doc, "", before=6, after=3, align=WD_ALIGN_PARAGRAPH.CENTER, keep=True, line=1)
                graphic = node.add_run().add_picture(str(figs[match[1]]), width=Inches(float(match[2])))
                graphic._inline.docPr.set("descr", blocks[j+1])
                source_blocks.append(f"![{blocks[j + 1]}]({relpath(figs[match[1]], THESIS)})")
                continue
            elif (match := caption_re.fullmatch(block)):
                kind, number, _ = match.groups()
                node = paragraph(doc, block, 10.5, before=7 if kind == "Table" else 1, after=5 if kind == "Table" else 8,
                                 align=WD_ALIGN_PARAGRAPH.CENTER, keep=kind == "Table", line=1.05)
                bookmark(node, anchor_for_float(kind, number), identifiers)
            elif n == 1:
                node = paragraph(doc, block, 16 if j == 1 else 12,
                                 before=15 if block.startswith("**") else 0, after=9,
                                 align=WD_ALIGN_PARAGRAPH.CENTER, bold=j <= 3)
            elif re.match(r"^\[\d+\]", block):
                node = paragraph(doc, block, 10.5, after=7, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.07)
                node.paragraph_format.keep_together = True
                node.paragraph_format.left_indent = Inches(.26)
                node.paragraph_format.first_line_indent = Inches(-.26)
            else:
                node = paragraph(doc, block, before=7 if j and (blocks[j-1].startswith("|") or blocks[j-1].startswith("{{TABLE ")) else 0,
                                 after=8, align=WD_ALIGN_PARAGRAPH.LEFT if n in (2, 3) else WD_ALIGN_PARAGRAPH.JUSTIFY)
            if j == 0 and n not in (1, 8):
                node.paragraph_format.page_break_before = True
            source_blocks.append(block)
        source_pages.append("\n\n".join(source_blocks))
    assert identifiers == {anchor for _, _, anchor in entries + float_lists["Table"] + float_lists["Figure"]}
    output.mkdir(parents=True, exist_ok=True)
    doc.save(output / "MTech_Thesis_Report.docx")
    (output / "MTech_Thesis_Report.md").write_text("\n\n".join(source_pages) + "\n", encoding="utf-8")
    print(f"Built {len(pages)} planned pages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", action="store_true")
    parser.add_argument("--final-figures", action="store_true")
    parser.add_argument("--template", type=Path)
    parser.add_argument("--manuscript", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.figure:
        make_distribution_figure()
    elif args.final_figures:
        make_distribution_figure(own_distribution_rows(inventory()), RESULTS_FIGURES / "Thesis_Audited_Corpus_Composition")
        make_open_jl_figure(read_json(OPEN_JL / "evaluation.json"))
    else:
        build(args.template, args.manuscript, args.output)
