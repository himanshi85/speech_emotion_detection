"""Build the current-study academic thesis after numerical reconciliation.

The review copy is separate from the canonical report until rendering, page
navigation reconciliation and full visual inspection pass.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import mean, stdev
from zipfile import ZipFile

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml.ns import qn
from docx.oxml import parse_xml
from docx.shared import Inches, Pt

from build_phase1_final_report import (
    TEMPLATE_HASH,
    WIDTH,
    bookmark,
    paragraph as source_paragraph,
    rich,
    run_style,
    setup_section,
    signature_lines,
    table as source_table,
    xml,
)

PROJECT = Path(__file__).resolve().parents[1]
STUDY = PROJECT / "artifacts/experiments/full-ser-32k-v1"
OUT = PROJECT / "artifacts/thesis/report-build-20261123-v2"
FIG = OUT / "figures"
TEMPLATE = OUT / "reference/MTech_Phase_I_Final_Report_Format.docx"
TEMPLATE_HASH = "3b16f0ca8aadddcd3af5933f9fc048436072a7b292941bb4da6d90b64f92f246"


def paragraph(*args, **kwargs):
    kwargs.setdefault("line", 1.5)
    return source_paragraph(*args, **kwargs)


def table(doc, rows, widths, numeric=False):
    fractions = widths or [1 / len(rows[0])] * len(rows[0])
    result = doc.add_table(rows=0, cols=len(rows[0]))
    result.alignment = WD_TABLE_ALIGNMENT.CENTER
    result.autofit = False
    for column, width in zip(result.columns, fractions):
        column.width = Inches(WIDTH * width)
    for i, values in enumerate(rows):
        row = result.add_row()
        properties = row._tr.get_or_add_trPr()
        properties.append(xml("cantSplit"))
        if i == 0:
            properties.append(xml("tblHeader"))
        for j, (cell, value, width) in enumerate(zip(row.cells, values, fractions)):
            cell.width = Inches(WIDTH * width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if numeric and j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.05
            rich(p, value, 12, i == 0)
            if i == 0:
                cell._tc.get_or_add_tcPr().append(xml("shd", fill="E8EFF5"))
    borders = xml("tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        borders.append(xml(edge, val="single", sz=4, color="D9D9D9"))
    result._tbl.tblPr.append(borders)
    return result


NAMES = {"en": "English", "hi": "Hindi", "gu": "Gujarati"}
PRIMARY = {"en": "cremad", "hi": "vishlb_hindi_v1", "gu": "basis_gu_in"}
LABELS = ("neutral", "happy", "sad", "angry")
MODELS = json.loads((PROJECT / "configs/full_collection_ser.json").read_text())[
    "models"
]
MODELS = [kind for kind in MODELS if kind != "cnn-mfcc"]

MODEL_NAMES = {
    "mfcc": "MFCC baseline",
    "cnn-mfcc": "CNN MFCC",
    "cnn-bilstm-attention": "CNN BiLSTM attention",
    "hubert": "HuBERT Base",
    "xls-r": "XLS R 300M",
    "wavlm": "WavLM Base Plus",
    "beats": "BEATs Iter3",
    "emotion2vec": "emotion2vec+ Base",
    "majority": "Majority reference",
}
SOURCE_NAMES = {
    "cremad": "CREMA-D",
    "ravdess": "RAVDESS",
    "jl_corpus": "JL-Corpus",
    "tess": "TESS",
    "emov_db": "EmoV-DB",
    "vishlb_hindi_v1": "Hindi SER by Vishlb",
    "basis_hi_in": "Basis Hindi",
    "basis_gu_in": "Basis Gujarati",
    "rasa_hi": "Rasa Hindi",
    "rasa_gu": "Rasa Gujarati",
}
REFERENCES = [
    'S. B. Davis and P. Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences," IEEE Transactions on Acoustics, Speech, and Signal Processing, vol. 28, no. 4, pp. 357-366, 1980. doi: 10.1109/TASSP.1980.1163420.',
    'W.-N. Hsu et al., "HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units," 2021. https://arxiv.org/abs/2106.07447',
    'A. Babu et al., "XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale," 2021. https://arxiv.org/abs/2111.09296',
    'S. Chen et al., "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing," IEEE Journal of Selected Topics in Signal Processing, 2022. doi: 10.1109/JSTSP.2022.3188113. https://arxiv.org/abs/2110.13900',
    'S. Chen et al., "BEATs: Audio Pre-Training with Acoustic Tokenizers," 2022. https://arxiv.org/abs/2212.09058',
    'Z. Ma et al., "emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation," 2023. https://arxiv.org/abs/2312.15185',
    'emotion2vec, "emotion2vec+ Base," model card. https://huggingface.co/emotion2vec/emotion2vec_plus_base',
    'EmoBox, "Multilingual Multi-corpus Speech Emotion Recognition Toolkit and Benchmark," corpus inventory, 2024. https://github.com/emo-box/EmoBox',
    'H. Cao et al., "CREMA-D: Crowd-Sourced Emotional Multimodal Actors Dataset," IEEE Transactions on Affective Computing, 2014. doi: 10.1109/TAFFC.2014.2336244. Dataset: https://github.com/CheyneyComputerScience/CREMA-D',
    'S. R. Livingstone and F. A. Russo, "The Ryerson Audio-Visual Database of Emotional Speech and Song," PLOS ONE, vol. 13, no. 5, 2018. doi: 10.1371/journal.pone.0196391. Dataset: https://zenodo.org/records/1188976',
    'vishlb, "Speech Emotion Recognition Hindi," Kaggle dataset, version 1. https://www.kaggle.com/datasets/vishlb/speech-emotion-recognition-hindi',
    'Basis, "Basis Global Emotions," dataset and publisher documentation. https://huggingface.co/datasets/basis-ai/basis-global-emotions',
    'K. Pichora-Fuller and K. Dupuis, "Toronto Emotional Speech Set," Borealis, version 1, 2020. doi: 10.5683/SP2/E8H2MF.',
    'Numediart, "EmoV-DB: The Emotional Voices Database," dataset and source documentation. https://github.com/numediart/EmoV-DB',
    'AI4Bharat, "Rasa: Towards Building an Expressive Multilingual Text-To-Speech Dataset for Indian Languages," dataset and source documentation. https://huggingface.co/datasets/ai4bharat/Rasa',
    'J. James, L. Tian and C. I. Watson, "An Open Source Emotional Speech Corpus for Human Robot Interaction Applications," Proceedings of Interspeech, 2018. https://www.isca-archive.org/interspeech_2018/james18_interspeech.html',
    'C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On Calibration of Modern Neural Networks," Proceedings of ICML, PMLR, vol. 70, pp. 1321-1330, 2017. https://proceedings.mlr.press/v70/guo17a.html',
    'Silero Team, "Silero VAD," pretrained voice activity detection. https://github.com/snakers4/silero-vad',
    'NVIDIA, "Nemotron 3 Diarization," pretrained model card. https://huggingface.co/nvidia/Nemotron-3-Diarization',
    'A. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision," Proceedings of ICML, PMLR, vol. 202, pp. 28492-28518, 2023. https://proceedings.mlr.press/v202/radford23a.html',
    'J. W. Du Bois et al., "Santa Barbara Corpus of Spoken American English," University of California, Santa Barbara. https://www.linguistics.ucsb.edu/research/santa-barbara-corpus-spoken-american-english',
]


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def score_text(row, metric):
    return f"{float(row[metric+'_mean']):.3f} ± {float(row[metric+'_sd']):.3f}"


class Manuscript:
    def __init__(self):
        self.pages = []
        self.current = None

    def page(self, title, *, chapter=False, front=False, index=False):
        self.current = {
            "title": title,
            "chapter": chapter,
            "front": front,
            "index": index,
            "blocks": [],
        }
        self.pages.append(self.current)

    def text(self, *values):
        self.current["blocks"].extend({"type": "text", "text": t} for t in values)

    def heading(self, text):
        self.current["blocks"].append({"type": "heading", "text": text})

    def table(self, caption, rows, widths=None, numeric=False):
        self.current["blocks"].append(
            {
                "type": "table",
                "caption": caption,
                "rows": rows,
                "widths": widths,
                "numeric": numeric,
            }
        )

    def figure(self, caption, filename, width=6.1):
        self.current["blocks"].append(
            {"type": "figure", "caption": caption, "file": filename, "width": width}
        )


def assemble():
    verification = load(STUDY / "verification.json")
    if not verification.get("summary_files_sha256"):
        raise ValueError("The final numerical tables have not been sealed")
    for name, expected in verification["summary_files_sha256"].items():
        if digest(PROJECT / name) != expected:
            raise ValueError("A reconciled report input changed: " + name)
    summary = load(STUDY / "summary/summary.json")
    selection = load(STUDY / "selection.json")
    if (
        not verification["passed"]
        or verification["training_runs"] != 72
        or not summary["complete"]
    ):
        raise ValueError("All 72 runs and their source evaluations must be verified")
    if digest(STUDY / "selection.json") != verification["selection_sha256"]:
        raise ValueError("Report selection differs from its reconciliation")
    if digest(TEMPLATE) != TEMPLATE_HASH:
        raise ValueError("Supplied academic format changed")
    n = load(OUT / "academic_narrative.json")
    data = load(STUDY / "manifest.json")["records"]
    scores = summary["model_comparison"]
    classes = summary["emotion_wise"]

    def result(language, model, corpus=None):
        return next(
            r
            for r in scores
            if (r["language"], r["model"], r["corpus"])
            == (language, model, corpus or PRIMARY[language])
        )

    def selected_class(language, emotion):
        kind = selection["selected"][language]["kind"]
        return next(
            r
            for r in classes
            if (r["language"], r["corpus"], r["model"], r["emotion"])
            == (language, PRIMARY[language], kind, emotion)
        )

    m = Manuscript()
    for title in (
        "VoxNadi",
        "Supervisor Approval",
        "Acknowledgement",
        "Abstract",
        "Table of Contents",
        "List of Figures",
        "List of Tables",
        "Abbreviations",
    ):
        m.page(title, front=True)
    m.pages[0]["blocks"] = [{"type": "cover"}]
    m.pages[1]["blocks"] = [{"type": "approval"}]
    m.pages[2]["blocks"] = [
        {
            "type": "text",
            "text": "I acknowledge the guidance and feedback received during this work. I thank the participants who consented to the development recordings and the authors and maintainers of the datasets and pretrained models cited in this report.",
        }
    ]
    abstract = "VoxNadi examines four-class speech emotion recognition in English, Hindi and Gujarati and integrates vocal-expression estimates into a conversation analysis application. The accepted collection contains 32,442 recordings: 10,964 English, 10,736 Hindi and 10,742 Gujarati. The comparison covers seven model families with three seeds per language, giving 63 trained classifiers. It compares MFCC statistics, a CNN BiLSTM architecture with attention and classifier heads over five frozen pretrained representations. Model selection uses validation macro F1; 147 reserved evaluations are reported separately by source."
    findings = []
    for language, name in NAMES.items():
        kind = selection["selected"][language]["kind"]
        r = result(language, kind)
        findings.append(
            f"{name}: {MODEL_NAMES[kind]}, macro F1 {score_text(r,'macro_f1')}"
        )
    m.pages[3]["blocks"] = [
        {"type": "text", "text": abstract},
        {
            "type": "text",
            "text": "The validation-selected families achieve the following primary test results across the three seeds: "
            + "; ".join(findings)
            + ". These corpora differ in class and speaker support, so their language scores are descriptive rather than a direct ranking of language difficulty.",
        },
        {
            "type": "text",
            "text": "The collection's main limitations are neutral-class dominance, concentration of Hindi and Gujarati training clips in two source voices, sparse Gujarati minority evaluation and potential prior corpus exposure in an emotion-specialist encoder. Shared-voice Rasa holdouts are treated as diagnostics. The application supports language selection, upload or recording, synchronised playback, transcript and speaker tracks, and exports. Public conversation timing and operational checks are measured separately; independently annotated conversational emotion remains future work.",
        },
        {
            "type": "text",
            "text": "Keywords: speech emotion recognition, multilingual speech, MFCC, self-supervised representations, macro F1, speaker-held-out evaluation, conversation analysis.",
        },
    ]
    m.pages[4]["blocks"] = [{"type": "index", "kind": "contents"}]
    m.pages[5]["blocks"] = [{"type": "index", "kind": "figures"}]
    m.pages[6]["blocks"] = [{"type": "index", "kind": "tables"}]
    m.pages[7]["blocks"] = [
        {
            "type": "table",
            "caption": "",
            "rows": [
                ["Term", "Meaning"],
                ["ASR", "Automatic speech recognition"],
                ["CNN", "Convolutional neural network"],
                ["BiLSTM", "Bidirectional long short-term memory"],
                ["DER", "Diarization error rate"],
                ["MFCC", "Mel-frequency cepstral coefficient"],
                ["SER", "Speech emotion recognition"],
                ["SD", "Sample standard deviation across training seeds"],
                ["SSL", "Self-supervised learning"],
                ["TTS", "Text-to-speech"],
                ["UAR", "Unweighted average recall"],
                ["VAD", "Voice activity detection"],
                ["WER", "Word error rate"],
            ],
            "widths": [0.2, 0.8],
            "numeric": False,
        }
    ]

    m.page("Chapter 1 Introduction", chapter=True, index=True)
    m.heading("1.1 Background and problem statement")
    m.text(*n["introduction"])
    m.page("1.2 Objectives and research questions", index=True)
    m.text(*n["objectives"])
    m.table(
        "Table 1.1 Research questions and evaluation scope",
        [
            ["Question", "Evidence"],
            [
                "RQ1 Representation",
                "Seven families, three seeds and language-specific primary tests",
            ],
            [
                "RQ2 Generalisation",
                "Source distributions, minority support, external corpora and shared-voice diagnostics",
            ],
            [
                "RQ3 Conversation analysis",
                "Measured timing and operational checks, with independent emotion annotation still required",
            ],
        ],
        [0.3, 0.7],
    )

    m.page("Chapter 2 Literature Review", chapter=True, index=True)
    m.heading("2.1 Acoustic and temporal approaches")
    m.text(*n["acoustic_literature"])
    m.table(
        "Table 2.1 Representation families and their role",
        [
            ["Family", "Representation", "Role in this study"],
            [
                "MFCC statistics",
                "Spectral means and variability",
                "Compact acoustic reference",
            ],
            [
                "CNN and BiLSTM",
                "Time-ordered MFCC frames",
                "Local and sequence modelling",
            ],
            [
                "Frozen speech encoders",
                "Learned speech embeddings",
                "General pretrained speech features",
            ],
            ["BEATs", "General audio representation", "Audio-pretraining comparison"],
            [
                "emotion2vec+",
                "Emotion-adapted representation",
                "Emotion-focused frozen feature comparison",
            ],
        ],
        [0.25, 0.34, 0.41],
    )
    m.page("2.2 Pretrained representations", index=True)
    m.text(*n["representation_literature"])
    m.page("2.3 Comparison of related methods", index=True)
    m.table(
        "Table 2.2 Related representation studies",
        [
            ["Study", "Method", "Relevance and qualification"],
            [
                "HuBERT\nHsu et al. 2021 [2]",
                "Masked prediction of clustered acoustic units",
                "General speech representation; the project trains only a downstream head.",
            ],
            [
                "XLS-R\nBabu et al. 2021 [3]",
                "Large multilingual self-supervised speech pretraining",
                "Motivates cross-language feature evaluation; emotion performance still requires measurement.",
            ],
            [
                "WavLM\nChen et al. 2022 [4]",
                "Masked speech prediction and denoising",
                "Provides speech features with potential paralinguistic information.",
            ],
            [
                "BEATs\nChen et al. 2022 [5]",
                "Audio representation learning with acoustic tokenisers",
                "General audio comparison rather than a speech-only pretrained encoder.",
            ],
            [
                "emotion2vec\nMa et al. 2023 [6]",
                "Emotion representation through online distillation",
                "Motivates emotion-specialist embeddings; the study uses the later emotion2vec+ Base release.",
            ],
            [
                "Calibration\nGuo et al. 2017 [17]",
                "Assessment and adjustment of neural prediction confidence",
                "Class discrimination and reliability of confidence scores require separate evaluation.",
            ],
        ],
        [0.25, 0.35, 0.4],
    )
    m.text(
        "These studies motivate the representations and evaluation concerns. Their published scores use different data and protocols and are not substituted for VoxNadi's measurements. The current comparison fits language-specific heads under one fixed project protocol, with the released encoders held frozen.",
        "The study's contribution is controlled integration and evaluation across the available English, Hindi and Gujarati sources. It does not attribute the prior pretraining work to the project or infer conversational validity from a published clip benchmark.",
    )
    m.page("2.4 Generalisation and research gaps", index=True)
    m.text(*n["generalisation_literature"])
    m.table(
        "Table 2.3 Research gaps and evaluation choices",
        [
            ["Issue", "Evaluation choice"],
            [
                "Class imbalance",
                "Macro F1, UAR, majority reference and support by emotion",
            ],
            [
                "Few performers",
                "Speaker-grouped partitions and class-level speaker counts",
            ],
            ["Corpus shift", "Separate external English and primary source tests"],
            [
                "Unknown pretraining exposure",
                "Explicit qualification and fresh-speaker confirmation",
            ],
            [
                "Continuous speech",
                "Timed speaker checks and a separate annotation protocol",
            ],
        ],
        [0.32, 0.68],
    )

    m.page("Chapter 3 Data and Methodology", chapter=True, index=True)
    m.heading("3.1 Dataset inventory")
    m.text(*n["dataset_scope"])
    source_table = [["Language and source", "Clips", "Speaker IDs", "Role"]]
    roles = {
        "cremad": "Training, validation, test [9]",
        "tess": "Training [13]",
        "emov_db": "Training [14]",
        "ravdess": "External test [10]",
        "jl_corpus": "External test [16]",
        "vishlb_hindi_v1": "Training, validation, test [11]",
        "basis_hi_in": "Training [12]",
        "basis_gu_in": "Training, validation, test [12]",
        "rasa_hi": "Training and source holdout [15]",
        "rasa_gu": "Training and source holdout [15]",
    }
    for language in NAMES:
        for source in SOURCE_NAMES:
            rows = [
                r
                for r in data
                if r["language"] == language and r["source_id"] == source
            ]
            if rows:
                source_table.append(
                    [
                        NAMES[language] + "\n" + SOURCE_NAMES[source],
                        f"{len(rows):,}",
                        str(len({r["speaker_id"] for r in rows})),
                        roles[source],
                    ]
                )
    m.table(
        "Table 3.1 Accepted source collection",
        source_table,
        [0.29, 0.12, 0.14, 0.45],
        True,
    )

    m.page("3.2 Source composition by emotion", index=True)
    source_classes = [["Language and source", *[x.title() for x in LABELS]]]
    for language in NAMES:
        for source in SOURCE_NAMES:
            group = [
                r
                for r in data
                if r["language"] == language and r["source_id"] == source
            ]
            if group:
                source_classes.append(
                    [
                        NAMES[language] + "\n" + SOURCE_NAMES[source],
                        *[
                            f"{sum(r['label']==label for r in group):,}"
                            for label in LABELS
                        ],
                    ]
                )
    m.table(
        "Table 3.2 Emotion counts by source",
        source_classes,
        [0.32, 0.17, 0.17, 0.17, 0.17],
        True,
    )
    m.text(
        "Counts include all accepted roles for each source. EmoV-DB contributes the directly compatible neutral and angry categories. TESS adds four categories from two source voices. Rasa contributes large neutral subsets as well as the three expressive target categories. These source compositions can affect what a classifier learns beyond the overall language total."
    )
    m.figure(
        "Figure 3.1 Recording allocation across the three languages",
        "dataset_partitions.png",
    )

    m.page("3.3 Label mapping and integrity", index=True)
    m.text(*n["taxonomy"])
    m.figure(
        "Figure 3.2 Emotion distribution in the accepted collection",
        "dataset_classes.png",
    )
    m.text(
        "Neutral recordings account for different proportions across the three languages. These are observed collection properties, not target proportions imposed by resampling. No synthetic audio, duplicated crops or pseudo-labels are counted toward the accepted recording totals."
    )

    m.page("3.4 Partitions and evaluation roles", index=True)
    m.text(*n["partitions"])
    partition_table = [["Language", "Training", "Validation", "Reserved", "Total"]]
    for language, name in NAMES.items():
        rows = [r for r in data if r["language"] == language]
        c = Counter(r["split"] for r in rows)
        partition_table.append(
            [
                name,
                f"{c['train']:,}",
                f"{c['validation']:,}",
                f"{sum(v for k,v in c.items() if k not in {'train','validation'}):,}",
                f"{len(rows):,}",
            ]
        )
    m.table(
        "Table 3.3 Recording counts by analysis role",
        partition_table,
        [0.24, 0.19, 0.19, 0.19, 0.19],
        True,
    )

    m.page("3.5 Class and speaker coverage", index=True)
    m.figure(
        "Figure 3.3 Training speaker coverage by emotion",
        "training_speaker_support.png",
    )
    support_table = [["Language and role", *[c.title() for c in LABELS]]]
    for language, name in NAMES.items():
        for split, title in (
            ("train", "training"),
            ("validation", "validation"),
            ("test", "primary test"),
        ):
            rows = [
                r for r in data if r["language"] == language and r["split"] == split
            ]
            support_table.append(
                [
                    f"{name} {title}",
                    *[str(sum(r["label"] == c for r in rows)) for c in LABELS],
                ]
            )
    m.table(
        "Table 3.4 Emotion counts in the primary partitions",
        support_table,
        [0.32, 0.17, 0.17, 0.17, 0.17],
        True,
    )
    m.text(
        "The chart counts distinct source speaker IDs within a class; a person can appear in more than one class. Additional utterances from the same source voice increase clip support without increasing independent speaker support. Class-level Gujarati minority validation and test counts therefore remain important even after the overall collection exceeds ten thousand recordings."
    )

    m.page("3.6 Training and evaluation design", index=True)
    m.figure("Figure 3.4 Data flow for the comparative experiment", "study_design.png")
    m.text(
        "The comparison covers 7 families × 3 languages × 3 seeds = 63 trained classifiers. Reserved evaluation contains seven source-language cohorts. Applying each family's three seed-specific classifiers to those cohorts gives 147 source-level evaluations. Different source roles are retained in the result tables rather than pooled into one overall accuracy."
    )

    m.page("3.7 Methodology overview", index=True)
    m.figure(
        "Figure 3.5 End to end methodology for the three language study",
        "methodology_from_presentation.png",
    )
    m.text(
        "The methodology connects dataset collection, audio preparation, representations, supervised fitting and source-wise evaluation. The acoustic branch uses MFCC statistics or time-ordered MFCC frames. The representation branch holds the released encoders frozen and trains only a four-class head. All branches retain the same recording and speaker partitions.",
        "The final stages connect research outputs with the conversation application. Newly selected classifiers remain offline candidates until they are checked on continuous annotated speech. The current prototype supplies the recording, playback, speaker and acoustic examples described in Chapter 4.",
    )
    m.page("3.8 Features and model architecture", index=True)
    m.text(*n["features"])
    m.table(
        "Table 3.5 Inputs and trainable components",
        [
            ["Model family", "Input to trained component", "Trainable component"],
            ["MFCC baseline", "80 statistics", "80 → 128 → 4 head"],
            [
                "CNN BiLSTM attention",
                "40 coefficients per frame",
                "Convolutions, BiLSTM, attention and head",
            ],
            ["HuBERT Base", "768 pooled features", "768 → 128 → 4 head"],
            ["XLS R 300M", "1,024 pooled features", "1,024 → 128 → 4 head"],
            ["WavLM Base Plus", "768 pooled features", "768 → 128 → 4 head"],
            ["BEATs Iter3", "768 pooled features", "768 → 128 → 4 head"],
            ["emotion2vec+ Base", "768 utterance features", "768 → 128 → 4 head"],
        ],
        [0.29, 0.29, 0.42],
    )

    m.page("3.9 Optimisation and selection", index=True)
    m.text(*n["training"])
    m.table(
        "Table 3.6 Fixed optimisation settings",
        [
            ["Setting", "Value"],
            ["Seeds", "42, 43, 44"],
            ["Optimiser", "AdamW"],
            ["Learning rate and weight decay", "0.001 and 0.0001"],
            ["Hidden units and dropout", "128 and 0.3"],
            ["Effective batch size", "32"],
            ["Maximum epochs and patience", "50 and 8"],
            ["Selection", "Best validation macro F1; family mean across seeds"],
        ],
        [0.45, 0.55],
    )
    m.page("3.10 Evaluation measures", index=True)
    m.text(*n["metrics"])

    m.page("Chapter 4 System Implementation", chapter=True, index=True)
    m.heading("4.1 Conversation analysis workflow")
    m.text(*n["application"][:2])
    m.figure("Figure 4.1 Conversation analysis architecture", "architecture.png", 5.7)
    m.page("4.2 Language selection and audio input", index=True)
    m.figure(
        "Figure 4.2 Language selection and upload or recording interface",
        "ui_audio_input.png",
    )
    m.text(
        "The main screen begins with the recording language: English, Hindi or Gujarati. A person then chooses Upload audio or Record audio, previews the source and starts analysis. Microphone capture exposes elapsed time and provisional activity; stopping capture triggers final reconciliation. Saved conversations can be reopened for playback and export.",
        "The language setting configures transcription in the illustrated prototype. The offline study fits separate emotion classifiers for all three languages; those candidates require continuous-speech qualification before replacement of the established application classifier.",
    )
    m.page("4.3 Expression decisions and uncertainty", index=True)
    m.text(*n["application"][2:], *n["decisions"])
    m.table(
        "Table 4.1 Output interpretation",
        [
            ["Output", "Interpretation"],
            [
                "Neutral, happy, sad or angry",
                "A learned vocal-expression category for eligible speech",
            ],
            ["Unknown", "Speech scored, maximum score below the operating threshold"],
            ["Insufficient evidence", "Speech eligibility requirement not met"],
            ["Provisional", "In-progress estimate awaiting final reconciliation"],
        ],
        [0.3, 0.7],
    )
    m.page("4.4 From speech windows to expression labels", index=True)
    m.figure(
        "Figure 4.3 Decision flow for a vocal expression estimate",
        "emotion_decisions.png",
    )
    m.text(
        "The classifier operates on eligible speech rather than on an entire silent interval. The frozen encoder transforms the waveform into learned speech features. The trained head produces four outputs, and softmax converts them into relative class scores. The prototype may combine the current scores with earlier scores assigned to the same anonymous speaker before applying its operating threshold.",
        "A voiced pitch measurement or a high energy value does not, by itself, trigger a particular emotion label. The trained classifier combines its learned acoustic representation. Pitch and energy remain separate measured cues that help inspect the audio, while the displayed expression remains a model estimate. Unknown and insufficient evidence follow different branches and are never silently converted to neutral.",
        "The decision flow describes the established WavLM conversation prototype. Clip-level benchmark evaluation instead assigns the largest class score without abstention; its confusion matrices therefore concern the four supervised classes only.",
    )
    m.page("4.5 Public conversation timing", index=True)
    m.text(*n["conversation"])
    m.table(
        "Table 4.2 Speaker and overlap timing on SBC006",
        [
            ["Measure", "Observed value"],
            ["Input duration", "600.00 s"],
            ["Reference and detected speakers", "2 and 3"],
            ["Diarization error rate", "29.5%"],
            ["Overlap precision and recall", "62.8% and 14.5%"],
            ["Reference and detected overlap", "90.50 s and 20.90 s"],
            ["Processing time", "171.16 s"],
        ],
        [0.6, 0.4],
    )
    m.page("4.6 Recording playback and exports", index=True)
    m.text(
        "A physical Safari microphone recording contains 41.077 seconds of audio and completes all five final processing stages in 12.300 seconds. A separate consented English development take contains 314.411 seconds; both participants confirmed speaking. Its model output contains two speaker labels and 2.540 seconds of detected overlap. Those labels and overlap are estimates, not independent annotations.",
        "A playback check confirms that selecting a transcript cue at 35.3 seconds seeks the corresponding source boundary. All 578 exported interval rows match the saved timeline, including 105 transcript rows. These checks assess recording, playback and consistency of exports rather than transcription or emotion accuracy.",
        "A technical endurance input repeats one utterance with silence over 1,800 seconds. All 1,800 packets are acknowledged; median acknowledgement is 10.87 ms and final analysis takes 340.98 seconds. Acknowledgement latency measures transport, not the delay of a stable emotion decision. This constructed input does not replace a natural 30-minute conversation.",
    )
    image = PROJECT / "artifacts/verification/voxnadi/spectrum_playback.jpg"
    if image.exists():
        m.figure(
            "Figure 4.4 Playback and frequency display for the 30 second SBC006 sample",
            str(image),
            4.15,
        )

    m.page("4.7 Synchronized conversation timeline", index=True)
    m.figure(
        "Figure 4.5 Waveform speaker activity and predicted expression on the 30 second demonstration",
        "public_demo_timeline.png",
    )
    m.text(
        "The three tracks share source time. The waveform displays the measured signal amplitude, speaker rows display estimated activity and the expression row displays the prototype's reconciled model outputs. Selecting an interval seeks to its source audio. Pauses remain visible as gaps instead of being removed from the playback clock.",
        "The pale intervals identify insufficient evidence, whereas unknown intervals contain usable speech whose class score did not satisfy the operating threshold. These are example application outputs from the saved 30-second SBC006 demonstration, not independently annotated emotional ground truth. The separate 600-second timing experiment in Section 4.5 uses a public speaker reference.",
    )
    m.page("4.8 Pitch energy and behavioural interpretation", index=True)
    m.figure(
        "Figure 4.6 Pitch and relative signal energy on the 30 second demonstration",
        "public_demo_acoustics.png",
    )
    m.text(
        "Pitch is shown only where the acoustic estimator accepts a voiced frame. Gaps therefore do not imply zero pitch. Energy is expressed in dBFS relative to digital full scale; it is a recording-relative signal measurement rather than a calibrated sound-pressure level. Both measurements can change with the microphone, distance and recording gain.",
        "Speaker activity supports interval-based speaking share, turn counts, gaps and overlap estimates. Their accuracy depends on correct speech and speaker boundaries. The plots allow a reader to relate those estimates to the recording, but they do not validate emotion decisions or establish a psychological explanation for them. Independent temporal annotations are needed for that evaluation.",
    )
    m.page("Chapter 5 Results and Discussion", chapter=True, index=True)
    m.heading("5.1 Validation selection and reporting scope")
    m.text(
        "All 63 classifiers in this comparison use the complete accepted development inputs for their language. Their best checkpoints are replayed and their predictions reconciled before the source-wise results are assembled. Tables report mean ± sample SD across three seeds. A displayed 0.000 SD reflects rounding or identical seed outcomes, not proof of zero population uncertainty."
    )
    select_table = [
        [
            "Language",
            "Validation-selected family",
            "Validation macro F1",
            "Seed-42 epoch",
        ]
    ]
    for language, name in NAMES.items():
        chosen = selection["selected"][language]
        row = next(
            r
            for r in selection["summaries"]
            if r["language"] == language and r["model"] == chosen["kind"]
        )
        doc = load(STUDY / "validation" / language / f"{chosen['kind']}.json")
        run = next(r for r in doc["runs"] if r["identity"]["seed"] == 42)
        select_table.append(
            [
                name,
                MODEL_NAMES[chosen["kind"]],
                score_text(row, "macro_f1"),
                str(run["best_epoch"]),
            ]
        )
    m.table(
        "Table 5.1 Families selected using validation data",
        select_table,
        [0.16, 0.34, 0.29, 0.21],
        True,
    )
    m.text(
        "The primary test corpora are CREMA-D for English, the Hindi benchmark for Hindi and Basis Gujarati for Gujarati. English external tests and Rasa diagnostics appear separately. Selecting the best family on a test result would change the experiment; the highlighted family is the one chosen from validation.",
        "A source may have many recordings and few independent performers. Consequently, the following figures must be interpreted with class support and source design. The majority reference is deterministic and is not counted among the seven trained families.",
    )
    m.figure(
        "Figure 5.1 Model performance across the primary language corpora",
        "model_language_overview.png",
    )

    section = 2
    figure_number = 2
    table_number = 2
    for language, name in NAMES.items():
        chosen = selection["selected"][language]["kind"]
        m.page(f"5.{section} {name} model performance", index=True)
        section += 1
        row = result(language, chosen)
        m.text(
            f"The primary {name} test contains {int(row['clips']):,} recordings from {int(row['speakers'])} source speaker IDs. The validation-selected {MODEL_NAMES[chosen]} obtains accuracy {score_text(row,'accuracy')}, macro F1 {score_text(row,'macro_f1')} and UAR {score_text(row,'uar')} across three seeds."
        )
        model_table = [["Family", "Accuracy", "Macro F1", "UAR"]]
        for kind in [*MODELS, "majority"]:
            r = result(language, kind)
            model_table.append(
                [
                    MODEL_NAMES[kind] + (" *" if kind == chosen else ""),
                    *[score_text(r, k) for k in ("accuracy", "macro_f1", "uar")],
                ]
            )
        m.table(
            f"Table 5.{table_number} {name} primary test comparison",
            model_table,
            [0.34, 0.22, 0.22, 0.22],
            True,
        )
        table_number += 1
        m.figure(
            f"Figure 5.{figure_number} {name} model performance with seed variability",
            f"{language}_model_comparison.png",
        )
        figure_number += 1
        m.text(
            "* Selected by validation macro F1. Error bars show sample SD over training seeds. The majority row has no training-seed variation."
        )

        m.page(f"5.{section} {name} emotion wise classification", index=True)
        section += 1
        emotion_table = [["Emotion", "Precision", "Recall", "F1", "Support"]]
        for label in LABELS:
            r = selected_class(language, label)
            emotion_table.append(
                [
                    label.title(),
                    *[score_text(r, k) for k in ("precision", "recall", "f1-score")],
                    str(int(r["support"])),
                ]
            )
        m.table(
            f"Table 5.{table_number} {name} per emotion scores for the selected family",
            emotion_table,
            [0.19, 0.22, 0.22, 0.22, 0.15],
            True,
        )
        table_number += 1
        m.figure(
            f"Figure 5.{figure_number} {name} precision recall and F1",
            f"{language}_emotion_performance.png",
        )
        figure_number += 1
        m.text(
            "Support is the fixed number of reference recordings per emotion and does not triple across seeds. The mean and SD describe the same test cohort evaluated with three trained classifiers. Class recall reveals whether a family recognises minority expressions rather than mainly predicting the majority class."
        )
        if language == "gu":
            m.text(
                "Each minority emotion has only four recordings from two voices in this primary cohort. A single error changes its seed-specific recall by 0.25. These percentages are descriptive and require substantially more independent minority examples for stable confirmation."
            )
        if language == "hi":
            m.text(
                "The primary Hindi cohort contains only two test voices. Its near-balanced clip counts do not imply broad population coverage, particularly when the expanded training data are concentrated in Rasa's two source voices."
            )

        m.page(f"5.{section} {name} classification errors", index=True)
        section += 1
        m.figure(
            f"Figure 5.{figure_number} {name} selected seed 42 confusion matrices",
            f"{language}_confusion.png",
        )
        figure_number += 1
        evaluation = load(STUDY / "evaluation" / language / f"{chosen}.json")
        e = next(
            r
            for r in evaluation["results"]
            if r["source"] == PRIMARY[language] and r["seed"] == 42
        )
        matrix = e["metrics"]["confusion_matrix"]
        errors = sorted(
            (
                (matrix[i][j], LABELS[i], LABELS[j])
                for i in range(4)
                for j in range(4)
                if i != j
            ),
            reverse=True,
        )
        largest = errors[0]
        m.text(
            f"The matrices show the validation-selected seed-42 checkpoint, rather than an average or a sum of different trained models. Rows are reference labels and columns are predictions. An off-diagonal cell with the maximum count contains {largest[0]} {largest[1]} {'recording' if largest[0] == 1 else 'recordings'} predicted as {largest[2]}.",
            "Raw counts describe the amount of evidence. The row-normalised view divides each row by that class's support, so its diagonal is class recall. A dark normalised cell based on few recordings should not be interpreted as stronger evidence than a larger supported class. The full per-model emotion tables are included in Appendix A.",
        )

    m.page(f"5.{section} English external corpus evaluation", index=True)
    section += 1
    for source in ("ravdess", "jl_corpus"):
        rows = [["Family", "Accuracy", "Macro F1", "UAR"]]
        for kind in [*MODELS, "majority"]:
            r = result("en", kind, source)
            rows.append(
                [
                    MODEL_NAMES[kind],
                    *[score_text(r, k) for k in ("accuracy", "macro_f1", "uar")],
                ]
            )
        m.table(
            f"Table 5.{table_number} English performance on {SOURCE_NAMES[source]}",
            rows,
            [0.34, 0.22, 0.22, 0.22],
            True,
        )
        table_number += 1
    m.text(
        "Neither external corpus supplies project training examples or threshold selection. Scores measure transfer to the accepted source recordings. Prior exposure within pretrained encoder training cannot be excluded, particularly for emotion2vec+; external to project training does not necessarily mean unseen during encoder pretraining."
    )

    m.page(f"5.{section} Shared voice source diagnostics", index=True)
    section += 1
    for language, source in (("hi", "rasa_hi"), ("gu", "rasa_gu")):
        rows = [["Family", "Accuracy", "Macro F1", "UAR"]]
        for kind in [*MODELS, "majority"]:
            r = result(language, kind, source)
            rows.append(
                [
                    MODEL_NAMES[kind],
                    *[score_text(r, k) for k in ("accuracy", "macro_f1", "uar")],
                ]
            )
        m.table(
            f"Table 5.{table_number} {SOURCE_NAMES[source]} different utterance diagnostic",
            rows,
            [0.34, 0.22, 0.22, 0.22],
            True,
        )
        table_number += 1
    m.text(
        "These source holdouts share the two Rasa source voices with training. They assess different utterances under familiar source voices and recording conditions. Their scores must not be presented as independent-speaker or conversational generalisation."
    )

    for language, name in NAMES.items():
        chosen = selection["selected"][language]["kind"]
        doc = load(STUDY / "validation" / language / f"{chosen}.json")
        run = next(r for r in doc["runs"] if r["identity"]["seed"] == 42)
        m.page(f"5.{section} {name} training behaviour", index=True)
        section += 1
        m.figure(
            f"Figure 5.{figure_number} {name} selected family learning history",
            f"{language}_{chosen}_learning.png",
        )
        figure_number += 1
        best = next(r for r in run["history"] if r["epoch"] == run["best_epoch"])
        m.text(
            f"For {MODEL_NAMES[chosen]} with seed 42, the retained epoch is {run['best_epoch']} of {len(run['history'])} completed epochs. At that epoch, training macro F1 is {best['train']['macro_f1']:.3f} and validation macro F1 is {best['validation']['macro_f1']:.3f}. The vertical line identifies selection by validation macro F1. Values after that point document the early-stopping observation period.",
            "Weighted loss uses training-derived class weights. Unweighted loss describes mean per-recording cross-entropy without those weights. Accuracy and macro F1 use class predictions. Curves show raw measured epoch values; no smoothing or artificial convergence is applied.",
        )
    m.page(f"5.{section} Interpreting validation curves", index=True)
    section += 1
    m.text(*n["curve_discussion"])

    costs = read_csv(STUDY / "summary/training_costs.csv")
    m.page(f"5.{section} Training cost and inference timing", index=True)
    section += 1
    m.text(
        "Training durations cover the recorded epoch loop and per-epoch scoring after preparation. They exclude frozen feature extraction and final figure export. CPU and MPS identify the recorded training backend; MPS is the Mac GPU backend. These are implementation-specific timings rather than hardware-independent complexity estimates."
    )
    for language, name in NAMES.items():
        if language != "en":
            m.page(f"{name} training cost and inference timing")
        rows = [
            [
                "Family",
                "Best epoch range",
                "Training seconds",
                "Device",
                "Cached inference ms per clip",
            ]
        ]
        for kind in MODELS:
            group = [
                r for r in costs if r["language"] == language and r["model"] == kind
            ]
            values = [float(r["training_seconds"]) for r in group]
            epochs = [int(r["best_epoch"]) for r in group]
            evals = load(STUDY / "evaluation" / language / f"{kind}.json")["results"]
            timings = [
                1000 * r["head_inference_seconds"] / r["clips"]
                for r in evals
                if r["source"] == PRIMARY[language]
            ]
            rows.append(
                [
                    MODEL_NAMES[kind],
                    f"{min(epochs)} to {max(epochs)}",
                    f"{mean(values):.1f} ± {stdev(values):.1f}",
                    "/".join(sorted({r["training_device"].upper() for r in group})),
                    f"{mean(timings):.3f}",
                ]
            )
        m.table(
            f"Table 5.{table_number} {name} measured classifier costs",
            rows,
            [0.29, 0.14, 0.20, 0.12, 0.25],
            True,
        )
        table_number += 1
    m.text(
        "Training seconds include the fitted classifier's training process and exclude cached feature extraction. Cached inference timings exclude decoding and the frozen encoder; temporal-model measurements include their sequence classifier. They are batch amortised measurements, not microphone update delays. The 171.16-second public conversation measurement in Chapter 4 has a different end-to-end scope."
    )

    uncertainty = load(STUDY / "summary/selected_speaker_uncertainty.json")
    m.page(f"5.{section} Speaker level uncertainty", index=True)
    section += 1
    interval_rows = [
        [
            "Language and corpus",
            "Selected family",
            "Seed 42 macro F1",
            "95% speaker interval",
        ]
    ]
    for row in uncertainty:
        interval = row["bootstrap"]
        bounds = interval.get("macro_f1_95_ci")
        interval_rows.append(
            [
                NAMES[row["language"]] + "\n" + SOURCE_NAMES[row["corpus"]],
                MODEL_NAMES[row["model"]],
                f"{row['macro_f1']:.3f}",
                (
                    f"{bounds[0]:.3f} to {bounds[1]:.3f}"
                    if bounds
                    else "Insufficient speaker support"
                ),
            ]
        )
    m.table(
        f"Table 5.{table_number} Selected model uncertainty by source",
        interval_rows,
        [0.27, 0.28, 0.19, 0.26],
        True,
    )
    m.text(
        "Available intervals use 1,000 source-speaker bootstrap resamples and the 2.5th and 97.5th percentiles of macro F1. They refer to the selected seed-42 checkpoint. They are separate from the sample SD across training seeds in the model comparison tables.",
        "An interval is withheld when any reference class has fewer than eight represented source speaker IDs. Resampling a few repeated voices would otherwise create an impression of precision without sufficient independent coverage. The intervals that are available remain conditional on the observed corpus and its recording design.",
    )
    table_number += 1
    m.page(f"5.{section} Interpretation and limitations", index=True)
    m.text(*n["limitations"])

    section += 1
    m.page(f"5.{section} Performance across evaluation corpora", index=True)
    m.figure(
        "Figure 5.14 Accuracy macro F1 and UAR by model and corpus",
        "corpus_metric_comparison.png",
    )
    m.text(
        "Bars report the three-seed means, and whiskers show one sample standard deviation. All panels use the same score scale and model order. Accuracy weights individual recordings equally, macro F1 weights classes equally and UAR averages class recall. The deterministic majority reference helps reveal why high accuracy alone can be misleading on the imbalanced Gujarati test.",
        "The English RAVDESS panel is external to project classifier training; the other panels are each language's primary test. These corpus roles remain distinct. Prior corpus exposure in the released emotion2vec+ encoder cannot be excluded, so its strong English results do not establish fresh-speaker confirmation.",
    )
    section += 1
    m.page(f"5.{section} Emotion wise classification overview", index=True)
    m.figure(
        "Figure 5.15 Mean emotion F1 across models and evaluation corpora",
        "emotion_corpus_heatmaps.png",
    )
    m.text(
        "Each cell averages the F1 score for one emotion across seeds 42, 43 and 44. Labels below each column give reference clips followed by distinct source speaker IDs. The same reference recordings are used for every family and seed. Dark cells indicate stronger class F1 within that cohort, not greater evidence size.",
        "The Gujarati panel is supported by 78 neutral recordings but only four recordings in each other class. Hindi uses nearly equal class counts from two test voices. Those supports must accompany the scores when interpreting model differences. The detailed precision, recall, F1 and support values for all seven families appear in Appendix A.",
    )
    section += 1
    m.page(f"5.{section} Classification errors across corpora", index=True)
    m.figure(
        "Figure 5.16 Counts and row percentages for the selected seed 42 classifiers",
        "selected_confusion_comparison.png",
    )
    m.text(
        "Each matrix uses the validation-selected family and its seed-42 best-validation weights. Every cell shows a recording count and its percentage within the reference row. The colour scale follows the row percentage, allowing recall patterns to be inspected despite different class sizes. These single-seed matrices complement the three-seed mean tables.",
        "The Hindi classifier frequently assigns happy to reference neutral or sad speech. In Gujarati, a single changed prediction moves minority-class recall by 25 percentage points. Primary and external results use the same four labels, but corpus composition and pretrained-encoder exposure still affect interpretation.",
    )
    section += 1
    m.page(f"5.{section} Errors on external English speech", index=True)
    m.figure(
        "Figure 5.17 Selected English classifier decisions on JL Corpus",
        "jl_selected_confusion.png",
        5.0,
    )
    m.text(
        "JL-Corpus contributes 959 accepted recordings from four source voices and supplies no project training examples. The matrix uses the selected English emotion2vec+ Base head at seed 42. Counts and row percentages make the remaining errors visible rather than replacing them with a single accuracy percentage.",
        "The reported transfer score remains conditional on the corpus and the released encoder's prior training. Four test voices are insufficient for the prespecified class-level speaker-bootstrap requirement. The three-seed external comparison in Section 5.11 therefore remains descriptive and is not an estimate of performance on all natural English conversations.",
    )
    m.text(
        "Speaker-resampled intervals are limited to cohorts meeting the minimum class-level speaker support. Three-seed variation and speaker resampling address different uncertainties; neither repairs corpus bias. The results support conclusions about the measured source cohorts and motivate broader confirmation."
    )

    m.page("Chapter 6 Conclusions and Future Work", chapter=True, index=True)
    m.heading("6.1 Conclusions")
    m.text(
        "This study compares seven speech emotion classifier families on a 32,442-record English, Hindi and Gujarati collection. It separates trained classifier components from frozen encoders and pretrained conversation stages. The comparison covers 63 fitted classifiers and 147 source-level evaluations, using a fixed validation selection rule and source-wise reserved evaluation."
    )
    m.text(
        "The validation-selected primary-test results are "
        + "; ".join(findings)
        + ". These results should be read alongside their source and emotion supports. The selected family is a candidate determined by the fixed validation design; the study does not establish a universally best model for every language or conversation condition.",
        "The expanded collection provides more labelled utterances while leaving substantial limitations in speaker diversity and minority-class evaluation. Macro F1, UAR, majority references and class-level tables make those limits visible. A high shared-voice diagnostic score cannot replace unseen-speaker evidence.",
        "VoxNadi also provides a working recording and upload workflow with synchronised output and exports. Measured browser, timing and endurance checks establish specific operational behaviours. Independent natural-conversation emotion scoring remains the next step before claiming that the new candidate classifiers improve the live pipeline.",
    )
    m.page("6.2 Future work", index=True)
    m.text(*n["future"])

    for start in range(0, len(REFERENCES), 7):
        m.page(
            "References" if start == 0 else "References continued",
            chapter=start == 0,
            index=start == 0,
        )
        for i, reference in enumerate(REFERENCES[start : start + 7], start + 1):
            m.current["blocks"].append(
                {"type": "reference", "text": f"[{i}] {reference}"}
            )

    for language, name in NAMES.items():
        for part in range(2):
            title = (
                "Appendix A Detailed Emotion Performance"
                if language == "en" and part == 0
                else f"{name} emotion performance continued"
            )
            m.page(
                title,
                chapter=language == "en" and part == 0,
                index=language == "en" and part == 0,
            )
            m.heading(f"{name} primary test")
            rows = [["Family and emotion", "Precision", "Recall", "F1", "Support"]]
            for kind in MODELS[part * 4 : part * 4 + 4]:
                for label in LABELS:
                    r = next(
                        r
                        for r in classes
                        if (r["language"], r["corpus"], r["model"], r["emotion"])
                        == (language, PRIMARY[language], kind, label)
                    )
                    rows.append(
                        [
                            MODEL_NAMES[kind] + "\n" + label.title(),
                            *[
                                score_text(r, k)
                                for k in ("precision", "recall", "f1-score")
                            ],
                            str(int(r["support"])),
                        ]
                    )
            m.table(
                f"Table A.{list(NAMES).index(language)*2+part+1} {name} emotion results part {part+1}",
                rows,
                [0.31, 0.18, 0.18, 0.18, 0.15],
                True,
            )
            m.text(
                "Values are mean ± sample SD across three seeds on one fixed test cohort. Support counts recordings per reference emotion. They do not represent independent new participants per seed."
            )
    return m, verification


def anchor(text):
    return "a_" + hashlib.sha256(text.encode()).hexdigest()[:18]


def roman(number):
    result = ""
    for value, symbol in (
        (1000, "m"),
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    ):
        while number >= value:
            result += symbol
            number -= value
    return result


def render_word(manuscript):
    doc = Document(TEMPLATE)
    for child in list(doc._element.body):
        if child.tag != qn("w:sectPr"):
            doc._element.body.remove(child)
    doc.core_properties.title = (
        "VoxNadi Multilingual Speech Emotion Recognition and Conversation Analysis"
    )
    doc.core_properties.subject = "MTech Data Science Thesis"
    doc.core_properties.author = doc.core_properties.last_modified_by = ""
    doc.core_properties.comments = ""
    settings = doc.settings.element
    flag = settings.find(qn("w:updateFields"))
    if flag is None:
        settings.append(xml("updateFields", val="true"))
    else:
        flag.set(qn("w:val"), "true")
    setup_section(doc.sections[0], front=True)
    anchors = set()
    front_count = sum(p["front"] for p in manuscript.pages)
    entries = {"contents": [], "figures": [], "tables": []}
    for i, page in enumerate(manuscript.pages, 1):
        label = roman(i) if page["front"] else str(i - front_count)
        if page["index"]:
            entries["contents"].append((page["title"], label, anchor(page["title"])))
        for block in page["blocks"]:
            if block["type"] == "heading" and re.match(r"^\d+\.\d+", block["text"]):
                entries["contents"].append((block["text"], label, anchor(block["text"])))
            if block["type"] in {"table", "figure"} and block["caption"]:
                entries["tables" if block["type"] == "table" else "figures"].append(
                    (block["caption"], label, anchor(block["caption"]))
                )
    nav = []
    source = []
    for i, page in enumerate(manuscript.pages):
        if i == front_count:
            setup_section(doc.add_section(WD_SECTION_START.NEW_PAGE), front=False)
        heading = paragraph(
            doc,
            (
                page["title"]
                if i == 0
                else page["title"].upper() if page["chapter"] else page["title"]
            ),
            18 if i == 0 else 16 if page["chapter"] or page["front"] else 14,
            before=24 if i == 0 else 0,
            after=15,
            align=(
                WD_ALIGN_PARAGRAPH.CENTER
                if page["chapter"] or page["front"]
                else WD_ALIGN_PARAGRAPH.LEFT
            ),
            style=(
                "Title"
                if i == 0
                else "Heading 1" if page["chapter"] or page["front"] else "Heading 2"
            ),
            bold=True,
            keep=True,
            line=1.1,
        )
        if i not in (0, front_count):
            heading.paragraph_format.page_break_before = True
        if page["index"]:
            bookmark(heading, anchor(page["title"]), anchors)
        source.append(f"<!-- PAGE {i+1} -->\n# {page['title']}\n")
        for block in page["blocks"]:
            kind = block["type"]
            if kind == "text":
                paragraph(doc, block["text"])
                source.append(block["text"] + "\n")
            elif kind == "heading":
                section_heading = paragraph(
                    doc,
                    block["text"],
                    12 if re.match(r"^\d+\.\d+\.\d+", block["text"]) else 14,
                    before=6,
                    after=6,
                    bold=True,
                    style="Heading 2",
                    align=WD_ALIGN_PARAGRAPH.LEFT,
                    keep=True,
                )
                if re.match(r"^\d+\.\d+", block["text"]):
                    bookmark(section_heading, anchor(block["text"]), anchors)
                source.append("## " + block["text"] + "\n")
            elif kind == "table":
                if block["caption"]:
                    folder = OUT / "tables"
                    folder.mkdir(exist_ok=True)
                    filename = re.sub(r"[^A-Za-z0-9]+", "_", block["caption"]) + ".csv"
                    with (folder / filename).open(
                        "w", encoding="utf-8-sig", newline=""
                    ) as stream:
                        csv.writer(stream).writerows(block["rows"])
                if block["caption"]:
                    p = paragraph(
                        doc,
                        block["caption"],
                        12,
                        before=6,
                        after=4,
                        align=WD_ALIGN_PARAGRAPH.CENTER,
                        keep=True,
                        line=1.05,
                    )
                    bookmark(p, anchor(block["caption"]), anchors)
                table(doc, block["rows"], block["widths"], block["numeric"])
                source.append(
                    block["caption"]
                    + "\n\n"
                    + "\n".join(
                        "| " + " | ".join(str(c).replace("\n", " ") for c in row) + " |"
                        for row in block["rows"]
                    )
                    + "\n"
                )
            elif kind == "figure":
                path = Path(block["file"])
                if not path.is_absolute():
                    path = FIG / path
                p = paragraph(
                    doc,
                    "",
                    before=5,
                    after=2,
                    align=WD_ALIGN_PARAGRAPH.CENTER,
                    keep=True,
                    line=1,
                )
                picture = p.add_run().add_picture(
                    str(path), width=Inches(block["width"])
                )
                picture._inline.docPr.set("descr", block["caption"])
                p = paragraph(
                    doc,
                    block["caption"],
                    12,
                    after=8,
                    align=WD_ALIGN_PARAGRAPH.CENTER,
                    line=1.05,
                )
                bookmark(p, anchor(block["caption"]), anchors)
                source.append(f"![{block['caption']}]({path})\n")
            elif kind == "reference":
                p = paragraph(
                    doc,
                    block["text"],
                    12,
                    after=12,
                    align=WD_ALIGN_PARAGRAPH.LEFT,
                    line=1.5,
                )
                p.paragraph_format.left_indent = Inches(0.27)
                p.paragraph_format.first_line_indent = Inches(-0.27)
                p.paragraph_format.keep_together = True
                source.append(block["text"] + "\n")
            elif kind == "index":
                start = block.get("start", 0)
                limit = block.get("limit", 24)
                for title, label, target in entries[block["kind"]][
                    start : start + limit
                ]:
                    p = paragraph(
                        doc, "", after=6, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.05
                    )
                    p.paragraph_format.tab_stops.add_tab_stop(
                        Inches(WIDTH), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
                    )
                    link = xml("hyperlink", anchor=target)
                    link.append(run_style(p.add_run(title), 12)._r)
                    p._p.append(link)
                    run_style(p.add_run("\t" + label), 12)
                    nav.append(
                        {"title": title, "anchor": target, "planned_page_label": label}
                    )
            elif kind == "cover":
                for text, size, before in [
                    (
                        "Multilingual Speech Emotion Recognition\nand Conversation Analysis",
                        18,
                        10,
                    ),
                    (
                        "M.Tech Data Science (Batch 2025)\nPRDS651T Project Phase I Report",
                        14,
                        18,
                    ),
                    (
                        "Submitted by\n________________________________\nEnrollment number ________________________________",
                        12,
                        25,
                    ),
                    (
                        "Supervisor name and designation\n________________________________",
                        12,
                        20,
                    ),
                    (
                        "Department of Computer Science and Engineering\nSchool of Technology\nPandit Deendayal Energy University\nGandhinagar",
                        12,
                        25,
                    ),
                    ("Semester III\nAcademic year 2026–27", 12, 18),
                ]:
                    paragraph(
                        doc,
                        text,
                        size,
                        before=before,
                        after=12,
                        align=WD_ALIGN_PARAGRAPH.CENTER,
                        line=1.2,
                    )
            elif kind == "template_paragraph":
                element = parse_xml(block["xml"])
                for sect in list(element.iter(qn("w:sectPr"))):
                    sect.getparent().remove(sect)
                doc._element.body.insert(len(doc._element.body) - 1, element)
                source.append(block["text"] + "\n")
            elif kind == "code":
                p = paragraph(
                    doc, "", before=4, after=8, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.05
                )
                p.paragraph_format.keep_together = True
                run = p.add_run(block["text"])
                run.font.name = "Courier New"
                run.font.size = Pt(12)
                source.append("```python\n" + block["text"] + "\n```\n")
            elif kind == "approval":
                paragraph(
                    doc,
                    "This report entitled VoxNadi Multilingual Speech Emotion Recognition and Conversation Analysis is submitted in partial fulfilment of the requirements for the MTech Data Science project.",
                    after=20,
                )
                for label in (
                    "Student name",
                    "Enrollment number",
                    "Supervisor name",
                    "Department",
                    "Institute",
                    "Date",
                ):
                    paragraph(
                        doc,
                        label + "  ________________________________",
                        after=16,
                        align=WD_ALIGN_PARAGRAPH.LEFT,
                    )
                signature_lines(doc)
    assert all(
        target in anchors for group in entries.values() for _, _, target in group
    )
    target = OUT / "VoxNadi_MTech_Thesis.docx"
    doc.save(target)
    # Preserve the reference's non-layout package parts as in the reviewed report.
    editable = {
        "[Content_Types].xml",
        "word/document.xml",
        "word/_rels/document.xml.rels",
        "word/settings.xml",
        "docProps/core.xml",
    }
    buf = BytesIO()
    with ZipFile(TEMPLATE) as old, ZipFile(target) as new, ZipFile(buf, "w") as final:
        preserved = set(old.namelist()) - editable
        assert preserved.issubset(new.namelist())
        for part in new.infolist():
            final.writestr(
                part,
                (
                    old.read(part.filename)
                    if part.filename in preserved
                    else new.read(part.filename)
                ),
            )
    target.write_bytes(buf.getvalue())
    (OUT / "VoxNadi_MTech_Thesis.md").write_text("\n".join(source))
    (OUT / "navigation.json").write_text(
        json.dumps(
            {"front_matter_planned_pages": front_count, "entries": nav}, indent=2
        )
        + "\n"
    )
    (OUT / "report_content.json").write_text(
        json.dumps(manuscript.pages, indent=2) + "\n"
    )
    return target


def main():
    manuscript, verification = assemble()
    from thesis_phase1_format import adapt

    manuscript = adapt(manuscript, OUT)
    # Index length is known before layout. Reserve full pages instead of
    # allowing an unplanned spill to shift the body numbering.
    counts = {
        "contents": sum(p["index"] for p in manuscript.pages) + sum(
            b["type"] == "heading" and bool(re.match(r"^\d+\.\d+", b["text"]))
            for p in manuscript.pages for b in p["blocks"]
        ),
        "figures": sum(
            b["type"] == "figure" for p in manuscript.pages for b in p["blocks"]
        ),
        "tables": sum(
            b["type"] == "table" and bool(b["caption"])
            for p in manuscript.pages
            for b in p["blocks"]
        ),
    }
    expanded = []
    for page in manuscript.pages:
        if page["blocks"] and page["blocks"][0]["type"] == "index":
            kind = page["blocks"][0]["kind"]
            pages_needed = (counts[kind] + 33) // 34
            capacity = (counts[kind] + pages_needed - 1) // pages_needed
            for start in range(0, counts[kind], capacity):
                expanded.append(
                    {
                        **page,
                        "title": page["title"] + (" continued" if start else ""),
                        "blocks": [
                            {
                                "type": "index",
                                "kind": kind,
                                "start": start,
                                "limit": capacity,
                            }
                        ],
                    }
                )
        else:
            expanded.append(page)
    manuscript.pages = expanded
    target = render_word(manuscript)
    (OUT / "build_inputs.json").write_text(
        json.dumps(
            {
                "report_sha256": digest(target),
                "template_sha256": digest(TEMPLATE),
                "study_verification_sha256": digest(STUDY / "verification.json"),
                "summary_sha256": digest(STUDY / "summary/summary.json"),
                "planned_pages": len(manuscript.pages),
                "numerical_runs": 63,
                "source_evaluations": 147,
                "source_archive_runs": verification["training_runs"],
                "report_analysis_scope_sha256": digest(OUT / "analysis_scope.json"),
                "source": str(Path(__file__).relative_to(PROJECT)),
                "render_review": "pending",
            },
            indent=2,
        )
        + "\n"
    )
    print(target)


if __name__ == "__main__":
    main()
