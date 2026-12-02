"""Build the standalone explanation requested on 1 December 2026.

Uses preserved study outputs; does not modify the thesis or experiment selection.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/thesis/explanations/20261201/ensemble-update"
OUT.mkdir(parents=True, exist_ok=True)
DEST = OUT / "VoxNadi_Datasets_Training_and_Results_Explained_v2.docx"
MANIFEST = ROOT / "artifacts/experiments/full-ser-32k-v1/manifest.json"
COMPARISON = ROOT / "artifacts/experiments/generalisation-improvement-v3/ensemble_summary.csv"
ABLATIONS = ROOT / "artifacts/thesis/generalisation-improvement-v3/decision-review-20261129/Ablation_Steps.csv"
RECALL = ABLATIONS.with_name("Emotion_Recall_Changes.csv")
TESTS = ROOT / "artifacts/thesis/report-build-20261123-v2/numerical_summary/model_comparison.csv"
RECIPES = ROOT / "artifacts/experiments/generalisation-improvement-v3/selection/screened_recipes.json"


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


records = json.loads(MANIFEST.read_text())["records"]
comparison = read_csv(COMPARISON)
ablations = read_csv(ABLATIONS)
recall = read_csv(RECALL)
test_rows = read_csv(TESTS)
recipes = json.loads(RECIPES.read_text())
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1)
sec.header_distance = sec.footer_distance = Inches(0.45)

for name in ["Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "Caption", "Header", "Footer", "List Bullet", "List Number"]:
    style = doc.styles[name]
    style.font.name = "Times New Roman"
    style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is not None:
        for attr in ["asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"]:
            fonts.attrib.pop(qn("w:" + attr), None)
        for attr in ["ascii", "hAnsi", "eastAsia", "cs"]:
            fonts.set(qn("w:" + attr), "Times New Roman")
normal = doc.styles["Normal"]
normal.font.size = Pt(12)
normal.paragraph_format.line_spacing = 1.1
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.widow_control = True
doc.styles["Title"].font.size = Pt(19)
doc.styles["Title"].paragraph_format.space_after = Pt(8)
for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
    border.set(qn("w:val"), "nil")
for name, size in [("Heading 1", 15), ("Heading 2", 12)]:
    st = doc.styles[name]
    st.font.size = Pt(size)
    st.font.bold = True
    st.paragraph_format.space_before = Pt(12)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.keep_with_next = True
doc.styles["Caption"].font.size = Pt(10.5)
doc.styles["Caption"].font.italic = False
doc.styles["Caption"].paragraph_format.keep_with_next = True
doc.styles["Caption"].paragraph_format.space_after = Pt(4)

h = sec.header.paragraphs[0]
h.text = "VoxNadi"
h.style = doc.styles["Header"]
h.runs[0].font.size = Pt(10)
h.runs[0].font.color.rgb = RGBColor.from_string("526174")
f = sec.footer.paragraphs[0]
f.alignment = WD_ALIGN_PARAGRAPH.CENTER
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
f._p.append(field)

def p(text, style=None):
    return doc.add_paragraph(text, style=style)


def heading(text):
    doc.add_heading(text, level=1)


table_count = 0


def table(title, headers, rows, widths, numeric=()):
    global table_count
    table_count += 1
    p(f"Table {table_count}. {title}", "Caption")
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for c, w in zip(t.columns, widths):
        c.width = Inches(w)
    pr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        el = OxmlElement("w:" + side)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "D9D9D9")
        borders.append(el)
    pr.append(borders)
    margins = OxmlElement("w:tblCellMar")
    for side, val in [("top", "65"), ("bottom", "65"), ("left", "85"), ("right", "85")]:
        el = OxmlElement("w:" + side)
        el.set(qn("w:w"), val)
        el.set(qn("w:type"), "dxa")
        margins.append(el)
    pr.append(margins)
    for j, text in enumerate(headers):
        t.rows[0].cells[j].text = text
    repeat = OxmlElement("w:tblHeader")
    t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row in rows:
        cells = t.add_row().cells
        for j, val in enumerate(row):
            cells[j].text = str(val)
    for i, row in enumerate(t.rows):
        cant = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(cant)
        for j, cell in enumerate(row.cells):
            cell.width = Inches(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            fill = "E7EDF4" if i == 0 else ("F6F8FA" if i % 2 == 0 else "FFFFFF")
            shade = OxmlElement("w:shd")
            shade.set(qn("w:fill"), fill)
            cell._tc.get_or_add_tcPr().append(shade)
            for para in cell.paragraphs:
                para.paragraph_format.line_spacing = 1.03
                para.paragraph_format.space_before = Pt(0)
                para.paragraph_format.space_after = Pt(1)
                para.paragraph_format.keep_with_next = i == 0
                if j in numeric:
                    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                for run in para.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(10.5)
                    run.font.bold = i == 0
    p("").paragraph_format.space_after = Pt(0)
    return t


names = {"en": "English", "hi": "Hindi", "gu": "Gujarati"}
labels = ["neutral", "happy", "sad", "angry"]

p("VoxNadi: Datasets, Training and Results", "Title")
p("An explanation of the dataset partitions, model training, measured improvements and application decisions")
date = p("Study position: 1 December 2026")
date.runs[0].font.size = Pt(10.5)

p("The latest adaptation experiments improved Hindi and Gujarati performance by changing how the existing recordings were sampled and how frozen pretrained speech representations were combined. On the same validation cohorts, Hindi accuracy increased from 66.9% to 77.2%, while Gujarati accuracy increased from 77.6% to 85.5%. No new recordings were added in this latest 43-fit experiment. [1], [3]")
p("These are validation improvements. They do not establish the same gains on previously unseen speakers or natural conversations. The earlier reserved-test results, new validation results and application demonstrations are described separately throughout this explanation.")

heading("1. Dataset collection and source roles")
p("The accepted collection contains 32,442 recordings across English, Hindi and Gujarati. Every classification example uses one of four labels: Neutral, Happy, Sad or Angry. Counts refer to the recordings retained after the project’s filtering and audit, rather than each publisher’s complete corpus. [1]")
overview = []
for lang in names:
    counts = Counter(r["split"] for r in records if r["language"] == lang)
    reserve = sum(n for split, n in counts.items() if split not in {"train", "validation"})
    overview.append([names[lang], f'{counts["train"]:,}', f'{counts["validation"]:,}', f'{reserve:,}', f'{sum(counts.values()):,}'])
table("Accepted recordings by language and role [1]", ["Language", "Training", "Validation", "Reserved evaluation", "Total"], overview, [1.15, 1.02, 1.02, 1.7, 1.61], numeric=(1, 2, 3, 4))
p("The requirement of more than 10,000 recordings per language was met for the complete accepted collection. The training partition itself contains fewer than 10,000 recordings because validation and evaluation material must remain separate.")

source_order = [
    ("en", "cremad", "English: CREMA-D"), ("en", "tess", "English: TESS"),
    ("en", "emov_db", "English: EmoV-DB"), ("en", "ravdess", "English: RAVDESS"),
    ("en", "jl_corpus", "English: JL-Corpus"), ("hi", "vishlb_hindi_v1", "Hindi: Vishlb Hindi SER"),
    ("hi", "basis_hi_in", "Hindi: Basis Global Emotions"), ("hi", "rasa_hi", "Hindi: Rasa"),
    ("gu", "basis_gu_in", "Gujarati: Basis Global Emotions"), ("gu", "rasa_gu", "Gujarati: Rasa"),
]
source_rows = []
for lang, source, label in source_order:
    counts = Counter(r["split"] for r in records if r["language"] == lang and r["source_id"] == source)
    reserve = []
    for key, role in [("test", "primary test"), ("external_test", "external test"), ("source_holdout", "source holdout")]:
        if counts[key]:
            reserve.append(f"{counts[key]:,} {role}")
    source_rows.append([label, f'{counts["train"]:,}' if counts["train"] else "—", f'{counts["validation"]:,}' if counts["validation"] else "—", "; ".join(reserve) or "—"])
table("Sources and their use in the study [1]", ["Language and source", "Training", "Validation", "Evaluation role"], source_rows, [2.55, .88, .9, 2.17], numeric=(1, 2))
p("Rasa contributes human expressive recordings collected for speech synthesis work. Its contribution increases the number of examples, but its two source voices per language provide limited speaker diversity.")

heading("2. Dataset splitting and leakage controls")
p("A single random 80:20 clip split was not used. A clip-level random split can place the same voice in training and testing, allowing the classifier to exploit speaker characteristics. The main benchmark partitions therefore group recordings by the available source speaker IDs. [1], [2]")
table("Speaker grouping in the primary benchmarks [1]", ["Benchmark", "Training IDs", "Validation IDs", "Test IDs"], [
    ["English CREMA-D", "64", "13", "14"], ["Hindi Vishlb", "4", "2", "2"], ["Gujarati Basis", "86", "18", "18"]
], [2.6, 1.25, 1.4, 1.25], numeric=(1, 2, 3))
p("CREMA-D actor assignments were generated with seed 42 and saved: 64 training actors, 13 validation actors and 14 test actors. All retained recordings from an actor remain in that actor’s assigned partition. The Hindi and Gujarati benchmark assignments were also preserved rather than regenerated for each training run.")
p("Validation recordings guide recipe selection and early stopping. Primary test recordings provide a reserved benchmark after selection. English RAVDESS and JL-Corpus test transfer to other corpora and did not enter our classifier training or validation selection.")
p("Rasa source holdouts contain different utterances from the same two source voices represented in Rasa training. Their 872 Hindi and 1,028 Gujarati recordings therefore measure new-utterance performance for familiar voices. They are not unseen-speaker evaluation cohorts.")
p("Speaker separation is checked using the available source IDs. Cross-corpus identity aliases have not been independently resolved, so differently named IDs from different corpora cannot automatically be treated as verified different people.")
p("Normalisation statistics, training class weights and sampling probabilities are derived from the training partition only. Reserved evaluation recordings did not enter the latest adaptation training. Three random seeds use the same fixed partitions, rather than three different data splits. [2], [3]")

heading("3. Class imbalance and speaker imbalance")
p("Class imbalance means unequal numbers of emotion examples. Speaker imbalance means unequal contributions from different voices. Increasing clip counts can leave both problems unresolved. [1]")
train_rows = []
for lang in names:
    counts = Counter(r["label"] for r in records if r["language"] == lang and r["split"] == "train")
    train_rows.append([names[lang]] + [f"{counts[label]:,}" for label in labels])
table("Training recordings by emotion [1]", ["Language", "Neutral", "Happy", "Sad", "Angry"], train_rows, [1.45, 1.27, 1.27, 1.27, 1.24], numeric=(1, 2, 3, 4))
speaker_rows = []
for lang in names:
    train = [r for r in records if r["language"] == lang and r["split"] == "train"]
    top2 = sum(n for _, n in Counter(r["speaker_id"] for r in train).most_common(2)) / len(train)
    speaker_rows.append([names[lang], f"{100 * top2:.1f}%"])
table("Training share contributed by the two largest source speaker IDs [1]", ["Language", "Share of training recordings"], speaker_rows, [2.6, 3.9], numeric=(1,))
p("The Hindi and Gujarati collections are therefore large in recording count but concentrated in very few voices. Thousands of readings from two voices cannot provide the same independent variation as recordings from many speakers.")
val_rows = []
for lang in names:
    counts = Counter(r["label"] for r in records if r["language"] == lang and r["split"] == "validation")
    val_rows.append([names[lang]] + [str(counts[label]) for label in labels])
table("Validation recordings by emotion [1]", ["Language", "Neutral", "Happy", "Sad", "Angry"], val_rows, [1.45, 1.27, 1.27, 1.27, 1.24], numeric=(1, 2, 3, 4))
p("Gujarati validation contains only four recordings for each minority emotion. One changed prediction moves that emotion’s recall by 25 percentage points. Hindi validation contains 100 examples per emotion, but only two source speaker IDs overall. These limitations constrain generalisation claims.")

heading("4. Models and original training procedure")
p("The current reported comparison contains seven model families. MFCC remains the benchmark; CNN–MFCC is excluded from the reported study. The original eight-family experiment archive remains preserved. [6]")
table("Seven reported model families [6]", ["Model family", "What was trained"], [
    ["MFCC benchmark", "A small classifier over handcrafted acoustic features."],
    ["CNN–BiLSTM with attention", "A temporal classifier trained for the emotion task."],
    ["HuBERT Base", "Our classification head over frozen pretrained features."],
    ["XLS-R 300M", "Our classification head over frozen pretrained features."],
    ["WavLM Base Plus", "Our classification head over frozen pretrained features."],
    ["BEATs Iter3", "Our classification head over frozen pretrained features."],
    ["emotion2vec+ Base", "Our four-class head over frozen pretrained features."],
], [2.05, 4.45])
p("Seven families, three languages and three seeds produce 63 reported fits. The original archive contains 72 fits including the subsequently excluded CNN–MFCC family. Separate classifiers were trained for each language; the full collection was not simply pooled into one multilingual training set.")
p("For pretrained encoders, training means learning our classifier using speech representations from an existing model. The large encoders were frozen, not trained from scratch. The typical head uses the speech representation as input, followed by 128 hidden units, ReLU, dropout and four output logits.")
p("The MFCC benchmark extracts 40 coefficients and takes their temporal means and standard deviations, producing 80 features per recording. Its architecture is 80 inputs → 128 hidden units → four emotion outputs. [2]")
table("Established classifier training settings [2]", ["Setting", "Value"], [
    ["Optimiser", "AdamW"], ["Effective batch size", "32"], ["Hidden units", "128"],
    ["Dropout", "0.3"], ["Weight decay", "0.0001"], ["Initial learning rate", "0.001"],
    ["Maximum epochs", "50"], ["Early-stopping patience", "Eight epochs without validation Macro F1 improvement"],
    ["Training seeds", "42, 43 and 44"],
], [2.2, 4.3])
p("The training procedure decodes and validates audio, prepares mono 16 kHz analysis audio, extracts features, calculates training-only normalisation, trains the classifier and evaluates validation performance after every epoch. Frozen representations are cached so the large encoder need not be rerun for every head-training epoch.")
p("The earlier comparison used training-class-weighted cross-entropy, with weights calculated from training frequencies. The best checkpoint is chosen by validation Macro F1 rather than training accuracy or the final epoch. Model families are compared using mean validation Macro F1 across seeds; the seed-42 best-validation checkpoint provides a specific integration candidate.")

heading("5. Changes in the latest improvement study")
p("The latest study completed 43 additional fits: 15 Hindi, 15 Gujarati and 13 English. These comprise 12 sampling fits, 15 additional pooling fits, four transfer fits, six learning-rate fits and six seed-replication fits. No new recordings were added and no large encoder fine-tuning was performed. [3], [4]")
doc.add_heading("Sampling the existing recordings", level=2)
p("Four conditions were compared: ordinary shuffled training, uniform sampling with replacement, class-balanced sampling, and hierarchical emotion/source/speaker-balanced sampling. Class-balanced sampling gives minority emotions more opportunities to affect training. Repeatedly drawing an existing recording does not increase the number of independent examples.")
p("The new recipes use unweighted cross-entropy. Class-balanced sampling was therefore not automatically combined with another layer of inverse-frequency class weighting. This changes the optimisation recipe, so the sampling-stage comparison is not a pure one-variable test against the historical weighted reference.")
doc.add_heading("Combining information from speech encoder layers", level=2)
p("The earlier classifiers generally used a temporal mean from the final encoder layer. The new experiments compared that representation with an equal average of layers and a learned weighted combination of layers. Different layers can retain different speech information; learned pooling adjusts their relative contributions.")
p("For XLS-R, the 24 encoder layers remain frozen. Training updates the layer-combination weights and the small emotion head. Each layer is normalised using the target language’s training data before aggregation. The pooling experiments covered HuBERT and XLS-R.")
doc.add_heading("Transfer and learning-rate selection", level=2)
p("Hindi and Gujarati experiments tested initialising their layer-combination weights from an English experiment. Only those layer weights were transferred. Each target language retained its own classifier head and its own training-derived normalisation. Learning rates of 0.001, 0.0003 and 0.0001 were compared.")
table("Selected new recipes [3]", ["Language", "Selected recipe"], [
    ["Hindi", "XLS-R; class-balanced sampling; learned layer combination; English layer-weight initialisation; learning rate 0.0003."],
    ["Gujarati", "XLS-R; uniform sampling with replacement; learned layer combination; English layer-weight initialisation; learning rate 0.001."],
    ["English", "XLS-R; emotion/source/speaker-balanced sampling; equal layer averaging; target-only initialisation; learning rate 0.001."],
], [1.0, 5.5])
p("A fixed 50:50 average of old and new prediction probabilities was also evaluated. The following section explains its construction, full results and selection decision.")

heading("6. Ensemble method, results and selection")
p("An ensemble combines predictions from multiple models. This study evaluated fixed equal-weight probability averaging, also called soft voting. It did not train a stacking model or learn a language-dependent mixing coefficient. For each recording and each emotion, the ensemble probability is calculated as follows: [3], [8]")
p("Ensemble probability = 0.5 × earlier-model probability + 0.5 × new-model probability")
p("The predicted emotion is the class with the largest combined probability. For example, an earlier Happy score of 0.40 and a new Happy score of 0.80 produce an ensemble Happy score of 0.60. This is an illustrative calculation, not a measured recording result. The same averaging is performed for all four emotion classes before selecting the largest score.")
table("Models combined in each language [3], [8]", ["Language", "Earlier member", "New member"], [
    ["English", "Selected emotion2vec+ Base representation and trained head", "Experimental XLS-R recipe with equal layer averaging"],
    ["Hindi", "Selected earlier XLS-R final-layer classifier", "New XLS-R classifier with learned layer pooling and the selected Hindi recipe"],
    ["Gujarati", "Selected earlier XLS-R final-layer classifier", "New XLS-R classifier with learned layer pooling and the selected Gujarati recipe"],
], [0.85, 2.65, 3.0])
p("The two members are paired within the same training seed: seed 42 with seed 42, then 43 with 43 and 44 with 44. Each pair predicts the identical validation recordings. Recording IDs, reference labels and the order Neutral, Happy, Sad, Angry are aligned before averaging; checkpoint identities and hashes are checked. This produces nine ensemble evaluations: three languages × three seed pairs.")
p("The three seed-pair metrics are then averaged for reporting. This is different from combining three seeds into one six-member deployed ensemble. No calibration fitting, test-set weight tuning or additional neural-network training was performed for this fusion. The fixed probability averages are uncalibrated.")
ensemble_rows = []
for lang in ["en", "hi", "gu"]:
    for condition, label in [("preserved selected family", "Earlier selected"), ("new trained candidate", "New individual"), ("fixed 50:50 ensemble", "50:50 ensemble")]:
        r = next(r for r in comparison if r["language"] == lang and r["condition"] == condition)
        ensemble_rows.append([names[lang], label] + [f"{100 * float(r[key]):.2f}%" for key in ["accuracy_mean", "macro_f1_mean", "uar_mean"]])
table("Individual models and ensemble: three-seed validation means [3]", ["Language", "Condition", "Accuracy", "Macro F1", "UAR"], ensemble_rows, [0.85, 1.85, 1.25, 1.3, 1.25], numeric=(2, 3, 4))
p("For Hindi, the ensemble improves on the earlier model’s Macro F1, from 64.31% to 74.14%, but remains 2.82 percentage points below the new individual model’s 76.96%. Accuracy is also lower than the new individual model: 75.25% versus 77.17%.")
p("For Gujarati, ensemble accuracy is slightly higher than the new individual model: 85.96% versus 85.53%, a gain of 0.44 percentage points calculated from unrounded values. However, Macro F1 falls from 66.76% to 57.79%, and UAR falls from 74.22% to 64.58%. The ensemble therefore offers a less balanced result across emotions despite its marginally higher overall accuracy.")
p("For English, ensemble Macro F1 is 95.62%, slightly below the preserved emotion2vec candidate’s 95.85%. Its accuracy is also slightly lower, 95.63% versus 95.87%. The new English XLS-R member does not improve the stronger preserved candidate through equal-weight averaging.")
p("The selection decision is to retain the stronger individual candidate by validation Macro F1: preserved emotion2vec for English and the new XLS-R recipes for Hindi and Gujarati. The optional Hindi/Gujarati application preview consequently uses the selected individual seed-42 heads; it does not run the evaluated two-model ensemble.")
p("Combining models helps when their errors and probability estimates complement each other sufficiently. Averaging can also carry a weaker member’s errors into the result. The measurements show that this particular fixed blend did not exceed the best individual candidate on Macro F1. They do not establish that every possible ensemble would fail. A calibrated or weighted blend would be a separate proposed experiment requiring development-only fitting and independent confirmation; no result is claimed for it here.")

heading("7. Matched validation improvements")
p("The fair before-and-after comparison uses identical validation recording IDs and the mean of three training seeds. Hindi and Gujarati compare the preserved selected XLS-R family against the new XLS-R recipes. English compares the preserved selected emotion2vec family against the new XLS-R candidate. [3]")
perf = []
gains = {}
for lang in ["hi", "gu", "en"]:
    old = next(r for r in comparison if r["language"] == lang and r["condition"] == "preserved selected family")
    new = next(r for r in comparison if r["language"] == lang and r["condition"] == "new trained candidate")
    perf.append([names[lang]] + [f"{100 * float(row[key]):.2f}%" for key in ["accuracy_mean", "macro_f1_mean"] for row in [old, new]])
    gains[lang] = {key: 100 * (float(new[key]) - float(old[key])) for key in ["accuracy_mean", "macro_f1_mean"]}
table("Matched validation performance: three-seed means [3]", ["Language", "Earlier accuracy", "New accuracy", "Earlier Macro F1", "New Macro F1"], perf, [1.0, 1.3, 1.3, 1.45, 1.45], numeric=(1, 2, 3, 4))
p("Hindi gained 10.25 percentage points in accuracy and 12.65 points in Macro F1. Gujarati gained 7.89 points in accuracy and 13.61 points in Macro F1. The new English candidate declined by approximately 6.08 accuracy points and 6.04 Macro F1 points, so it does not replace the stronger preserved English candidate.")
p("Across the three new training seeds, Hindi validation accuracy is 77.17% ± 0.76 percentage points and Macro F1 is 76.96% ± 0.65 points. Gujarati accuracy is 85.53% ± 4.56 points and Macro F1 is 66.76% ± 2.35 points. These are sample standard deviations across training seeds, not confidence intervals across new speakers.")
ablation_rows = []
for title, match in [
    ("Earlier XLS-R reference", "historical weighted XLS-R reference"),
    ("Selected sampling; final-layer features", "selected sampling / last / target initialisation"),
]:
    ablation_rows.append([title] + [f"{100 * float(next(r for r in ablations if r['language'] == lang and r['comparison'] == match)['macro_f1']):.2f}%" for lang in ["hi", "gu"]])
ablation_rows.append(["Final selected adaptation recipe"] + [f"{100 * recipes[lang]['metrics']['macro_f1']:.2f}%" for lang in ["hi", "gu"]])
table("Selected intermediate results: seed-42 validation Macro F1 [4]", ["Experiment", "Hindi", "Gujarati"], ablation_rows, [3.5, 1.5, 1.5], numeric=(1, 2))
p("The intermediate results support the final recipes on these cohorts. They do not prove that every component independently improves every language. In particular, the Gujarati sampling-only condition increased Macro F1 but reduced Angry recall to zero for that seed; later stages improved the final recipe. Both successful and unsuccessful conditions remain part of the study.")

heading("8. Emotion-wise changes and earlier test results")
p("Accuracy is the fraction of recordings classified correctly. Macro F1 averages the four class-specific F1 scores equally, so a majority emotion cannot dominate it in the way it can dominate accuracy. Unweighted average recall (UAR) is the mean recall across the four emotions. Confusion matrices show which true emotions are being mistaken for which predictions.")
recall_rows = []
for lang, emotion in [("hi", "neutral"), ("hi", "happy"), ("hi", "sad"), ("hi", "angry"), ("gu", "neutral"), ("gu", "happy"), ("gu", "sad"), ("gu", "angry")]:
    r = next(r for r in recall if r["language"] == lang and r["emotion"] == emotion)
    recall_rows.append([names[lang], emotion.title(), f"{100 * float(r['reference_recall_mean']):.1f}%", f"{100 * float(r['new_recall_mean']):.1f}%"])
table("Validation recall by emotion: means across three seeds [5]", ["Language", "Emotion", "Earlier recall", "New recall"], recall_rows, [1.4, 1.5, 1.8, 1.8], numeric=(2, 3))
p("Hindi Neutral improves substantially, but Angry recall falls slightly. Gujarati Sad and Angry improve, while Happy declines. The result is therefore an overall improvement with class-specific trade-offs, rather than a uniform gain for every emotion.")
p("The earlier reported Hindi Macro F1 of 54.5% and Gujarati Macro F1 of 37.2% are reserved-test outcomes. They must not be compared directly with the new validation scores of 77.0% and 66.8% as if the recordings were identical. [6]")
old_test = []
for lang, model in [("en", "emotion2vec"), ("hi", "xls-r"), ("gu", "xls-r")]:
    r = next(r for r in test_rows if r["language"] == lang and r["model"] == model and r["split"] == "test")
    old_test.append([names[lang], r["clips"], f"{100 * float(r['accuracy_mean']):.2f}%", f"{100 * float(r['macro_f1_mean']):.2f}%"])
table("Earlier selected-family primary-test results: three-seed means [6]", ["Language", "Recordings", "Accuracy", "Macro F1"], old_test, [1.6, 1.4, 1.75, 1.75], numeric=(1, 2, 3))
p("Gujarati’s primary test contains 78 Neutral recordings and only four each for Happy, Sad and Angry. Always predicting Neutral would achieve 86.7% accuracy while failing every minority emotion. This illustrates why accuracy alone is inadequate for this cohort.")
p("The supported conclusion is that the revised recipes improved Hindi and Gujarati performance on unchanged validation cohorts. Independent confirmation of those gains remains open. Same-voice Rasa holdout scores, primary benchmark scores and new validation results must retain their separate meanings.")

heading("9. How the application makes emotion decisions")
p("The user selects English, Hindi or Gujarati, then uploads audio or records a microphone session. Final analysis prepares the audio, detects speech, estimates speaker activity, extracts emotion features, classifies eligible speech windows, transcribes speech and creates synchronised results and exports. [7]")
p("The emotion classifier produces scores for Neutral, Happy, Sad and Angry. Low-confidence estimates can remain Unknown; windows without enough usable speech remain Insufficient evidence. Neutral is an emotion class and is not used as a substitute for either missing evidence or uncertainty.")
p("The current moving analysis uses approximately three-second windows with 1.5-second hops and a minimum usable-speech requirement. Speaker-aware causal smoothing reduces abrupt changes between neighbouring eligible windows. Short single-voice recordings may also show a whole-clip estimate separately from the moving timeline. Different audio context and smoothing can make these two outputs differ.")
p("The approved Hindi/Gujarati language-specific preview uses the selected seed-42 XLS-R heads, saved target-language normalisation and learned layer pooling. Research tables report three-seed averages; an individual application session uses one pinned model checkpoint, not an average of those reported scores.")
p("The preview is optional and the established default remains preserved. Preview microphone emotion output waits for final analysis, while the established default path supports provisional updates. Provisional live output and reconciled final output retain separate meanings.")
p("VAD, diarization and transcription use pretrained components. They were not trained in the emotion experiments. An improvement in emotion classification does not establish an improvement in transcription or speaker separation. SraVaani feasibility work is a separate ASR comparison and is not the cause of the reported emotion gains.")
p("The Hindi and Gujarati videos demonstrate the working upload, processing, playback, timeline and export path. Their examples do not establish independent live accuracy: the Hindi example is a Rasa training recording and the Gujarati example comes from validation. Model confidence scores are also not accuracy percentages measured over a population. [7]")

heading("10. Reading the training and validation curves")
p("The new recipes improved validation classification but did not eliminate overfitting. Strong training scores alongside weaker validation scores indicate that performance on seen training examples exceeds performance on the development cohort. A small or unrepresentative validation set, unfamiliar speakers and class imbalance can make this gap persistent.")
p("Validation loss can rise even when accuracy changes little because cross-entropy also penalises how confidently a wrong answer is made. Training and validation curves do not have to meet. Smoothing a graph would not improve the underlying model, and the raw epoch histories should remain visible.")
p("For the selected seed-42 Hindi run, epoch 4 had the best validation Macro F1 and training stopped after epoch 12. For Gujarati, epoch 10 was best and training stopped after epoch 18. With eight-epoch patience, later epochs provide evidence that the chosen score did not improve. The application preview uses the saved best checkpoint, not the last epoch. [3]")
p("Many recipe choices were examined on the same validation cohorts. This can make the selected validation score optimistic, especially for Gujarati’s small minority groups. Repeating training with three seeds measures one source of variability; it does not create three independent speaker populations.")

heading("11. What the results establish and what remains")
p("The study establishes a reproducible seven-family comparison, a separately identified adaptation experiment, measurable Hindi/Gujarati validation improvements and an application path using the selected preview heads. Its main technical contribution is the controlled comparison of representations, sampling and layer aggregation, together with the trained emotion heads and integrated analysis workflow.")
p("It does not establish that the large pretrained encoders were developed from scratch, that the latest validation gains transfer unchanged to new speakers, or that the displayed application examples measure population-level accuracy. English project-level separation also cannot by itself exclude related-corpus exposure during a pretrained encoder’s earlier development.")
p("The next evaluation priorities are:")
for text in [
    "Obtain independent speaker recordings, with balanced minority-emotion coverage in Gujarati and more speaker diversity in Hindi.",
    "Freeze the selected recipe before evaluating an eligible independent confirmation cohort.",
    "Verify speaker continuity, short turns and overlap on the consented continuous English development conversation, then extend the checks to Hindi and Gujarati.",
    "Use independently annotated conversations to measure emotion classification, coverage, delay, diarization error and transcription error separately.",
    "Qualify the complete conversation pipeline before promoting a preview model to the default application path.",
]:
    p(text, "List Bullet")
p("Further data collection should prioritise new voices and useful class coverage. The present findings show why adding many recordings from the same few voices is insufficient to resolve generalisation.")

heading("12. Source records")
p("The numerical statements in this explanation are based on preserved VoxNadi experiment records. These references identify the internal study records; they are not additional external literature or newly measured evaluations.")
sources = [
    "[1] VoxNadi, Accepted collection and frozen partition inventory, full-ser-32k-v1, 32,442 recordings; checked 1 December 2026.",
    "[2] VoxNadi, Research and training configurations: research.json and generalisation_improvement.json; checked 1 December 2026.",
    "[3] VoxNadi, Generalisation improvement study v3: three-seed comparison, screened recipes and frozen training archive, 29 November 2026.",
    "[4] VoxNadi, Decision review: Ablation Steps, seed-42 validation experiments, 29 November 2026.",
    "[5] VoxNadi, Decision review: Emotion Recall Changes, three-seed validation comparisons, 29 November 2026.",
    "[6] VoxNadi, Seven-family Phase-I comparison: source-level primary-test summary and approved reporting scope, 23 November 2026.",
    "[7] VoxNadi, Hindi and Gujarati language-specific preview: configuration, verification and demonstration evidence, 1 December 2026.",
    "[8] VoxNadi, Generalisation study ensemble stage: same-seed member alignment, fixed probability averaging and validation prediction exports, checked 1 December 2026.",
]
for text in sources:
    p(text)

doc.core_properties.title = "VoxNadi: Datasets, Training and Results"
doc.core_properties.subject = "Dataset partitions, training methods, measured improvements and evaluation limits"
doc.core_properties.author = "VoxNadi"
doc.core_properties.keywords = "speech emotion recognition, English, Hindi, Gujarati, validation, Macro F1"
doc.save(DEST)
provenance = {
    "document": str(DEST.relative_to(ROOT)), "date": "2026-12-01", "scope": "Standalone explanation; canonical thesis unchanged",
    "source_records": [str(p.relative_to(ROOT)) for p in [MANIFEST, COMPARISON, ABLATIONS, RECALL, TESTS, RECIPES, ROOT / "scripts/run_generalisation_study.py"]],
    "tables": table_count, "matched_validation_gains_percentage_points": gains,
    "collection_count": len(records), "reserved_test_and_validation_distinct": True,
}
(OUT / "source_records.json").write_text(json.dumps(provenance, indent=2) + "\n")
print(DEST)
print(f"Tables: {table_count}; paragraphs: {len(doc.paragraphs)}")
