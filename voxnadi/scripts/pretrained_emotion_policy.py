"""Four-class evaluation that preserves extra native labels and abstentions."""
from __future__ import annotations

from collections import Counter
import hashlib
import math
import re

LABELS = ("neutral", "happy", "sad", "angry")
ABSTAIN = "abstain"
ALIASES = {"neutral": "neutral", "neu": "neutral", "happy": "happy", "hap": "happy",
           "sad": "sad", "angry": "angry", "ang": "angry"}


def canonical_label(native):
    label = native.strip().split("/")[-1].casefold()
    if label.startswith("emotion_"):
        label = label[len("emotion_"):]
    if label.startswith("<|") and label.endswith("|>"):
        label = label[2:-2]
    return ALIASES.get(label, ABSTAIN)


def distribution(labels, scores):
    if not labels or len(labels) != len(scores) or len(set(labels)) != len(labels):
        raise ValueError("Native score/label schema differs")
    values = [float(s) for s in scores]
    if any(not math.isfinite(s) or not 0 <= s <= 1 for s in values) or abs(sum(values)-1) > 1e-4:
        raise ValueError("Native scores are not normalised probabilities")
    native = labels[max(range(len(values)), key=values.__getitem__)]
    masses = {label: 0. for label in (*LABELS, ABSTAIN)}
    for label, value in zip(labels, values):
        masses[canonical_label(label)] += value
    return {"native_labels": list(labels), "native_probabilities": values, "native_prediction": native,
            "prediction": canonical_label(native), "canonical_probability_mass": masses,
            "confidence_calibrated": False, "decision": "Native argmax; no four-class renormalisation or threshold tuning"}


def tag_output(text, family):
    if family == "gujlish":
        native = re.findall(r"\bEMOTION_[A-Z_]+\b", text)
    elif family == "sensevoice":
        native = [token for token in re.findall(r"<\|[A-Z_]+\|>", text)
                  if token in {"<|NEUTRAL|>", "<|HAPPY|>", "<|SAD|>", "<|ANGRY|>", "<|FEARFUL|>",
                               "<|DISGUSTED|>", "<|SURPRISED|>", "<|EMO_UNKNOWN|>"}]
    else:
        raise ValueError("Unsupported tag family")
    distinct = list(dict.fromkeys(native))
    prediction = canonical_label(distinct[0]) if len(distinct) == 1 else ABSTAIN
    return {"raw_output_sha256": hashlib.sha256(text.encode()).hexdigest(), "native_emotion_tags": native, "prediction": prediction,
            "unrelated_tag_categories": "ignored; no age/gender/intent/entity profiling is retained",
            "abstention_reason": "missing_or_conflicting_tags" if len(distinct) != 1 else ("extra_native_class" if prediction == ABSTAIN else None),
            "probabilities": None, "confidence_calibrated": False,
            "score_policy": "Decoded tags are not utterance emotion probabilities; no fabricated ROC or calibration scores"}


def score_cohort(rows):
    if not rows or len({r["clip_id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate recording cohort")
    matrix = [[0]*5 for _ in LABELS]
    for row in rows:
        if row["reference"] not in LABELS or row["prediction"] not in (*LABELS, ABSTAIN):
            raise ValueError("Unexpected evaluation label")
        matrix[LABELS.index(row["reference"])][(*LABELS,ABSTAIN).index(row["prediction"])] += 1
    per_class = {}
    for index, label in enumerate(LABELS):
        true_positive = matrix[index][index]
        support = sum(matrix[index]); predicted = sum(row[index] for row in matrix)
        precision = true_positive/predicted if predicted else 0.
        recall = true_positive/support if support else 0.
        per_class[label] = {"precision": precision, "recall": recall,
            "f1": 2*precision*recall/(precision+recall) if precision+recall else 0., "support": support,
            "source_speaker_ids": len({r['speaker_id'] for r in rows if r['reference']==label})}
    covered = sum(sum(row[:4]) for row in matrix)
    correct = sum(matrix[i][i] for i in range(4))
    return {"accuracy": correct/len(rows), "macro_f1": sum(r["f1"] for r in per_class.values())/4,
            "uar": sum(r["recall"] for r in per_class.values())/4, "coverage": covered/len(rows),
            "recordings": len(rows), "source_speaker_ids": len({r["speaker_id"] for r in rows}),
            "covered_only_accuracy_secondary": correct/covered if covered else None,
            "per_class": per_class, "confusion_matrix": matrix, "columns": [*LABELS,ABSTAIN],
            "policy": "All recordings retained; extra/missing/conflicting outputs count as abstentions and false negatives"}
