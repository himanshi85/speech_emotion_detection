"""Audit and seal data for the separate three-language emotion study."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import correlate, correlation_lags, resample_poly

from abi.audio import canonical_hash, load_audio
from abi.common import LABELS, fingerprint, now, read_json, sha256, write_csv, write_json


PROJECT = Path(__file__).resolve().parents[1]
EXPERIMENT = PROJECT / "artifacts/experiments/expanded-ser-v1"
HISTORY = {
    "en": PROJECT,
    "hi": PROJECT / "artifacts/experiments/hindi-emotion-v1",
    "gu": PROJECT / "artifacts/experiments/gujarati-emotion-v1",
}
SPLITS = ("train", "validation", "test")
PUBLISHER_DEVELOPMENT_STUDIES = (
    "tess-development-v1", "basis-hindi-development-v1", "rasa-gujarati-development-v1",
)
INTAKE_FIELDS = (
    "clip_id", "source_id", "language", "split", "speaker_id", "prompt_id", "audio_path",
    "label", "label_basis", "rater_a", "rater_a_label", "rater_b", "rater_b_label", "adjudication_id",
)


def relative(path: Path) -> str:
    return path.relative_to(PROJECT).as_posix()


def historic_rows() -> list[dict]:
    rows = []
    for language, root in HISTORY.items():
        manifest = read_json(root / "data/manifests/corpus.json")
        if fingerprint({k: v for k, v in manifest.items() if k != "manifest_id"}) != manifest["manifest_id"]:
            raise ValueError(f"{language} historical manifest checksum differs")
        for row in manifest["records"]:
            rows.append({
                "clip_id": row["clip_id"], "source_id": row["dataset"], "language": language,
                "split": row["split"], "speaker_id": row["speaker_id"], "label": row["label"],
                "raw_sha256": row["sha256"], "decoded_sha256": row["decoded_sha256"],
                "audio_path": relative(root / row["path"]), "origin": "historical",
            })
    return rows


def prior_development_rows() -> list[dict]:
    rows = []
    for study in PUBLISHER_DEVELOPMENT_STUDIES:
        path = EXPERIMENT.parent / study / "manifest.json"
        manifest = read_json(path)
        if manifest is None:
            continue
        records = manifest["records"]
        if fingerprint(records) != manifest["manifest_id"]:
            raise ValueError(f"{study} development manifest checksum differs")
        rows.extend(row for row in records if row["origin"] == "intake")
    return rows


def incoming_rows() -> list[dict]:
    path = EXPERIMENT / "intake/clips.csv"
    sources = read_json(EXPERIMENT / "intake/sources.json", {})
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(INTAKE_FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("Intake CSV is missing required columns")
        rows = []
        for entry in reader:
            row = {key: (entry.get(key) or "").strip() for key in INTAKE_FIELDS}
            source = sources.get(row["source_id"], {})
            if not all(source.get(key) for key in ("url", "revision", "terms", "permission_evidence")):
                raise ValueError(f"Missing source permission or version for {row['source_id']}")
            for key in ("clip_id", "speaker_id", "prompt_id"):
                if not row[key]:
                    raise ValueError(f"Missing {key} in intake")
            if row["language"] not in HISTORY or row["split"] not in SPLITS:
                raise ValueError(f"Invalid language or split for {row['clip_id']}")
            if row["label_basis"] not in {"independent_raters", "publisher_reviewed"}:
                raise ValueError(f"Unknown label basis for {row['clip_id']}")
            if row["label_basis"] == "publisher_reviewed" and not source.get("label_audit"):
                raise ValueError(f"Missing publisher label audit for {row['source_id']}")
            if row["label_basis"] == "independent_raters":
                if not row["rater_a"] or not row["rater_b"] or row["rater_a"] == row["rater_b"]:
                    raise ValueError(f"Two distinct rater IDs required for {row['clip_id']}")
                ratings = (row["rater_a_label"], row["rater_b_label"])
                if any(label not in (*LABELS, "uncertain") for label in ratings):
                    raise ValueError(f"Invalid independent rating for {row['clip_id']}")
                if ratings != (row["label"], row["label"]) and not row["adjudication_id"]:
                    raise ValueError(f"Adjudication required for {row['clip_id']}")
            if row["label"] not in (*LABELS, "uncertain"):
                raise ValueError(f"Invalid final label for {row['clip_id']}")
            audio_path = (PROJECT / row["audio_path"]).resolve()
            if not audio_path.is_relative_to(PROJECT) or not audio_path.is_file():
                raise ValueError(f"Audio must be a readable project file for {row['clip_id']}")
            audio, _ = load_audio(audio_path)
            if len(audio) < 400 or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-5:
                raise ValueError(f"Invalid or silent audio for {row['clip_id']}")
            rows.append({
                **row, "audio_path": relative(audio_path), "origin": "intake",
                "raw_sha256": sha256(audio_path), "decoded_sha256": canonical_hash(audio),
            })
    return rows


def waveform_signature(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wave = resample_poly(audio, 1, 8)
    activity = np.abs(wave) >= 0.025 * np.max(np.abs(wave))
    bounds = np.flatnonzero(activity)
    wave = wave[bounds[0]:bounds[-1] + 1] if len(bounds) else wave
    vectors = np.zeros((4, 128), dtype=np.float32)
    for i, step in enumerate((16, 32, 64, 128)):
        smooth = np.convolve(np.abs(wave), np.full(step, 1 / step), mode="same")
        vectors[i] = np.interp(np.linspace(0, len(smooth) - 1, 128), np.arange(len(smooth)), smooth)
    features = vectors.flatten()
    features -= features.mean()
    return wave, features / max(np.linalg.norm(features), 1e-9)


def near_duplicates(rows: list[dict], intake: list[dict]) -> list[dict]:
    if not intake:
        return []
    pairs = []
    signatures = [waveform_signature(load_audio(PROJECT / row["audio_path"])[0]) for row in rows]
    waveforms, patterns = zip(*signatures)
    lengths = np.array([len(w) for w in waveforms])
    patterns = np.asarray(patterns)
    for index in range(len(rows) - len(intake), len(rows)):
        wave = waveforms[index]
        candidates = np.flatnonzero((patterns[:index] @ patterns[index] >= 0.94)
                                    & (np.abs(lengths[:index] - len(wave)) <= 400))
        for match in candidates:
            other = waveforms[match]
            norm = np.linalg.norm(wave) * np.linalg.norm(other)
            if not norm:
                continue
            shifts = correlation_lags(len(wave), len(other))
            similarity = float(np.max(np.abs(correlate(wave, other, method="fft")[np.abs(shifts) <= 300])) / norm)
            if similarity >= 0.97:
                pairs.append({"clip_id": rows[index]["clip_id"], "matched_clip_id": rows[match]["clip_id"],
                              "waveform_correlation": min(similarity, 1.0)})
    return pairs


def audit() -> dict:
    historical = historic_rows()
    development = prior_development_rows()
    prior = historical + development
    intake = incoming_rows()
    historical_test = [row for row in historical if row["split"] in {"test", "external_test"}]
    pilot = read_json(PROJECT / "data/pilot/registry.json", {})
    pilot_speakers = {
        speaker for session in pilot.get("sessions", ()) if session["partition"] == "development"
        for speaker in session["participant_ids"]
    }
    used_speakers = {row["speaker_id"] for row in prior} | pilot_speakers
    test_speakers = {row["speaker_id"] for row in historical_test}
    fingerprints = {row["decoded_sha256"]: row for row in prior}
    unique_ids = {row["clip_id"] for row in prior}
    missing = []
    for row in prior:
        path = PROJECT / row["audio_path"]
        if not path.is_file():
            missing.append(row["clip_id"])
        elif sha256(path) != row["raw_sha256"]:
            raise ValueError(f"Archived audio checksum differs for {row['clip_id']}")
    if missing:
        raise ValueError(f"{len(missing)} archived audio files are missing")

    accepted = [row for row in historical if row["split"] in {"train", "validation"}]
    exclusions = []
    by_speaker = {row["speaker_id"]: row["split"] for row in (accepted + development)}
    by_prompt = {(row["source_id"], row["prompt_id"]): row["split"] for row in development}
    near_matches = {row["clip_id"]: row for row in near_duplicates(prior + intake, intake)}
    for row in intake:
        clip, speaker, split = row["clip_id"], row["speaker_id"], row["split"]
        prompt = (row["source_id"], row["prompt_id"])
        reason = None
        if clip in unique_ids:
            reason = "duplicate_clip_id"
        elif row["label"] == "uncertain":
            reason = "uncertain_label"
        elif row["decoded_sha256"] in fingerprints:
            reason = "duplicate_decoded_audio"
        elif clip in near_matches:
            reason = "near_duplicate_audio"
        elif speaker in test_speakers or (split == "test" and speaker in used_speakers):
            reason = "speaker_used_in_historical_study"
        elif by_speaker.get(speaker, split) != split:
            reason = "speaker_crosses_splits"
        elif row["prompt_id"] and by_prompt.get(prompt, split) != split:
            reason = "prompt_crosses_intake_splits"
        unique_ids.add(clip)
        if reason:
            exclusions.append({"clip_id": clip, "language": row["language"], "reason": reason})
            continue
        accepted.append(row)
        by_speaker[speaker] = split
        fingerprints[row["decoded_sha256"]] = row
        if row["prompt_id"]:
            by_prompt[prompt] = split

    summary, distribution, source_counts = {}, [], []
    for language in HISTORY:
        records = [row for row in accepted if row["language"] == language]
        sources = sorted({row["source_id"] for row in records})
        for source in sources:
            entries = [row for row in records if row["source_id"] == source]
            source_counts.append({"language": language, "source_id": source, "clips": len(entries),
                                  "speakers": len({row["speaker_id"] for row in entries})})
        tests = defaultdict(Counter)
        for row in records:
            if row["split"] == "test":
                tests[row["speaker_id"]][row["label"]] += 1
        qualifying = sum(all(counts[label] >= 3 for label in LABELS) for counts in tests.values())
        gaps = []
        for split in SPLITS:
            for label in LABELS:
                entries = [row for row in records if row["split"] == split and row["label"] == label]
                speakers = len({row["speaker_id"] for row in entries})
                distribution.append({"language": language, "split": split, "label": label,
                                     "clips": len(entries), "speakers": speakers})
                if split == "train" and (len(entries) < 100 or speakers < 6):
                    gaps.append({"label": label, "additional_training_clips": max(0, 100 - len(entries)),
                                 "additional_training_speakers": max(0, 6 - speakers)})
                if split == "validation" and not entries:
                    gaps.append({"label": label, "missing_validation_class": True})
        total_gap = max(0, 1000 - len(records))
        summary[language] = {
            "eligible_clips": len(records), "distinct_speakers": len({r["speaker_id"] for r in records}),
            "additional_clips_for_floor": total_gap, "training_or_validation_gaps": gaps,
            "fresh_test_clips": sum(sum(counts.values()) for counts in tests.values()),
            "qualifying_fresh_test_speakers": qualifying,
            "ready": not total_gap and not gaps and qualifying >= 8,
        }
    result = {"checked_at": now(), "historical_audio_byte_checks": len(historical),
              "prior_development_audio_byte_checks": len(development),
              "registered_development_pilot_speakers": len(pilot_speakers),
              "intake_clips": len(intake), "historical_tests_reserved": len(historical_test),
              "languages": summary, "exclusions": exclusions, "near_duplicate_pairs": near_matches}
    write_json(EXPERIMENT / "dataset_audit.json", result)
    write_csv(EXPERIMENT / "class_distribution.csv", distribution)
    write_csv(EXPERIMENT / "source_counts.csv", source_counts)
    for language, row in summary.items():
        path = EXPERIMENT / "manifests" / f"{language}.json"
        records = [entry for entry in accepted if entry["language"] == language]
        digest = fingerprint(records)
        if path.exists() and (not row["ready"] or read_json(path)["manifest_id"] != digest):
            raise ValueError(f"{language} split sealed already. Assign changes a new experiment ID.")
        if row["ready"] and not path.exists():
            write_json(path, {"manifest_id": digest, "language": language, "records": records})
    return result


def load_manifest(language: str) -> dict:
    manifest = read_json(EXPERIMENT / "manifests" / f"{language}.json")
    if not manifest:
        raise ValueError(f"{language} cannot train until PS5.3 passes. See dataset_audit.json.")
    if manifest["language"] != language or manifest["manifest_id"] != fingerprint(manifest["records"]):
        raise ValueError("Sealed data manifest has changed")
    return manifest


if __name__ == "__main__":
    print(json.dumps(audit()["languages"], indent=2))
