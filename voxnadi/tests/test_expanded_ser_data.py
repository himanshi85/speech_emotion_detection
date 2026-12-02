import csv

import pytest

from abi.common import fingerprint, sha256, write_json
from scripts import expanded_ser_data as intake


def test_fresh_audit_excludes_development_recordings(tmp_path, monkeypatch):
    experiment = tmp_path / "experiments/expanded-ser-v1"
    monkeypatch.setattr(intake, "PROJECT", tmp_path)
    monkeypatch.setattr(intake, "EXPERIMENT", experiment)
    monkeypatch.setattr(intake, "historic_rows", lambda: [])
    monkeypatch.setattr(intake, "near_duplicates", lambda *_: [])

    audio = tmp_path / "prior.wav"
    audio.write_bytes(b"archived fixture")
    trained = {
        "clip_id": "previous", "speaker_id": "trained-speaker", "decoded_sha256": "known-audio",
        "source_id": "publisher", "prompt_id": "known-prompt", "split": "train", "origin": "intake",
        "audio_path": audio.name, "raw_sha256": sha256(audio),
    }
    records = [trained]
    write_json(experiment.parent / intake.PUBLISHER_DEVELOPMENT_STUDIES[0] / "manifest.json",
               {"records": records, "manifest_id": fingerprint(records)})
    write_json(tmp_path / "data/pilot/registry.json",
               {"sessions": [{"partition": "development", "participant_ids": ["pilot-speaker"]}]})

    def row(clip_id, **values):
        return {
            **trained, "clip_id": clip_id, "language": "hi", "label": "happy", "split": "test",
            "speaker_id": clip_id, "prompt_id": clip_id, "decoded_sha256": clip_id, **values,
        }

    incoming = [
        row("known-speaker", speaker_id="trained-speaker"),
        row("known-clip", decoded_sha256="known-audio"),
        row("known-prompt", prompt_id="known-prompt"),
        row("pilot", speaker_id="pilot-speaker"),
        row("fresh"),
    ]
    monkeypatch.setattr(intake, "incoming_rows", lambda: incoming)
    report = intake.audit()

    assert report["prior_development_audio_byte_checks"] == 1
    assert {entry["clip_id"]: entry["reason"] for entry in report["exclusions"]} == {
        "known-speaker": "speaker_used_in_historical_study",
        "known-clip": "duplicate_decoded_audio",
        "known-prompt": "prompt_crosses_intake_splits",
        "pilot": "speaker_used_in_historical_study",
    }
    assert report["languages"]["hi"]["fresh_test_clips"] == 1
    assert report["languages"]["hi"]["qualifying_fresh_test_speakers"] == 0


def test_intake_requires_prompt_id(tmp_path, monkeypatch):
    monkeypatch.setattr(intake, "EXPERIMENT", tmp_path)
    directory = tmp_path / "intake"
    write_json(directory / "sources.json", {"source": dict.fromkeys(
        ("url", "revision", "terms", "permission_evidence"), "fixture"
    )})
    with (directory / "clips.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=intake.INTAKE_FIELDS)
        writer.writeheader()
        writer.writerow({"clip_id": "clip", "speaker_id": "speaker", "source_id": "source"})

    with pytest.raises(ValueError, match="Missing prompt_id"):
        intake.incoming_rows()
