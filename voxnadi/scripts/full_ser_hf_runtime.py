"""Numerically checked, bounded HF encoder execution for the full study."""

from __future__ import annotations

import gc
from pathlib import Path
import time

import numpy as np
import torch

from abi.audio import load_audio
from abi.common import fingerprint, now, read_json, sha256, write_json
from expanded_ser_models import FeatureExtractor
from expanded_ser_data import EXPERIMENT
from full_ser_common import PROJECT, ROOT, relative, rows_for, snapshot_sources
from local_resource_guard import POLICY


class HybridHF:
    def __init__(self, kind, mode="cpu"):
        self.kind = kind
        self.mode = mode
        self.reference = FeatureExtractor(kind)
        self.model = self.reference.encoder
        self.processor = self.reference.processor
        self.identity = self.reference.identity
        if getattr(self.model, "adapter", None) is not None:
            raise ValueError("Unexpected output adapter")
        if mode == "mps":
            torch.mps.set_per_process_memory_fraction(
                POLICY["mps_recommended_memory_fraction"]
            )

    @torch.inference_mode()
    def cpu(self, audio):
        self.model.encoder.to("cpu")
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return self.reference(audio)

    @torch.inference_mode()
    def batch(self, audios):
        if self.mode != "mps" or any(len(a) / 16000 > 18 for a in audios):
            return np.stack([self.cpu(a) for a in audios])
        self.model.encoder.to("mps")
        projected = []
        for audio in audios:
            audio = np.pad(audio, (0, max(0, 4000 - len(audio))))
            values = self.processor(audio, sampling_rate=16000, return_tensors="pt")[
                "input_values"
            ]
            features = self.model.feature_extractor(values).transpose(1, 2)
            hidden = self.model.feature_projection(features)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            projected.append(hidden[0])
        lengths = [len(v) for v in projected]
        width = 1 << (max(lengths) - 1).bit_length()
        padded = torch.zeros(len(projected), width, projected[0].shape[-1])
        valid = torch.zeros(len(projected), width, dtype=torch.bool)
        for i, (value, n) in enumerate(zip(projected, lengths)):
            padded[i, :n] = value
            valid[i, :n] = True
        hidden = self.model.encoder(
            padded.to("mps"), attention_mask=valid.to("mps"), return_dict=True
        ).last_hidden_state
        result = np.stack(
            [hidden[i, :n].mean(0).cpu().numpy() for i, n in enumerate(lengths)]
        )
        del hidden, padded, valid, projected
        torch.mps.empty_cache()
        return result


def backend(kind):
    path = ROOT / "resources" / f"{kind}_feature_backend.json"
    old = read_json(path)
    if old:
        if old["implementation_sha256"] != sha256(Path(__file__)):
            raise ValueError("HF execution source differs from its verification")
        return old
    pool = [
        r
        for language in ("en", "hi", "gu")
        for r in rows_for(language)
        if r["split"] == "train" and r.get("origin") == "new"
    ]
    samples = []
    for language in ("en", "hi", "gu"):
        group = sorted(
            [r for r in pool if r["language"] == language],
            key=lambda r: r["duration_seconds"],
        )
        samples.extend(
            group[i]
            for i in (
                len(group) // 10,
                len(group) // 2,
                len(group) * 9 // 10,
                len(group) - 1,
            )
        )
    samples = sorted(
        {r["clip_id"]: r for r in samples}.values(), key=lambda r: r["duration_seconds"]
    )
    audios = [load_audio(PROJECT / r["audio_path"])[0] for r in samples]
    runner = HybridHF(kind)
    torch.set_num_threads(4)
    expected = []
    cpu_times = []
    for audio in audios:
        started = time.perf_counter()
        expected.append(runner.cpu(audio))
        cpu_times.append(time.perf_counter() - started)
    result = {
        "checked_at": now(),
        "kind": kind,
        "mode": "cpu",
        "implementation_sha256": sha256(Path(__file__)),
        "checks": [],
        "purpose": "Training-audio numerical/backend check; no evaluation labels or scores used",
    }
    if torch.backends.mps.is_available():
        runner.mode = "mps"
        torch.mps.set_per_process_memory_fraction(
            POLICY["mps_recommended_memory_fraction"]
        )
        try:
            for repeat in range(2):
                started = time.perf_counter()
                actual = []
                size = 1 if kind == "xls-r" else 2
                for offset in range(0, len(audios), size):
                    actual.extend(runner.batch(audios[offset : offset + size]))
                elapsed = time.perf_counter() - started
                differences = [
                    float(np.abs(a - b).max()) for a, b in zip(expected, actual)
                ]
                passed = all(
                    np.allclose(a, b, atol=1e-4, rtol=1e-3)
                    for a, b in zip(expected, actual)
                )
                result["checks"].append(
                    {
                        "repeat": repeat,
                        "samples": len(audios),
                        "seconds": elapsed,
                        "maximum_absolute_difference": max(differences),
                        "passed": bool(passed),
                    }
                )
                print(kind, "backend check", result["checks"][-1], flush=True)
            if all(c["passed"] for c in result["checks"]) and result["checks"][-1][
                "seconds"
            ] < sum(cpu_times):
                result["mode"] = "mps"
        except (RuntimeError, NotImplementedError) as error:
            result["gpu_fallback_reason"] = str(error)[:1800]
            runner.model.encoder.to("cpu")
            torch.mps.empty_cache()
    result["cpu_reference_seconds"] = sum(cpu_times)
    result["sample_clip_ids"] = [r["clip_id"] for r in samples]
    result["frozen_model_identity"] = runner.identity
    write_json(path, result)
    snapshot_sources([Path(__file__), path])
    del runner
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return result


def ensure_hf(language, kind, heldout=False):
    from full_ser_features import definition, source_identity

    receipt = backend(kind)
    identity = definition(kind)
    identity.update(
        new_extraction_device=(
            "verified_mps_and_cpu_reference" if receipt["mode"] == "mps" else "cpu"
        ),
        backend_verification_sha256=sha256(
            ROOT / "resources" / f"{kind}_feature_backend.json"
        ),
        hf_execution_sha256=sha256(Path(__file__)),
    )
    rows = rows_for(language, heldout)
    scope = "heldout" if heldout else "development"
    folder = ROOT / "features" / language / kind
    folder.mkdir(parents=True, exist_ok=True)
    index_path = folder / f"{scope}.json"
    old = read_json(index_path)
    if old and (
        old["definition"] != identity or old["records_id"] != fingerprint(rows)
    ):
        raise ValueError("HF feature definition changed")
    if old and all((PROJECT / r["feature_path"]).is_file() for r in old["features"]):
        return old
    target_dir = folder / "clips" / fingerprint(identity)[:16]
    target_dir.mkdir(parents=True, exist_ok=True)
    prior = EXPERIMENT / "features" / kind / fingerprint(source_identity(kind))[:16]
    entries = {}
    pending = []
    timings = []
    started = time.perf_counter()

    def retain(row, path, values):
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("Invalid frozen representation")
        entries[row["clip_id"]] = {
            "clip_id": row["clip_id"],
            "feature_path": relative(path),
            "feature_sha256": sha256(path),
            "shape": list(values.shape),
            "new_cache": path.is_relative_to(target_dir),
        }

    for row in rows:
        name = f"{row['raw_sha256']}.npy"
        path = next(
            (p / name for p in (target_dir, prior) if (p / name).is_file()), None
        )
        if path is None:
            pending.append(row)
        else:
            retain(row, path, np.load(path, allow_pickle=False))
    # Only uncached recordings need sorting; published waveform durations are
    # used when present, with header-only duration reads for older inputs.
    import soundfile as sf

    duration = (
        lambda r: r.get("duration_seconds")
        or sf.info(PROJECT / r["audio_path"]).duration
    )
    pending.sort(key=lambda r: (duration(r), r["clip_id"]))
    runner = HybridHF(kind, receipt["mode"]) if pending else None
    torch.set_num_threads(4)
    while pending:
        size = 1 if kind == "xls-r" or duration(pending[0]) > 18 else 2
        group, pending = pending[:size], pending[size:]
        audios = []
        for row in group:
            path = PROJECT / row["audio_path"]
            if sha256(path) != row["raw_sha256"]:
                raise ValueError("Input audio changed")
            audios.append(load_audio(path)[0])
        begin = time.perf_counter()
        try:
            values = runner.batch(audios)
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            runner.mode = "cpu"
            runner.model.encoder.to("cpu")
            gc.collect()
            torch.mps.empty_cache()
            values = runner.batch(audios)
            write_json(
                folder / f"{scope}_cpu_fallback.json",
                {
                    "recorded_at": now(),
                    "reason": "GPU allocation cap retained",
                    "scope": "Remaining frozen feature extraction uses full CPU reference",
                },
            )
        timings.append(
            {
                "recording_ids": [r["clip_id"] for r in group],
                "feature_seconds": time.perf_counter() - begin,
                "audio_seconds": sum(len(a) / 16000 for a in audios),
                "mode": (
                    "cpu_reference_long_input"
                    if runner.mode == "mps" and any(len(a) / 16000 > 18 for a in audios)
                    else runner.mode
                ),
            }
        )
        for row, value in zip(group, values):
            target = target_dir / f"{row['raw_sha256']}.npy"
            temporary = target.with_suffix(".tmp.npy")
            np.save(temporary, value, allow_pickle=False)
            temporary.replace(target)
            retain(row, target, value)
        if len(entries) % 50 < size or not pending:
            write_json(
                folder / f"{scope}_progress.json",
                {
                    "updated_at": now(),
                    "language": language,
                    "model": kind,
                    "completed": len(entries),
                    "total": len(rows),
                    "elapsed_seconds": time.perf_counter() - started,
                    "backend": runner.mode,
                },
            )
            print(f"{language} {kind} {scope} {len(entries)}/{len(rows)}", flush=True)
    ordered = [entries[r["clip_id"]] for r in rows]
    result = {
        "created_at": now(),
        "language": language,
        "scope": scope,
        "records_id": fingerprint(rows),
        "definition": identity,
        "features": ordered,
        "feature_index_id": fingerprint(ordered),
        "timings": timings,
        "elapsed_seconds": time.perf_counter() - started,
        "writer_sha256": sha256(Path(__file__)),
    }
    if old and old["feature_index_id"] != result["feature_index_id"]:
        raise ValueError("Regenerated HF features differ")
    write_json(index_path, result)
    return result
