"""Frozen, resource-bounded per-layer means with CPU/MPS equivalence evidence."""
from __future__ import annotations

import gc
from pathlib import Path
import time

import numpy as np
import torch

from abi.audio import load_audio
from abi.common import fingerprint, now, read_json, sha256, write_json
from expanded_ser_models import FeatureExtractor
from generalisation_study import PROJECT, ROOT, event, load_dense, relative, rows_for, study_config, update_status
from local_resource_guard import POLICY


class LayerExtractor:
    def __init__(self, kind):
        self.reference = FeatureExtractor(kind)
        self.model = self.reference.encoder.eval().requires_grad_(False)
        self.processor = self.reference.processor
        self.layers = self.model.config.num_hidden_layers
        self.width = self.model.config.hidden_size
        self.identity = self.reference.identity
        if getattr(self.model, "adapter", None) is not None:
            raise ValueError("Unexpected encoder adapter")
        if torch.backends.mps.is_available():
            torch.mps.set_per_process_memory_fraction(POLICY["mps_recommended_memory_fraction"])

    @torch.inference_mode()
    def extract(self, audio, mode="cpu"):
        audio = np.pad(audio, (0, max(0, 4000 - len(audio))))
        inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
        actual_mode = "cpu" if len(audio) > POLICY["long_audio_seconds"] * 16000 else mode
        self.model.encoder.to(actual_mode)
        if actual_mode == "cpu":
            outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
        else:
            features = self.model.feature_extractor(inputs["input_values"]).transpose(1, 2)
            hidden = self.model.feature_projection(features)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            # Per-utterance input has no artificial batch padding; every frame is valid.
            outputs = self.model.encoder(hidden.to(actual_mode), output_hidden_states=True, return_dict=True)
        states = outputs.hidden_states[-self.layers:]
        result = np.stack([h[0].mean(0).float().cpu().numpy() for h in states])
        if result.shape != (self.layers, self.width) or not np.isfinite(result).all():
            raise ValueError("Invalid layer means")
        del states, outputs
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return result

    def release(self):
        self.model.to("cpu")
        del self.model, self.reference, self.processor
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def training_probe(rows):
    """Choose one deterministic training-only probe without optional metadata."""
    candidates = sorted((r for r in rows if r["split"] == "train"), key=lambda r: r["clip_id"])
    if not candidates:
        raise ValueError("No training recordings for backend verification")
    return candidates[len(candidates) // 2]


def choose_backend(extractor, kind):
    path = ROOT / "resources" / f"{kind}_layer_backend.json"
    old = read_json(path)
    if old:
        if old["implementation_sha256"] != sha256(Path(__file__)) or old["model"] != extractor.identity:
            raise ValueError("Layer execution definition changed")
        return old
    spec = study_config()["layer_cache"]
    clips = []
    for language in study_config()["languages"]:
        clips.append(training_probe(rows_for(language)))
    comparisons, cpu_total, mps_total, errors = [], 0., 0., []
    for row in clips:
        source = PROJECT / row["audio_path"]
        if sha256(source) != row["raw_sha256"]:
            raise ValueError("Source audio changed")
        audio = load_audio(source)[0]
        started = time.perf_counter(); expected = extractor.extract(audio, "cpu")
        cpu_seconds = time.perf_counter() - started
        cpu_total += cpu_seconds
        item = {"clip_id": row["clip_id"], "language": row["language"], "cpu_seconds": cpu_seconds}
        archived_rows, archived_values, _ = load_dense(row["language"], kind)
        archived_position = next(i for i, r in enumerate(archived_rows) if r["clip_id"] == row["clip_id"])
        canonical = archived_values[archived_position, 0]
        item["canonical_last_layer_matches"] = bool(np.allclose(expected[-1], canonical, atol=spec["backend_atol"], rtol=spec["backend_rtol"]))
        if not item["canonical_last_layer_matches"]:
            raise ValueError("Preflight canonical final-layer feature mismatch")
        del archived_rows, archived_values
        if torch.backends.mps.is_available():
            try:
                started = time.perf_counter(); actual = extractor.extract(audio, "mps")
                item.update(mps_seconds=time.perf_counter() - started,
                            maximum_absolute_difference=float(abs(actual - expected).max()),
                            passed=bool(np.allclose(actual, expected, atol=spec["backend_atol"], rtol=spec["backend_rtol"])))
                mps_total += item["mps_seconds"]
            except (RuntimeError, NotImplementedError) as error:
                errors.append(str(error)[:1200]); item["passed"] = False
                extractor.model.encoder.to("cpu")
                torch.mps.empty_cache()
        comparisons.append(item)
        event(f"{kind} layer backend check {row['language']}", check=item)
    mode = "mps" if comparisons and all(r.get("passed") for r in comparisons) and mps_total < cpu_total else "cpu"
    receipt = {"checked_at": now(), "mode": mode, "model": extractor.identity,
               "implementation_sha256": sha256(Path(__file__)), "checks": comparisons,
               "errors": errors, "cpu_seconds": cpu_total, "mps_seconds": mps_total,
               "purpose": "Training audio only; frozen eval-mode layer means"}
    write_json(path, receipt)
    return receipt


def ensure_layers(kind):
    extractor = None
    try:
        extractor = LayerExtractor(kind)
        backend = choose_backend(extractor, kind)
        for language in study_config()["languages"]:
            rows, final_layer, original = load_dense(language, kind)
            folder = ROOT / "layers" / kind / language
            folder.mkdir(parents=True, exist_ok=True)
            target, temporary = folder / "means.npy", folder / "means.building.npy"
            index_path, progress_path = folder / "index.json", folder / "progress.json"
            definition = {"records_id": fingerprint(rows), "model": extractor.identity,
                          "backend_sha256": sha256(ROOT / "resources" / f"{kind}_layer_backend.json"),
                          "implementation_sha256": sha256(Path(__file__)),
                          "canonical_last_layer": original, "dtype": "float32",
                          "shape": [len(rows), extractor.layers, extractor.width]}
            old = read_json(index_path)
            if old:
                if old["definition"] != definition or sha256(target) != old["sha256"]:
                    raise ValueError("Completed layer cache differs")
                event(f"Reusing verified {language} {kind} layer cache")
                continue
            progress = read_json(progress_path, {})
            if progress and progress["definition"] != definition:
                raise ValueError("Partial layer cache identity differs")
            done = progress.get("completed", 0)
            if done and not temporary.exists():
                if target.exists() and done == len(rows):
                    data = np.load(target, mmap_mode="r", allow_pickle=False)
                else:
                    raise ValueError("Missing committed partial layer file")
            else:
                data = np.lib.format.open_memmap(temporary, mode="r+" if temporary.exists() else "w+",
                                                dtype="float32", shape=tuple(definition["shape"]))
            started = time.perf_counter()
            update_status(current_stage=f"Layer means: {language} {kind}", language=language, encoder=kind, current_run=None,
                          feature_progress=relative(progress_path))
            for position in range(done, len(rows)):
                row = rows[position]
                source = PROJECT / row["audio_path"]
                if sha256(source) != row["raw_sha256"]:
                    raise ValueError("Source recording changed")
                values = extractor.extract(load_audio(source)[0], backend["mode"])
                canonical = final_layer[position, 0]
                if not np.allclose(values[-1], canonical, atol=1e-4, rtol=1e-3):
                    raise ValueError(f"Layer extraction differs from canonical final-layer feature: {row['clip_id']}")
                # Hold the established final-layer reference exactly fixed for the ablation.
                values[-1] = canonical
                data[position] = values
                if (position + 1) % 25 == 0 or position + 1 == len(rows):
                    data.flush()
                    elapsed = progress.get("elapsed_seconds", 0.) + time.perf_counter() - started
                    write_json(progress_path, {"updated_at": now(), "completed": position + 1,
                        "total": len(rows), "elapsed_seconds": elapsed, "definition": definition})
                    event(f"{language} {kind} layers {position+1:,}/{len(rows):,}")
            del data
            if temporary.exists():
                temporary.replace(target)
            index = {"created_at": now(), "path": relative(target), "sha256": sha256(target),
                     "records_id": definition["records_id"], "definition": definition}
            write_json(index_path, index)
            event(f"Completed {language} {kind} layer cache", path=relative(target))
    finally:
        if extractor is not None:
            extractor.release()
