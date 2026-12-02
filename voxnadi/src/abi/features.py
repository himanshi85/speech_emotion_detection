from __future__ import annotations
import os
import time
from pathlib import Path
import librosa
import numpy as np
import torch
from .audio import RATE, load_audio, write_canonical
from .common import config, fingerprint, location, now, read_json, relative, write_json
from .checkpoints import record


def mfcc_features(audio: np.ndarray) -> np.ndarray:
    spec = config()["features"]
    audio = np.pad(audio, (0, max(0, spec["n_fft"] - len(audio))))
    values = librosa.feature.mfcc(y=audio, sr=RATE, n_mfcc=spec["n_mfcc"], n_fft=spec["n_fft"],
                                  hop_length=spec["hop_length"], n_mels=spec["n_mels"], center=False)
    return np.concatenate([values.mean(axis=1), values.std(axis=1)]).astype(np.float32)


class WavLMFeatures:
    def __init__(self, local_only: bool = False):
        from transformers import AutoFeatureExtractor, AutoModel
        assets = location("data", "models", "wavlm_manifest.json")
        manifest = read_json(assets)
        model_id = config()["features"]["wavlm_model"]
        if manifest is None:
            if local_only:
                raise FileNotFoundError("Prepare the pinned WavLM model with abi models first")
            pin=read_json(location('configs/assets.json'))['wavlm']
            if pin['model_id']!=model_id: raise ValueError('WavLM asset pin and research configuration disagree')
            manifest = {"model_id": model_id, "revision": pin['revision'], "frozen": True, "created_at": now()}
            write_json(assets, manifest)
        self.manifest = manifest
        cache = str(location("data", "models", "huggingface"))
        self.processor = AutoFeatureExtractor.from_pretrained(model_id, revision=manifest["revision"], cache_dir=cache, local_files_only=local_only)
        self.model = AutoModel.from_pretrained(model_id, revision=manifest["revision"], cache_dir=cache, local_files_only=local_only)
        self.model.eval().requires_grad_(False)
        # CPU is the deterministic reference path; representations are cached only once.
        self.model.to("cpu")
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.size = self.model.config.hidden_size

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) < 400:
            audio = np.pad(audio, (0, 400-len(audio)))
        values = self.processor(audio, sampling_rate=RATE, return_tensors="pt")
        with torch.inference_mode():
            hidden = self.model(**values).last_hidden_state
        # One unpadded utterance per forward pass: no padding contributes to the mean.
        return hidden[0].mean(dim=0).cpu().numpy().astype(np.float32)


def manifest() -> dict:
    data = read_json(location("data", "manifests", "corpus.json"))
    if not data:
        raise ValueError("Run dataset acquisition and audit first")
    if fingerprint({k:v for k,v in data.items() if k!='manifest_id'}) != data['manifest_id']:
        raise ValueError('Corpus manifest checksum changed')
    return data


def prepare(kind: str, heldout: bool = False) -> dict:
    if kind not in {"mfcc", "wavlm"}:
        raise ValueError("Unknown feature definition")
    corpus = manifest()
    selection = read_json(location("artifacts", "selection.json"))
    if heldout and (not selection or selection["manifest_id"] != corpus["manifest_id"]):
        raise ValueError("Held-out features require frozen model selection for this corpus")
    partitions = {"test", "external_test"} if heldout else {"train", "validation"}
    rows = [r for r in corpus["records"] if r["split"] in partitions]
    encoder = WavLMFeatures(local_only=True) if kind == "wavlm" else None
    definition = {"kind": kind, "parameters": config()["features"], "encoder": encoder.manifest if encoder else None,
                  "pooling": "unpad_per_utterance_mean" if encoder else "mfcc_mean_population_std"}
    definition_id = fingerprint(definition)
    folder = location("data", "features", kind)
    folder.mkdir(parents=True, exist_ok=True)
    features, metadata = [], []
    started = time.perf_counter()
    for n, row in enumerate(rows, 1):
        key = fingerprint({"decoded_sha256": row["decoded_sha256"], "definition_id": definition_id})
        cache = folder / "clips" / (key + ".npy")
        cache.parent.mkdir(parents=True, exist_ok=True)
        canonical = location("data", "canonical", row["dataset"], row["clip_id"] + ".wav")
        if cache.exists() and canonical.exists():
            values = np.load(cache, allow_pickle=False)
        else:
            audio, _ = load_audio(location(row["path"]))
            write_canonical(canonical, audio)
            t0 = time.perf_counter()
            values = encoder(audio) if encoder else mfcc_features(audio)
            temp = cache.with_suffix(".tmp.npy")
            np.save(temp, values, allow_pickle=False)
            os.replace(temp, cache)
            write_json(cache.with_suffix(".json"), {"definition_id": definition_id, "audio_sha256": row["decoded_sha256"],
                       "feature_seconds": time.perf_counter()-t0, "audio_seconds": row["duration_seconds"]})
        expected_size = encoder.size if encoder else 80
        if values.shape != (expected_size,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid features for {row['clip_id']}")
        features.append(values)
        metadata.append({**row, "canonical_path": relative(canonical), "cache_key": key})
        if n % 100 == 0 or n == len(rows):
            print(f"{kind} {'held-out' if heldout else 'development'} features {n}/{len(rows)}", flush=True)
    suffix = "heldout" if heldout else "development"
    matrix_path = folder / f"{suffix}.npz"
    np.savez_compressed(matrix_path, features=np.stack(features), clip_ids=np.array([r["clip_id"] for r in metadata]))
    result = {"schema_version": 1, "manifest_id": corpus["manifest_id"], "split_id": corpus["split_id"],
              "definition": definition, "definition_id": definition_id, "created_at": now(), "elapsed_seconds": time.perf_counter()-started,
              "matrix_path": relative(matrix_path), "records": metadata}
    write_json(folder / f"{suffix}.json", result)
    if not heldout:
        record("2.1", "completed", "Canonical 16 kHz audio preserved separately from originals.", [relative(folder / f"{suffix}.json")])
        record("2.2" if kind == "mfcc" else "2.3", "completed", f"Validated {len(metadata)} {kind} vectors, training/validation only.", [relative(folder / f"{suffix}.json")])
        if all(location("data", "features", k, "development.json").exists() for k in ("mfcc", "wavlm")):
            record("2.4", "completed", "Both feature caches contain only training/validation records; held-out extraction is gated.", ["data/features/mfcc/development.json", "data/features/wavlm/development.json"])
    return {k: v for k, v in result.items() if k != "records"}


def load_cache(kind: str, heldout: bool = False) -> tuple[np.ndarray, dict]:
    if kind not in {'mfcc','wavlm'}:
        raise ValueError('Unknown feature cache')
    suffix = "heldout" if heldout else "development"
    info = read_json(location("data", "features", kind, suffix + ".json"))
    corpus=manifest()
    if not info or info["manifest_id"] != corpus["manifest_id"]:
        raise ValueError("Feature cache missing or incompatible")
    if heldout:
        selected=read_json(location('artifacts/selection.json'))
        if not selected or selected['manifest_id']!=corpus['manifest_id']:
            raise ValueError('Held-out cache requires frozen model selection')
    if fingerprint(info['definition'])!=info['definition_id']:
        raise ValueError('Feature definition checksum changed')
    source={r['clip_id']:r for r in corpus['records']}
    partitions={'test','external_test'} if heldout else {'train','validation'}
    if len({r['clip_id'] for r in info['records']})!=len(info['records']):
        raise ValueError('Duplicate feature row IDs')
    for row in info['records']:
        original=source.get(row['clip_id'])
        if not original or row['split'] not in partitions or any(row[k]!=original[k] for k in ('split','label','speaker_id','decoded_sha256')):
            raise ValueError('Feature labels or partitions disagree with frozen corpus')
    with np.load(location(info["matrix_path"]), allow_pickle=False) as data:
        if list(data["clip_ids"]) != [r["clip_id"] for r in info["records"]]:
            raise ValueError("Feature row IDs disagree with metadata")
        x = data["features"].copy()
    expected=80 if kind=='mfcc' else 768
    if x.shape!=(len(info['records']),expected) or not np.isfinite(x).all():
        raise ValueError('Feature matrix shape or values are invalid')
    return x, info
