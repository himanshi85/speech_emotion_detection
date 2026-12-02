"""Versioned full-collection features, with disk-backed temporal sequences."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import torch

from abi.audio import load_audio
from abi.common import config, fingerprint, now, read_json, sha256, write_json
from expanded_ser_models import FeatureExtractor, HF_MODELS
from expanded_ser_data import EXPERIMENT
from full_ser_common import COLLECTION, PROJECT, ROOT, SEQUENCE, relative, rows_for


def source_identity(kind):
    if kind in SEQUENCE:
        return {"definition": "40 MFCC frames", "config": config()["features"]}
    if kind == "mfcc":
        return {"definition": "40 MFCC mean/std", "config": config()["features"]}
    if kind == "wavlm":
        return read_json(PROJECT / "data/models/wavlm_manifest.json")
    if kind == "beats":
        return read_json(EXPERIMENT / "models/beats/assets.json")
    repo, revision, digest = HF_MODELS[kind]
    return {"repo": repo, "revision": revision, "weights_sha256": digest}


def definition(kind):
    return {
        "source": source_identity(kind),
        "kind": "mfcc-sequence" if kind in SEQUENCE else kind,
        "source_implementation": {
            name: sha256(PROJECT / name)
            for name in ("scripts/expanded_ser_models.py", "src/abi/features.py")
        },
        "pooling": (
            "none"
            if kind in SEQUENCE
            else "publisher_utterance" if kind == "emotion2vec" else "valid_clip_mean"
        ),
        "frame_center": True if kind in SEQUENCE else False if kind == "mfcc" else None,
        "dtype": "float32",
        "encoder_training": False,
        "new_extraction_device": "cpu",
    }


def ensure(language, kind, heldout=False):
    if kind in {"hubert", "xls-r"}:
        from full_ser_hf_runtime import ensure_hf

        return ensure_hf(language, kind, heldout)
    rows = rows_for(language, heldout)
    scope = "heldout" if heldout else "development"
    group = "mfcc-sequence" if kind in SEQUENCE else kind
    identity = definition(kind)
    folder = ROOT / "features" / language / group
    folder.mkdir(parents=True, exist_ok=True)
    index_path = folder / f"{scope}.json"
    old = read_json(index_path)
    if old and (
        old["definition"] != identity or old["records_id"] != fingerprint(rows)
    ):
        raise ValueError("Frozen feature definition or recording order changed")
    if old and all((PROJECT / r["feature_path"]).is_file() for r in old["features"]):
        return old
    source_id = source_identity(kind)
    prior_dirs = [
        EXPERIMENT / "features" / k / fingerprint(source_id)[:16]
        for k in (tuple(SEQUENCE) if kind in SEQUENCE else (kind,))
    ]
    target_dir = folder / "clips" / fingerprint(identity)[:16]
    target_dir.mkdir(parents=True, exist_ok=True)
    extractor, entries, timings = None, [], []
    started = time.perf_counter()
    for index, row in enumerate(rows, 1):
        filename = f"{row['raw_sha256']}.npy"
        target = target_dir / filename
        path = next(
            (
                directory / filename
                for directory in [target_dir, *prior_dirs]
                if (directory / filename).is_file()
            ),
            None,
        )
        newly_computed = path is None
        if newly_computed:
            if extractor is None:
                extractor = FeatureExtractor("cnn-mfcc" if kind in SEQUENCE else kind)
                if extractor.identity != source_id:
                    raise ValueError(
                        "Encoder identity differs from its pinned definition"
                    )
                torch.set_num_threads(4)
            audio_path = PROJECT / row["audio_path"]
            if sha256(audio_path) != row["raw_sha256"]:
                raise ValueError("Source audio changed")
            begin = time.perf_counter()
            audio, _ = load_audio(audio_path)
            values = extractor(audio)
            timings.append(
                {
                    "clip_id": row["clip_id"],
                    "audio_seconds": len(audio) / 16000,
                    "feature_seconds": time.perf_counter() - begin,
                }
            )
            temporary = target.with_suffix(".tmp.npy")
            np.save(temporary, values, allow_pickle=False)
            temporary.replace(target)
            path = target
        else:
            values = np.load(path, allow_pickle=False, mmap_mode="r")
        if kind in SEQUENCE:
            if values.ndim != 2 or values.shape[1] != 40 or len(values) < 1:
                raise ValueError("Invalid MFCC frame sequence")
        elif values.ndim != 1 or not len(values):
            raise ValueError("Invalid pooled representation")
        if not np.isfinite(values).all():
            raise ValueError("Non-finite features")
        entries.append(
            {
                "clip_id": row["clip_id"],
                "feature_path": relative(path),
                "feature_sha256": sha256(path),
                "shape": list(values.shape),
                "new_cache": path.is_relative_to(target_dir),
            }
        )
        if index % 100 == 0 or index == len(rows):
            write_json(
                folder / f"{scope}_progress.json",
                {
                    "updated_at": now(),
                    "language": language,
                    "model": kind,
                    "completed": index,
                    "total": len(rows),
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
            print(f"{language} {kind} {scope} features {index}/{len(rows)}", flush=True)
    result = {
        "created_at": now(),
        "language": language,
        "scope": scope,
        "records_id": fingerprint(rows),
        "definition": identity,
        "features": entries,
        "feature_index_id": fingerprint(entries),
        "timings": timings,
        "elapsed_seconds": time.perf_counter() - started,
        "writer_sha256": sha256(Path(__file__)),
    }
    if old and old["feature_index_id"] != result["feature_index_id"]:
        raise ValueError("Regenerated features differ from their saved checksums")
    write_json(index_path, result)
    return result


def dense_matrix(index):
    values = []
    for entry in index["features"]:
        path = PROJECT / entry["feature_path"]
        if sha256(path) != entry["feature_sha256"]:
            raise ValueError("Feature bytes changed")
        values.append(np.load(path, allow_pickle=False))
    result = np.stack(values)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("Invalid dense feature matrix")
    return result


def evict_sequence(language, heldout=False):
    scope = "heldout" if heldout else "development"
    path = ROOT / "features" / language / "mfcc-sequence" / f"{scope}.json"
    index = read_json(path)
    if not index:
        return
    if not heldout:
        for kind in sorted(SEQUENCE):
            verification = read_json(ROOT / "validation" / language / f"{kind}.json")
            if (
                not verification
                or len(verification["runs"]) != 3
                or not verification.get("replayed")
            ):
                raise ValueError(
                    "Complete and replay both temporal families before cache eviction"
                )
    removed, released = [], 0
    allowed = (ROOT / "features" / language / "mfcc-sequence" / "clips").resolve()
    for entry in index["features"]:
        candidate = (PROJECT / entry["feature_path"]).resolve()
        if candidate.is_relative_to(allowed) and candidate.is_file():
            if sha256(candidate) != entry["feature_sha256"]:
                raise ValueError("Refusing to evict changed feature bytes")
            released += candidate.stat().st_size
            removed.append(entry["feature_path"])
            candidate.unlink()
    receipt_path = path.with_name(f"{scope}_cache_eviction.json")
    if not removed and receipt_path.exists():
        return
    write_json(
        receipt_path,
        {
            "evicted_at": now(),
            "bytes_released": released,
            "removed": removed,
            "source_recordings_retained": True,
            "feature_index_id": index["feature_index_id"],
            "recovery": "Recompute the unchanged feature definition from the retained source audio and recording manifest",
        },
    )
