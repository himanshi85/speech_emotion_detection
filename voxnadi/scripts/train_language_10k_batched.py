"""Use numerically verified GPU encoder batches for the enlarged Indic study."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from abi.common import config, fingerprint, now, read_json, sha256, write_json
from abi.audio import load_audio
from benchmark_wavlm_batches import BatchedEncoder
import train_language_10k as reference
from run_expanded_ser import ArchivedFeatures

ROOT, PROJECT = reference.ROOT, reference.PROJECT
ORIGINAL_IDENTITY = reference.feature_identity
BENCHMARK = ROOT / "features/batched_mps_benchmark.json"


def identity(kind):
    if kind != "wavlm": raise ValueError("The batched adapter is WavLM-only")
    return {**ORIGINAL_IDENTITY(kind), "device": "cpu_convolution_mps_encoder",
            "reused_vectors": "Verified historical and previously cached CPU reference vectors",
            "backend_verification_sha256": sha256(BENCHMARK),
            "adapter_sha256": sha256(Path(__file__)), "head_training_device": "cpu"}


def features(language, kind, heldout=False):
    if not torch.backends.mps.is_available(): raise RuntimeError("This command requires local Metal access")
    doc = reference.collection()
    if heldout:
        seal = read_json(ROOT / "validation/selection.json")
        if not seal or seal["collection_manifest_id"] != doc["manifest_id"]:
            raise ValueError("Complete and seal validation selection before evaluation")
        rows = [r for r in doc["records"] if r["language"] == language and r["split"] not in {"train", "validation"}]
    else:
        rows = read_json(ROOT / "development" / f"{language}.json")["records"]
    suffix = "heldout" if heldout else "development"
    folder = ROOT / "features" / language / kind
    folder.mkdir(parents=True, exist_ok=True)
    metadata, matrix_path = folder / f"{suffix}.json", folder / f"{suffix}.npz"
    definition = identity(kind)
    old = read_json(metadata)
    if old:
        if old["identity"] != definition or old["matrix_sha256"] != sha256(matrix_path) or old["records_id"] != fingerprint(rows):
            raise ValueError("Frozen batch feature identity differs")
        with np.load(matrix_path, allow_pickle=False) as archive:
            if list(archive["clip_ids"]) != [r["clip_id"] for r in rows]: raise ValueError("Feature row order differs")
            return rows, archive["features"].copy(), old
    values, pending, timings = {}, [], []
    historical = [r for r in rows if r.get("origin") == "historical"]
    if historical:
        values.update(zip([r["clip_id"] for r in historical], ArchivedFeatures(kind, language).read(historical)))
    original_clips = ROOT / "feature_clips" / kind / fingerprint(ORIGINAL_IDENTITY(kind))[:16]
    prior_clips = reference.EXPERIMENT / "features" / kind / fingerprint(read_json(PROJECT / "data/models/wavlm_manifest.json"))[:16]
    batch_clips = ROOT / "feature_clips" / kind / fingerprint(definition)[:16]
    batch_clips.mkdir(parents=True, exist_ok=True)
    for row in rows:
        if row["clip_id"] in values: continue
        file = next((directory / f"{row['raw_sha256']}.npy" for directory in (batch_clips, original_clips, prior_clips)
                     if (directory / f"{row['raw_sha256']}.npy").exists()), None)
        if file is not None: values[row["clip_id"]] = np.load(file, allow_pickle=False)
        else: pending.append(row)
    started, reused = time.perf_counter(), len(values)
    pending.sort(key=lambda r: (r.get("duration_seconds", 0), r["clip_id"]))
    extractor = BatchedEncoder() if pending else None
    torch.set_num_threads(2)
    while pending:
        # Length buckets reduce padding. Long recordings use smaller batches.
        batch_size = 8 if pending[0].get("duration_seconds", 0) < 18 else 2
        group, pending = pending[:batch_size], pending[batch_size:]
        audios = []
        for row in group:
            source = PROJECT / row["audio_path"]
            if sha256(source) != row["raw_sha256"]: raise ValueError("Source bytes changed")
            audios.append(load_audio(source)[0])
        begin = time.perf_counter(); batch_values = extractor(audios); elapsed = time.perf_counter() - begin
        for row, value in zip(group, batch_values):
            if value.shape != (768,) or not np.isfinite(value).all(): raise ValueError("Invalid batch vector")
            values[row["clip_id"]] = value
            target = batch_clips / f"{row['raw_sha256']}.npy"
            temporary = target.with_suffix(".tmp.npy"); np.save(temporary, value, allow_pickle=False); temporary.replace(target)
        timings.append({"recording_ids": [r["clip_id"] for r in group], "batch_seconds": elapsed,
                        "audio_seconds": sum(len(a) / 16000 for a in audios)})
        write_json(folder / f"{suffix}_progress.json", {"updated_at": now(), "language": language, "kind": kind,
                   "scope": suffix, "completed": len(values), "total": len(rows),
                   "elapsed_seconds": time.perf_counter() - started, "backend": "batched_mps", "cpu_reference_vectors_reused": reused})
        if len(timings) % 10 == 0 or not pending:
            print(f"{language} {kind} {suffix} GPU: {len(values)}/{len(rows)}", flush=True)
    matrix = np.stack([values[r["clip_id"]] for r in rows])
    if matrix.shape != (len(rows),768) or not np.isfinite(matrix).all(): raise ValueError("Invalid feature matrix")
    temporary = matrix_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, features=matrix, clip_ids=np.array([r["clip_id"] for r in rows])); temporary.replace(matrix_path)
    info = {"created_at": now(), "identity": definition, "records_id": fingerprint(rows),
            "matrix_sha256": sha256(matrix_path), "shape": list(matrix.shape), "reused_vectors": reused,
            "new_vectors": len(rows)-reused, "elapsed_seconds": time.perf_counter()-started, "timings": timings}
    write_json(metadata,info)
    return rows,matrix,info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("train","evaluate"))
    parser.add_argument("--language",choices=("hi","gu"),required=True)
    args=parser.parse_args()
    benchmark=read_json(BENCHMARK)
    if not benchmark or not benchmark["numerical_agreement"] or not benchmark["faster_than_cpu"]:
        raise ValueError("A passing numerical and timing comparison is required")
    source=PROJECT/'scripts/benchmark_wavlm_batches.py'
    if sha256(source)!=benchmark['source_sha256']: raise ValueError('Benchmark source changed')
    reference.feature_set=features
    reference.SOURCE_FILES=(*reference.SOURCE_FILES,Path(__file__),source,BENCHMARK)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.command=='train': reference.run_language(args.language,('wavlm',))
        else: reference.evaluate(args.language,'wavlm')


if __name__=='__main__':main()
