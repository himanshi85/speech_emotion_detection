"""Verified Mac GPU feature extraction adapter for the isolated enlarged study."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from abi.audio import load_audio
from abi.common import fingerprint, now, read_json, sha256, write_json
import train_language_10k as reference

ROOT = reference.ROOT
PROJECT = reference.PROJECT
BACKEND = ROOT / "features/mps_backend.json"
REFERENCE_EXTRACTOR = reference.FeatureExtractor
REFERENCE_IDENTITY = reference.feature_identity


class MacFeatures(REFERENCE_EXTRACTOR):
    def __init__(self, kind):
        if kind != "wavlm": raise ValueError("This adapter handles frozen WavLM only")
        if not torch.backends.mps.is_available():
            raise RuntimeError("Metal is unavailable in this execution environment")
        super().__init__(kind)
        self.encoder.model.to("mps")

    @torch.inference_mode()
    def __call__(self, audio):
        if len(audio) < 400: audio = np.pad(audio, (0, 400 - len(audio)))
        values = self.encoder.processor(audio, sampling_rate=16000, return_tensors="pt")
        hidden = self.encoder.model(**{k: v.to("mps") for k, v in values.items()}).last_hidden_state
        return hidden[0].mean(dim=0).cpu().numpy().astype(np.float32)


def benchmark():
    old = read_json(BACKEND)
    if old:
        if not old["passed"] or old["adapter_sha256"] != sha256(Path(__file__)):
            raise ValueError("The GPU verification belongs to a different adapter")
        print(old)
        return old
    rows = reference.collection()["records"]
    samples = []
    # Short, medium and long unpadded utterances in every language.
    for language in reference.NAMES:
        eligible = sorted([r for r in rows if r["language"] == language and r.get("origin") == "new" and r["split"] == "train"],
                          key=lambda r: r["duration_seconds"])
        samples.extend(eligible[i] for i in (len(eligible) // 10, len(eligible) // 2, len(eligible) * 9 // 10))
    extractor = REFERENCE_EXTRACTOR("wavlm")
    checks = []
    for row in samples:
        source = PROJECT / row["audio_path"]
        if sha256(source) != row["raw_sha256"]: raise ValueError("Benchmark input changed")
        audio, _ = load_audio(source)
        extractor.encoder.model.to("cpu")
        started = time.perf_counter(); cpu = extractor(audio); cpu_seconds = time.perf_counter() - started
        extractor.encoder.model.to("mps")
        inputs = extractor.encoder.processor(audio, sampling_rate=16000, return_tensors="pt")
        started = time.perf_counter()
        with torch.inference_mode():
            hidden = extractor.encoder.model(**{k: v.to("mps") for k, v in inputs.items()}).last_hidden_state
            gpu = hidden[0].mean(dim=0).cpu().numpy()
        gpu_seconds = time.perf_counter() - started
        difference = float(np.abs(cpu - gpu).max())
        passed = bool(np.allclose(cpu, gpu, atol=1e-4, rtol=1e-3))
        checks.append({"clip_id": row["clip_id"], "language": row["language"], "duration_seconds": len(audio) / 16000,
                       "cpu_seconds": cpu_seconds, "gpu_seconds": gpu_seconds,
                       "maximum_absolute_difference": difference, "passed": passed})
        print(checks[-1], flush=True)
    result = {"verified_at": now(), "adapter_sha256": sha256(Path(__file__)),
              "reference_feature_identity": REFERENCE_IDENTITY("wavlm"),
              "device": "mps", "dtype": "float32", "pooling": "unpad_per_utterance_mean",
              "torch_version": str(torch.__version__), "absolute_tolerance": 1e-4, "relative_tolerance": 1e-3,
              "checks": checks, "passed": all(r["passed"] for r in checks),
              "note": "CPU and GPU numerical agreement was measured on nine samples; the saved feature matrix fixes inputs for all training seeds. Head training uses CPU."}
    write_json(BACKEND, result)
    if not result["passed"]: raise ValueError("GPU agreement check failed; keep the CPU extraction path")
    return result


def configure():
    receipt = read_json(BACKEND)
    if not receipt or not receipt["passed"] or receipt["adapter_sha256"] != sha256(Path(__file__)):
        raise ValueError("Run the GPU reference check first")
    reference.feature_identity = lambda kind: {
        **REFERENCE_IDENTITY(kind), "device": "mps", "backend_verification_sha256": sha256(BACKEND),
        "adapter_sha256": sha256(Path(__file__)), "head_training_device": "cpu"}
    reference.FeatureExtractor = MacFeatures
    reference.SOURCE_FILES = (*reference.SOURCE_FILES, Path(__file__), BACKEND)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("benchmark", "train", "evaluate"))
    parser.add_argument("--language", choices=reference.NAMES)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.command == "benchmark": benchmark(); return
        configure()
        if not args.language: parser.error("--language is required")
        if args.command == "train": reference.run_language(args.language, ("wavlm",))
        else: reference.evaluate(args.language, "wavlm")


if __name__ == "__main__":
    main()
