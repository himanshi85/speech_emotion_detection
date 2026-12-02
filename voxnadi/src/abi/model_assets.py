from __future__ import annotations
import os
import platform
import tarfile
from pathlib import Path
from .common import location, now, read_json, relative, sha256, write_json
from .datasets import download, get_json


def prepare_wavlm() -> dict:
    from .features import WavLMFeatures
    encoder = WavLMFeatures()
    manifest = {**encoder.manifest, "ready": True, "feature_size": encoder.size}
    write_json(location("data", "models", "wavlm_manifest.json"), manifest)
    return manifest


def prepare_asr() -> dict:
    from huggingface_hub import snapshot_download
    path = location("data", "models", "asr_manifest.json")
    existing = read_json(path)
    pin=read_json(location('configs/assets.json'))['asr']
    repo=pin['model_id']
    revision = existing["revision"] if existing else pin['revision']
    local = snapshot_download(repo, revision=revision, cache_dir=str(location("data", "models", "huggingface")),
                              allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.*", "preprocessor_config.json"])
    manifest = {"model_id": repo, "revision": revision, "path": relative(Path(local)), "ready": True, "prepared_at": now()}
    write_json(path, manifest)
    return manifest


def prepare_native() -> dict:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError('Automatic native runtime preparation currently supports macOS arm64')
    pin=read_json(location('configs/assets.json'))['native']
    release = get_json(f"https://api.github.com/repos/NVIDIA/NeMo-Speech.cpp/releases/tags/{pin['version']}")
    write_json(location("data", "sources", "nemo_release.json"), release)
    candidates = [a for a in release["assets"] if a['name']==pin['asset']]
    candidates.sort(key=lambda a: ("metal" not in a["name"], a["name"]))
    if not candidates:
        raise ValueError("No matching native release asset. Published assets: " + ", ".join(a["name"] for a in release["assets"]))
    asset = candidates[0]
    archive = location(".tools", asset["name"])
    download(asset["browser_download_url"], archive)
    digest = asset.get("digest", "").removeprefix("sha256:")
    if not digest or digest!=pin['sha256'] or sha256(archive) != digest:
        raise ValueError("Native release checksum missing or mismatched")
    target = location(".tools", "nemo", release["tag_name"])
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as source:
        source.extractall(target, filter="data")
    binaries = [p for p in target.rglob("nemo-speech") if p.is_file()]
    if len(binaries) != 1:
        raise ValueError("Could not identify the official native executable")
    binaries[0].chmod(binaries[0].stat().st_mode | 0o111)
    result = {"version": release["tag_name"], "binary": relative(binaries[0]), "sha256": digest,
              "asset": asset["browser_download_url"], "runtime_ready": True, "diarization_model_ready": False, "prepared_at": now()}
    write_json(location("data", "models", "native_manifest.json"), result)
    return result


def prepare_diarization() -> dict:
    native = read_json(location("data", "models", "native_manifest.json"))
    if not native:
        native = prepare_native()
    binary = location(native["binary"])
    index = read_json(binary.parents[1] / "share" / "nemo-speech" / "model-index.json")
    model = next(m for m in index["models"] if m["repo"] == "nvidia/Nemotron-3-Diarization")
    artifact = next(a for a in model["artifacts"] if a["role"] == "diarization")
    pin=read_json(location('configs/assets.json'))['diarization']
    if model['revision']!=pin['revision'] or artifact['sha256']!=pin['sha256']:
        raise ValueError('Bundled diarization index disagrees with the frozen asset pins')
    target = location("data", "models", "diarization", artifact["filename"])
    url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{artifact['filename']}"
    download(url, target)
    if target.stat().st_size != artifact["size"] or sha256(target) != artifact["sha256"]:
        raise ValueError("Diarization model checksum mismatch")
    result = {"model_id": model["repo"], "revision": model["revision"], "quantization": "q8_0", "path": relative(target),
              "sha256": artifact["sha256"], "binary": native["binary"], "ready": True, "prepared_at": now(), "license": model["license"]}
    write_json(location("data", "models", "diarization_manifest.json"), result)
    return result
