"""Fetch verified research encoders into the isolated experiment directory."""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import disk_usage
from urllib.request import urlopen

from huggingface_hub import snapshot_download

from abi.common import sha256, write_json
from expanded_ser_data import EXPERIMENT
from expanded_ser_models import BEATS_REVISION, HF_MODELS


BEATS_MIRROR = "lpepino/beats_ckpts"
BEATS_MIRROR_REVISION = "a2ddb6b0411c39942ae144a6414872e14e5a4329"
BEATS_WEIGHTS_SHA256 = "8d1b234032a9ccff353612dc6c20982346dc2968b205b79d97303eb5e77bfb34"


def publisher_file(url: str, output: Path) -> None:
    with urlopen(url, timeout=30) as response:
        data = response.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError(f"Unexpected source file size for {output.name}")
    compile(data, str(output), "exec")
    output.write_bytes(data)


def stage(kind: str) -> Path:
    target = EXPERIMENT / "models" / kind
    target.mkdir(parents=True, exist_ok=True)
    if disk_usage(target).free < 3 * 1024**3:
        raise RuntimeError("Fewer than 3 GiB free for model staging and scratch files")
    if kind == "beats":
        filename = "BEATs_iter3.pt"
        snapshot_download(BEATS_MIRROR, revision=BEATS_MIRROR_REVISION, local_dir=target, allow_patterns=[filename])
        if sha256(target / filename) != BEATS_WEIGHTS_SHA256:
            raise ValueError("BEATs weights checksum differs")
        source = f"https://raw.githubusercontent.com/microsoft/unilm/{BEATS_REVISION}/beats"
        names = ["BEATs.py", "backbone.py", "modules.py"]
        for name in names:
            publisher_file(f"{source}/{name}", target / name)
        write_json(target / "assets.json", {
            "revision": BEATS_REVISION, "source": source,
            "weights_mirror": BEATS_MIRROR, "weights_revision": BEATS_MIRROR_REVISION,
            "sha256": {name: sha256(target / name) for name in [*names, filename]},
        })
    else:
        repo, revision, expected = HF_MODELS[kind]
        metadata = ["config.json", "preprocessor_config.json"]
        filename = "pytorch_model.bin"
        if kind == "emotion2vec":
            metadata, filename = ["config.yaml", "configuration.json", "tokens.txt"], "model.pt"
        snapshot_download(repo, revision=revision, local_dir=target, allow_patterns=[*metadata, filename])
        if sha256(target / filename) != expected:
            raise ValueError(f"{kind} weights checksum differs")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", choices=[*HF_MODELS, "beats"], nargs="+")
    for model in parser.parse_args().models:
        print(stage(model), flush=True)
