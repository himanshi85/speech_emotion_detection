"""Pin the five approved pretrained candidates; download small review files only."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "artifacts/experiments/generalisation-improvement-v3/external/pretrained"
REVIEW_FILES = {"README.md", "LICENSE", "LICENSE.md", "LICENSE.txt", "config.json", "config.yaml",
                "configuration.json", "tokens.txt", "hyperparams.yaml", "label_encoder.txt", "custom_interface.py",
                "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "special_tokens_map.json",
                "model.py", "infer_wav2vec2_gujlish.py"}


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def inspect(candidate):
    import requests
    from huggingface_hub import HfApi, hf_hub_url
    repo = candidate["model"]
    result = {"model": repo, "languages": candidate["languages"], "role": candidate["role"],
              "checked_at": datetime.now(timezone.utc).isoformat(), "inference_run": False,
              "weights_downloaded": False, "source": "https://huggingface.co/"+repo}
    try:
        info = HfApi(token=False).model_info(repo, files_metadata=True)
        folder = ROOT / "sources" / repo.replace("/", "--") / info.sha
        result.update(revision=info.sha, gated=info.gated,
            card_metadata=info.card_data.to_dict() if info.card_data else {},
            files=[{"name": f.rfilename, "bytes": f.size, "git_blob_id": f.blob_id,
                    "lfs_sha256": f.lfs.sha256 if f.lfs else None} for f in info.siblings])
        reviewed = []
        for item in result["files"]:
            name = item["name"]
            if name not in REVIEW_FILES or item["bytes"] is None or item["bytes"] > 256*1024:
                continue
            response = requests.get(hf_hub_url(repo, name, revision=info.sha), timeout=30)
            response.raise_for_status()
            data = response.content
            if len(data) != item["bytes"]:
                raise ValueError("Small-file size differs: "+name)
            digest = hashlib.sha256(data).hexdigest()
            if item["lfs_sha256"]:
                good = digest == item["lfs_sha256"]
            else:
                good = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() == item["git_blob_id"]
            if not good:
                raise ValueError("Publisher small-file checksum differs: "+name)
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != data:
                raise ValueError("Pinned source snapshot changed")
            target.write_bytes(data)
            reviewed.append({"name": name, "path": str(target.relative_to(PROJECT)), "sha256": digest})
        result.update(status="metadata_and_review_files_pinned", review_files=reviewed)
        if repo == "emotion2vec/emotion2vec_plus_base":
            weights = PROJECT / "artifacts/experiments/expanded-ser-v1/models/emotion2vec/model.pt"
            expected = next(f for f in result["files"] if f["name"] == "model.pt")
            result["existing_base_weights_match"] = weights.exists() and sha(weights) == expected["lfs_sha256"]
            result["existing_base_weights_path"] = str(weights.relative_to(PROJECT))
    except Exception as error:
        result.update(status="review_unavailable", error_type=type(error).__name__, error=str(error)[:700])
    return result


def main():
    candidates = json.loads((PROJECT/"configs/generalisation_improvement.json").read_text())["pretrained_candidates"]
    # Public source metadata only; no browser/session credential is accessed.
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(inspect, candidates))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    archive = ROOT / "reviews" / (stamp+".json")
    output = {"checked_at": datetime.now(timezone.utc).isoformat(), "models": results,
              "candidate_language_combinations": sum(len(c["languages"]) for c in candidates),
              "policy": "Published scores are source claims; no local result, compatibility, calibrated confidence or language-generalisation improvement is inferred.",
              "review_script_sha256": sha(Path(__file__)), "weights_downloaded_by_review": False}
    write(archive, output)
    write(ROOT / "latest_review.json", {"path": str(archive.relative_to(PROJECT)), "sha256": sha(archive)})
    for result in results:
        print(result["model"],result["status"],result.get("revision", ""),
              "weights MB",round(sum(f["bytes"] or 0 for f in result.get("files",[]) if f["name"].endswith((".pt",".bin",".safetensors",".ckpt")))/1e6,1))


if __name__=="__main__":
    main()
