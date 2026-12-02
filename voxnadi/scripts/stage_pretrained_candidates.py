"""Stage pinned comparison assets with disk reservation; never load a model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
CORE = PROJECT / "artifacts/experiments/generalisation-improvement-v3"
ROOT = CORE / "external/pretrained"
FILES = {
    "emotion2vec/emotion2vec_plus_base": ["model.pt","config.yaml","configuration.json","tokens.txt"],
    "emotion2vec/emotion2vec_plus_large": ["model.pt","config.yaml","configuration.json","tokens.txt"],
    "speechbrain/emotion-recognition-wav2vec2-IEMOCAP": ["wav2vec2.ckpt","model.ckpt","hyperparams.yaml","custom_interface.py","label_encoder.txt"],
    "WhissleAI/speech-tagger_gujlish_wav2vec2_meta": ["model.safetensors","config.json","vocab.json"],
    "FunAudioLLM/SenseVoiceSmall": ["model.pt","config.yaml","configuration.json","am.mvn","chn_jpn_yue_eng_ko_spectok.bpe.model"],
}


def now(): return datetime.now(timezone.utc).isoformat()


def read(path, default=None): return json.loads(path.read_text()) if path.exists() else default


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")
    temporary.replace(path)


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()


def verified(path, item):
    if path.stat().st_size != item["bytes"]: raise ValueError("Asset size differs: "+path.name)
    digest=sha(path)
    expected=item.get("lfs_sha256")
    if expected:
        good=digest==expected
    else:
        contents=path.read_bytes()
        good=hashlib.sha1(f"blob {len(contents)}\0".encode()+contents).hexdigest()==item["git_blob_id"]
    if not good: raise ValueError("Publisher asset checksum differs: "+path.name)
    return digest


def future_layer_reserve():
    # Reserve the approved full-collection estimate conservatively, allowing sparse files.
    allocated=sum(p.stat().st_blocks*512 for p in (CORE/"layers").rglob("*.npy"))
    return max(0,int(4.1*2**30)-allocated)


def required_free(remaining_bytes, layer_reserve):
    return remaining_bytes+layer_reserve+6*2**30


def staged_directory(model):
    if model["model"]=="emotion2vec/emotion2vec_plus_base" and model.get("existing_base_weights_match"):
        return PROJECT/"artifacts/experiments/expanded-ser-v1/models/emotion2vec"
    return ROOT/"models"/model["model"].replace("/","--")/model["revision"]


def download(model,item,target):
    import requests
    from huggingface_hub import hf_hub_url
    temporary=target.with_suffix(target.suffix+".partial")
    done=temporary.stat().st_size if temporary.exists() else 0
    if done==item["bytes"]:
        verified(temporary,item); temporary.replace(target); return
    if done>item["bytes"]: raise ValueError("Partial asset is larger than the pinned object")
    headers={"Range":f"bytes={done}-"} if done else {}
    with requests.get(hf_hub_url(model["model"],item["name"],revision=model["revision"]),headers=headers,stream=True,timeout=(15,60)) as response:
        response.raise_for_status()
        resumed=done>0 and response.status_code==206
        if resumed and not response.headers.get("Content-Range","").startswith(f"bytes {done}-"):
            raise ValueError("Download range differs from the committed partial object")
        if not resumed: done=0
        last=0.
        with temporary.open("ab" if resumed else "wb") as stream:
            for chunk in response.iter_content(1024*1024):
                if not chunk: continue
                stream.write(chunk); done+=len(chunk)
                if done>item["bytes"]: raise ValueError("Downloaded asset exceeds pinned size")
                if time.monotonic()-last>5:
                    if shutil.disk_usage(PROJECT).free < required_free(item["bytes"]-done,future_layer_reserve()):
                        raise RuntimeError("Disk reserve reached while staging; partial download preserved")
                    write(ROOT/"stage_status.json",{"status":"downloading","updated_at":now(),"pid":os.getpid(),
                        "model":model["model"],"file":item["name"],"completed_bytes":done,"total_bytes":item["bytes"],"models_loaded":False})
                    last=time.monotonic()
    verified(temporary,item); temporary.replace(target)


def stage():
    pointer=read(ROOT/"latest_review.json")
    review_path=PROJECT/pointer["path"]
    if sha(review_path)!=pointer["sha256"]: raise ValueError("Pinned review changed")
    review=read(review_path)
    with (ROOT/".stage.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        remaining=0
        for model in review["models"]:
            if model["status"]!="metadata_and_review_files_pinned" or model.get("gated"):
                raise ValueError("Candidate access/source review unresolved")
            items={f["name"]:f for f in model["files"]}
            directory=staged_directory(model)
            remaining+=sum(items[n]["bytes"] for n in FILES[model["model"]] if not (directory/n).exists())
        free=shutil.disk_usage(PROJECT).free
        reserve=future_layer_reserve()
        write(ROOT/"disk_preflight.json",{"checked_at":now(),"free_bytes":free,"new_asset_bytes":remaining,
            "remaining_layer_reserve_bytes":reserve,"minimum_final_reserve_bytes":6*2**30,"models_loaded":False})
        if free<required_free(remaining,reserve): raise RuntimeError("Insufficient disk reserve for all pinned candidates plus ongoing layer extraction")
        assets=[]
        for model in review["models"]:
            items={f["name"]:f for f in model["files"]}
            directory=staged_directory(model); directory.mkdir(parents=True,exist_ok=True)
            hashes={}
            for name in FILES[model["model"]]:
                target=directory/name
                if not target.exists():
                    download(model,items[name],target)
                hashes[name]=verified(target,items[name])
            assets.append({"model":model["model"],"revision":model["revision"],"languages":model["languages"],
                "directory":str(directory.relative_to(PROJECT)),"files_sha256":hashes,"inference_run":False})
            write(ROOT/"staged_assets.json",{"updated_at":now(),"source_review":pointer,"models":assets,"complete":len(assets)==5})
            print("Verified assets: "+model["model"],flush=True)
        write(ROOT/"stage_status.json",{"status":"assets_staged_compatibility_pending","updated_at":now(),"pid":os.getpid(),"models":5,"models_loaded":False})


def start():
    with (ROOT/".stage-starter.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=read(ROOT/"stage_launcher.json",{})
        try: os.kill(int(previous["pid"]),0)
        except (KeyError,TypeError,ValueError,ProcessLookupError): pass
        else: print("Asset staging already active"); return
        with (ROOT/"stage.log").open("ab",buffering=0) as log:
            worker=subprocess.Popen([sys.executable,"-u",str(Path(__file__)),"stage"],cwd=PROJECT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(ROOT/"stage_launcher.json",{"started_at":now(),"pid":worker.pid})
        print(f"Pinned asset staging started: PID {worker.pid}. No model is loaded.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("stage","start","status"))
    action=parser.parse_args().action
    if action=="status": print(json.dumps(read(ROOT/"stage_status.json",{}),indent=2))
    elif action=="start": start()
    else:
        try: stage()
        except BaseException as error:
            write(ROOT/"stage_status.json",{"status":"stopped_on_error","updated_at":now(),"error_type":type(error).__name__,
                "message":str(error) if not hasattr(error,"response") else "HTTP download failed; partial file preserved", "models_loaded":False})
            raise


if __name__=="__main__": main()
