"""Prepare pinned public model assets; no input recordings leave this machine."""
import argparse
import json
from abi.model_assets import prepare_asr, prepare_native, prepare_wavlm, prepare_diarization

p = argparse.ArgumentParser()
p.add_argument("--only", choices=["wavlm", "asr", "native", "diarization"])
args = p.parse_args()
actions = {"native": prepare_native, "diarization": prepare_diarization, "wavlm": prepare_wavlm, "asr": prepare_asr}
for name, action in actions.items():
    if args.only is None or args.only == name:
        print(f"Preparing {name}", flush=True)
        print(json.dumps(action(), indent=2), flush=True)
