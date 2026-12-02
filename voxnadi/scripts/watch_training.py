"""Read-only terminal dashboard for the existing VoxNadi background job."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import time
from zoneinfo import ZoneInfo

from finish_full_collection_study import PROJECT, STUDY, COLLECTION, STATE, counts, read


def bar(done, total, width=30):
    filled = round(width * min(done / max(total, 1), 1))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def age(timestamp):
    try:
        return f"{max(0,int((datetime.now(timezone.utc)-datetime.fromisoformat(timestamp)).total_seconds()))}s ago"
    except (ValueError, TypeError):
        return "unknown"


def latest_resource():
    paths = list((COLLECTION / "resources").glob("*/samples.jsonl"))
    if not paths:
        return {}
    path = max(paths, key=lambda p: p.stat().st_mtime)
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 8192))
        for line in reversed(stream.read().splitlines()):
            try:
                return json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
    return {}


def frame():
    queue = read(STUDY / "status.json", {})
    pipeline = read(STATE, {})
    progress = counts()
    stage = queue.get("current_stage", "Waiting for queue status")
    if pipeline.get("stage") not in {None, "training", "resuming_training"}:
        stage = pipeline["stage"].replace("_", " ")
    lines = [
        "VoxNadi | Live training progress",
        datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y  %I:%M:%S %p IST"),
        "",
        f"Completed runs  {bar(progress['complete'],72)}  {progress['complete']}/72",
        f"Remaining: {progress['remaining']} runs",
        "  |  ".join(
            f"{name}: {progress['by_language'][lang]}/24"
            for lang, name in (("en", "English"), ("hi", "Hindi"), ("gu", "Gujarati"))
        ),
        "",
        f"Active stage: {stage}",
        f"Pipeline update: {age(pipeline.get('updated_at'))}",
    ]
    match = re.match(
        r"^(Train|Evaluate) (en|hi|gu) (.+)$", queue.get("current_stage", "")
    )
    if match and queue.get("status") == "running":
        action, language, kind = match.groups()
        temporal = kind == "temporal pair" or kind in {
            "cnn-mfcc",
            "cnn-bilstm-attention",
        }
        group = "mfcc-sequence" if temporal else kind
        scope = "development" if action == "Train" else "heldout"
        features = read(
            STUDY / "features" / language / group / f"{scope}_progress.json", {}
        )
        if features:
            done, total = features["completed"], features["total"]
            lines += [
                "",
                f"Features        {bar(done,total)}  {done:,}/{total:,} ({done/total:.1%})",
                f"Feature update: {age(features.get('updated_at'))}",
            ]
        kinds = {"cnn-mfcc", "cnn-bilstm-attention"} if temporal else {kind}
        candidates = [
            p
            for p in (STUDY / "runs" / language).rglob("progress.json")
            if any(k in p.parts for k in kinds)
        ]
        if candidates:
            path = max(candidates, key=lambda p: p.stat().st_mtime)
            epoch = read(path, {})
            if epoch:
                seed = path.parent.name.split("-")[0]
                lines += [
                    f"Latest epoch: seed {seed} | epoch {epoch['epoch']}/50 | best epoch {epoch['best_epoch']}",
                    f"Best validation macro F1: {epoch['validation_macro_f1']:.4f}",
                ]
        elif action == "Train":
            lines += ["Epoch updates appear after feature extraction finishes."]
    sample = latest_resource()
    if sample:
        lines += [
            "",
            f"Memory pressure: {sample.get('pressure_label','unknown')} | Swap: {sample.get('swap_used_bytes',0)/2**30:.2f} GiB | Free disk: {sample.get('disk_free_bytes',0)/2**30:.1f} GiB",
            f"Resource sample: {age(sample.get('recorded_at'))}",
        ]
    logs = list(
        (STUDY / "logs").glob(
            "*_" + queue.get("current_stage", "").replace(" ", "_") + ".log"
        )
    )
    if logs:
        log = max(logs, key=lambda p: p.stat().st_mtime)
        recent = [
            line
            for line in log.read_text(errors="replace").splitlines()
            if line.strip()
            and "warnings.warn" not in line
            and "UserWarning" not in line
        ][-5:]
        lines += ["", "Recent model log:", *recent]
    if pipeline.get("error"):
        lines += ["Attention: " + pipeline["error"]]
    if pipeline.get("stage") == "completed":
        lines += [
            "",
            "Training, evaluation and reviewed thesis are complete.",
            "Reports: artifacts/thesis/full-collection-outputs/",
            "Ctrl+C closes this viewer.",
        ]
    else:
        lines += ["", "Ctrl+C closes this viewer. Background work continues."]
    width = max(60, shutil.get_terminal_size((100, 30)).columns - 1)
    return "\n".join(
        line if len(line) <= width else line[: width - 3] + "..." for line in lines
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args()
    try:
        while True:
            if sys.stdout.isatty() and not args.once:
                sys.stdout.write("\033[2J\033[H")
            print(frame(), flush=True)
            if args.once:
                return
            time.sleep(max(2, args.interval))
    except KeyboardInterrupt:
        print("\nViewer closed. Background jobs were not changed.")


if __name__ == "__main__":
    main()
