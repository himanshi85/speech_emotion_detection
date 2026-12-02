"""Offline, pinned SraVaani/Whisper comparison, queued behind emotion training."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import types
import unicodedata

PROJECT = Path(__file__).resolve().parents[1]
CORE = PROJECT / "artifacts/experiments/generalisation-improvement-v3"
ROOT = CORE / "external/sravaani"
REQUIRED = ("README.md", "config.json", "configuration_sravaani.py", "modeling_sravaani.py",
            "processing_sravaani.py", "model_meta.json", "preproc.pt", "tokenizer.model", "model-asr.fp16.ts")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_file(path, expected):
    if path.stat().st_size != expected["bytes"]:
        raise ValueError(f"File size differs: {path.name}")
    digest = sha(path)
    if expected.get("lfs_sha256"):
        matches = digest == expected["lfs_sha256"]
    else:
        contents = path.read_bytes()
        matches = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest() == expected["git_blob_id"]
    if not matches:
        raise ValueError(f"Publisher checksum differs: {path.name}")
    return digest


def stage():
    published = read(ROOT / "repository_manifest.json")
    target = ROOT / "models" / published["revision"]
    target.mkdir(parents=True, exist_ok=True)
    definitions = {f["name"]: f for f in published["files"]}
    needed = sum(definitions[n]["bytes"] for n in REQUIRED if not (target / n).exists())
    if shutil.disk_usage(PROJECT).free - needed < 6 * 2**30:
        raise RuntimeError("Insufficient disk reserve for staging")
    checks = {}
    for name in REQUIRED:
        destination = target / name
        if not destination.exists():
            source = Path.home() / "Downloads" / name
            verify_file(source, definitions[name])
            partial = destination.with_suffix(destination.suffix + ".copying")
            shutil.copyfile(source, partial)
            partial.replace(destination)
        checks[name] = verify_file(destination, definitions[name])
    output = {"checked_at": now(), "model": published["model"], "revision": published["revision"],
              "directory": str(target.relative_to(PROJECT)), "files_sha256": checks,
              "access_route": "authorised Safari downloads; account grant visible; no token/cookie extraction",
              "publisher_identity": "Pinned official ARTPARK-IISc Hugging Face repository",
              "source_review": "Reviewed all three Python modules. Local audio/graph/tokenizer loading and optional HF download only; direct local imports and offline mode avoid remote code resolution.",
              "timestamp_limit": "Publisher word times derive from token emission frames; alignment quality unverified",
              "inference_has_run": False}
    previous = read(ROOT / "assets.json")
    if previous:
        if previous["revision"] != output["revision"] or previous["files_sha256"] != checks:
            raise ValueError("Staged assets changed; preserve this benchmark and use a new identity")
        return previous
    write(ROOT / "assets.json", output)
    return output


def select_probes(rows, language, duration_of):
    selected, speakers, durations = [], set(), {}
    candidates = sorted((r for r in rows if r["language"] == language and r["split"] == "train"),
                        key=lambda r: hashlib.sha256(r["clip_id"].encode()).hexdigest())
    # Seek different IDs and varied deliveries where available; these are ASR probes.
    # Missing delivery categories do not justify inventing voices or reusing a test clip.
    for label in ("neutral", "happy", "sad", "angry", None, None, None, None, None):
        if len(selected) == 5:
            break
        for row in candidates:
            if row["speaker_id"] in speakers or (label is not None and row["label"] != label):
                continue
            if row["clip_id"] not in durations:
                durations[row["clip_id"]] = duration_of(row)
            duration = durations[row["clip_id"]]
            if not 2 <= duration <= 15:
                continue
            selected.append({**row, "duration_seconds": duration})
            speakers.add(row["speaker_id"])
            break
    if len(selected) != 5:
        raise ValueError(f"Insufficient eligible distinct source-speaker probes: {language}")
    return selected


def prepare():
    import soundfile as sf
    assets = read(ROOT / "assets.json")
    if not assets:
        raise ValueError("Stage verified assets first")
    rows = read(CORE / "manifest.json")["development_records"]
    samples = []
    for language in ("hi", "en", "gu"):
        samples.extend(select_probes(rows, language, lambda row: sf.info(PROJECT / row["audio_path"]).duration))
    baseline = read(PROJECT / "data/models/asr_manifest.json")
    baseline_dir = PROJECT / baseline["path"]
    baseline_files = {str(p.relative_to(PROJECT)): sha(p) for p in sorted(baseline_dir.iterdir()) if p.is_file()}
    spec = {"benchmark_id": "sravaani-whisper-development-v1", "samples": samples,
            "assets": assets, "baseline": baseline, "baseline_files_sha256": baseline_files,
            "core_manifest_sha256": sha(CORE / "manifest.json"), "runner_sha256": sha(Path(__file__)),
            "sources_sha256": {name: sha(PROJECT / name) for name in ("src/abi/audio.py", "scripts/local_resource_guard.py", "configs/local_training_resources.json")},
            "runtime": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "sentencepiece", "faster-whisper")},
            "settings": {"batch_size": 1, "device": "cpu", "whisper_compute_type": "int8", "whisper_beam_size": 3,
                         "cpu_threads": 2, "word_timestamps": True, "normalised_audio": "mono 16000 Hz PCM16 WAV"},
            "limitations": ["15 development recordings; not an independent ASR test set",
                "No checked reference transcripts supplied; WER/CER remain unavailable",
                "SraVaani auto language behaviour; Whisper receives the selected language",
                "Short-clip feasibility only; long-audio, speaker attribution and word-alignment accuracy remain open",
                "This comparison cannot measure improvement in acoustic emotion classification"]}
    old = read(ROOT / "benchmark.json")
    if old and old != spec:
        raise ValueError("Benchmark definition changed; preserve it and use a new identity")
    write(ROOT / "benchmark.json", spec)
    template = ROOT / "checked_references.csv"
    if not template.exists():
        with template.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["clip_id", "language", "reference_text", "independently_checked", "checked_by", "checked_at"])
            writer.writeheader()
            writer.writerows({"clip_id": r["clip_id"], "language": r["language"]} for r in samples)
    return spec


def verify_definition():
    spec = read(ROOT / "benchmark.json")
    receipt = read(ROOT / "tests.json", {})
    if not receipt.get("passed") or receipt.get("benchmark_sha256") != sha(ROOT / "benchmark.json"):
        raise ValueError("ASR protocol differs from its prelaunch verification receipt")
    if sha(Path(__file__)) != spec["runner_sha256"] or sha(CORE / "manifest.json") != spec["core_manifest_sha256"]:
        raise ValueError("Benchmark source or collection definition changed")
    directory = PROJECT / spec["assets"]["directory"]
    for name, digest in spec["sources_sha256"].items():
        if sha(PROJECT / name) != digest:
            raise ValueError("ASR preprocessing or resource policy changed: " + name)
    for name, digest in spec["assets"]["files_sha256"].items():
        if sha(directory / name) != digest:
            raise ValueError("Pinned ASR asset changed: " + name)
    for name, digest in spec["baseline_files_sha256"].items():
        if sha(PROJECT / name) != digest:
            raise ValueError("Preserved Whisper asset changed")
    for name, version in spec["runtime"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError("ASR runtime changed: " + name)
    return spec


def timestamp_checks(words, duration):
    return {"count": len(words), "non_negative_ordered_bounds": all(0 <= w["start"] <= w["end"] <= duration + .16 for w in words),
            "monotonic_starts": all(a["start"] <= b["start"] for a, b in zip(words, words[1:])),
            "alignment_accuracy": "unverified; geometry is not reference alignment"}


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (x != y)))
        row = nxt
    return row[-1]


def error_counts(reference, hypothesis):
    if not reference or reference.get("independently_checked", "").strip().lower() != "yes" or not reference.get("checked_by") or not reference.get("checked_at") or not reference.get("reference_text", "").strip():
        return {"status": "pending_checked_reference", "wer": None, "cer": None}
    ref = unicodedata.normalize("NFC", reference["reference_text"]).casefold().strip()
    hyp = unicodedata.normalize("NFC", hypothesis).casefold().strip()
    words, chars = ref.split(), list("".join(ref.split()))
    errors_w = distance(words, hyp.split()); errors_c = distance(chars, list("".join(hyp.split())))
    return {"status": "scored", "word_errors": errors_w, "reference_words": len(words), "wer": errors_w/len(words),
            "character_errors": errors_c, "reference_characters": len(chars), "cer": errors_c/len(chars)}


def verify_paired_outputs(spec, first, second):
    expected = {r["clip_id"] for r in spec["samples"]}
    maps = []
    for data in (first, second):
        mapped = {r["clip_id"]: r for r in data["results"]}
        if not data.get("complete") or len(mapped) != len(data["results"]) or set(mapped) != expected:
            raise ValueError("ASR recording identities do not match the frozen probes")
        maps.append(mapped)
    if any(maps[0][clip]["audio_sha256"] != maps[1][clip]["audio_sha256"] for clip in expected):
        raise ValueError("ASR systems received different normalised audio")


def worker(kind):
    import local_resource_guard as guard
    with (PROJECT / "artifacts/experiments/language-10k-v1/.heavy-job.lock").open("a") as heavy:
        fcntl.flock(heavy, fcntl.LOCK_EX)
        if read(CORE / "status.json", {}).get("status") != "training_validation_complete":
            raise RuntimeError("Emotion queue must finish before ASR inference")
        spec = verify_definition()
        guard.EVIDENCE = ROOT / "resources" / kind
        with guard.ResourceGuard("hi-en-gu", "asr-" + kind):
            import torch
            from abi.audio import load_audio
            import soundfile as sf
            torch.set_num_threads(2)
            os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
            started = time.perf_counter()
            if kind == "sravaani":
                package = types.ModuleType("voxnadi_sravaani_pinned")
                package.__path__ = [str(PROJECT / spec["assets"]["directory"])]
                sys.modules[package.__name__] = package
                module = importlib.import_module(package.__name__ + ".modeling_sravaani")
                model = module.SraVaaniTDTModel.from_pretrained(package.__path__[0], local_files_only=True).to("cpu").eval()
            else:
                from faster_whisper import WhisperModel
                model = WhisperModel(str(PROJECT / spec["baseline"]["path"]), device="cpu", compute_type="int8", cpu_threads=2, num_workers=1, local_files_only=True)
            load_seconds = time.perf_counter() - started
            results = []
            for i, row in enumerate(spec["samples"]):
                source = PROJECT / row["audio_path"]
                if sha(source) != row["raw_sha256"]:
                    raise ValueError("ASR probe audio changed")
                wav = ROOT / "audio" / (row["clip_id"] + ".wav")
                audio = load_audio(source)[0]
                encoded = io.BytesIO(); sf.write(encoded, audio, 16000, subtype="PCM_16", format="WAV")
                expected_audio_sha256 = hashlib.sha256(encoded.getvalue()).hexdigest()
                if wav.exists() and sha(wav) != expected_audio_sha256:
                    raise ValueError("Previously normalised ASR audio changed")
                if not wav.exists():
                    wav.parent.mkdir(exist_ok=True); wav.write_bytes(encoded.getvalue())
                duration = sf.info(wav).duration
                started = time.perf_counter()
                if kind == "sravaani":
                    hyp = model.transcribe(str(wav), batch_size=1, return_hypotheses=True, timestamps=True)[0]
                    text, words = hyp.text, hyp.timestamp.get("word", [])
                else:
                    segments, info = model.transcribe(str(wav), language=row["language"], beam_size=3, word_timestamps=True,
                        vad_filter=False, condition_on_previous_text=False, no_speech_threshold=.6)
                    segments = list(segments)
                    text = " ".join(s.text.strip() for s in segments)
                    words = [{"word": w.word.strip(), "start": w.start, "end": w.end} for s in segments for w in s.words or []]
                elapsed = time.perf_counter() - started
                result = {"clip_id": row["clip_id"], "language": row["language"], "source_speaker_id": row["speaker_id"],
                    "text": text, "words": words, "audio_sha256": sha(wav), "audio_seconds": duration, "inference_seconds": elapsed,
                    "real_time_factor": elapsed/duration, "first_call": i == 0, "word_time_checks": timestamp_checks(words, duration),
                    "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)}
                results.append(result)
                write(ROOT / kind / "results.json", {"model": kind, "updated_at": now(), "model_initialisation_seconds": load_seconds,
                    "benchmark_sha256": sha(ROOT / "benchmark.json"), "runner_sha256": sha(Path(__file__)),
                    "first_call_policy": "SraVaani first decode includes lazy graph loading; subsequent calls are warm", "results": results,
                    "complete": len(results) == 15})
                print(f"{kind} {i+1}/15 {row['language']} {elapsed:.2f}s", flush=True)


def summarise():
    spec = read(ROOT / "benchmark.json")
    first = read(ROOT / "sravaani/results.json", {})
    second = read(ROOT / "whisper/results.json", {})
    verify_paired_outputs(spec, first, second)
    with (ROOT / "checked_references.csv").open() as stream:
        references = {r["clip_id"]: r for r in csv.DictReader(stream)}
    outputs, summary = [], []
    for kind in ("sravaani", "whisper"):
        data = read(ROOT / kind / "results.json", {})
        for row in data.get("results", []):
            outputs.append({"model": kind, **{k: row[k] for k in ("clip_id", "language", "source_speaker_id", "text", "audio_seconds", "inference_seconds", "real_time_factor", "first_call", "peak_process_rss_bytes")},
                            **error_counts(references.get(row["clip_id"]), row["text"])})
        for language in ("hi", "en", "gu"):
            group = [r for r in outputs if r["model"] == kind and r["language"] == language]
            scored = [r for r in group if r["status"] == "scored"]
            summary.append({"model": kind, "language": language, "clips": len(group), "decoded_nonempty": sum(bool(r["text"].strip()) for r in group),
                "source_speaker_ids": len({r["source_speaker_id"] for r in group}), "checked_reference_clips": len(scored),
                "wer": sum(r["word_errors"] for r in scored)/sum(r["reference_words"] for r in scored) if scored else None,
                "cer": sum(r["character_errors"] for r in scored)/sum(r["reference_characters"] for r in scored) if scored else None})
    if outputs:
        keys = list(dict.fromkeys(k for r in outputs for k in r))
        with (ROOT / "comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(outputs)
    write(ROOT / "summary.json", {"updated_at": now(), "summary": summary, "limitations": spec["limitations"],
        "reference_sha256": sha(ROOT / "checked_references.csv"), "normalisation": "NFC, casefold, whitespace word tokens; CER excludes whitespace and counts Unicode codepoints; punctuation retained",
        "application_promoted": False})


def wait_and_run():
    with (ROOT / ".benchmark.lock").open("a") as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while read(CORE / "status.json", {}).get("status") != "training_validation_complete":
            write(ROOT / "status.json", {"status": "waiting_for_emotion_queue", "pid": os.getpid(), "updated_at": now(),
                                        "note": "No ASR model loaded; core training retains the shared heavy-job lock"})
            time.sleep(15)
        for kind in ("sravaani", "whisper"):
            cached = read(ROOT / kind / "results.json", {})
            if cached.get("complete"):
                if cached.get("benchmark_sha256") != sha(ROOT / "benchmark.json") or cached.get("runner_sha256") != sha(Path(__file__)):
                    raise ValueError("Completed ASR output identity changed")
                continue
            write(ROOT / "status.json", {"status": "running", "model": kind, "pid": os.getpid(), "updated_at": now()})
            child = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), "worker", "--model", kind], cwd=PROJECT)
            try:
                if child.wait() != 0:
                    raise RuntimeError(f"{kind} worker failed; inspect benchmark.log and resource evidence")
            except BaseException:
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
                    try: child.wait(timeout=15)
                    except subprocess.TimeoutExpired: child.terminate(); child.wait()
                raise
        summarise()
        write(ROOT / "status.json", {"status": "inference_complete_references_pending", "pid": os.getpid(), "updated_at": now(),
                                    "application_promoted": False, "long_audio_and_alignment_checks": "open"})


def start():
    tests = read(ROOT / "tests.json", {})
    if not tests.get("passed") or tests.get("runner_sha256") != sha(Path(__file__)):
        raise RuntimeError("Record passing benchmark checks first")
    verify_definition()
    with (ROOT / ".starter.lock").open("a") as starter:
        fcntl.flock(starter, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read(ROOT / "launcher.json", {})
        try:
            os.kill(int(previous["pid"]), 0)
        except (KeyError, TypeError, ValueError, ProcessLookupError):
            pass
        else:
            print(f"ASR benchmark already queued: PID {previous['pid']}"); return
        with (ROOT / "benchmark.log").open("ab", buffering=0) as log:
            worker_process = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), "wait-and-run"], cwd=PROJECT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write(ROOT / "launcher.json", {"started_at": now(), "pid": worker_process.pid, "runner_sha256": sha(Path(__file__))})
        print(f"ASR benchmark queued: PID {worker_process.pid}; waits for emotion training completion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "prepare", "start", "wait-and-run", "worker", "summarise", "status"))
    parser.add_argument("--model", choices=("sravaani", "whisper"))
    args = parser.parse_args()
    if args.action == "stage": stage(); print("Publisher checksums verified; inference assets staged")
    elif args.action == "prepare": prepare(); print("15 development probes and separate ASR protocol frozen")
    elif args.action == "start": start()
    elif args.action == "worker":
        if not args.model: parser.error("worker requires --model")
        worker(args.model)
    elif args.action == "wait-and-run":
        try: wait_and_run()
        except BaseException as error:
            write(ROOT / "status.json", {"status": "stopped_on_error", "updated_at": now(), "error": f"{type(error).__name__}: {error}"})
            raise
    elif args.action == "summarise": summarise()
    else: print(json.dumps(read(ROOT / "status.json", {}), indent=2))


if __name__ == "__main__":
    main()
