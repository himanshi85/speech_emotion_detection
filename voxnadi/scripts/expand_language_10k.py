"""Acquire and audit the separately versioned 10,000-record language collections."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256 as bytes_sha256
import io
import json
from pathlib import Path
import shutil
import tarfile
from time import sleep

import numpy as np
import pyarrow.parquet as pq
import requests
import soundfile as sf
from scipy.signal import resample_poly

from abi.audio import canonical_hash, load_audio
from abi.common import fingerprint, now, read_json, sha256, write_csv, write_json
from expanded_ser_data import PROJECT, historic_rows, prior_development_rows


ROOT = PROJECT / "artifacts/experiments/language-10k-v1"
POLICY_PATH = PROJECT / "configs/data_expansion_10k.json"
POLICY = read_json(POLICY_PATH)
REVISION = POLICY["rasa_distribution_revision"]
BASE_URL = f"https://huggingface.co/datasets/{POLICY['rasa_distribution']}/resolve/{REVISION}"


def relative(path):
    return path.relative_to(PROJECT).as_posix()


def download(url, target, checksum=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (checksum is None or sha256(target) == checksum):
        return target
    scratch = target.with_suffix(target.suffix + ".partial")
    if checksum is not None and scratch.exists() and sha256(scratch) == checksum:
        scratch.replace(target)
        return target
    for attempt in range(3):
        try:
            offset = scratch.stat().st_size if checksum is not None and scratch.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(url, headers=headers, timeout=(20, 90), stream=True) as response:
                response.raise_for_status()
                resumed = offset and response.status_code == 206
                if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Server returned an inconsistent download offset")
                with scratch.open("ab" if resumed else "wb") as stream:
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
            if checksum is not None and sha256(scratch) != checksum:
                raise ValueError(f"Source checksum differs for {target.name}")
            scratch.replace(target)
            return target
        except requests.RequestException:
            if attempt == 2:
                raise
            sleep(2 * (attempt + 1))
        except ValueError:
            scratch.unlink(missing_ok=True)
            if attempt == 2:
                raise


def normalise(data, target):
    raw, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if len(raw) < 400 or not np.isfinite(raw).all():
        raise ValueError("Empty, short or non-finite audio")
    audio = raw.mean(axis=1)
    if rate != 16000:
        import math
        factor = math.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // factor, rate // factor).astype(np.float32)
    if len(audio) < 400 or np.max(np.abs(audio)) < 1e-5:
        raise ValueError("Silent audio")
    original_hash = canonical_hash(audio)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".partial.flac")
    sf.write(temp, audio, 16000, subtype="PCM_16", format="FLAC")
    temp.replace(target)
    restored, info = load_audio(target)
    return {
        "audio_path": relative(target), "raw_sha256": sha256(target),
        "decoded_sha256": canonical_hash(restored), "source_decoded_sha256": original_hash,
        "duration_seconds": len(restored) / 16000, "source_sample_rate": int(rate),
        "source_channels": int(raw.shape[1]), "peak_amplitude": float(np.max(np.abs(restored))),
    }


def prior_rows():
    rows = historic_rows() + prior_development_rows()
    jl = read_json(PROJECT / "artifacts/experiments/open-jl-evaluation-v1/manifest.json")
    rows.extend({**row, "language": "en", "source_id": "jl_corpus", "split": "external_test"}
                for row in jl["records"])
    return rows


def rasa_selection(language):
    index_path = ROOT / "source/rasa-rows.parquet"
    if sha256(index_path) != POLICY["rasa_index_sha256"]:
        raise ValueError("Rasa index changed")
    language_name = {"hi": "Hindi", "gu": "Gujarati"}[language]
    rows = pq.read_table(index_path).to_pylist()
    kept = [row for row in rows if row["source_ns"] == "rasa" and row["status"] == "accepted"
            and row["voice_group"] and f":{language_name}:" in row["voice_group"]
            and row["style"] in POLICY["rasa_labels"]
            and not set(row["flags"]) & {"dup_cross_source", "cross_split_audio_included_test"}]
    return kept


def rasa_shard(job):
    language, shard, entries, metadata = job
    key = fingerprint(shard)[:20]
    receipt_path = ROOT / "receipts" / language / f"{key}.json"
    prior = read_json(receipt_path)
    if prior is not None:
        if any(sha256(PROJECT / row["audio_path"]) != row["raw_sha256"] for row in prior["records"]):
            raise ValueError("Previously saved audio differs from its receipt")
        return prior
    source_path = ROOT / "scratch" / language / f"{key}.tar"
    download(BASE_URL + "/" + shard, source_path, metadata["sha256"])
    if source_path.stat().st_size != metadata["bytes"]:
        raise ValueError("Downloaded shard size differs")
    rows = []
    with tarfile.open(source_path, mode="r:") as archive:
        for entry in entries:
            ident = entry["id"]
            details = json.load(archive.extractfile(ident + ".json"))
            data = archive.extractfile(ident + ".wav").read()
            digest = bytes_sha256(data).hexdigest()
            if digest != entry["audio_sha256"] or digest != details["audio_sha256"]:
                raise ValueError("Recording bytes differ from the publisher index")
            if details["source_revision"] != POLICY["rasa_upstream_revision"]:
                raise ValueError("Unreviewed upstream Rasa version")
            tag = entry["style"]
            group = entry["voice_group"]
            speaker = f"rasa_{language}_{'f' if group.endswith(':female') else 'm'}"
            clip = f"rasa_{language}_{ident[:24]}"
            filename = details["upstream_filename"]
            original_id = f"rasa_{language}_{fingerprint(Path(filename).stem)[:24]}"
            target = ROOT / "audio" / language / f"{clip}.flac"
            row = normalise(data, target)
            rows.append({
                **row, "clip_id": clip, "language": language, "speaker_id": speaker,
                "label": POLICY["rasa_labels"][tag], "source_id": f"rasa_{language}",
                "source_recording_id": original_id,
                "split": "train" if entry["split"] == "train" else "source_holdout",
                "upstream_split": entry["split"], "upstream_filename": filename,
                "upstream_shard": entry["source_shard"], "upstream_row": entry["source_row_index"],
                "source_audio_sha256": digest, "style": tag, "origin": "new",
                "prompt_id": fingerprint(" ".join(details["text_raw"].casefold().split())),
                "text_normalized_sha256": entry["text_normalized_sha256"],
                "custody_flags": entry["flags"], "source_shard": shard,
                "source_revision": REVISION, "source_url": BASE_URL + "/" + shard,
                "label_basis": "Publisher intended delivery",
            })
    receipt = {"source": shard, "source_sha256": metadata["sha256"], "records": rows}
    write_json(receipt_path, receipt)
    # The verified source shard is temporary staging. Its exact recovery URL and checksum are retained.
    source_path.unlink()
    return receipt


def acquire_rasa(languages, workers):
    for language in languages:
        selected = rasa_selection(language)
        by_key, by_shard = defaultdict(list), defaultdict(list)
        for row in selected:
            by_key[row["source_key"]].append(row)
            by_shard[row["shard_path"]].append(row)
        marker_paths = {}
        for key in sorted(by_key):
            path = ROOT / "source/rasa" / f"{key}.json"
            marker_paths[key] = download(BASE_URL + f"/manifests/sources/rasa/{key}.json", path)
        metadata = {}
        for key, path in marker_paths.items():
            marker = read_json(path)
            if marker["source_revision"] != POLICY["rasa_upstream_revision"]:
                raise ValueError("Rasa source marker revision differs")
            metadata.update({row["path"]: row for row in marker["shards"]})
        total = sum(metadata[shard]["bytes"] for shard in by_shard)
        print(f"{language}: {len(selected)} candidate clips in {len(by_shard)} shards, {total / 1e9:.2f} GB source transfer", flush=True)
        jobs = [(language, shard, entries, metadata[shard]) for shard, entries in sorted(by_shard.items())]
        done = clips = 0
        pending = jobs
        for attempt in range(3):
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(rasa_shard, job): job for job in pending}
                pending = []
                for future in as_completed(futures):
                    try:
                        receipt = future.result()
                    except requests.RequestException:
                        pending.append(futures[future])
                        continue
                    done += 1
                    clips += len(receipt["records"])
                    if done % 5 == 0 or done == len(jobs):
                        print(f"{language}: {done}/{len(jobs)} verified shards, {clips} recordings saved", flush=True)
            if not pending:
                break
            print(f"{language}: retrying {len(pending)} interrupted source downloads", flush=True)
            sleep(5 * (attempt + 1))
        if pending:
            raise RuntimeError(f"{language}: {len(pending)} source downloads still need network recovery")


def emov_part(job):
    speaker, style = job
    name = f"{speaker}_{style}.tar.gz"
    path = ROOT / "receipts/en" / (name + ".json")
    previous = read_json(path)
    if previous is not None:
        if any(sha256(PROJECT / row["audio_path"]) != row["raw_sha256"] for row in previous["records"]):
            raise ValueError("Previously saved EmoV audio differs")
        return previous
    url = f"https://openslr.elda.org/resources/115/{name}"
    source = download(url, ROOT / "source/emov" / name)
    rows = []
    with tarfile.open(source, "r:gz") as archive:
        members = [member for member in archive.getmembers() if member.isfile() and member.name.lower().endswith(".wav")]
        for member in members:
            data = archive.extractfile(member).read()
            stem = Path(member.name).stem
            clip = f"emov_{speaker}_{fingerprint(member.name)[:24]}"
            row = normalise(data, ROOT / "audio/en" / (clip + ".flac"))
            rows.append({**row, "clip_id": clip, "language": "en", "speaker_id": f"emov_{speaker}",
                         "label": POLICY["emov_labels"][style], "source_id": "emov_db", "split": "train",
                         "origin": "new", "source_recording_id": f"{speaker}/{stem}",
                         "prompt_id": f"cmu_arctic_{stem.rsplit('_', 1)[-1]}",
                         "source_audio_sha256": bytes_sha256(data).hexdigest(),
                         "source_url": url, "source_member": member.name,
                         "label_basis": "Publisher recorded Neutral or Angry category"})
    receipt = {"source": url, "source_sha256": sha256(source), "records": rows}
    write_json(path, receipt)
    return receipt


def acquire_english(workers):
    jobs = [(speaker, style) for speaker in ("bea", "jenie", "sam") for style in ("Neutral", "Angry")]
    jobs.append(("josh", "Neutral"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(emov_part, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            print(f"en: {len(result['records'])} verified recordings from {result['source'].rsplit('/', 1)[-1]}", flush=True)


def audit():
    archive = prior_rows()
    acquired = []
    for path in sorted((ROOT / "receipts").glob("*/*.json")):
        acquired.extend(read_json(path)["records"])
    seen, ids = set(), set()
    records, exclusions = [], []
    for row in archive + sorted(acquired, key=lambda item: item["clip_id"]):
        original_hash = row.get("source_decoded_sha256", row["decoded_sha256"])
        if row["clip_id"] in ids or row["decoded_sha256"] in seen or original_hash in seen:
            exclusions.append({"clip_id": row["clip_id"], "reason": "duplicate_recording"})
            continue
        if row.get("source_recording_id") in ids:
            exclusions.append({"clip_id": row["clip_id"], "reason": "previously_admitted_source_recording"})
            continue
        path = PROJECT / row["audio_path"]
        if sha256(path) != row["raw_sha256"]:
            raise ValueError(f"Recording checksum differs: {path}")
        ids.add(row["clip_id"])
        ids.add(row.get("source_recording_id", row["clip_id"]))
        seen.update((row["decoded_sha256"], original_hash))
        records.append(row)
    languages = {}
    distribution = []
    for language in ("en", "hi", "gu"):
        selected = [row for row in records if row["language"] == language]
        for split, label in sorted({(row["split"], row["label"]) for row in selected}):
            group = [r for r in selected if (r["split"], r["label"]) == (split, label)]
            distribution.append({"language": language, "split": split, "label": label, "clips": len(group),
                                 "speakers": len({r["speaker_id"] for r in group})})
        languages[language] = {"accepted_clips": len(selected),
                               "minimum": POLICY["minimum_unique_records"][language],
                               "remaining": max(0, POLICY["minimum_unique_records"][language] - len(selected)),
                               "class_counts": dict(Counter(row["label"] for row in selected)),
                               "speakers": len({row["speaker_id"] for row in selected}),
                               "new_recordings": sum(row.get("origin") == "new" for row in selected)}
    result = {"checked_at": now(), "policy_sha256": sha256(POLICY_PATH), "languages": languages,
              "record_manifest_id": fingerprint(records), "records": records,
              "exclusions": exclusions,
              "size_target_passed": all(row["remaining"] == 0 for row in languages.values()),
              "training_status": "New collection only. No new training or test scores are claimed."}
    write_json(ROOT / "inventory.json", result)
    write_csv(ROOT / "class_distribution.csv", distribution)
    write_csv(ROOT / "exclusions.csv", exclusions, ["clip_id", "reason"])
    print(json.dumps(languages, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=("en", "hi", "gu", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("Workers must be between one and sixteen")
    if not args.audit_only:
        if shutil.disk_usage(ROOT).free < 5 * 1024**3:
            raise SystemExit("The 10,000-record acquisition needs 5 GiB of available workspace storage")
        if args.language in ("en", "all"):
            acquire_english(args.workers)
        selected = ("hi", "gu") if args.language == "all" else (args.language,)
        if selected != ("en",):
            acquire_rasa(selected, args.workers)
    audit()
