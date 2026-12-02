"""Reconcile the language collection and screen newly added waveforms for near duplicates."""

from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits

from abi.audio import canonical_hash, load_audio
from abi.common import fingerprint, now, read_json, sha256, write_csv, write_json
from expanded_ser_data import PROJECT, near_duplicates
from expand_language_10k import ROOT, POLICY, POLICY_PATH


def thesis_summary(report, class_rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    names = {"en": "English", "hi": "Hindi", "gu": "Gujarati"}
    colours = ("#376b9b", "#76a9d1", "#8b9cb5", "#183b61")
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained")
    labels = POLICY["labels"]
    for index, language in enumerate(names):
        rows = [row for row in class_rows if row["language"] == language]
        counts = [next(row["clips"] for row in rows if row["label"] == label) for label in labels]
        axes[0].bar(np.arange(4) + (index - 1) * .25, counts, .25, label=names[language],
                    color=("#183b61", "#5489b5", "#9abbd7")[index])
        start = 0
        for label, colour, count in zip(labels, colours, counts):
            percentage = count / sum(counts) * 100
            axes[1].barh(index, percentage, left=start, color=colour)
            axes[1].text(start + percentage / 2, index, f"{percentage:.1f}%", ha="center", va="center",
                         color="white" if colour in ("#183b61", "#376b9b") else "#13283f", fontsize=10)
            start += percentage
    axes[0].set_xticks(range(4), [label.title() for label in labels])
    axes[0].set_ylabel("Accepted recordings")
    axes[0].legend(frameon=False)
    axes[1].set_yticks(range(3), list(names.values()))
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Share of four-class recordings (%)")
    axes[1].invert_yaxis()
    axes[1].legend([plt.Rectangle((0, 0), 1, 1, color=colour) for colour in colours],
                   [label.title() for label in labels], frameon=False, ncol=2,
                   loc="upper center", bbox_to_anchor=(.5, -.2))
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    stem = PROJECT / "artifacts/thesis/results_figures/Language_Data_Above_10000"
    figure.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(figure)

    lines = [
        "# VoxNadi language collections above ten thousand recordings",
        "",
        "The collection contains the four recorded expression categories neutral, happy, sad and angry. "
        "Counts include training, validation and reserved evaluation recordings after exact and waveform duplicate checks. "
        "Each language exceeds 10,000 accepted recordings.",
        "",
        "| Language | Accepted recordings | Training | Validation | Reserved evaluation | Source speaker IDs |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for language, name in names.items():
        row = report["languages"][language]
        lines.append(f"| {name} | {row['accepted_clips']:,} | {row['training']:,} | {row['validation']:,} | "
                     f"{row['reserved_evaluation']:,} | {row['speakers']:,} |")
    lines += ["", "| Language | Neutral | Happy | Sad | Angry |", "| --- | ---: | ---: | ---: | ---: |"]
    for language, name in names.items():
        counts = report["languages"][language]["classes"]
        lines.append("| " + " | ".join([name, *[f"{counts[label]:,}" for label in labels]]) + " |")
    lines += [
        "",
        "![Verified expression counts and class proportions](results_figures/Language_Data_Above_10000.png)",
        "",
        "EmoV-DB contributes neutral and angry English recordings. Hindi and Gujarati use the publisher's matching "
        "Rasa expression categories, with neutral Wikipedia and IndicTTS readings. The Rasa supplement represents two "
        "voices per language. Source speaker IDs describe the publisher's grouping. Reuse of a performer across "
        "independently published corpora cannot be ruled out solely from those IDs.",
        "",
        "The original training and evaluation roles are retained. The Rasa source holdout shares its two voices with "
        "that source's training material. The source holdout therefore supplies different recorded utterances, "
        "with performer overlap documented in the study. Independently eligible speakers and reference labels remain "
        "required for the confirmatory evaluation.",
        "",
        "New classifiers have yet to be trained on this collection. The source proportions and minority expression "
        "coverage should guide a matched development comparison. Numerical improvements require measured predictions.",
        "",
        "[Verified inventory](../experiments/language-10k-v1/verified_manifest.json) · "
        "[Class distributions](../experiments/language-10k-v1/verified_class_distribution.csv) · "
        "[Source counts](../experiments/language-10k-v1/verified_source_distribution.csv) · "
        "[EmoV-DB](https://www.openslr.org/115/) · "
        "[Rasa](https://huggingface.co/datasets/ai4bharat/Rasa)",
        "",
    ]
    (PROJECT / "artifacts/thesis/Language_Data_Expansion.md").write_text("\n".join(lines), encoding="utf-8")


def verify():
    report = read_json(ROOT / "inventory.json")
    records = report["records"]
    if fingerprint(records) != report["record_manifest_id"]:
        raise ValueError("Collection manifest checksum differs")
    baseline = read_json(ROOT / "source/pre_expansion_model_and_report.json")
    for path, checksum in baseline["files"].items():
        if sha256(PROJECT / path) != checksum:
            raise ValueError(f"Archived model selection or report differs: {path}")
    source_shards = {}
    for marker in (ROOT / "source/rasa").glob("*.json"):
        source_shards.update({row["path"]: row["sha256"] for row in read_json(marker)["shards"]})
    receipts = list((ROOT / "receipts").glob("*/*.json"))
    for path in receipts:
        receipt = read_json(path)
        expected = (sha256(ROOT / "source/emov" / receipt["source"].rsplit("/", 1)[-1])
                    if path.parent.name == "en" else source_shards[receipt["source"]])
        if receipt["source_sha256"] != expected:
            raise ValueError(f"A source receipt differs from its archive: {path}")
    pairs = []
    for language in ("en", "hi", "gu"):
        subset = [row for row in records if row["language"] == language]
        old = [row for row in subset if row.get("origin") != "new"]
        new = [row for row in subset if row.get("origin") == "new"]
        identity = fingerprint([{"clip": r["clip_id"], "audio": r["raw_sha256"]} for r in old + new])
        cache = ROOT / "verification" / f"near-duplicates-{language}-{identity[:16]}.json"
        previous = read_json(cache)
        if previous is None:
            print(f"{language}: screening {len(new)} new clips against {len(old)} archived clips and each other", flush=True)
            with threadpool_limits(limits=2):
                candidates = near_duplicates(old + new, new)
            previous = {"identity": identity, "checked_at": now(), "pairs": candidates}
            write_json(cache, previous)
        if previous["identity"] != identity:
            raise ValueError("Near-duplicate receipt differs")
        pairs.extend(previous["pairs"])
        print(f"{language}: {len(previous['pairs'])} near-duplicate candidate pairs", flush=True)

    excluded = {row["clip_id"] for row in pairs}
    admitted = [row for row in records if row["clip_id"] not in excluded]
    if len({row["decoded_sha256"] for row in admitted}) != len(admitted):
        raise ValueError("Duplicate decoded recordings remain in the final manifest")
    if any(row["label"] not in POLICY["labels"] for row in admitted):
        raise ValueError("A recording is outside the four-class taxonomy")
    languages = {}
    by_class, by_source, by_split = [], [], []
    for language in ("en", "hi", "gu"):
        selected = [row for row in admitted if row["language"] == language]
        new = [row for row in selected if row.get("origin") == "new"]
        for source in sorted({row["source_id"] for row in selected}):
            source_rows = [row for row in selected if row["source_id"] == source]
            by_source.append({"language": language, "source": source, "clips": len(source_rows),
                              "speakers": len({row["speaker_id"] for row in source_rows})})
        for split, label in sorted({(row["split"], row["label"]) for row in selected}):
            group = [row for row in selected if (row["split"], row["label"]) == (split, label)]
            by_split.append({"language": language, "split": split, "label": label, "clips": len(group),
                             "speakers": len({row["speaker_id"] for row in group})})
        for label in POLICY["labels"]:
            selected_class = [row for row in selected if row["label"] == label]
            by_class.append({"language": language, "label": label, "clips": len(selected_class),
                             "percentage": len(selected_class) / len(selected) * 100,
                             "speakers": len({r["speaker_id"] for r in selected_class})})
        for row in new:
            path = PROJECT / row["audio_path"]
            if sha256(path) != row["raw_sha256"]:
                raise ValueError(f"New audio differs: {path}")
            audio, info = load_audio(path)
            if (info["sample_rate"], info["channels"]) != (16000, 1):
                raise ValueError("Analysis audio format differs")
            if canonical_hash(audio) != row["decoded_sha256"] or not np.isfinite(audio).all():
                raise ValueError("Analysis audio checksum differs")
        expected = POLICY["minimum_unique_records"][language]
        languages[language] = {"accepted_clips": len(selected), "minimum": expected,
                               "size_requirement_passed": len(selected) >= expected,
                               "training": sum(r["split"] == "train" for r in selected),
                               "validation": sum(r["split"] == "validation" for r in selected),
                               "reserved_evaluation": sum(r["split"] not in {"train", "validation"} for r in selected),
                               "speakers": len({r["speaker_id"] for r in selected}),
                               "classes": dict(Counter(r["label"] for r in selected))}
    final = {"verified_at": now(), "policy_sha256": sha256(POLICY_PATH),
             "inventory_id": report["record_manifest_id"], "manifest_id": fingerprint(admitted),
             "source_receipts_verified": len(receipts), "baseline_files_verified": len(baseline["files"]),
             "languages": languages, "records": admitted,
             "exact_exclusions": report["exclusions"], "near_duplicate_exclusions": pairs,
             "complete": all(row["size_requirement_passed"] for row in languages.values())}
    write_json(ROOT / "verified_manifest.json", final)
    write_csv(ROOT / "verified_class_distribution.csv", by_class)
    write_csv(ROOT / "verified_source_distribution.csv", by_source)
    write_csv(ROOT / "verified_split_distribution.csv", by_split)
    print({language: row["accepted_clips"] for language, row in languages.items()}, flush=True)
    if not final["complete"]:
        raise ValueError("One or more language collections need additional recordings")
    thesis_summary(final, by_class)
    return final


if __name__ == "__main__":
    verify()
