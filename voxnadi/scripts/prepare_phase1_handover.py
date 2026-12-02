"""Collect report-ready Phase I figures and numeric demonstration exports."""
from pathlib import Path
from shutil import copy2
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from abi import sessions
from abi.common import read_json, write_csv, write_json
from abi.reporting import session_csv, session_html

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/thesis/handover/phase1-v1"
MATRIX = ROOT / "artifacts/experiments/weighting-matrix-v1"
DEMO_ID = "2286a7002f0e4563aeff4d6e2e940c2b"
BENCHMARKS = (
    ("english", "test", "English · CREMA-D"),
    ("english", "external_test", "English · RAVDESS"),
    ("hindi", "test", "Hindi · acted speech"),
    ("gujarati", "test", "Gujarati · Basis subset"),
)


def save_plot(fig, path):
    for suffix in ("png", "svg"):
        fig.savefig(path.with_suffix("." + suffix), dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture(path):
    fig, ax = plt.subplots(figsize=(10, 3.25))
    ax.set(xlim=(0, 10), ylim=(0, 3.3))
    ax.axis("off")
    rows = [
        (2.78, [(0.15, 2.75, "Upload or microphone\nLanguage selection"),
                (3.62, 2.75, "Canonical 16 kHz mono\nCommon sample clock"),
                (7.10, 2.75, "Speech detection\nPause and gap handling")]),
        (1.70, [(0.15, 2.75, "Pitch and signal level\nPlayback-linked cues"),
                (3.62, 2.75, "Frozen WavLM + trained head\nVocal expression estimates"),
                (7.10, 2.75, "Nemotron diarization\nSpeaker intervals and overlap")]),
        (0.62, [(0.15, 2.75, "Faster Whisper\nTranscript and timestamps"),
                (3.62, 2.75, "Final reconciliation\nOne synchronized timeline"),
                (7.10, 2.75, "Playback and report\nJSON, CSV and figures")]),
    ]
    for y, nodes in rows:
        for x, w, label in nodes:
            ax.add_patch(FancyBboxPatch((x, y-.32), w, .64, boxstyle="round,pad=.035,rounding_size=.06",
                                       fc="#eff5fc", ec="#42628a", lw=1))
            ax.text(x+w/2, y, label, ha="center", va="center", fontsize=10, color="#132338")
    arrows = [((2.94,2.78),(3.57,2.78)), ((6.41,2.78),(7.05,2.78)), ((8.48,2.41),(8.48,2.07)),
              ((7.04,1.70),(6.42,1.70)), ((3.57,1.70),(2.94,1.70)), ((1.53,1.32),(1.53,1.0)),
              ((2.94,.62),(3.57,.62)), ((6.41,.62),(7.05,.62))]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle":"->","color":"#42628a","lw":1.2})
    save_plot(fig, path)


def main():
    figures, metrics, examples = (OUT / key for key in ("figures", "metrics", "example_output"))
    for path in (figures, metrics, examples):
        path.mkdir(parents=True, exist_ok=True)
    published = read_json(MATRIX / "evaluation.json")
    rows, chosen = [], []
    for language, split, title in BENCHMARKS:
        for model in ("mfcc", "wavlm"):
            group = [r for r in published["results"] if (r["language"], r["split"], r["condition"]) ==
                     (language, split, f"{model}_inverse")]
            assert sorted(r["seed"] for r in group) == [42,43,44]
            seed42 = next(r for r in group if r["seed"] == 42)
            row = {"benchmark":title,"language":language,"split":split,"model":model,
                   "test_clips":sum(sum(r) for r in seed42["confusion_matrix"])}
            for key in ("macro_f1","uar","accuracy"):
                row.update({f"{key}_mean":mean(r[key] for r in group),f"{key}_sd":stdev(r[key] for r in group)})
            rows.append(row)
            if model == "wavlm" and split == "test":
                run_dir = MATRIX / seed42["run_dir"]
                chosen.append(seed42)
                for suffix in ("png","svg"):
                    copy2(run_dir / f"learning_curves.{suffix}", figures / f"{language}_learning_curves.{suffix}")
                copy2(run_dir / "history.csv", metrics / f"{language}_wavlm_seed42_history.csv")
    write_csv(metrics / "benchmark_comparison.csv", rows)
    write_json(metrics / "seed42_confusions.json",
               [{"language":r["language"],"labels":["neutral","happy","sad","angry"],
                 "run_id":r["run_id"],"matrix":r["confusion_matrix"]} for r in chosen])
    for name in ("evaluation_matrix.csv","per_class.csv","confusion_matrix.csv"):
        copy2(MATRIX / name, metrics / name)

    fig, ax = plt.subplots(figsize=(8.9, 3.45))
    x = range(len(BENCHMARKS))
    for i, (kind, color, label) in enumerate((("mfcc","#7192ba","MFCC"),("wavlm","#174b8d","Frozen WavLM + head"))):
        group = [r for r in rows if r["model"] == kind]
        ax.bar([k+(i-.5)*.35 for k in x],[r["macro_f1_mean"] for r in group],.35,
               yerr=[r["macro_f1_sd"] for r in group],capsize=3,label=label,color=color)
    ax.set(xticks=list(x),xticklabels=["English\nCREMA-D","English\nRAVDESS","Hindi\nActed speech","Gujarati\nBasis subset"],
           ylabel="Macro F1",ylim=(0,1))
    ax.legend(loc="upper right",frameon=False)
    ax.spines[["right","top"]].set_visible(False)
    save_plot(fig, figures / "benchmark_macro_f1")
    architecture(figures / "system_workflow")
    labels = ["Neutral","Happy","Sad","Angry"]
    for row in chosen:
        matrix = row["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(5.35, 4.1))
        ax.imshow([[cell/sum(line) for cell in line] for line in matrix], cmap="Blues", vmin=0, vmax=1)
        for i, line in enumerate(matrix):
            for j, cell in enumerate(line):
                ax.text(j,i,f"{cell}\n{cell/sum(line):.0%}",ha="center",va="center",fontsize=10,
                        color="white" if cell/sum(line)>.52 else "#112544")
        ax.set(xlabel="Predicted label",ylabel="Reference label",xticks=range(4),yticks=range(4),
               xticklabels=labels,yticklabels=labels,title=f"{row['language'].title()} WavLM · test · seed 42")
        save_plot(fig,figures / f"{row['language']}_confusion")

    s, result = sessions.get(DEMO_ID), sessions.result(DEMO_ID)
    assert s["duration_seconds"] == 30 and result["session_id"] == DEMO_ID
    source = ROOT / "artifacts/sessions" / DEMO_ID
    for name in ("timeline","acoustics"):
        for suffix in ("png","svg"):
            copy2(source / f"{name}.{suffix}", figures / f"public_demo_{name}.{suffix}")
    ref = ROOT / "artifacts/verification/public_conversation_checks/sbc006-blind-v1"
    for suffix in ("png","svg"):
        copy2(ref / f"speaker_timeline.{suffix}",figures / f"external_speaker_check.{suffix}")
    for name in ("spectrum_playback.jpg","vocal_cues.jpg"):
        copy2(ROOT / "artifacts/verification/voxnadi" / name, figures / name)
    demo = {k:result[k] for k in ("sample_rate","duration_samples","language","status","provisional",
                                 "speech","speakers","emotions","emotion_timeline","metrics","warnings",
                                 "stage_status","timing")}
    demo.update(scope="Public SBC006 30-second example. Numeric analysis only; audio and transcript not included.",
                transcript=None)
    keys = {"vad":("package","version"), "diarization":("model_id","revision","quantization"),
            "asr":("model_id","revision"), "ser_selection":("deployment_run_id","checkpoint_sha256","inference")}
    demo["model_manifest"] = {stage:{k:result["model_manifest"][stage][k] for k in fields}
                              for stage,fields in keys.items()}
    write_json(examples / "public_demo.json", demo)
    (examples / "public_demo.csv").write_text(session_csv(s,demo),encoding="utf-8")
    html_input = {**demo, **{k: result[k] for k in ("created_at", "input_sha256", "figures")}}
    (examples / "public_demo_report.html").write_text(
        session_html(s,html_input).replace("No transcript available.", "Transcript omitted from this shared example."),
        encoding="utf-8")
    print(f"Prepared figures, benchmark tables and numeric sample outputs: {OUT}")


if __name__ == "__main__":
    main()
