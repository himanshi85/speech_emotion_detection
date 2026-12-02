from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .common import LABELS, location

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})


def save(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def dataset_figure(counts: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(4)
    for n, split in enumerate(("train", "validation", "test", "external_test")):
        values = [next(r["clips"] for r in counts if r["split"] == split and r["label"] == label) for label in LABELS]
        ax.bar(x + (n-1.5)*.19, values, .19, label=split)
    ax.set_xticks(x, LABELS); ax.set_ylabel("Audited recordings"); ax.legend()
    ax.set_title("Four-class corpus partition")
    save(fig, location("artifacts", "datasets", "class_distribution"))


def learning_curves(history: list[dict], output: Path) -> None:
    if not history:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, metric in zip(axes, ("loss", "accuracy", "macro_f1")):
        for split in ("train", "validation"):
            ax.plot([r["epoch"] for r in history], [r[split][metric] for r in history], label=split)
        ax.set_xlabel("Epoch"); ax.set_ylabel(metric.replace("_", " ")); ax.legend()
    fig.suptitle("Measured training and validation history")
    save(fig, output / "learning_curves")


def confusion_figure(matrix, output: Path, normalised=False) -> None:
    arr = np.asarray(matrix, dtype=float)
    if normalised:
        arr = np.divide(arr, arr.sum(axis=1, keepdims=True), out=np.zeros_like(arr), where=arr.sum(axis=1, keepdims=True) != 0)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(arr, cmap="Blues", vmin=0, vmax=1 if normalised else None)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{arr[i,j]:.2f}" if normalised else str(int(arr[i,j])), ha="center", va="center", color="white" if arr[i,j] > arr.max()/2 else "black")
    ax.set_xticks(range(4), LABELS, rotation=30); ax.set_yticks(range(4), LABELS)
    ax.set_xlabel("Predicted expression"); ax.set_ylabel("Reference expression")
    fig.colorbar(im, ax=ax)
    save(fig, output)


def audio_example(audio, clip_id, output):
    import librosa
    fig,axes=plt.subplots(2,1,figsize=(10,5.4),sharex=True)
    time=np.arange(len(audio))/16000
    axes[0].plot(time,audio,color='#227a71',linewidth=.5)
    axes[0].set_ylabel('Amplitude (FS)');axes[0].set_title(f'Audited development example: {clip_id}')
    power=np.abs(librosa.stft(audio,n_fft=400,hop_length=160,center=False))**2
    db=librosa.power_to_db(power,ref=np.max)
    image=axes[1].imshow(db,origin='lower',aspect='auto',extent=[0,len(audio)/16000,0,8000],vmin=-80,vmax=0,cmap='magma')
    axes[1].set_ylabel('Frequency (Hz)');axes[1].set_xlabel('Time (s)')
    fig.colorbar(image,ax=axes[1],label='Power relative to peak (dB)')
    fig.tight_layout();save(fig,output)


def session_figures(result, output):
    from matplotlib.patches import Patch
    rate=16000;duration=result['duration_samples']/rate
    palette={'neutral':'#9aaca4','happy':'#cfad62','sad':'#7a9fb1','angry':'#c57d70','unknown':'#b5a3c5','insufficient_evidence':'#d5ddda'}
    fig,axes=plt.subplots(3,1,figsize=(12,6),sharex=True,gridspec_kw={'height_ratios':[1,1.3,1]})
    wave=result['waveform']
    axes[0].fill_between([w['sample']/rate for w in wave],[w['min'] for w in wave],[w['max'] for w in wave],color='#438d75')
    axes[0].set_ylabel('Amplitude (FS)')
    ids=sorted({s['speaker_id'] for s in result['speakers']})
    for i,sid in enumerate(ids):
        spans=[(s['start_sample']/rate,(s['end_sample']-s['start_sample'])/rate) for s in result['speakers'] if s['speaker_id']==sid]
        axes[1].broken_barh(spans,(i-.3,.6),facecolors=['#438d75','#8eaa72','#6f99af','#b99674'][i%4])
    axes[1].set_yticks(range(len(ids)),ids);axes[1].set_ylabel('Speaker activity')
    timeline=result.get('emotion_timeline',result['emotions'])
    for label,colour in palette.items():
        spans=[(s['start_sample']/rate,(s['end_sample']-s['start_sample'])/rate) for s in timeline if s['label']==label]
        axes[2].broken_barh(spans,(0,1),facecolors=colour)
    axes[2].set_yticks([]);axes[2].set_ylabel('Vocal expression');axes[2].set_xlabel('Time (s)');axes[2].set_xlim(0,duration)
    axes[2].legend(handles=[Patch(color=c,label=k.replace('_',' ')) for k,c in palette.items()],ncol=3,loc='upper center',bbox_to_anchor=(.5,-.4),fontsize=8)
    fig.suptitle('Saved final conversation analysis · measured signal and model predictions');fig.tight_layout();save(fig,output/'timeline')
    acoustic=result.get('acoustics')
    if acoustic:
        fig,axes=plt.subplots(2,1,figsize=(12,5),sharex=True)
        trace=acoustic['trace'];time=[r['sample']/rate for r in trace]
        axes[0].plot(time,[r['pitch_hz'] if r['pitch_hz'] is not None else np.nan for r in trace],color='#438d75',linewidth=.8)
        axes[0].set_ylabel('Valid pitch (Hz)')
        axes[1].plot(time,[r['dbfs'] for r in trace],color='#8eaa72',linewidth=.8)
        axes[1].set_ylabel('Energy (dBFS)');axes[1].set_xlabel('Time (s)');axes[1].set_xlim(0,duration)
        fig.suptitle('Recording-relative acoustic measurements');fig.tight_layout();save(fig,output/'acoustics')
