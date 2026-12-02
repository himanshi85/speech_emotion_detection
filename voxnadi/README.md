# VoxNadi

VoxNadi analyses vocal expression and conversation activity in English, Hindi and
Gujarati. Select a language, upload or record audio, and play it alongside its
transcript, speaker timeline and acoustic charts. Export the session as a readable
report, JSON, CSV, SVG or PNG.

## Language models

**Latest language model · automatic** is selected for new sessions. Changing the
language selects the corresponding trained head automatically.

| Language | Frozen speech encoder | Trained expression model |
|---|---|---|
| English | emotion2vec+ Base | English four-class head with utterance pooling |
| Hindi | XLS-R 300M | Improved Hindi head with learned layer pooling |
| Gujarati | XLS-R 300M | Improved Gujarati head with learned layer pooling |

All three recognise **Neutral, Happy, Sad and Angry**. Saved training-only
normalisation, selected seed-42 weights, encoder revisions and checksums are
restored exactly. The application does not retrain when the language changes.
The original English-trained WavLM remains selectable as **Original English model**.
Previously saved sessions retain their recorded profile and results; the former
Hindi/Gujarati preview profile is supported when reopening them.

Small trained heads are included in `model_bundle/`. Large pretrained encoders,
speech detection, transcription and speaker-separation assets are prepared
separately. Training datasets are not required to use the application.

## Installation

The verified local platform is **Apple silicon macOS, Python 3.11 and FFmpeg**.
The automatic native diarization installer requires macOS arm64. Use a machine
with 16 GB RAM and allow approximately 20 GB free disk space for a fresh environment,
model downloads and recordings. This is a setup allowance, not measured peak usage.
Node.js is only needed for the optional JavaScript syntax check.

Install Python 3.11 and FFmpeg if they are missing. With Homebrew:

```sh
brew install python@3.11 ffmpeg
python3.11 --version
ffmpeg -version
```

Clone this branch, then install from its application directory:

```sh
git clone --branch voxnadi/updated-models-20261202 --single-branch https://github.com/himanshi85/speech_emotion_detection.git
cd speech_emotion_detection/voxnadi
python3.11 -m venv .venv311
.venv311/bin/python -m pip install -r requirements-lock.txt -r requirements-language-models.txt
.venv311/bin/python -m pip install --no-deps -e .
```

Prepare the exact selected heads and upstream assets:

```sh
.venv311/bin/python scripts/bootstrap_application_models.py
.venv311/bin/python scripts/bootstrap_application_models.py --download-assets
.venv311/bin/python scripts/bootstrap_application_models.py --check-only
```

The first command restores and checks the bundled small heads. The download command
needs internet access and fetches pinned official upstream assets. It can be rerun
after an interrupted download. A checksum mismatch stops restoration rather than
overwriting a different model file. In the final check, every item under
`upstream_assets`, including `all_upstream_assets_present`, should be `true`.
This checks file readiness; use a real recording to check end-to-end inference.

Start the application:

```sh
.venv311/bin/python -m abi init
.venv311/bin/python -m abi serve
```

Open [Analyse audio](http://127.0.0.1:8000/#analyse). Leave the terminal running.
Stop the server with **Ctrl+C**. Start it again with the same `abi serve` command;
there is no need to download models or initialise again. For a different port:

```sh
.venv311/bin/python -m abi serve --port 8001
```

## Analyse a recording

1. Select **English**, **Hindi** or **Gujarati**. Keep **Latest language model · automatic** selected.
2. Choose **Upload audio**, select a file and preview it, then click **Analyse recording**.
3. Alternatively choose **Record audio**, allow microphone access, speak, and stop
   recording to save the audio and run final analysis.
4. Follow the processing stages. Play the completed audio and click its timeline
   or transcript to seek. Inspect expression, speaker activity, overlap, pitch and energy.
5. Open the report or export JSON, CSV and figures. Reopen saved recordings from the session list.

Inputs are limited to **250 MB and 30 minutes**. FFmpeg decodes supported compressed
formats; analysis uses mono 16 kHz audio and preserves the uploaded original.
During microphone capture, level and speech updates are provisional. With the latest
models, expression appears after final analysis; speaker attribution and transcript
also require final reconciliation. The original WavLM profile retains its provisional
expression path. The latest models do not fall back to that older model if assets are missing.

## How decisions are made

```mermaid
flowchart TD
    A[Select language and upload or record] --> B[Decode to mono 16 kHz]
    B --> C[Speech activity and pauses]
    B --> D[Speaker activity and overlap]
    C --> E[Eligible speech windows]
    D --> E
    E --> F{Selected language}
    F -->|English| G[Frozen emotion2vec+ and trained English head]
    F -->|Hindi| H[Frozen XLS-R and trained Hindi head]
    F -->|Gujarati| I[Frozen XLS-R and trained Gujarati head]
    G --> J[Scores and causal speaker smoothing]
    H --> J
    I --> J
    B --> K[Faster Whisper transcript]
    B --> L[Pitch and energy]
    J --> M[Reconciled timeline and measurements]
    K --> M
    L --> M
    M --> N[Playback, report and exports]
```

The encoder creates speech features; the trained head returns four model scores.
An eligible window needs at least 1.5 seconds of speech. The standard window is
3 seconds with a 1.5-second hop. Missing audio, substantial overlap and ambiguous
speaker changes are excluded from eligible emotion evidence. Saved thresholds
and causal speaker-aware smoothing produce the timeline. A score below 0.45
becomes **Unknown**; too little or unsuitable speech is **Insufficient evidence**.
**Neutral** is a learned emotion class, not a substitute for silence or errors.

Short recordings of at most 18 seconds with one detected speaker can additionally
show a whole-recording estimate. It is separate from the windowed timeline and
can differ from individual intervals. Model scores are uncalibrated and do not
represent the percentage accuracy of a recording. Frequency, pitch and energy
charts describe the signal; they do not independently verify its emotion.

Silero VAD, Nemotron diarization and Faster Whisper small transcription are
pretrained components. SraVaani remains a separate ASR experiment; it is not the
application transcription backend. Automatic language selection configures the
transcription language as well as the expression model.

## Saved results and verification

| Language | Validation accuracy | Validation Macro F1 | Validation recordings |
|---|---:|---:|---:|
| English | 95.87% | 95.85% | 702 |
| Hindi | 77.17% | 76.96% | 400 |
| Gujarati | 85.53% | 66.76% | 76 |

Values are means across seeds 42, 43 and 44 on fixed **clip-validation** cohorts.
Each application route uses its selected seed-42 head, not an ensemble or an
average of these scores. The tested fixed 50:50 ensemble did not improve Macro F1
over the best individual model. Results, distributions and error bars are in
[results/](results/); the application registry records exact provenance.

English retains the related-corpus pretraining exposure qualification. Hindi
validation contains two source speaker IDs. Gujarati validation contains 64 Neutral
clips and four per minority emotion. These validation values do not establish
independent live conversation accuracy. Natural multilingual conversation checks,
independent annotations and checked transcript references remain necessary.

Technical verification includes application routing, saved normalisation, checkpoint
and class-order checks, failure handling and recording-linked output replay. Run:

```sh
.venv311/bin/python -m pytest
node --check src/abi/web/app.js
.venv311/bin/python scripts/bootstrap_application_models.py --check-only
```

For a command-line analysis using the same latest route:

```sh
.venv311/bin/python -m abi analyse /absolute/path/recording.wav --language hi --output artifacts/hindi_analysis.json
```

The default CLI route is also `language-updated-v1`; add `--model-profile stable`
only when explicitly comparing with the original model. Existing experiment
curves are retained for the six original runs in **Experiments**. Those curves
belong to the original MFCC/WavLM experiments, not the latest application heads.
Research-clip playback and training scripts require the separately acquired source
datasets and caches. They are not needed for ordinary upload or microphone use.

## Troubleshooting and storage

| Symptom | Action |
|---|---|
| Model unavailable / file missing | Check the restore and download commands above; read the saved stage error. |
| `No module named funasr` | Install `requirements-language-models.txt` in the same `.venv311` environment used to start the server. |
| Audio cannot be decoded | Confirm FFmpeg is on PATH and the file is playable; try WAV. |
| Microphone denied | Enable microphone access for the browser and localhost, then retry or upload audio. |
| Port 8000 already in use | Stop the previous server or start with `--port 8001`. |
| Old model still shown | Restart the server, refresh the page and create a new session. Saved sessions retain their original model. |
| Slow first analysis | Initial encoder loading is included in processing time; use one analysis at a time on this Mac. |
| Native setup rejects the platform | The automatic diarization runtime currently requires Apple silicon macOS. |

The server binds to localhost. Audio and sessions are saved under `data/sessions/`;
downloaded assets are under `data/models/`, `.tools/` and the registry's encoder
directories in `artifacts/`. Runtime audio, private sessions, access tokens and
large upstream assets are excluded from Git. Do not delete active model assets
after training; inference still needs them. Back up recordings and exports before
moving or cleaning a checkout.

See [architecture](docs/Architecture.md), [runbook](docs/Runbook.md) and
[model and data notices](MODEL_NOTICES.md). Original research outputs and frozen
dataset assignments remain preserved.
