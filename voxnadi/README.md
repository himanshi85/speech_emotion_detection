# VoxNadi

A local speech-analysis application for English, Hindi and Gujarati. Select a
language, upload or record audio, run analysis, play the recording alongside its
timeline, and export a session report, JSON, CSV and figures.

## Included model profiles

| Profile | Emotion model | Status |
|---|---|---|
| Current model (default) | Frozen WavLM with the original trained English head | Preserved default |
| Language-specific preview, Hindi | Frozen XLS-R with the improved Hindi head and learned layer pooling | Explicit opt-in |
| Language-specific preview, Gujarati | Frozen XLS-R with the improved Gujarati head and learned layer pooling | Explicit opt-in |

The small trained heads and exact checksums are included in `model_bundle/`.
Large upstream encoders are restored from pinned official model revisions.
No dataset download or retraining is needed to analyse your own audio.

## Install and run

The reference setup is **macOS on Apple silicon, Python 3.11 and FFmpeg**.
The current automatic native speaker-diarization installer requires macOS arm64.
Install FFmpeg with your package manager before analysis.

From the repository root:

```sh
cd voxnadi
python3.11 -m venv .venv311
.venv311/bin/python -m pip install -r requirements-lock.txt
.venv311/bin/python -m pip install --no-deps -e .
.venv311/bin/python scripts/bootstrap_application_models.py
.venv311/bin/python scripts/bootstrap_application_models.py --download-assets
.venv311/bin/python scripts/bootstrap_application_models.py --check-only
.venv311/bin/python -m abi init
.venv311/bin/python -m abi serve
```

Open **http://127.0.0.1:8000/#analyse**. The first model setup needs internet access
and several gigabytes of disk space. Subsequent analysis uses the local assets.
The restore command verifies checksums and refuses to overwrite different model files.

1. Select English, Hindi or Gujarati.
2. For the improved Hindi/Gujarati model, select **Language-specific preview**.
3. Upload a recording or start microphone capture and allow microphone access.
4. Stop a microphone recording and start final analysis.
5. Play the audio, inspect expression and speaker timelines, then open or export the report.

Microphone preview emotion waits for final analysis in the new profile. The
preserved default provides provisional capture output. Final speaker activity and
transcription are reconciled after capture. Neutral, Unknown and Insufficient
evidence remain separate. Short single-voice inputs may also show a whole-clip estimate.

## Measured results

The new heads achieved the following **validation means over seeds 42, 43 and 44**:

| Language | Accuracy | Macro F1 | Validation recordings |
|---|---:|---:|---:|
| Hindi | 77.17% | 76.96% | 400 |
| Gujarati | 85.53% | 66.76% | 76 |

These are clip-validation results, not independent live-system accuracy. Hindi
validation contains two source speaker IDs. Gujarati validation has 64 Neutral
recordings and four per minority emotion. The application preview uses the pinned
seed-42 head rather than averaging the three reported scores.

The evaluated 50:50 ensemble did not beat the best individual model on Macro F1
and is not used by the preview. Full comparison CSVs and the single model/language
chart are in [results/](results/). Original six-run curve metadata is restored for
the legacy Experiments view. Source-audio playback for research clips requires the
separately acquired dataset; that audio is not distributed here.

VAD, Nemotron diarization and Faster Whisper transcription are pretrained stages.
SraVaani is a separate research comparison and is not the application's ASR backend.
Transcription errors and uncertainty remain visible; emotion confidence is uncalibrated.

## Verify

```sh
.venv311/bin/python -m pytest
node --check src/abi/web/app.js
.venv311/bin/python scripts/bootstrap_application_models.py --check-only
```

The app binds to localhost. Your uploaded recordings, microphone captures and
session exports stay in this checkout and are ignored by Git. Raw datasets,
access tokens, private conversations, native binaries, dependency environments
and large pretrained weights are excluded from this source release.

See [architecture](docs/Architecture.md), [runbook](docs/Runbook.md) and
[model and data notices](MODEL_NOTICES.md). The existing default selection and
research assignments are preserved; independent conversation qualification remains open.
