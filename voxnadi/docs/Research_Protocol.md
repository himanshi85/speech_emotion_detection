# Audio Behaviour Intelligence Research Protocol

Protocol version 1.0 — 2 November 2026

## Research questions

RQ1 measures whether a head trained on frozen WavLM representations improves four-class emotion classification over an MFCC baseline on unseen actors and another English corpus. RQ2 measures the effect of VAD-aware segmentation and causal speaker-specific score smoothing on classification, evidence coverage and delay. RQ3 measures the behaviour of the English-trained system on English, Hindi and Gujarati conversation pilots.

The trained components are two classification heads. Silero VAD, Nemotron diarization and Whisper transcription are pretrained components evaluated by this project. Their pretraining is not claimed as project training.

## Taxonomy and provenance

The ordered training labels are neutral, happy, sad and angry. Unknown and insufficient evidence are application outcomes, not additional training classes. CREMA-D filename emotion codes are the supervised intended-expression labels. Human perceived vocal expression may disagree; retain that distinction in the thesis and use independent perceived-expression labels for the pilot. Model scores are uncalibrated.

CREMA-D audio is acquired from the official repository at a recorded commit. Its other emotion classes are inventoried and excluded. RAVDESS uses only the official audio speech archive and four matching classes. Calm is excluded, never merged into neutral. Source metadata, published checksums where available, downloaded checksums, exclusions and the exact corpus partition are preserved. Intended use is non-commercial research. No subject identity or raw pilot audio is published automatically.

## Split and leakage controls

Sort the 91 CREMA-D actor IDs, shuffle them with Python Random(42), then assign 64 to training, 13 to validation and 14 to test. Save the algorithm, assignments and manifest fingerprint. All audio crops inherit their parent actor partition. Exact decoded-audio duplicates crossing partitions are quarantined from every affected partition. RAVDESS is external_test only.

Feature preparation defaults to training and validation. The training command rejects test and external_test examples. Fit means, scales and loss weights only on training features. Run each architecture using seeds 42, 43 and 44. Select architecture using mean best validation macro F1 across all three seeds; ties prefer the MFCC baseline. Integrate the winning architecture's seed-42 best-validation epoch. Freeze its checkpoint hash, fixed inference threshold 0.45 and configuration before unlocking held-out feature extraction and scoring. Test scores cannot change model selection. Existing sealed evaluations are not silently overwritten.

## Training specification

All analysis audio is mono float32 at 16 kHz. Originals are preserved. The baseline concatenates temporal mean and population standard deviation of 40 MFCCs: 80 inputs. Use a 400-sample FFT, 160-sample hop, 64 mel filters and no centred framing. Very short frames are padded only for feature computation and recorded as short evidence during inference.

WavLM uses the pinned microsoft/wavlm-base-plus model in evaluation mode with all encoder parameters frozen. Extract each complete benchmark utterance separately and mean-pool the final hidden states without padded frames. Cache representations with audio hash, extraction definition and encoder revision. No encoder fine tuning or audio augmentation is included in the initial controlled comparison.

Each head is input → Linear(128) → ReLU → Dropout(0.3) → Linear(4). Optimisation uses AdamW, learning rate 0.001, weight decay 0.0001, batch size 32 and weighted cross-entropy. Class weight is n_train / (4 * class_count). Maximum 50 epochs; stop after eight consecutive epochs without a strictly higher validation macro F1. Retain the earliest epoch on ties. Save best and last weights, optimiser and random states, dataset identity and configuration. Report training metrics in evaluation mode as well as epoch optimisation loss.

## Evaluation specification

SER reports four-class macro F1, unweighted average recall, accuracy, per-class support and raw/row-normalised confusion matrices on full reference utterances. These benchmark scores use argmax predictions, independently of application abstention. Application experiments additionally report evidence coverage and abstentions. Report mean and sample standard deviation across three training seeds. Bootstrap confidence intervals resample actors or independent conversations, not windows.

VAD is scored on 20 ms reference frames. Diarization is scored with zero collar and overlap included, with speaker-label permutation resolved against the reference. Report missed speaker time, false-alarm time and speaker-confusion time. Timing events use one-to-one matching with a stated tolerance. Transcription uses Unicode NFC, language-appropriate punctuation handling and both WER and CER. Do not claim word-rate validity where transcription quality is unknown.

Windowing and smoothing are separate factors in a 2 by 2 ablation. Evaluate all four conditions on the same annotated timeline and include unmatched or abstained reference intervals. Smooth only past eligible windows for the same speaker, with alpha 0.6. Reset history across gaps or uncertain attribution. Never concatenate independent acted clips to invent temporal context. If continuous emotion labels are absent, the temporal experiment remains awaiting data, with no generated scores.

## Evidence requirements

Each run preserves epoch metrics, curves, best epoch, classification report, validation predictions, timings and reproducible weights. Held-out predictions are created only by the sealed-evaluation command. Each pipeline session preserves canonical sample positions, input checksum, model revisions, quality flags, provisional versus final status and stage timing.

Data collection, training, application verification and final thesis readiness have separate checkpoint states. A checkpoint may contain working software while its human recording or annotation requirements remain awaiting input. No checkpoint passes solely because a screen exists.
