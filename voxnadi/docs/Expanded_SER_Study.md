# VoxNadi three-language speech emotion study

The user approved a dataset-first sequence through PS5–PS7. Research CheckPoint 1 remains the reference for the first screening. Existing conversation checkpoints resume at PS2 after the training study.

## PS5 data inventory and intake

The revised collection requirement is more than 10,000 accepted recordings per language. The [new acquisition study](Language_10k_Expansion.md) implements that target with separate manifests and source receipts. The earlier 1,000-clip intake audit below describes the original expanded-study design and remains part of its experiment history.

The confirmatory training split needs at least 100 clips and six speakers in each of the four classes. The fresh test needs eight speakers per language with at least three clips per class for each speaker. Use global anonymous speaker IDs across languages and separate prompt sets across the new partitions.

The latest measured inventory is in [dataset_audit.json](../artifacts/experiments/expanded-ser-v1/dataset_audit.json). It lists class and speaker gaps beside the [count tables](../artifacts/experiments/expanded-ser-v1/class_distribution.csv). Track published sources and recovery information in the [Dataset Register](../artifacts/thesis/Dataset_Register.csv).

The [training expansion implementation plan](Training_Expansion_Implementation_Plan.md) records the proposed first intake for each language, baseline preservation, and the matched tests for data and training changes.

Place new audio under the experiment's local intake directory and register it in [clips.csv](../artifacts/experiments/expanded-ser-v1/intake/clips.csv). Provide the publisher, URL, pinned release, use terms and permission evidence for each source in the accompanying `sources.json`. Keep consent forms and names in the local study records, using anonymous IDs in the intake.

For curated published labels, set `label_basis` to `publisher_reviewed` and provide `label_audit` in the source entry. For prompted or weakly labelled data, set it to `independent_raters`. Record two distinct rater IDs and their perceived labels. Use `uncertain` when the final label is unresolved and retain both readings. Where a final class differs from either rating, supply the ID of the separate adjudication record.

The audit checks archived audio hashes, exact decoded duplicates, waveform-similar candidates for new clips, prompt and speaker assignments, and class support. A fresh test file is eligible only under a source or consent record and with a speaker identity outside the archived cohorts.

Prior-use checks include the three archived publisher development studies and the registered conversation development participants. The [fresh-speaker recording pack](Fresh_Speaker_Recording_Pack.md) provides prompts and independent annotation instructions for English, Hindi and Gujarati. The [readiness audit](../artifacts/thesis/Fresh_Speaker_Readiness.md) records remaining intake gaps and published audio options.

## PS6–PS7 methods and commands

Run commands from the workspace root. The optional research dependencies are staged under the experiment, separate from the application environment. Use `PYTHONPATH=artifacts/experiments/expanded-ser-v1/extras` for BEATs and emotion2vec.

```sh
.venv311/bin/python scripts/expanded_ser_data.py
.venv311/bin/python scripts/run_expanded_ser.py replay
.venv311/bin/python scripts/run_expanded_ser.py smoke
.venv311/bin/python scripts/run_expanded_ser.py train --language en
.venv311/bin/python scripts/run_expanded_ser.py train --language hi
.venv311/bin/python scripts/run_expanded_ser.py train --language gu
.venv311/bin/python scripts/run_expanded_ser.py compare
.venv311/bin/python scripts/run_expanded_ser.py evaluate --language en
.venv311/bin/python scripts/run_expanded_ser.py evaluate --language hi
.venv311/bin/python scripts/run_expanded_ser.py evaluate --language gu
```

The eight-model comparison uses seeds 42, 43 and 44. All trainable heads use the saved research settings. Freeze the five pretrained encoders, derive standardisation and class weights on training data, and select epochs by validation macro F1. The comparison stage freezes the original-data, expanded-data, transfer and pooled WavLM configurations before fresh test features are loaded. Every test report includes per-clip predictions and independently reconciled accuracy, macro F1, recall and confusion counts. Coverage measures how many clips receive one of the four classes at the validation-selected threshold.

## Available-data comparison

The approved interim study uses the original speaker partitions for English, Hindi and Gujarati and writes to `artifacts/experiments/available-ser-v1`. It uses the archived test partitions, which have already been seen in earlier project studies. Treat these results as exploratory. Gujarati's original training and test minority-class sample sizes and Hindi's test speaker count limit the claims.

The emotion2vec+ release card traces the model family to an EmoBox-trained seed. EmoBox lists CREMA-D and RAVDESS, and the clip-level pretraining membership for the Base checkpoint has not been verified. Record possible prior corpus exposure alongside the English scores and use newly recorded speakers for confirmation. [emotion2vec+ Base model card](https://huggingface.co/emotion2vec/emotion2vec_plus_base) · [EmoBox corpus inventory](https://github.com/emo-box/EmoBox#datasets)

```sh
PYTHONPATH=artifacts/experiments/expanded-ser-v1/extras .venv311/bin/python scripts/run_expanded_ser.py local
```

Use repeatable `--model` options to stage runs model by model. Per-model completion files and saved optimiser checkpoints allow the comparison to resume. The BEATs source is pinned to Microsoft UniLM. Its Iter3 checkpoint is pinned to a verified mirror because the publisher's OneDrive download returned an access error.

The research handover contains the source code, trained heads, figures and aggregate tables. Rerunning the study requires the authorised corpus copies and frozen split and feature assets listed in the Dataset Register. Access-restricted source audio and per-record inputs stay in the local workspace.

The thesis update follows verified results. The fresh-speaker study and conversation evaluation keep separate claims and completion evidence.

## Publisher audio development comparison

The first intake added 2,255 training clips across English, Hindi and Gujarati. Matched original and expanded data runs compared MFCC and WavLM on the archived validation speakers using three seeds. Mean validation macro F1 fell in all six comparisons. The verified results support retaining the current selection while fresh test speakers are collected. [Results and learning curves](../artifacts/thesis/Training_Data_Expansion_Results.md) · [Measured results archive](../artifacts/thesis/handover/development-data-expansion-20261118/VoxNadi_Development_Data_Expansion.zip)
