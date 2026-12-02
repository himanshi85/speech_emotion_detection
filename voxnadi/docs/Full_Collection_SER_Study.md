# Final study on the complete three-language collection

Approved 20 November 2026. The thesis presents one study using the complete accepted collection: 10,964 English, 10,736 Hindi and 10,742 Gujarati recordings. Existing training, validation and reserved evaluation assignments stay fixed. All eligible training recordings are used. Reserved recordings are excluded from training.

The final comparison trains MFCC, CNN–MFCC, CNN–BiLSTM with attention, HuBERT Base, wav2vec 2.0 XLS-R 300M, WavLM Base Plus, BEATs Iter3 and emotion2vec+ Base in each language, with seeds 42, 43 and 44. This gives 72 full-collection runs. Pretrained encoders are frozen. MFCC and WavLM runs already trained on these exact development inputs are retained after verification; earlier-data reference conditions are excluded from the final comparison.

| Checkpoint | Completion evidence |
| --- | --- |
| FC0 Protocol and partitions | Configuration, immutable collection reference and development input identities. |
| FC1 Features and runtime | Verified pretrained assets, finite features, shared temporal feature definitions and guarded execution. |
| FC2 Training | Eight families × three languages × three seeds, best/last weights, epoch histories and validation predictions. |
| FC3 Selection | Per-language mean validation macro F1 across seeds and a frozen candidate before final evaluation. |
| FC4 Evaluation | Corpus- and language-specific accuracy, macro F1, UAR, precision, recall, support, confusion matrices and predictions. |
| FC5 Reconciliation | Best-checkpoint replay, source and weight hashes, partition checks and independent prediction-derived metrics. |
| FC6 Thesis | One current methodology and result narrative in the supplied academic format, blank personal/supervisor fields, complete references, diagrams and verified Word/PDF layout. |

The 16 GiB Mac continues one heavy job at a time. Resource preflight and monitoring retain the existing pressure, swap and disk reserves. Temporal features are loaded by batch, with gradient accumulation preserving an effective training batch of 32. Reproducible intermediate caches may be removed after their validation checks; source audio, assignments, feature definitions, model weights and measured results are retained.

The report contains the current dataset distributions and newly trained model results. It includes emotion-wise and corpus-wise comparisons and the measured application workflow. Earlier experimental histories and operational evidence stay in the internal research archive. Missing fresh-speaker cohorts and independent conversation labels remain research limitations; they are not recorded as completed evaluations.

## Completed outcome

Completed 21 November 2026: 72 training runs and 168 source evaluations verified, with 28,272 validation and 114,552 reserved prediction decisions reconciled. The 61-page thesis passed all-page visual review and navigation/table checks. Reviewed [Word](../artifacts/thesis/MTech_Thesis_Report.docx), [PDF](../artifacts/thesis/MTech_Thesis_Report.pdf) and [results package](../artifacts/thesis/full-collection-outputs/VoxNadi_Thesis_Results.zip) are saved. Further training requires a new experiment identity; the independent conversation and application-qualification work remains open.
