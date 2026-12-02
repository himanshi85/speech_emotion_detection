# Project runbook

## Everyday use

Launch `.venv311/bin/python -m abi serve`, then open http://127.0.0.1:8000. Conversation analysis accepts English, Hindi and Gujarati. Upload audio or explicitly start microphone capture in the browser. Microphone permission is requested only when that control is used.

New sessions default to the latest language model automatically: English emotion2vec+
and improved Hindi/Gujarati XLS-R. The original WavLM remains selectable. Latest-profile
microphone expression is calculated after capture; level and speech updates are live.
Saved sessions retain their recorded profile. Restart the server after a source update
and create a new session to use the new default. See [installation and workflow](Application_Readme.md)
for dependency installation, model restoration and troubleshooting.

Audio is downmixed to mono and analysed at 16 kHz. Every interval uses integer half-open sample boundaries, so one second is 16,000 samples. Uploads are limited to 250 MB and recordings to 30 minutes. Saved results replace provisional capture updates after final reconciliation. The analysis worker processes one recording at a time.

Live capture retains the complete saved audio. Binary frames contain a 16-byte little-endian header: sequence u32, source sample offset u64 and PCM16 byte length u32, followed by signed mono PCM16. Source audio is resampled continuously with soxr. Identical recent duplicates are acknowledged without re-appending audio. Conflicting duplicates, overlapping offsets and oversized frames are rejected. Missing source offsets are explicitly recorded as gaps, not counted as silence. The browser stops if its bounded queue cannot keep up. Interrupted recordings retain their saved prefix and carry a warning.

## Pilot collection and scoring

1. Collect two approximately ten-minute conversations per language with different speaker pairs. Keep a person in one partition across all languages. Obtain permission for thesis recording and analysis.
2. Use anonymous IDs, such as P001. Register the saved recording in the matching language/partition slot.
3. Download its annotation template. Two fluent raters independently annotate the entire canonical recording without seeing predictions or each other's labels.
4. Import rater_1 and rater_2, then a separately adjudicated reference. Preserve uncertainty as null. Set complete=true only after the entire recording is reviewed.
5. Run the slot evaluation. The application saves a job record, full measured results and an ablation CSV under `artifacts/pilot/<slot_id>/`.

The evaluator measures 20 ms frame VAD, zero-collar overlap-inclusive DER with Hungarian speaker matching, overlap F1, onset-event F1 at 0.2 s tolerance, Unicode-normalised WER/CER, annotation agreement and all four fixed/VAD × independent/causal-context conditions. It reports coverage, covered-frame metrics, all-labeled metrics counting abstentions as errors, label-switch frequency and window availability delay. Frame-wise results do not receive independent-window confidence intervals. Single sessions are not sufficient for session-bootstrap uncertainty.

Pilot scoring requires a complete recording without missing-audio gaps. A recording with capture gaps can still be analysed in the application, but it cannot close the continuous-conversation research checkpoints. Upload its complete original source or collect a replacement recording.

Model selection remains frozen. Pilot labels do not train the English heads. The three held-out pilot evaluations close the associated ablation and cross-language checkpoints only when real recordings and complete references exist. Recordings shorter than eight minutes remain outside the approximate ten-minute collection completion rule, though exploratory scoring is possible.

## Exports and evidence

Open a completed recording and choose JSON, CSV or Open report. The printable report uses the same saved values as the application and can be saved to PDF through the browser. Figures are exported as SVG and 300 dpi PNG. The Experiments view exports learning curves and tables directly from the original run directories.

`abi thesis` refreshes the measured-results narrative and evidence index. Run it after adding pilot results. The output identifies incomplete evidence and must be developed into the final thesis with the original dataset/model citations and interpretation of observed limitations.

## Recovery

Saved sessions and training files survive a restart. A process interrupted during recording or analysis becomes interrupted on startup; its saved audio can be analysed again. Training `last.pt` is the recovery point. New checkpoints include their committed metric history as well as optimiser and all random generators used by the optimiser/data order. Resume refuses inconsistent historical checkpoints instead of fabricating missing epochs.

Removing a session soft-deletes its record and hides its audio, reports and figures. The files are retained locally. To recover one, change deleted to false in its session.json while the application is stopped, then restart. No automatic permanent deletion or upload to another service occurs.

The service binds only to 127.0.0.1 and accepts local origins. It is intended as a local research application; public hosting and remote-user authentication are outside this version.
