# Continuous annotation format

Use the canonical 16 kHz audio downloaded from the saved recording. The sample clock starts at zero. Intervals include start_sample and exclude end_sample. Adjacent segments for one speaker are allowed; overlapping segments for the same reference speaker are rejected. Overlap between different speakers is represented by simultaneous intervals.

```json
{
  "schema_version": 1,
  "session_id": "replace_with_saved_recording_id",
  "sample_rate": 16000,
  "annotator_id": "rater_1",
  "complete": false,
  "segments": [
    {"start_sample": 16000, "end_sample": 64000, "speaker_id": "P001", "emotion": "neutral"},
    {"start_sample": 60000, "end_sample": 96000, "speaker_id": "P002", "emotion": null}
  ],
  "words": [
    {"start_sample": 16000, "end_sample": 24000, "speaker_id": "P001", "text": "Hello"}
  ],
  "notes": "Illustrative boundaries only. Replace with independently annotated real observations."
}
```

The example is a format illustration and is not evaluation evidence. Use the actual recording ID and registered participant IDs. Raters independently assign perceived vocal expression: neutral, happy, sad, angry or null for uncertain evidence. Unknown and insufficient_evidence are application outcomes and are not reference training labels. Words retain the original script in Hindi and Gujarati.

Supply one file each for rater_1 and rater_2. After reviewing disagreements, supply adjudicated as a third file. Keep the original raters' files; imports preserve revisions by content hash. Set complete to true only after reviewing speech, silence, overlap and words across the entire recording. An empty template cannot pass evaluation.

The scorer reports emotion agreement only on frames where both raters provide a non-uncertain single-speaker class. It additionally retains speech and speaker-activity agreement. Final WER/CER uses words in chronological onset order, including simultaneous speech; discuss ordering ambiguity in overlapped portions. No model output substitutes for missing annotations.
