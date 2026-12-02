# Conversation pilot and independent annotation

Collect two approximately ten-minute conversations for each of en, hi and gu. Each conversation has a different pair of voices: pair A is development and pair B is held-out evaluation. Four multilingual participants can be reused across languages, but each person must remain in the same partition globally. Use anonymous participant IDs; keep real names outside the project.

Obtain permission to record and analyse the audio for the thesis. Include quiet and mildly noisy portions in each partition, natural pauses, turns, overlap and varied vocal expression. If role-play elicits emotion, label it as elicited rather than spontaneous. Use different conversation prompts across partitions. Do not manufacture ground truth from model predictions.

Run `abi pilot-init` to prepare session records and an empty participant registry. Record through the application or import WAV/MP3 recordings with the appropriate pilot session ID. Link actual anonymous participant IDs before evaluating. Development audio may help debug timing and interface behaviour. Hindi and Gujarati pilot labels do not train or select the English SER heads.

Two fluent raters independently annotate held-out conversations without seeing predictions or each other's labels. Each annotation includes schema_version, session_id, annotator_id, sample_rate=16000, segments and words. Segments use start_sample, end_sample, speaker_id and an optional emotion from neutral/happy/sad/angry or null when uncertain. Overlap is represented by simultaneously active speaker segments. Words have text and sample boundaries. Use half-open intervals and preserve silence between segments.

An adjudicated reference is a third, explicit annotation with annotator_id=adjudicated. Preserve both original rater files and disagreements. Do not automatically substitute majority model output. Record emotion agreement on the common timeline and review timing differences and speaker-label alignment before scoring. Uncertain reference emotion is excluded from class scoring but its duration remains in the coverage report.

Held-out labels are imported only after model selection has been frozen. No real recordings or labels are pre-filled. A pilot slot without its audio, participant assignments, two rater files and an adjudicated reference remains incomplete.
