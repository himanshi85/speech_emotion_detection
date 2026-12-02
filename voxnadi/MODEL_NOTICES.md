# Model and data notices

The included `.pt` files are VoxNadi's trained task heads, with their saved
training normalisation and checkpoint metadata. They are provided for the
non-commercial thesis study. This package does not assign a blanket commercial
licence to source corpora or upstream model assets.

Large pretrained assets are downloaded from their pinned official sources;
their publisher terms continue to apply:

- emotion2vec+: https://huggingface.co/emotion2vec/emotion2vec_plus_base
- WavLM: https://huggingface.co/microsoft/wavlm-base-plus
- XLS-R: https://huggingface.co/facebook/wav2vec2-xls-r-300m
- Faster Whisper: https://huggingface.co/Systran/faster-whisper-small
- Diarization: https://huggingface.co/nvidia/Nemotron-3-Diarization
- Native runtime: https://github.com/NVIDIA/NeMo-Speech.cpp
- Voice activity detection: https://github.com/snakers4/silero-vad

The accepted research collection used CREMA-D, RAVDESS, TESS, EmoV-DB and
JL-Corpus for English; Vishlb Hindi SER, Basis Hindi and Rasa Hindi for Hindi;
and Basis Gujarati and Rasa Gujarati for Gujarati. Training and evaluation
roles differ by source. No source recordings are included in this application
package. Rasa source holdouts share voices with Rasa training and must not be
described as unseen-speaker tests. See the result CSVs and study documentation.
