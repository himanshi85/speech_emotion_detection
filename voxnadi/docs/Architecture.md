# Project architecture

```mermaid
flowchart LR
  C[CREMA-D audio] --> A[Audit and actor split]
  A --> F[MFCC summaries / frozen WavLM pooling]
  F --> T[Two heads × three seeds]
  T --> V[Validation-only selection freeze]
  V --> E[CREMA-D test and RAVDESS evaluation]
  V --> S[Selected seed-42 head]
  I[Upload / microphone] --> N[Canonical 16 kHz sample clock]
  N --> D[Pretrained VAD and stateful diarization]
  D --> S
  N --> W[Pretrained transcription]
  N --> B[Pitch and energy]
  S --> R[Final aligned result]
  W --> R
  B --> R
  D --> R
  R --> U[Dashboard / JSON / CSV / figures / report]
  P[Independent continuous annotations] --> Q[Pilot metrics and 2 × 2 ablation]
  R --> Q
  E --> H[Thesis evidence]
  Q --> H
```

`datasets` freezes corpus identity and leakage controls. `features` caches unpadded per-recording representations. `training` preserves weights and metric history. `evaluation` opens corpus tests only after validation selection is frozen. `pipeline` combines the real pretrained stages with the trained head. `analytics` uses unions and intersections of intervals to avoid double-counting overlapped windows. `sessions` persists recordings and serialises expensive final analyses. `live` handles resampling, framing, bounded capture and provisional output. `scoring` evaluates genuine continuous annotations. `reporting` exports saved measurements and accumulates thesis evidence.

FastAPI serves both the API and a static browser application without a separate frontend build. The browser reads saved research artifacts instead of inventing demonstration metrics. Session metadata and results use atomic JSON replacement. Soft deletion prevents in-flight analysis from restoring a removed session. Training, dataset and model identities are distinct from implementation checkpoint status.
