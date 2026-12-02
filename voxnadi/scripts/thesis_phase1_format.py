"""Map verified VoxNadi content to the supplied end-semester Phase I format."""

from copy import deepcopy
import json
import re

from docx import Document
from lxml import etree


def adapt(manuscript, build):
    old = deepcopy(manuscript.pages)

    def find(prefix):
        return deepcopy(next(p for p in old if p["title"].startswith(prefix)))

    def text(value):
        return {"type": "text", "text": value}

    def heading(value):
        return {"type": "heading", "text": value}

    def figure(caption, filename, width=6.1):
        return {"type": "figure", "caption": caption, "file": filename, "width": width}

    def table(caption, rows, widths):
        return {
            "type": "table",
            "caption": caption,
            "rows": rows,
            "widths": widths,
            "numeric": True,
        }

    def page(title, blocks, chapter_id, *, chapter=False, front=False, index=True):
        return {
            "title": title,
            "chapter": chapter,
            "front": front,
            "index": index,
            "chapter_id": chapter_id,
            "blocks": blocks,
        }

    def keep(prefix, title, chapter_id, chapter=False):
        p = find(prefix)
        p.update(
            title=title, chapter_id=chapter_id, chapter=chapter, front=False, index=True
        )
        return p

    def blocks(prefix, kind):
        return [b for b in find(prefix)["blocks"] if b["type"] == kind]

    title = "VoxNadi Multilingual Speech Emotion Recognition and Conversation Analysis"
    reference = Document(build / "reference/MTech_Phase_I_Final_Report_Format.docx")

    def template_blocks(indices):
        result = []
        for number in indices:
            source = deepcopy(reference.paragraphs[number]._p)
            if number in (77, 87):
                for node in source.iter(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
                ):
                    if (
                        node.text
                        and "________________________________________" in node.text
                    ):
                        node.text = node.text.replace(
                            "________________________________________", title, 1
                        )
            result.append(
                {
                    "type": "template_paragraph",
                    "xml": etree.tostring(source).decode(),
                    "text": "".join(node.text or "" for node in source.iter(
                        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
                    )),
                }
            )
        return result

    pages = [
        page("VoxNadi", [{"type": "cover"}], None, front=True, index=False),
        page(
            "CANDIDATE'S DECLARATION",
            template_blocks([77, 78, 80, 81, 82, 83, 84]),
            None,
            front=True,
            index=False,
        ),
        page(
            "CERTIFICATE",
            template_blocks([87, 88, 90, 91, 92, 93, 95, 96, 97]),
            None,
            front=True,
            index=False,
        ),
    ]
    acknowledgement = find("Acknowledgement")
    pages.append(acknowledgement)
    abstract = [
        "Speech emotion recognition estimates patterns of vocal expression from audio. Applying it to English, Hindi and Gujarati requires attention to source variation, class imbalance and the difference between acted clips and natural conversations. VoxNadi studies neutral, happy, sad and angry speech and connects those estimates with a conversation analysis application.",
        "The accepted collection contains 32,442 recordings: 10,964 English, 10,736 Hindi and 10,742 Gujarati. Seven classifier families are compared using fixed partitions and three training seeds, giving 63 fitted classifiers and 147 source-level evaluations. The methods comprise an MFCC baseline, a CNN BiLSTM model with attention, and trained heads over frozen HuBERT, XLS-R, WavLM, BEATs and emotion2vec+ representations. Training-only statistics, class-weighted cross-entropy, early stopping and validation macro F1 govern fitting and selection. Evaluation reports accuracy, macro F1, unweighted average recall, class precision and recall, confusion matrices and descriptive receiver operating characteristic curves.",
        "The validation-selected families obtain primary-test macro F1 of 0.958 ± 0.004 for English emotion2vec+ Base, 0.545 ± 0.050 for Hindi XLS-R 300M and 0.372 ± 0.040 for Gujarati XLS-R 300M. These are corpus-specific results. Potential prior English corpus exposure, repeated source voices and sparse Gujarati minority support limit generalisation claims. Shared-voice diagnostics are reported separately.",
        "The application supports language selection, upload or recording, synchronized playback, speaker and expression tracks, acoustic measurements and exports. Its operational checks remain separate from offline classifier accuracy. Saved predictions are reconciled with retained weights and recording identifiers. Phase II will prioritise diverse independently annotated conversations, confidence calibration, segmentation and context comparisons, and qualified integration of the language-specific candidates.",
    ]
    assert 250 <= sum(len(v.split()) for v in abstract) <= 300
    pages.append(
        page("Abstract", [text(v) for v in abstract], None, front=True, index=False)
    )
    for name, kind in [
        ("Table of Contents", "contents"),
        ("List of Figures", "figures"),
        ("List of Tables", "tables"),
    ]:
        pages.append(
            page(name, [{"type": "index", "kind": kind}], None, front=True, index=False)
        )
    pages.append(find("Abbreviations"))

    pages.append(
        page(
            "Chapter 1: Introduction",
            [
                heading("1.1 Background and problem statement"),
                text(
                    "Speech conveys linguistic content together with pitch, energy, rhythm and voice quality. An emotion classifier learns associations between acoustic observations and source labels. In acted and directed corpora, those labels describe a requested or perceived vocal performance; they do not directly measure a person's private emotional state."
                ),
                text(
                    "VoxNadi examines whether useful four-class representations generalise across speakers and recording sources in English, Hindi and Gujarati. The main difficulty is that larger clip collections can still contain few independent voices or highly unequal class frequencies. A model can fit those conditions without reliably recognising spontaneous speech."
                ),
                text(
                    "The project combines a reproducible comparison of seven model families with a separate conversation application. Audio upload or microphone capture leads to synchronized playback, transcript, anonymous speaker activity, vocal-expression estimates and acoustic measurements. Every displayed interval remains associated with its source time."
                ),
                heading("1.2 Motivation and project scope"),
                text(
                    "All three languages are included in the research comparison. The accepted collection exceeds ten thousand recordings per language, while the report also discloses the training, validation and reserved roles. The prototype's existing English WavLM classifier remains operational; the newly selected language-specific classifiers are offline candidates awaiting continuous-speech qualification."
                ),
            ],
            1,
            chapter=True,
        )
    )
    p = keep("1.2 Objectives", "1.3 Objectives and relevance to Data Science", 1)
    p["blocks"] = [
        text(
            "The main objective is to compare compact acoustic, temporal and pretrained representations under fixed four-class evaluation rules. Specific objectives are to preserve source and speaker separation, quantify per-emotion errors, examine cross-corpus transfer, and provide an inspectable recording-to-results workflow."
        ),
        *blocks("1.2 Objectives", "table"),
        heading("1.4 Relevance to Data Science and machine learning"),
        text(
            "The work applies dataset auditing, label mapping, grouped partitioning, feature engineering, supervised classification and uncertainty analysis. Deep learning supplies the temporal classifier and the frozen representation encoders. Training contributes new downstream classifiers; the pretrained encoders and speech-processing stages are attributed separately."
        ),
        text(
            "The evaluation links every decision to a recording, reports three-seed variation and preserves class support. Macro F1 and UAR complement accuracy under imbalance. Speaker-level resampling is used only where the class-level speaker count supports it. Independent conversation labels and broad unseen-speaker confirmation remain outside the measured Phase I evidence."
        ),
    ]
    pages.append(p)

    p = keep("Chapter 2", "Chapter 2: Literature Review", 2, True)
    texts_seen = 0
    retained = []
    for b in p["blocks"]:
        if b["type"] == "text":
            texts_seen += 1
            if texts_seen > 2:
                continue
        retained.append(b)
    p["blocks"] = retained
    pages.append(p)
    pages.append(keep("2.2 Pretrained", "2.2 Pretrained speech representations", 2))
    pages.append(keep("2.3 Comparison", "2.3 Comparison of related approaches", 2))
    pages.append(
        keep("2.4 Generalisation", "2.4 Research gaps and methodological motivation", 2)
    )

    architecture = blocks("Chapter 4", "figure")[0]
    pages.append(
        page(
            "Chapter 3: Methodology",
            [
                heading("3.1 System architecture and workflow"),
                text(
                    "The system uses a shared 16 kHz mono analysis clock. Pretrained speech detection, diarization and transcription produce activity and text; a trained emotion head produces expression scores on eligible windows. Acoustic analysis measures pitch, energy and interval-based behaviour. Final reconciliation aligns those outputs with source playback."
                ),
                architecture,
                text(
                    "The comparative clip study and the operational conversation prototype are evaluated separately. Offline scores assess recording-level classifier decisions; the application examples demonstrate the implemented workflow and its measured timing."
                ),
            ],
            3,
            chapter=True,
        )
    )
    p = keep("Chapter 3", "3.2 Datasets and accepted collection", 3)
    p["blocks"] = [
        heading("3.2.1 Source composition"),
        text(
            "The audited four-class collection contains 10,964 English, 10,736 Hindi and 10,742 Gujarati recordings. These totals include reserved evaluation material; the actual training counts are 7,878, 9,065 and 9,548 respectively. Eight source corpora contribute ten language-specific source groups."
        ),
        *blocks("Chapter 3", "table"),
        text(
            "CREMA-D, TESS and EmoV-DB contribute English training material; RAVDESS and JL-Corpus are external English evaluations. The Hindi benchmark supplies grouped development and test partitions. Basis and Rasa add Hindi or Gujarati recordings. Rasa contributes expressive speech and neutral readings from a text-to-speech corpus; it does not establish broad independent-speaker coverage."
        ),
    ]
    pages.append(p)
    pages.append(
        page(
            "3.3 Class distribution and speaker coverage",
            [
                figure(
                    "Figure 3.20 Accepted class distribution", "dataset_classes.png"
                ),
                figure(
                    "Figure 3.21 Training speaker support by expression",
                    "training_speaker_support.png",
                ),
                text(
                    "Both clip frequency and independent voice coverage affect interpretation. Neutral speech dominates Hindi and Gujarati. Distinct source speaker IDs are counted within each class; one source voice can contribute to several classes. Gujarati minority test classes have only four recordings from two voices each. Full source-by-class and partition tables appear in Appendix C."
                ),
            ],
            3,
        )
    )
    pages.append(
        page(
            "3.4 Preprocessing and partition strategy",
            [
                text(
                    "Recordings are checked for decoding, usable labels, silence and duplicate identity. The assembled intakes exclude 224 exact duplicates; the configured near-duplicate audit adds no further exclusions. Originals remain preserved. Channels are averaged to mono and polyphase resampling produces 16 kHz analysis audio."
                ),
                text(
                    "Only direct neutral, happy, sad and angry labels are retained. Songs, unrelated expression classes and ambiguous substitutes are excluded. Rasa HAPPY, SAD and ANGER map directly; its WIKI and INDIC neutral readings supply neutral examples. Unknown and insufficient evidence are application states rather than training classes."
                ),
                *blocks("3.4 Partitions", "table"),
                text(
                    "CREMA-D uses 64 training, 13 validation and 14 test actors. Hindi and Gujarati retain fixed source speaker assignments. Added training corpora do not move the primary validation or test speakers. RAVDESS and JL-Corpus supply no project training examples. Rasa reserves different utterances but shares its two source voices with training, so its holdouts are diagnostic."
                ),
                text(
                    "Hindi validation has two benchmark voices. Gujarati validation has 76 clips, including four examples per minority class. All model and epoch selection uses validation evidence. Project-held-out corpora have previous feasibility exposure; stronger confirmation requires genuinely fresh participants."
                ),
            ],
            3,
        )
    )
    p = keep("3.7 Methodology", "3.5 End to end experimental methodology", 3)
    p["blocks"] = [
        *blocks("3.7 Methodology", "figure"),
        text(
            "The methodology connects collection, preparation, representation, fitting and evaluation. MFCC statistics or temporal frames form the acoustic branch; frozen encoders form the representation branch. Training statistics and speaker partitions remain fixed. Research outputs include candidate weights and measured comparisons. The separate conversation prototype supplies the operational examples; newly selected candidates require continuous-speech qualification before integration."
        ),
    ]
    pages.append(p)
    p = keep("3.8 Features", "3.6 Features and implemented models", 3)
    p["blocks"] = [
        text(
            "The MFCC benchmark extracts 40 coefficients from 64 mel bands at 16 kHz, with a 400-sample Hann window and 160-sample hop. Means and population standard deviations yield 80 features. The temporal model retains MFCC frames and applies two convolutions, a bidirectional LSTM with 64 units per direction, valid-frame attention and a classifier head."
        ),
        text(
            "Five released encoders remain frozen. HuBERT, XLS-R, WavLM and BEATs use mean pooling over valid frames; emotion2vec+ uses its utterance embedding. A training-standardised vector feeds a 128-unit ReLU layer, dropout 0.3 and a four-output linear layer. Whole accepted clips are encoded for training; conversation windowing is separate."
        ),
        *blocks("3.8 Features", "table"),
    ]
    pages.append(p)
    p = keep("3.9 Optimisation", "3.7 Training and model selection", 3)
    p["blocks"] = [
        text(
            "Each family uses seeds 42, 43 and 44. Standardisation and class weights are fitted on training data only. A class weight equals the total training count divided by four times that class's count. Temporal microbatches accumulate to an effective batch of 32 without changing the weighted objective."
        ),
        *blocks("3.9 Optimisation", "table"),
        text(
            "For each language, the family with the highest three-seed mean validation macro F1 is selected. The earliest best-validation epoch is retained; its seed-42 weights are the candidate for later application integration. Selection is frozen before the final source-wise scores are assembled. Each fit saves best and last weights, optimiser and random state, histories and recording-linked decisions."
        ),
        text(
            "The comparison contains 63 fits and 147 source evaluations. Every retained best checkpoint is replayed and its predictions reconciled. A disappointing score is preserved as an observed result rather than removed from the comparison."
        ),
    ]
    pages.append(p)
    pages.append(
        page(
            "3.8 Evaluation measures and software",
            [
                text(
                    "Accuracy is the correctly classified fraction. Class precision divides true positives by all predictions of that class; recall divides true positives by reference support. F1 is their harmonic mean. Macro F1 averages the four class F1 values; UAR averages the four recalls. Zero denominators contribute zero, and a deterministic training-majority reference exposes imbalance."
                ),
                text(
                    "Means and sample standard deviations describe three training seeds on one fixed split. They are not population confidence intervals. Raw and row-normalised confusion matrices retain both counts and class recall. Descriptive one-vs-rest ROC curves use saved seed-42 scores. Speaker-bootstrap intervals require at least eight reference speaker IDs in every class."
                ),
                table(
                    "Table 3.20 Software and framework roles",
                    [
                        ["Component", "Role"],
                        [
                            "Python and PyTorch",
                            "Experiment orchestration and trained classifiers",
                        ],
                        [
                            "Transformers and pretrained assets",
                            "Frozen speech representation extraction",
                        ],
                        [
                            "NumPy SciPy librosa SoundFile",
                            "Signal preparation and acoustic features",
                        ],
                        [
                            "scikit-learn and Matplotlib",
                            "Metrics ROC analysis and scientific figures",
                        ],
                        [
                            "FastAPI Uvicorn WebSockets",
                            "Local analysis API and live transport",
                        ],
                        [
                            "HTML CSS and JavaScript",
                            "Language selection capture playback and visualisation",
                        ],
                        [
                            "Silero Nemotron Faster Whisper",
                            "Pretrained speech speaker and transcription stages",
                        ],
                    ],
                    [0.38, 0.62],
                ),
            ],
            3,
        )
    )

    pages.append(
        page(
            "Chapter 4: Implementation",
            [
                heading("4.1 Development process and modules"),
                text(
                    "Implementation proceeds from source intake and split validation to cached features, supervised fitting, frozen evaluation and the conversation application. The same recording identity connects audio, predictions and exports. Each stage saves an explicit state so that interrupted computation can resume without changing dataset assignments."
                ),
                table(
                    "Table 4.20 Implemented modules",
                    [
                        ["Module", "Implemented behaviour"],
                        [
                            "Intake and storage",
                            "Language metadata upload or capture and source preservation",
                        ],
                        [
                            "Speech pipeline",
                            "Speech activity anonymous speaker tracks and transcription",
                        ],
                        [
                            "Emotion inference",
                            "Training-normalised features four scores and explicit eligibility states",
                        ],
                        [
                            "Behaviour analysis",
                            "Pitch energy turns gaps speaking share and overlap estimates",
                        ],
                        [
                            "Reconciliation and exports",
                            "Synchronized final intervals session report and CSV or JSON",
                        ],
                    ],
                    [0.30, 0.70],
                ),
                heading("4.2 Coding workflow example"),
                text(
                    "The following excerpt presents the implemented inference operations with line wrapping for readability. The saved training statistics normalise the representation before classification. Softmax produces relative class scores; eligibility, speaker context and the unknown threshold are handled by the surrounding pipeline."
                ),
                {
                    "type": "code",
                    "text": 'x = (\n    torch.from_numpy(values) - self.saved["mean"]\n) / self.saved["scale"]\nwith torch.inference_mode():\n    probabilities = (\n        self.model(x.unsqueeze(0))\n        .softmax(dim=1)[0].numpy()\n    )',
                },
            ],
            4,
            chapter=True,
        )
    )
    pages.append(keep("4.2 Language", "4.3 Language selection upload and recording", 4))
    decision = keep("4.4 From speech", "4.4 Expression decisions and uncertainty", 4)
    decision["blocks"] = [
        *blocks("4.4 From speech", "figure"),
        text(
            "Eligible speech windows are up to 3.0 seconds with a 1.5-second hop and require at least 1.5 seconds of speech. The established WavLM head produces four scores. Causal speaker smoothing assigns 0.6 weight to the current window. A maximum score below 0.45 becomes unknown; inadequate speech becomes insufficient evidence. Neutral remains a learned class."
        ),
        *blocks("4.3 Expression", "table"),
        text(
            "Pitch or energy alone does not trigger an emotion label. The trained classifier combines its representation; acoustic cues remain separate measurements. Live capture output is provisional and can change during final reconciliation. Offline clip evaluation instead uses the largest class score without abstention."
        ),
    ]
    pages.append(decision)
    p = keep("4.6 Recording", "4.5 Playback frequency display and exports", 4)
    p["blocks"] = [
        *blocks("4.6 Recording", "figure"),
        text(
            "The playback display combines the source audio, a measured frequency spectrum and exports. The saved 30-second SBC006 demonstration contains 22.3 seconds of detected speech, two estimated speakers and 0.59 seconds of estimated overlap. These describe the prototype output and are not independent emotion annotations."
        ),
    ]
    pages.append(p)
    pages.append(
        page(
            "4.6 Timeline and acoustic analysis",
            [
                *blocks("4.7 Synchronized", "figure"),
                *blocks("4.8 Pitch", "figure"),
                text(
                    "Waveform, anonymous speaker activity and estimated expression share the same playback clock. Gaps preserve pauses. Unknown and insufficient evidence remain distinct. Pitch is displayed only on accepted voiced frames; energy is relative dBFS rather than calibrated sound pressure. These saved 30-second demonstration plots allow audio inspection but do not establish emotion accuracy."
                ),
            ],
            4,
        )
    )
    pages.append(
        page(
            "4.7 Operational verification",
            [
                text(
                    "A separate 600-second SBC006 excerpt is scored against public speaker timing in 20 ms frames, without a boundary collar and with overlap included. Ambiguous group spans are excluded, leaving 597.18 seconds on the scoring grid. A single global speaker mapping is used. The reference describes intonation units, which can include short pauses."
                ),
                *blocks("4.5 Public", "table"),
                text(
                    "A physical Safari capture contains 41.077 seconds and completes the five final stages in 12.300 seconds. A consented 314.411-second English take contains two participants confirmed to have spoken; its model labels are not an independently annotated reference. A playback cue at 35.3 seconds and all 578 exported interval rows reconcile with the saved timeline."
                ),
                text(
                    "A separate 1,800-second technical repeated-utterance stream acknowledges all packets, with median transport acknowledgement 10.87 ms and final analysis 340.98 seconds. It verifies sustained transport and processing, not a natural 30-minute conversation. Independent transcription and conversational emotion accuracy remain unmeasured."
                ),
            ],
            4,
        )
    )

    p = keep("Chapter 5", "Chapter 5: Results and Analysis", 5, True)
    p["blocks"] = [
        text(
            "The seven-family comparison uses complete accepted development inputs and fixed validation selection. Tables report mean ± sample SD across three seeds. The primary tests, external English corpora and shared-voice diagnostics retain distinct roles. Class support and source design accompany every interpretation."
        ),
        *[b for b in p["blocks"] if b["type"] in {"table", "figure"}],
    ]
    pages.append(p)
    for language, section, name in [
        ("en", 2, "English"),
        ("hi", 3, "Hindi"),
        ("gu", 4, "Gujarati"),
    ]:
        model = find(
            {
                "en": "5.2 English model",
                "hi": "5.5 Hindi model",
                "gu": "5.8 Gujarati model",
            }[language]
        )
        emotion = find(
            {
                "en": "5.3 English emotion",
                "hi": "5.6 Hindi emotion",
                "gu": "5.9 Gujarati emotion",
            }[language]
        )
        pages.append(
            page(
                f"5.{section} {name} model and emotion performance",
                [
                    *[b for b in model["blocks"] if b["type"] == "text"][:1],
                    *[b for b in model["blocks"] if b["type"] == "table"],
                    *[b for b in emotion["blocks"] if b["type"] == "table"],
                    text(
                        "The asterisk marks the validation-selected family. Values are mean ± sample SD across three seeds. Support is the fixed reference recording count and is not tripled across seeds. Minority and speaker support remain necessary when interpreting the scores."
                    ),
                ],
                5,
            )
        )
    for prefix, title in [
        ("5.20 Performance", "5.5 Model performance across corpora"),
        ("5.21 Emotion", "5.6 Emotion wise classification performance"),
        ("5.22 Classification", "5.7 Confusion matrices and error analysis"),
    ]:
        pages.append(keep(prefix, title, 5))
    roc = json.loads((build / "selected_roc.json").read_text())["results"]
    rows = [["Language", "Macro AUC", "Neutral", "Happy", "Sad", "Angry"]]
    names = {"en": "English", "hi": "Hindi", "gu": "Gujarati"}
    for r in roc:
        rows.append(
            [
                names[r["language"]],
                f"{r['macro_auc']:.3f}",
                *[
                    f"{r['class_auc'][c]:.3f}"
                    for c in ["neutral", "happy", "sad", "angry"]
                ],
            ]
        )
    pages.append(
        page(
            "5.8 Receiver operating characteristic analysis",
            [
                figure(
                    "Figure 5.30 One versus rest ROC curves at seed 42",
                    "selected_roc.png",
                ),
                table(
                    "Table 5.30 Descriptive ROC areas for selected seed 42 models",
                    rows,
                    [0.20, 0.16, 0.16, 0.16, 0.16, 0.16],
                ),
                text(
                    "Each curve treats one emotion as positive and the other three as negative. Areas are computed from the saved primary-test probabilities of the validation-selected seed-42 model, without threshold or model selection. Macro AUC averages the four class areas. The diagonal represents chance ranking."
                ),
                text(
                    "ROC analysis describes score ranking, not calibrated probabilities or deployment accuracy. The Gujarati minority curves use only four positive clips per class; the Hindi test has two voices. These descriptive areas do not remove the source, speaker-support or pretrained-exposure limitations."
                ),
            ],
            5,
        )
    )
    pages.append(keep("5.11 English external", "5.9 External English evaluation", 5))
    pages.append(keep("5.12 Shared", "5.10 Shared voice diagnostic evaluation", 5))
    for i, (prefix, name) in enumerate(
        [
            ("5.13 English training", "English"),
            ("5.14 Hindi training", "Hindi"),
            ("5.15 Gujarati training", "Gujarati"),
        ],
        11,
    ):
        pages.append(keep(prefix, f"5.{i} {name} training and validation history", 5))
    pages.append(keep("5.16 Interpreting", "5.14 Interpreting validation behaviour", 5))
    pages.append(
        page(
            "5.15 Discussion and limitations",
            [
                text(
                    "English emotion2vec+ scores are strong on the recorded corpora, but its released encoder may have encountered related English material during prior training. Primary Hindi performance is lower and its test contains only two voices. Gujarati accuracy is dominated by neutral support; macro F1, UAR and the emotion tables expose the remaining minority errors."
                ),
                text(
                    "The two most represented source voices contribute about 23.8% of English, 86.4% of Hindi and 96.8% of Gujarati training clips. More recordings therefore do not imply equivalent unseen-speaker coverage. Rasa source holdouts share voices with training and remain diagnostics, even when their scores are high."
                ),
                text(
                    "Gujarati validation and test minority support is especially sparse. One changed minority decision alters class recall by 25 percentage points. Seed variation measures fitting sensitivity on a fixed split; it cannot supply missing independent speakers. Speaker-bootstrap intervals are withheld where class-level speaker support is insufficient."
                ),
                text(
                    "The application demonstrates implemented recording, playback and timing behaviour. Independent conversational emotion labels, word error rate and planned segmentation/context ablations remain unavailable. These limitations motivate the Phase II programme rather than a claim of verified live emotion accuracy."
                ),
            ],
            5,
        )
    )

    conclusion = find("Chapter 6")
    pages.append(
        page(
            "Chapter 6: Conclusion",
            [
                heading("6.1 Phase I achievements and findings"),
                *[b for b in conclusion["blocks"] if b["type"] == "text"][:2],
                table(
                    "Table 6.1 Achievement of the research objectives",
                    [
                        ["Objective", "Phase I outcome"],
                        [
                            "Representation comparison",
                            "Seven families 63 fits and 147 source evaluations",
                        ],
                        [
                            "Data and error analysis",
                            "Audited source distributions class metrics and source-wise comparisons",
                        ],
                        [
                            "Conversation workflow",
                            "Upload recording synchronized playback and exports implemented",
                        ],
                        [
                            "Independent live validation",
                            "Operational checks measured; emotion annotations and candidate qualification pending",
                        ],
                    ],
                    [0.34, 0.66],
                ),
                text(
                    "The project provides a reproducible comparison and working prototype, with contributions attributed to trained heads, frozen encoders and pretrained speech stages. Sparse voices, class imbalance, prior encoder exposure and the absence of independent conversation labels limit the conclusions."
                ),
            ],
            6,
            chapter=True,
        )
    )
    pages.append(
        page(
            "Chapter 7: Future Scope and Plan for Project Phase II",
            [
                heading("7.1 Objectives for the Final Dissertation"),
                text(
                    "Phase II during January–May 2027 will extend the current study through stronger independent-speaker confirmation and annotated conversation evaluation in all three languages. Priority remains balanced minority evidence and varied voices, recording conditions and spontaneous speech. Every participant will remain in one global partition across languages."
                ),
                text(
                    "Two fluent annotators should label speech, speaker activity, overlap, transcript and perceived expression independently, followed by adjudication. Shortlisted classifiers can then be compared on identical continuous recordings while segmentation and causal smoothing are varied independently. Coverage, stability, DER, transcription error and delay should accompany emotion metrics."
                ),
                text(
                    "Prespecified follow-up experiments can examine learning rate, regularisation, balanced data sampling and suitable multilingual adaptation. Every new fit must preserve independent confirmation material. Confidence calibration, abstention and latency checks should precede integration of new language-specific classifiers."
                ),
                heading("7.2 Expected outcomes"),
                text(
                    "Expected outcomes are a stronger three-language evaluation collection, reproducible comparisons, a qualified conversation-analysis application and an updated Final Dissertation. A research manuscript may be prepared if the completed evidence supports a defensible contribution; publication or patent outcomes are not assumed."
                ),
            ],
            7,
            chapter=True,
        )
    )
    pages.append(
        page(
            "7.3 Month wise plan for January to May 2027",
            [
                table(
                    "Table 7.1 Proposed Phase II month wise work plan",
                    [
                        ["Month", "Planned work", "Expected evidence"],
                        [
                            "January 2027",
                            "Recruit diverse voices; finalise annotation and partition protocol",
                            "Consented intake source audit and frozen partitions",
                        ],
                        [
                            "February 2027",
                            "Independent annotation and adjudication in three languages",
                            "Reference transcripts timed speaker/emotion labels and agreement",
                        ],
                        [
                            "March 2027",
                            "Prespecified model adaptation calibration and segmentation/context comparisons",
                            "Separate experiment identities calibrated candidates and ablation results",
                        ],
                        [
                            "April 2027",
                            "Qualify candidates in the application and evaluate continuous sessions",
                            "Language-specific metrics coverage delay and failure analysis",
                        ],
                        [
                            "May 2027",
                            "Reconcile final results complete dissertation and demonstration",
                            "Reviewed thesis reproducibility archive and final demonstration",
                        ],
                    ],
                    [0.18, 0.42, 0.40],
                ),
                text(
                    "The plan proposes future work rather than completed results. Data availability, annotation quality and observed development failures will determine the precise experiments. Held-out confirmation material must remain excluded from tuning. The current Phase I evidence and measured failures remain preserved as the starting point."
                ),
            ],
            7,
        )
    )

    pages += [p for p in old if p["title"].startswith("References")]
    detailed = [
        p
        for p in old
        if p["title"].startswith("Appendix A")
        or "emotion performance continued" in p["title"]
    ]
    for p in detailed:
        p["chapter_id"] = "A"
        for b in p["blocks"]:
            if b["type"] == "text":
                b["text"] = "Mean ± sample SD across three seeds. Support counts recordings in one fixed cohort; seeds reuse participants."
    pages += detailed
    prefixes = [
        "5.17 Training cost",
        "Hindi training cost",
        "Gujarati training cost",
        "5.18 Speaker level",
        "5.23 Errors on external",
        "5.4 English classification",
        "5.7 Hindi classification",
        "5.10 Gujarati classification",
    ]
    for i, prefix in enumerate(prefixes):
        p = find(prefix)
        p.update(
            title=(
                "Appendix B Additional Evaluation Details"
                if i == 0
                else (
                    p["title"].split(" ", 1)[-1]
                    if re.match(r"\d+\.", p["title"])
                    else p["title"]
                )
            ),
            chapter=i == 0,
            index=i == 0,
            chapter_id="B",
        )
        pages.append(p)
    for i, prefix in enumerate(
        [
            "3.2 Source composition",
            "3.5 Class and speaker",
            "3.6 Training and evaluation",
            "5.19 Interpretation",
        ]
    ):
        p = find(prefix)
        p.update(
            title=(
                "Appendix C Dataset and Method Details"
                if i == 0
                else p["title"].split(" ", 1)[-1]
            ),
            chapter=i == 0,
            index=i == 0,
            chapter_id="C",
        )
        if i == 0:
            allocation = [b for b in p["blocks"] if b["type"] == "figure"]
            p["blocks"] = [b for b in p["blocks"] if b["type"] != "figure"]
        pages.append(p)
        if i == 0:
            pages.append(page("Recording allocation and evaluation roles", [
                *allocation,
                text("Allocation preserves the original primary speaker assignments. The English reserved total combines CREMA-D primary test, RAVDESS and JL-Corpus. Hindi and Gujarati reserved totals combine a primary speaker test with a separate Rasa diagnostic holdout. Those roles answer different questions and are never pooled into one headline performance score."),
                text("Rasa source holdouts reserve different utterances while sharing the two training source voices. External English corpora supply no project classifier training or threshold selection. The fixed source assignments, class counts and independent-speaker limits must be considered together when interpreting the expanded collection.")
            ], "C", index=False))

    counters = {}
    mapping = {}
    for p in pages:
        chapter = p.get("chapter_id")
        for b in p["blocks"]:
            if (
                b["type"] in {"table", "figure"}
                and b["caption"]
                and chapter is not None
            ):
                key = (chapter, b["type"])
                counters[key] = counters.get(key, 0) + 1
                prefix = "Table" if b["type"] == "table" else "Figure"
                old_prefix = re.match(
                    r"(?:Table|Figure)\s+[A-Z0-9]+\.\d+", b["caption"]
                )
                new_prefix = f"{prefix} {chapter}.{counters[key]}"
                if old_prefix:
                    mapping[old_prefix.group()] = new_prefix
                b["caption"] = re.sub(
                    r"^(?:Table|Figure)\s+[A-Z0-9]+\.\d+", new_prefix, b["caption"]
                )
        if p.get("chapter_id") == 5 and p["title"].startswith("Chapter"):
            p["blocks"] = [heading("5.1 Validation selection and reporting scope")] + [
                b for b in p["blocks"] if b["type"] != "heading"
            ]
    # Avoid stale section references after restructuring; numerical claims stay unchanged.
    for p in pages:
        for b in p["blocks"]:
            if b["type"] == "text":
                b["text"] = re.sub(
                    r"Section 4\.5",
                    "the public conversation timing experiment",
                    b["text"],
                )
                b["text"] = b["text"].replace(
                    "Section 5.11", "the external English evaluation section"
                )
        # Cite each numbered visual in the adjacent prose, as required by the
        # supplied academic formatting guidelines. Captions remain unchanged.
        citations = []
        for kind, singular, plural in (("table", "Table", "Tables"), ("figure", "Figure", "Figures")):
            numbers = [re.match(r"(?:Table|Figure) ([A-Z0-9]+\.\d+)", b["caption"]).group(1)
                       for b in p["blocks"] if b["type"] == kind and b.get("caption")]
            if numbers:
                citations.append((singular if len(numbers) == 1 else plural) + " " +
                                 (numbers[0] if len(numbers) == 1 else ", ".join(numbers[:-1]) + " and " + numbers[-1]))
        prose = next((b for b in p["blocks"] if b["type"] == "text"), None)
        if prose is not None and citations:
            prose["text"] = prose["text"].rstrip(".") + " (" + "; ".join(citations) + ")."
    manuscript.pages = pages
    (build / "format_mapping.json").write_text(
        json.dumps(
            {
                "front_order": [p["title"] for p in pages if p["front"]],
                "chapters": [
                    p["title"]
                    for p in pages
                    if p["chapter"] and str(p.get("chapter_id", "")).isdigit()
                ],
                "abstract_words": sum(len(v.split()) for v in abstract),
                "caption_mapping": mapping,
            },
            indent=2,
        )
        + "\n"
    )
    return manuscript
