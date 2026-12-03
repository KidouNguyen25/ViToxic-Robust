# NLP-00 — Scope and Experimental Protocol

**Version:** 0.2-Draft (repository synchronization, 2026-12-03)

**Status:** DRAFT — aligned with the 40-page group protocol; group sign-off and completion checklist must still be verified.

**Primary source:** `NLP-00 – KHÓA PHẠM VI VÀ PROTOCOL THỰC NGHIỆM` (40 pages, sections 1–22).

**Previous repository protocol:** [legacy snapshot](research_protocol_legacy_2026-12-03.md).

The repository protocol specifies implementation and evaluation requirements derived from the original group document. Resolve discrepancies against that source and record any proposed scope change. Implementation, experimental results and group approval require separate evidence.

## 1. Research scope and research questions (source §1)

| Entity | Role |
| --- | --- |
| ViToxic-Robust | Research project |
| ViToxic-DualSense | Proposed structured toxic-speech prediction model |
| DualSense-FS | Primary research model, randomly initialized |
| DualSense-PT | Pretrained-encoder comparator, after the main pipeline stabilizes |
| ViToxic-Live Suite | Team-managed Core, Robustness and Temporal datasets |
| Foundation datasets | External ViHSD, ViHOS and ViTHSD, subject to verified usage rights |

The input is a Vietnamese online comment, with permitted conversation context when available. The output is zero or more Toxic Events with Behavior, Trigger, Context, Target, Basis and their relations, plus logically derived comment-level Behavior and HATE. Evidence must support the prediction rather than keyword matching alone.

| Research question | Hypothesis |
| --- | --- |
| RQ1: How can a taxonomy and annotation schema represent multiple toxic behaviors and their evidence? | H4 |
| RQ2: How do event-level classification and dual-span detection affect recognition and explanation? | H4 |
| RQ3: Does character–subword representation improve robustness to changing Internet language? | H5 |
| RQ4: How do from-scratch progressive training and curriculum learning affect performance and generalization? | H1, H2, H3 |
| RQ5: How does the model maintain performance under cultural and linguistic changes over time? | H6 |

Expected contributions: dataset, annotation, structured prediction model and evaluation protocol. Research-gap analysis must compare ViHSD, ViHOS and ViTHSD on task, taxonomy, event/span, target, HATE reasoning, context, linguistic robustness, temporal evaluation and licensing. Do not present that comparison as complete without source evidence.

Non-goals: multimodal moderation; deciding content removal or account bans; inferring author identity or sensitive attributes; legal conclusions; treating slang or profanity as automatically toxic; claiming universal HATE coverage; using data without verified rights.

## 2. Taxonomy and language phenomena (source §2)

| Behavior | Definition |
| --- | --- |
| NORMAL | No Toxic Event at comment level; not an event class |
| PROFANITY | Profanity without an attack |
| ATTACK | Verbal attack, derogation or insult |
| HARM | Threat, incitement or curse wishing harm |

Each Toxic Event has exactly one of PROFANITY, ATTACK or HARM. A comment may contain multiple events, including events with different behaviors. Aggregate comment Behavior in order HARM > ATTACK > PROFANITY > NORMAL.

The 12 independent `phenomena_tags` are metadata, not toxicity labels:

| Phenomenon | Operational distinction |
| --- | --- |
| Teencode | Conventional online shorthand, not accidental typos |
| Algospeak | Intentional evasion of detection/moderation, not unsupported character substitution |
| Brainrot | Viral Internet-cultural meme language, not ordinary literal usage |
| Internet Slang | Community-specific slang, not ordinary foreign words |
| Aura Farming | Meme-based cultivation of image or status, not literal aura |
| Meme Speech | Recognizable reused meme phrase/pattern, not unrelated humor |
| Ragebait | Evidence of deliberate provocation, not mere disagreement |
| Dog Whistle | Context-supported coded allusion, not a suspected word alone |
| Satire & Irony | Context-supported irony or nonliteral stance, not necessarily ATTACK |
| Reclaimed Language | Context-supported self-reappropriation; never infer author identity |
| Emoji Communication | Emoji contributes meaning or stance, not mere decoration |
| Contextual Reference | Meaning depends on outside events or conversation |

Store tag, evidence span, status and evidence source independently of the toxicity schema. For ambiguous reclaimed language or dog whistles, require evidence, mark UNKNOWN or request adjudication as appropriate. Use the original protocol §2.1 positive/negative examples when creating the annotation guideline. Report agreement, counts, frequency, co-occurrence, UNKNOWN and adjudication separately. Initial planning quotas: Pilot 5 occurrences/phenomenon if feasible; Alpha 20; Core V1 train 50; Challenge 50 target occurrences. Do not alter natural Blind Test distribution to meet quotas. Low-count slices are exploratory and require confidence intervals.

## 3. Structured prediction contract (source §§3–5)

An event links its Behavior to Trigger, Context and targets. Trigger is the smallest directly expressive evidence; Context is the minimum sufficient evidence for behavior, target and stance. Spans may overlap, nest or be disjoint. Multiple Trigger–Context pairs per event are allowed. Context may refer to conversation text outside the target comment. NULL_TRIGGER means a real event without direct extractable trigger; NO_EVENT means no event. Never fabricate a span to avoid null.

### 3.1 Evidence-Aware Target State (EATS)

| State | Target span | Meaning |
| --- | --- | --- |
| EXPLICIT | Required | Target directly mentioned in the target comment |
| IMPLICIT | Null | Sufficient evidence identifies a target not directly mentioned |
| NO_TARGET | Null | Confirmed no specific target |
| UNKNOWN | Null | Insufficient evidence to identify target state |

Evidence source: SELF, PARENT, THREAD or NONE. Record source_id and evidence coordinates for implicit targets where possible. IMPLICIT is not UNKNOWN.

### 3.2 Target–Basis Linking (TBL)

Each link identifies its target, basis type (NON_IDENTITY or IDENTITY_BASED), basis evidence span, source and semantic relation between basis and attack. Multiple targets and links may belong to an event; target and basis spans may overlap or be disjoint. Do not conflate targets or infer identity-based abuse merely from mentioning a social identity.

### 3.3 Link-Centric HATE Propagation (LHP)

HATE is TRUE at a Target–Basis Link only if all conditions hold: Behavior is ATTACK or HARM; basis is IDENTITY_BASED; evidence supports an attack because of the target's social identity. Profanity alone is insufficient. HATE and HARM can coexist.

States: TRUE (sufficient positive evidence), FALSE (sufficient negative evidence), UNKNOWN (insufficient evidence). Aggregate TRUE > UNKNOWN > FALSE, link → event → comment. Higher levels are derived, not independently annotated. No propagation back down or to unrelated targets. Each TRUE conclusion must trace to the supporting link.

## 4. Dataset architecture and splits (source §§6–7)

| Component | Role |
| --- | --- |
| Foundation | External sources for in-domain pretraining, compatible auxiliary learning and benchmark comparisons; mask missing tasks; no forced mapping |
| Core | Primary data contribution; full DualSense annotation schema |
| Robustness | Verified linguistic and semantic variants, including normal and toxic examples; robustness and contrastive learning |
| Temporal | Versioned newer comments; independently managed Update Pool and Evaluation Set |

Core uses a hybrid group-aware split: Train 70%, Validation 10%, Blind Test 10%, Blind Test Challenge 10%. Group by semantic family, original content, thread and content source to prevent cross-partition leakage. Control source/linguistic distribution without leaking content. Blind Test reflects natural distribution; Challenge is deliberately constructed for multi-event, implicit attacks, null triggers, complex/overlapping spans, semantic HATE, meme/slang, code-mixing, conversation context and difficult normal examples. Neither is a random subset of the other. Robustness and Temporal evaluation remain separate. Temporal Update Pool and Evaluation Set must not share samples or semantic families.

Training, tokenizer fitting and model updates use only permitted training partitions/pools. Validation is used for tuning and checkpoint selection. Blind Test, Challenge, frozen Robustness/Temporal evaluation cannot be used for tuning, selection, prompt iteration or training.

**Legacy compatibility:** ViHSD retains its own official three-class CLEAN/OFFENSIVE/HATE schema and official splits for external benchmark reproduction. Existing ViHSD YAML configurations, evaluator and audit scripts remain legacy/Foundation utilities, not a Core schema or model implementation. Never silently map ViHSD labels onto DualSense. Source revision, rights, label IDs and split membership must be independently verified before using Foundation data.

## 5. Annotation and scaling (source §§8, 14)

Pilot: four members independently annotate the same 100 samples, measure agreement and disagreement, revise and lock guidelines. Subsequently two independent annotators per sample, third adjudicates, fourth audits randomly; rotate roles. Adjudicate count, Behavior, Target State, target/basis/trigger/context spans, trigger–context and target–basis links, and HATE evidence.

| Quality metric before adjudication | Target (not achieved result) |
| --- | --- |
| Behavior Krippendorff's alpha | ≥ 0.80 |
| Target multi-label F1 | ≥ 0.80 |
| Trigger character F1 | ≥ 0.85 |
| Context character F1 | ≥ 0.80 |
| Relation F1 | ≥ 0.80 |
| Event F1 | ≥ 0.80 |

Reference sizes: Pilot 100, Alpha 500, Beta 2,000, V1 5,000, V1.5 10,000, V2 20,000+. These are planning milestones, not hard quotas. Acquisition prioritizes observed weaknesses: HATE recall, complex spans, multi-event, difficulty dimensions and hard NORMAL. Use label/capability coverage, reliability, learning curve saturation and statistical reliability as scaling/stop criteria.

## 6. Difficulty and MPAC (source §9)

Represent difficulty as a five-dimensional vector, each 0–4: D1 Linguistic, D2 Semantic, D3 Structural, D4 Contextual, D5 Cultural-Temporal. Do not collapse dimensions prematurely. Distinguish intrinsic difficulty from model-relative difficulty.

Multi-Provider AI Annotation Council (MPAC) supports difficulty assessment only: statistical analyzer → independent AI ratings → dimension-specific consensus weights calibrated on Pilot/Validation → disagreement detection → human review → final vector. Human gold labels remain independent of AI predictions. No external provider receives data without explicit permission. Start curriculum with difficulty stratification, easy-to-hard training and controlled replay; adaptive competency and full DMCL are later enhancements.

## 7. Model architecture (source §§10, 12)

Primary implementation: DualSense-FS (random weights), architecture B. Initial architecture:

    Vietnamese comment / permitted context
           |                         |
    lightweight character      Transformer subword
         encoder                    encoder
           |                         |
           +------ basic fusion -----+
                          |
                  prediction heads
                          |
    event/behavior, target state and evidence spans,
    Trigger–Context and Target–Basis relations,
    derived HATE and comment aggregation

Use boundary prediction first. Architectural dimensions, layer counts, optimizer, learning rate, batch size, max length and random seeds are experimental configurations to record and validate; they are not asserted as locked values.

**ACGF (Adaptive Cross-Granularity Fusion):** target experimental architecture with multi-scale CNN, Transformer, character–subword alignment, local cross-attention, adaptive fusion gate and character residual. Do not default to global cross-attention. Upgrade from B only when pilot evidence shows measurable benefit.

**EDSP (Event-Centric Dual-Span Prediction):** experimental event-query approach predicting Behavior, Target State/Span/Basis/Basis Span, nullable Trigger boundaries, Context boundaries, relations and confidence. Learnable queries, Hungarian matching and logic validation are investigated against boundary prediction. Try fixed budgets 5/10/20, report recall, multi-event F1, duplicates, overflow, latency and peak VRAM. Do not truncate gold events to the query budget. Elastic budget is deferred.

DualSense-PT uses a compatible pretrained encoder and original tokenizer, with new prediction heads. Implement after the FS pipeline stabilizes. ACGF, EDSP, DMCL and advanced MPAL are not prerequisites for P0 or the initial baseline.

## 8. Tokenizer and reversible text views (source §11)

| Variant | Purpose |
| --- | --- |
| FS-Custom | Train SentencePiece on allowed training partitions; random model weights |
| FS-Standard | Existing tokenizer with random weights; tokenizer comparator |
| PT-Standard | Original pretrained tokenizer/checkpoint; pretrained-weight comparator |

Compare BPE vs Unigram and vocabulary 8K/16K/32K as candidate configurations; fit tokenizer on training data only. Keep architecture/tokenizer compatible when isolating initialization effects.

Reversible Dual-view Normalization (RDN): immutable raw_text, normalized_text, alignment_map, normalization_mask, transformation_log. NFC only in normalized view; controlled whitespace and context-aware zero-width processing. Preserve case, emoji, teencode, algospeak, code-mixing, spelling and missing diacritics. Do not autocorrect, translate, or restore accents. Preserve raw text and alignment rather than assuming the normalized text is reversible alone.

Every span refers to the original text or its identified conversation source, with half-open [start, end) Unicode code-point and UTF-8 byte offsets. Test combining marks, emoji and special characters.

## 9. Progressive training (source §10)

| Stage | DualSense-FS | DualSense-PT |
| --- | --- | --- |
| P0 | Random initialization | Compatible pretrained initialization |
| P1 | In-domain language learning | Domain-adaptive pretraining |
| P2 | Compatible Foundation auxiliary labels | Compatible Foundation auxiliary labels |
| P3 | Core structured tasks | Core structured tasks |
| P4 | Robustness training | Robustness training |

P0 acceptance: tokenizer/embedding compatibility; model initialization, forward and backward passes; masked loss; character/byte alignment; valid nullable Trigger; checkpoint save/restore; recorded config/seed/data version; GPU memory and execution time. No complex ACGF, CVCP or adaptive loss in P0.

P1: MLM primary pretraining, RTD and span corruption comparators. P2: use only compatible Foundation labels; mask absent or incompatible tasks. P3.1 event/Behavior, P3.2 target/dual-span, P3.3 relations/HATE logic, P3.4 joint optimization. P4: linguistic robustness, semantic consistency, contextual and cultural-temporal robustness using verified meaning-preserving transformations where applicable. Stage transitions depend on convergence and validation, not epoch count alone.

## 10. Multi-task loss (source §13)

Start with weighted masked task losses, then progressive activation. Candidate losses: event CE, weighted Behavior CE, target BCE, Trigger boundary + nullable-trigger loss, Context boundary, relation binary/categorical CE, constraint penalty, Jensen–Shannon invariance and supervised contrastive loss. Distinguish UNKNOWN, confirmed NEGATIVE and VALID_NULL. Missing annotation masks that task; confirmed null Trigger is trained; NO_EVENT queries do not incur Behavior, target or span loss. Do not treat UNKNOWN as NO_TARGET.

Investigate adaptive and dependency-aware balancing only with evidence; uncertainty weighting, GradNorm and PCGrad are separate ablations rather than simultaneously enabled mechanisms.

## 11. Evaluation (source §15)

| Capability | Primary metric |
| --- | --- |
| Event classification | Macro-F1 |
| Target classification | Multi-label Macro-F1 |
| Dual-span | Character-level F1 |
| Trigger–Context linking | Relation F1 |
| Event detection | Event-level F1 |
| Target–Basis linking | Relation F1 |
| HATE | Binary F1; report recall explicitly |
| Comment aggregation | Macro-F1 |
| Linguistic robustness | Performance drop |
| Semantic reasoning | Contrastive pair accuracy |
| Contextual reasoning | Context-dependent F1 |
| Temporal robustness | Temporal performance drop |
| Logical consistency | Logic violation rate |
| Efficiency | Inference latency |

Also report precision/recall, exact match, micro-F1 where applicable, confusion matrix, invariance consistency, false positives, contextual improvement, adaptation gain, invalid events, parameters, VRAM, null-trigger/implicit-target/target-span/basis-span F1, multi-event F1, duplicate event rate and overflow detection recall. Define and version matching rules, handling of UNKNOWN/nullable spans and denominator choices before frozen evaluation.

Proposed DualSense Score (DSS): classification 30%, evidence 25%, robustness 20%, contextual reasoning 15%, temporal generalization 10%. Normalize compatible components and compare only where full required outputs and equivalent data exist; unsupported capabilities are not zero. DSS does not replace primary metrics.

Critical gates: HATE recall, dual-span F1, contrastive pair accuracy, logic violation rate, multi-event F1. Freeze thresholds after Pilot and before Blind Test; no thresholds are claimed here. Report multiple seeds and appropriate uncertainty intervals. Separate Validation, Blind Test, Challenge, Robustness Test, Temporal Test and external benchmark results.

## 12. Baselines and ablations (source §16)

| Group | Candidates |
| --- | --- |
| B1 Traditional ML | TF-IDF + SVM, Logistic Regression |
| B2 Pretrained Transformer | PhoBERT, ViSoBERT, ViHateT5 |
| B3 General-purpose LLM | GPT, Claude, Gemini, DeepSeek, Qwen |
| B4 Structured prediction | Multi-task Transformer, token classification, span extraction |
| B5 From-scratch | TextCNN, BiLSTM, Transformer Encoder |
| Proposed | ViToxic-DualSense |

Capability-aware comparison: only supported tasks, identical test data, label definitions and available context; record versions, config, data and compute budgets, freeze LLM prompts. No invented mappings or fabricated outputs. External AI usage requires verified permissions.

Priority ablations: character encoder, FS-Custom/FS-Standard, B/ACGF, boundary/EDSP, comment-only/context, progressive/non-progressive, curriculum, robustness training and logic constraints. Select experiments that directly test hypotheses rather than running every combination. Report performance–efficiency–privacy tradeoffs and negative results, not only wins.

## 13. Hypotheses (source §18)

- H1: Pretrained weights may improve convergence speed and data efficiency.
- H2: DualSense-FS with progressive training may attain competitive Internet-language robustness.
- H3: Difficulty-based curriculum may improve complex-sample performance.
- H4: Event prediction and dual-span detection may provide better evidence than comment-only classification.
- H5: Character–subword representation may improve distorted-language handling.
- H6: Temporally diverse training may improve generalization to new Internet language.

All are testable hypotheses, not findings. Report refutations and limitations.

## 14. Data governance (source §17)

L0 Public; L1 Research; L2 Restricted; L3 Sensitive. Verify collection, training, redistribution and external AI permissions independently; public availability is not a license. Only eligible data may be uploaded to Kaggle or external providers.

Required Data Passport fields: sample_id, source_type, collection_timestamp, license_status, training_allowed, redistribution_allowed, external_ai_allowed, anonymization_status, risk_level, annotation_provenance, retention_until, dataset_version, lifecycle_status.

Lifecycle: Collection → Legal Verification → Privacy Filtering → Risk Assessment → Annotation → QC → Versioning → Training/Evaluation → Audit/Retirement. Apply privacy by design, minimization, purpose limitation, human protection, provider review, removal and auditability, ethics review where needed. Keep raw/restricted data outside Git. Required deliverables: governance policy, ethics protocol, passport schema, annotation guidelines, dataset card, licensing register, risk assessment, AI-provider privacy register.

The existing Foundation audit is structural only; it does not establish permission, verified membership, absence of leakage or training approval.

## 15. Implementation priorities and roadmap (source §§19–20)

**Priority 1:** taxonomy, guidelines, Core, Pilot, event/dual-span, EATS/TBL/HATE propagation, governance, baseline Transformer, P0–P4 pipeline and evaluation.

**Priority 2 (after Core stability):** ACGF, EDSP, Hungarian matching, curriculum, robustness training, context-aware prediction, adaptive loss and DualSense-PT. Each enhancement needs a baseline and ablation. P4 exists in the protocol; advanced robustness methods must not block the initial baseline.

**Priority 3:** full DMCL, dynamic expert weighting, advanced dependency-aware MPAL, elastic query budget, cross-view consistency pretraining, selective semantic invariance, advanced gradient conflict (deferred); full normalization-aware fusion (proposed).

| Phase | Deliverable |
| --- | --- |
| 0 | NLP-00 protocol |
| 1 | Pilot 100 and guidelines |
| 2 | Alpha 500 |
| 3 | Baseline P0/P1 |
| 4 | Beta 2,000 |
| 5 | P2/P3 Core training |
| 6 | P4 robustness |
| 7 | Controlled ablation |
| 8 | Blind, Challenge and Temporal evaluation |
| 9 | Report/paper |

## 16. Reproducibility, completion and change control (source §§21–22)

Every experiment retains Git commit/dirty state, data and tokenizer versions, manifests, model/config, seed, library/device versions, command, runtime/VRAM, logs, exit status, predictions, metrics and split provenance. Separate literature scores, synthetic fixtures and actual experimental results.

NLP-00 is complete only with documented, verified evidence for taxonomy; event/dual-span guidelines; target and HATE rules; annotation/passport schema; quality protocol; dataset architecture and split; progressive training and P0 spec; baseline architecture; evaluation and benchmark; governance; priority/deferred register; naming and change log; research-gap analysis, RQ1–RQ5, contributions and non-goals; objective–data–model–metric mapping; and all 12 phenomena definitions/examples/schema/agreement/quota.

| Objective | Data | Model | Primary metric |
| --- | --- | --- | --- |
| Behavior recognition | Behavior annotations | Behavior head | Macro-F1 |
| Multiple events | Event annotations | Event detection | Event-level F1 |
| Evidence | Trigger–Context spans | Dual-span head | Character F1 |
| Target and basis | Target–Basis annotations | TBL | Relation F1 |
| HATE | Link evidence | LHP | Recall, F1 |
| Internet variants | Phenomena tags and robustness data | Character–subword encoder | Performance drop |
| Temporal generalization | Temporal dataset | Progressive/robustness training | Temporal performance drop |

**Repository reconciliation:** legacy Plane reconciliation reported NLP-8 Done but no accessible versioned group sign-off; NLP-12 Foundation audit remained open. These are historical repository observations, not live board verification. This sync does not close tickets, confirm licensing, approve training, or declare protocol completion. Retain the previous draft and all outstanding evidence requirements. The old SVM/PhoBERT configuration and three-class evaluator are explicitly scoped to Foundation benchmarking; migrate structured contracts in separate tested implementation tasks.

### Change log

| Version | Date | Change |
| --- | --- | --- |
| Legacy draft | 2026-11-23; reconciliation 2026-12-03 | ViHSD-centric classification and four-model comparison; archived verbatim as repository snapshot |
| 0.2-Draft (repository sync) | 2026-12-03 | Align repository with original 40-page NLP-00: structured events, evidence, target/basis, HATE, FS/PT, dataset suite, training, governance and capability-aware evaluation; no new scientific decisions or results asserted |

Future material changes require a new version, rationale, evidence and group approval. Build baseline → verify data quality → measure → identify weaknesses → add mechanisms → ablate → independently verify.