# Implementation plan

Updated 2026-12-03 to reflect [NLP-00 version 0.2-Draft](research_protocol.md). The previous ViHSD-centered task schedule is a historical planning record; this roadmap does not change assigned owners, deadlines or ticket statuses. Coordinate revised task boundaries with the group.

| Phase | Deliverable | Acceptance evidence |
| --- | --- | --- |
| 0 | Scope, taxonomy and governance | Versioned protocol, original-source traceability, research-gap analysis, schema and sign-off evidence |
| 1 | Pilot annotation (100 reference samples) | Independent annotations, pre-adjudication agreement, disagreement analysis and revised guidelines |
| 2 | Alpha Core (500 reference samples) | Data passports, validated event schema, group-aware partition manifest |
| 3 | DualSense-FS architecture B, P0/P1 | Tokenizer/embedding compatibility, forward/backward, masked loss, offset tests, checkpoint restore, resource logs; in-domain pretraining evidence |
| 4 | Beta Core (2,000 reference samples) | Annotation reliability, coverage, leakage checks and learning curve |
| 5 | P2/P3 supervised training | Compatible Foundation auxiliary tasks, Core event/behavior, target/span, relation/HATE and joint optimization |
| 6 | P4 robustness | Verified transformations and separate training/evaluation partitions |
| 7 | Controlled ablation | Comparable runs for hypothesis-driven enhancements; ACGF/EDSP only with measurable benefit |
| 8 | Independent evaluation | Frozen Blind Test, Challenge, Robustness and Temporal results; capability-aware comparisons |
| 9 | Reporting | Reproducible results, limitations, report and presentation |

Reference sample counts are planning milestones, not acceptance by themselves. Progress depends on quality, validation and resources.

## Existing Foundation work

Retain the ViHSD audit, three-class evaluator and planned SVM/PhoBERT configurations as external benchmark utilities. Verify source rights, revisions, official splits and label mappings before training. Preserve teammate model boundaries and compare supported outputs under an explicit evaluation contract. Do not map legacy labels into the Core schema without a validated task-specific mapping.

## Implementation dependencies

- Define and test the structured annotation schema, Data Passport, RDN and split validators before structured training.
- Confirm permitted data and group sign-off; record open decisions and blockers without claiming approval.
- Establish the simple architecture B and boundary-prediction baseline before experimental ACGF, EDSP or adaptive mechanisms.
- Establish structured metrics and matching rules before opening blind sets.
- Record configuration, seeds, data versions, logs, predictions, metrics and resource usage; distinguish smoke tests from real experiments.

No completion or performance is inferred from the roadmap. Existing code must be validated separately.
