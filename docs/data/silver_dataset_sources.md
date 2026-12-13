# Silver smoke-training dataset: sources and labeling

Purpose: a small, event-structured dataset to smoke-test DualSense-FS training (for example on Kaggle). It is **not** ViToxic-Live Core, not gold, and its numbers must not be reported as benchmark or Core results.

## Sources

| Source | Use | Revision | License (dataset card) | Access |
|---|---|---|---|---|
| ViHSD, `uitnlp/vihsd` | Legacy 3-class label (CLEAN/OFFENSIVE/HATE) and official split | `88e81b36ca376867640dad9df295e0f7d499ab80` | MIT (card tag) | Already downloaded to `data/raw/vihsd/` |
| ViHOS, `phusroyal/ViHOS` ([card](https://huggingface.co/datasets/phusroyal/ViHOS), [paper](https://aclanthology.org/2023.eacl-main.47/)) | Human-annotated toxic character spans, used as TRIGGER evidence | `d465cb3b2a3f23fb0fb4a95687d80d2f6a0ccf2b` | MIT (card tag) | Ungated; downloaded to `data/raw/vihos/` |
| ViTHSD, `sonlam1102/vithsd` | Candidate for target annotations | `b7634be9c1fecfe8cb94bd71927adf523a875ef4` | MIT (card tag) | **Gated.** Anonymous download returned HTTP 401. Not downloaded. Needs the user's accepted terms and token. |

ViHOS file SHA-256 (from `data/raw/vihos/`):

- `train.csv` `b225cf257b5ce7c77e275ba900ffc6fee490ae0a1936afc98e250040e418adac`
- `dev.csv` `cbc682a6fd6750de2fc79e211b07a4be63ac355110a35bd2f1a8922239534712`
- `test.csv` `0c8d09f1e9d649ac206619a717610e805001c4e74d13325f16b931ddd43c3cd8`

Rights caveat: the card licenses are the dataset curators' declarations. The platform terms of the original comments are UNVERIFIED. Keep the data local; do not redistribute.

## Construction (`scripts/build_silver_core.py`, labeler `silver-rules-0.2`)

- All 11,056 ViHOS comments were found in ViHSD by exact text. The ViHSD official split is the split authority. ViHOS's own split is kept only as metadata (`vihos_split`) because ViHOS train comments also occur in the ViHSD test split.
- Dropped: 464 texts present in more than one ViHSD split, 123 with conflicting ViHSD labels, 158 OFFENSIVE/HATE comments without any ViHOS span.
- Result: 10,301 rows (train 8,918, dev 419, test 964). Never train, select checkpoints or tune on the `test` rows.
- Lexicon rules run on the RDN-normalized (NFC) view and map matches back to raw offsets. Before 0.2 they ran on raw text and missed 173 NFD-encoded rows with events.
- CLEAN with no span: NORMAL, no events. Otherwise ViHOS spans are merged into trigger runs, one event per sentence.
- Rule-derived fields per event:
  - `behavior`: HARM from a threat/curse lexicon; PROFANITY when every trigger token is a profanity word and no target term is in the sentence; else ATTACK.
  - `target_state` / `target_span`: EXPLICIT when a pronoun or address term is found, NO_TARGET for PROFANITY, IMPLICIT under the addressee-default convention below, otherwise UNKNOWN (masked in loss).
  - `target_source`: SELF for EXPLICIT/IMPLICIT, NONE otherwise (no parent/thread data exists).
  - `target_basis`: NON_IDENTITY for legacy OFFENSIVE; IDENTITY_BASED only for legacy HATE **and** an identity term in the context; otherwise null (masked). The legacy HATE label alone is not treated as identity-based.
  - `context_span`: sentence containing the trigger.
  - `hate_derived`: TRUE/FALSE/UNKNOWN from the event logic (TRUE > UNKNOWN > FALSE).
- Not produced: `phenomena_tags`, Target–Basis relation, parent/thread context.

## Target convention `addressee-default-v0.1` (status: OPEN, pending team decision)

The source datasets contain single comments only, with no post, parent comment or thread. To avoid masking most target labels, both the silver set and the pilot use this convention:

> An ATTACK or HARM event with no named target, no speaker self-reference (tôi, tui, mình, tao, tớ, t, bố, …) in its context, and not a generic proverb gets `target_state = IMPLICIT`, `target_source = SELF`, `target_span = null`. Events changed this way carry `target_convention = "addressee-default-v0.1"`.

- The convention decides only the target. It never decides whether an attack exists (bare profanity stays PROFANITY) and never sets `target_basis` or HATE.
- It reads NLP-00 §4.2 strictly as "the insult structure is evidence of an implicit target"; §4.2 forbids equating IMPLICIT with UNKNOWN. The team must accept or reject this reading.
- Silver 0.2: 3,047 events changed to IMPLICIT; 257 remain UNKNOWN. Silver behavior labels are noisy, so a wrong ATTACK also gets a wrong IMPLICIT target.
- Pilot (`data/pilot/pilot_final_v3.jsonl`): 2 events changed (p018, p023; both flagged for human review). p038 is a manual exception (generic proverb).
- To revert, drop the `addressee_default` call in `scripts/build_silver_core.py` and `scripts/pilot_apply_review.py`; changed events are identifiable by `target_convention`.

## Known limits

- Every label is `label_tier=SILVER_RULE`. The mapping legacy label to Core schema is unvalidated (NLP-00 forbids treating it as validated).
- A manual read of 60 random rows showed plausible triggers but frequent behavior and target errors: lexicon rules over-assign ATTACK, and address words such as "con" or "nó" can match non-target uses.
- Only 208 comments reach `hate_derived=TRUE`; 2,848 are UNKNOWN. Do not evaluate HATE on this file.
- Dev is small (419). Use it only for smoke checks.
- Output is local only: `data/processed/silver_core_v1.jsonl` (labeler 0.2), SHA-256 `07af2a7fb014e670a8c95eba352de527af139a339c2741194faf10cf90d44393`. Superseded: `silver_core_v0.jsonl` (labeler 0.1), SHA-256 `831cd47fbd1a6d006f4f092aab3924fda0deec5654cf65a7800ed70e3e6e5a98`.
