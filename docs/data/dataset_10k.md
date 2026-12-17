# 10k smoke-training set (real silver + synthetic)

Built on 2026-12-13 by `scripts/build_dataset_10k.py` to smoke-train DualSense-FS on a GPU. It is not ViToxic-Live Core and not gold, so no score on it can be reported as a benchmark, Core, robustness or temporal result.

Outputs (local, under ignored `data/`):

- `data/dataset_10k/dataset_10k.jsonl`: full structure (events, dual-coordinate spans, phenomena, tier, review reasons). SHA-256 `23d8afaa3441be3db6953e86586121f131288bed6102f764c81f9d250275895c`.
- `data/dataset_10k/dataset_10k.csv`: one row per comment. `need_review = x` only when the labels are uncertain, with `review_reason`; ticked rows are sorted first; `human_verdict` is empty for the reviewer. SHA-256 `3c00ba3b4b9cf7875454ec9bf1c5a75248077c16c3b3f3265c01a557e88b1efd`.
- `data/dataset_10k/summary.json`: counts.

## Composition

| Source | `label_tier` | train | dev | test |
|---|---|---|---|---|
| Real ViHSD ∩ ViHOS comments (`silver_core_v1`, see `docs/data/silver_dataset_sources.md`) | `SILVER_RULE`, 100 rows `AI_PILOT_REVIEWED` | 5,318 | 419 | 964 |
| Real ViHSD CLEAN comments from the official dev/test splits (added 2026-12-13) | `VIHSD_CLEAN` (official human CLEAN label, NORMAL by definition) | 0 | 400 | 900 |
| Synthetic comments, written and labeled by language models | `SYNTHETIC_AI` | 1,500 | 250 | 249 |

- Real rows keep the official ViHSD split. All real dev and test rows of the silver core are included; train rows are sampled (seed 42) in proportion to comment behavior.
- ViHOS contains only toxic comments plus a few CLEAN ones that all sit in ViHSD train, so the silver core alone gave real dev/test with no NORMAL rows. Version 1 of this set had that flaw. This version samples 400 dev and 900 test CLEAN comments from the ViHSD dev/test files (seed 42). The CLEAN share (about 48%) is deliberately lower than the natural share (about 80%), so scores on this set are not comparable with ViHSD benchmark scores.
- Total stays 10,000, so real train shrank from 6,618 to 5,318 rows. Train texts that also occur in dev/test, and repeated train texts, are removed.
- Synthetic rows are split by generation batch (A–F train, G dev, H test), so items written in the same batch never cross splits.
- One synthetic item identical to a real comment (an emoji-only text) was dropped. No normalized text appears in more than one split.
- All 19,757 event and phenomena spans match their text in char and UTF-8 byte offsets.

Comment-level behavior: real NORMAL 4,413 / ATTACK 3,160 / PROFANITY 318 / HARM 110; synthetic NORMAL 696 / ATTACK 792 / PROFANITY 320 / HARM 191. HATE: real TRUE 157, UNKNOWN 1,984; synthetic TRUE 211.

## Synthetic data

- Added because no newer Vietnamese toxic dataset with clear provenance turned up. The Hugging Face uploads from 2025–2026 are re-packs of unknown origin and may contain ViHSD test rows.
- Generation guide: `data/synthetic/GEN_GUIDE.md` (NLP-00 label rules, lexicon, safety constraints: fictional names only, no real people, generic threats without methods, no sexual content involving minors).
- 2,000 items in 8 batches of 250, one domain each: showbiz/livestream, football/esports, crime news (algospeak), regions/travel, gender/LGBT/body, school/brainrot, online flame wars/charity, robustness variants.
- Each item has events, `phenomena` with exact spans (most frequent: EMOJI, INTERNET_SLANG, ALGOSPEAK, TEENCODE, CODE_MIXING) and a generator confidence.
- Post-processing: whole-comment contexts were shrunk to the sentences containing the trigger and target; 6 appearance-only insults ("lùn", "béo") that the generator marked IDENTITY_BASED were corrected to NON_IDENTITY (`label_fixes`). The generation guide had listed body-shaming words next to disability terms, which caused it.
- A separate blind pass (5 reviewers working from the text only) re-labeled behavior and HATE: agreement 99.5% on behavior, 99.25% on HATE. This is high because the items were written to be prototypical and both passes use the same model family. It says nothing about whether the labels are right or the items realistic.

### Lexicon sources (consulted 2026-12-13)

- Nguyễn Phương Ngân, Đỗ Thị Xuân Dung, "Hiện tượng Algospeak…", Từ điển học & Bách khoa thư số 3/2025 (TikTok VN, late 2024): đăng xuất/ếch/chiết for chết, cho đăng xuất/quyết/hạ s\*t for giết, tác động vật lí, tân thầm, tỉnh hừ, dotted spellings.
- Báo Văn Hóa (2024-03-22) and VnExpress on regional discrimination: Parky, Namkiki, nói lái of Bắc Kỳ/Nam Kỳ.
- Znews (2022-11-20) on TikTok evasion language.
- Báo Lâm Đồng (2025-12-15), Tiền Phong, FPT Shop, Brands Vietnam, Shopee Blog on 2025 Gen Z slang and brainrot (to6, nấu xói, tuyệt đối điện ảnh, aura/bá khí, báo/báo thủ), mostly neutral and used as hard negatives.
- Not confirmed by any source found: "bò đỏ", "ba que", "xăng pha nhớt" (from the author's general knowledge).

## Review flags (650 rows)

| Reason | Rows |
|---|---|
| Real: classifier disagrees (TF-IDF + logistic regression, 5-fold out-of-fold on train, fit on train only for dev/test; flagged when p(given) < 0.15 and p(other) ≥ 0.6) | 342 |
| Real: IDENTITY_BASED only from the keyword rule | 151 |
| Real: HARM only from the keyword rule | 109 |
| Real: profanity-only trigger labeled ATTACK | 25 |
| Real: pilot items flagged for human review | 9 |
| Synthetic: generator low confidence | 31 |
| Synthetic: blind verifier disagreement or low confidence | 26 |

The classifier flag also ticks 90 of the added `VIHSD_CLEAN` rows; their CLEAN label is the official human label, so these ticks are optional to review. A row can carry several reasons. Unticked rows are not verified; they are only the rows with no uncertainty signal.

## Limits

- Real labels are rule-derived (`SILVER_RULE`, labeler `silver-rules-0.3`) and noisy. The keyword rules for HARM, target and identity also match accent-stripped patterns, but only in comments that contain no Vietnamese diacritics at all; ambiguous words (for example bay, cam, do, nguyen) are left out of the stripped patterns. Before this change, unaccented toxic comments had HARM 0.4% and IDENTITY_BASED 1.1%, against 3.0% and 4.6% for accented ones; they are now 2.4% and 5.5%; the target convention `addressee-default-v0.1` is still OPEN.
- Synthetic comments are cleaner and more typical than real ones. Use them for training and robustness probing, and report synthetic and real scores separately.
- No conversational context (post, parent, thread) exists for any row.
