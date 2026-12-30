# T2/T4 Natural Pipeline Audit & Fixes (`B1–B7, B9, B10` + `SPEC-NAT-GOLD-1`)

Date: 2026-12-30
Status: Complete (L0 audit over frozen splits + L1/L2 regression tests; `test_seen`/`test_unseen` texts never inspected or evaluated).
Code: `src/slm/corpus.py`, `src/slm/eval.py`, `scripts/step4_prepare_corpus.py`, `scripts/step5_dense_eval.py`, `scripts/step6_bm25_rag.py`, `scripts/step7_grid.py`, `scripts/audit_natural_labels.py`, `configs/data_registry.json`, `docs/datasets.md`.
Manifests updated: `configs/split_manifest.json` (`manifest_version=2.0`), `configs/frozen_eval_manifest.json` (`manifest_sha256=69c26ef2...`, synthetic split hashes bit-for-bit identical; locked 12k tokenizer `data/processed/tokenizer.json` preserved untouched at `sha256=91b60984...`).

## Before vs After Audit (`scripts/audit_natural_labels.py`, L0)

| Check | Pre-fix v1 (`artifacts/audit_natural_labels_before.json`) | Post-fix v2 (`artifacts/audit_natural_labels_after.json`) |
| --- | ---: | ---: |
| Total docs / recipes | `6,270` / `5,338` | `6,269` / `5,337` |
| **B1** Flattened recipes (`"\n" not in text`) | **`5,338` (`100.0%`)** | **`0` (`0.0%`)** |
| **B2** Double-norm artifacts (`^\d{4,} <small_unit>`) | `0` | **`0`** |
| **B3** Cross-split overlaps under strengthened `normalize_family_key` (Roman numerals + EN↔ID aliases + cross-kind) | **`23`** | **`0`** |
| **B4** Multi-doc families (`>=2` docs) / total families | `176` / `6,037` (`409` docs) | **`219`** / `5,987` (`502` docs) |
| **B5** N-gram (`n=8`) decontamination vs unseen eval prompts | never run in production (`eval_texts_checked=0`) | **`clean=True`, `0` overlaps across `4,643` prompts** (`1` contaminating seen recipe doc dropped; Wikibooks subpage book-path prefixes stripped) |
| **B6** Foodista non-recipe blog/essay docs flagged | **`539`** | **`0`** (all `1,440` sampled Foodista docs pass recipe filter) |
| **B9** Download SHA-256 verified before move & `permitted_uses` enforced | post-move check, unused | **pre-move fail-closed SHA-256 + `permitted_uses` enforced in Steps 4/5/6** |
| **B10** Persisted `family_id` in split JSONL + decontamination asserted on load | `False` | **`True`** |
| Natural consensus eval probes (`dev_seen / dev_unseen / test_seen / test_unseen`) | `6,393` (`1603 / 1410 / 1461 / 1519` under v2 extractor) | **`9,574`** (`2392 / 2224 / 2539 / 2419`) |
| Corpus mix (EN / ID; recipe / general) | `49.69% / 50.31%`; `80.16% / 19.84%` | `50.52% / 49.48%`; `80.48% / 19.52%` |

## `SPEC-NAT-GOLD-1` Additions

- **Prior-adjusted & long-tail metrics (`slm.eval.compute_prior_adjusted_metrics`):** per `(eval_lang, fact_type)` majority-class baseline, lift over majority, `top1_predicted` & share (exposes `1 cup` prior guessing), long-tail accuracy (outside top-20 frequent answers), and balanced macro accuracy (`n >= 20`). Wired automatically into natural reports in `scripts/step7_grid.py`.
- **Deterministic food-safety & unit-plausibility screen (`slm.eval.screen_answer_plausibility`):** flags impossible oven temperatures (`<50 C` or `>320 C`), non-positive quantities, corrupted multi-digit unit values (`>50 sdt/sdm/cup/kg/l`), and absurd cook times (`>1440 min` / `>24 hours`).
- **Routing reporting fixes:** added `by_lang_and_fact_type` cross-tab to `slm.eval.inspect_routing` and separated `overall_non_collapsed` from `per_slice_balanced` in `scripts/step7_grid.py`.
- **Manual dev gold-set template:** deterministic `100 EN + 100 ID` dev-only audit template exported to `artifacts/natural_gold_audit_template.json` (strictly `dev_seen` / `dev_unseen` only; zero sealed `test_*` rows).
