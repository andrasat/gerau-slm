# Step 7 Synthetic Dev Results — Post-Fix (L0, dev-only)

Date: 2026-12-30
Commit (training): `79e8003` (document-granular synthetic packing **D2**, per-seed `router_salt=seed`/`router_seed=seed` **D3**, shared unit/spacing/`°C` grading normalization **D4**, common-random-numbers `RandomRouter` ablation **A2**, strict Step 5/6 reuse & frozen-manifest verification **A3/A4/A5**, rendered-context RAG faithfulness & decimal-safe matching **T6**).
Report assembly: `--report-only` after fixing JSON list-vs-tuple `ModelConfig` comparison in `_load_step5_dense_dev` (zero training/eval changes; all 9 routed checkpoints verified by SHA-256 and seed-0 reload re-evaluation).

Artifacts (Apple M4 Pro, `dev-only` timings; `test_seen`/`test_unseen` untouched):
- Step 5 dense synthetic: `artifacts/step5/synthetic_report.json` (`all_matched=True`, `4183.52s` dev-only)
- Step 6 BM25 RAG synthetic: `artifacts/step6/synthetic_report.json` (`all_matched=True`, `1220.18s` dev-only)
- Step 7 synthetic dev: `artifacts/step7/synthetic_dev_report.json` (`all_matched=True`, `test_splits_evaluated=False`)
- Pre-fix baseline comparison: [2026-12-30-step7-prefix-dev-snapshot.md](2026-12-30-step7-prefix-dev-snapshot.md) (`artifacts/prefix_snapshot/`)

## 1. Six-variant comparison on `dev_seen` / `dev_unseen` (`4M` tokens, 3 seeds, L0 empirical)

Weighted cloze chance floor: `0.0317`.

| Variant | `dev_seen` gen (pre → post) | `dev_seen` cloze (pre → post) | `dev_unseen` gen (post) | Ablation mean Δ LM loss |
| --- | ---: | ---: | ---: | ---: |
| `bm25_rag` | `0.1092 ± 0.0474` → **`0.0723 ± 0.0147`** | n/a | `0.0281 ± 0.0019` | n/a |
| `routed_random` | `0.0402 ± 0.0034` → **`0.0417 ± 0.0085`** | `0.0517 ± 0.0056` → **`0.0587 ± 0.0062`** | `0.0217 ± 0.0057` | `+0.0005 ± 0.0026` |
| `dense_small` | `0.0365 ± 0.0109` → **`0.0419 ± 0.0095`** | `0.0508 ± 0.0062` → **`0.0535 ± 0.0116`** | `0.0252 ± 0.0030` | n/a |
| `routed_learned` | `0.0344 ± 0.0027` → **`0.0348 ± 0.0085`** | `0.0446 ± 0.0079` → **`0.0460 ± 0.0089`** | `0.0267 ± 0.0045` | `+0.0191 ± 0.0012` |
| `dense_large` | `0.0360 ± 0.0016` → **`0.0327 ± 0.0058`** | `0.0458 ± 0.0007` → **`0.0402 ± 0.0067`** | `0.0269 ± 0.0023` | n/a |
| `routed_hash` | `0.0327 ± 0.0014` → **`0.0296 ± 0.0156`** | `0.0469 ± 0.0127` → **`0.0471 ± 0.0092`** | `0.0233 ± 0.0126` | `+0.0227 ± 0.0110` |

## 2. Exposure curves (`dev_seen` cloze mean across seeds 0–2)

| Variant | b=1 | b=2 | b=4 | b=8 | b=16 | b=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `routed_random` | `0.034` | `0.025` | `0.042` | `0.056` | `0.092` | `0.102` |
| `dense_small` | `0.038` | `0.039` | `0.038` | `0.047` | `0.069` | `0.089` |
| `routed_hash` | `0.034` | `0.029` | `0.042` | `0.049` | `0.064` | `0.064` |
| `routed_learned` | `0.034` | `0.033` | `0.040` | `0.051` | `0.060` | `0.058` |
| `dense_large` | `0.034` | `0.034` | `0.020` | `0.059` | `0.055` | `0.038` |

## 3. BM25 RAG controls (`dev_seen` generative QA mean across seeds 0–2)

- `oracle_all_gold`: **`0.0777 ± 0.0176`**
- `bm25_rag`: **`0.0723 ± 0.0147`** (`doc_recall@1 = 1.0`, `doc_recall@3 = 1.0`, `MRR = 1.0`, `answer_recall@3 = 0.9169`; `dev_unseen` retrieval `0.0`)
- `oracle_1gold_2dist`: `0.0663 ± 0.0159`
- `rag_no_context`: `0.0379 ± 0.0063`
- `distractors_only`: `0.0352 ± 0.0072`

Ordering is cleanly monotonic (`oracle_all_gold > bm25_rag > oracle_1gold_2dist > rag_no_context > distractors_only`), confirming that Step 6's apparent `bm25_rag > oracle_1gold_2dist` inversion came from multi-gold retrieval on high-exposure dishes rather than an oracle defect.

## 4. Paired differences (`routed_learned` minus comparator, cluster-by-dish mean across seeds 0–2)

- `routed_learned - bm25_rag` (gen): **`-0.0375 ± 0.0071`** (`[-0.0425, -0.0294]`)
- `routed_learned - dense_small` (cloze / gen): `-0.0075 ± 0.0136` / `-0.0071 ± 0.0089`
- `routed_learned - dense_large` (cloze / gen): `+0.0058 ± 0.0040` / `+0.0021 ± 0.0036`
- `routed_learned - routed_hash` (cloze / gen): `-0.0010 ± 0.0141` / `+0.0052 ± 0.0159`
- `routed_learned - routed_random` (cloze / gen): `-0.0127 ± 0.0100` / `-0.0069 ± 0.0017`

## 5. Honest dev-phase observations (L0)

1. **External BM25 RAG clearly wins** on synthetic seen-fact recall at the `4M`-token budget (`0.0723` vs `0.030–0.042` parametric generative QA, `+3.75 pp` over `routed_learned`) with zero `dev_unseen` leakage.
2. **Learned routing does not beat dense or non-learned routing controls** on `4M`-token synthetic recall (`routed_learned` cloze `0.0460` vs `dense_small` `0.0535`, `routed_hash` `0.0471`, `routed_random` `0.0587`), though it slightly exceeds the undertrained `dense_large` (`0.0402`) on all 3 seeds (`+0.0058 ± 0.0040`).
3. **Document-granular packing (D2)** lowered pretrain loss (`~0.38 → 0.28–0.34`, `0–1` spikes) and lifted `dense_small` (`b32: 0.080 → 0.089`) and `routed_random` (`cloze: 0.0517 → 0.0587`, `b32 = 0.102`).
4. **Ablation fix (A2) confirmed:** with common random numbers, `routed_random` ablation delta collapses to `+0.0005 ± 0.0026` (near zero, as expected for unspecialized random routing), whereas `routed_learned` (`+0.0191 ± 0.0012`) and `routed_hash` (`+0.0227 ± 0.0110`) show positive expert-removal loss increases.
5. **Reproducibility:** `all_matched=True` across Step 5, Step 6, and Step 7 (`test_splits_evaluated=False`).
