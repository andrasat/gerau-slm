# `SPEC-RAG-LADDER-1` — Synthetic RAG Extraction Ladder Diagnostic (L0, dev-only)

Date: 2026-12-30
Status: Complete (eval-only, zero retraining, `dev_seen` only; `test_splits_evaluated=False`).
Code: `src/slm/rag_ladder.py`, `tests/spec_rag_ladder.py` (`19 passed in 0.69s`), `scripts/rag_ladder_eval.py`.
Artifact: `artifacts/rag_ladder/synthetic_dev_ladder.json` (git-ignored).
Target checkpoints: post-fix Step 6 `artifacts/step6/synthetic/dense_small/seed_{0,1,2}/ckpt_rag_sft.pt` (SHA-256 verified against `run_summary.json` before loading).
Parity check: **`step6_parity_ok=True`** — `bm25_top3` reproduced Step 6 `dev_seen` `bm25_rag` counts exactly (`seed 0: 139/139`, `seed 1: 116/116`, `seed 2: 92/92`).

---

## Headline Results (`dev_seen`, `N=1,600` per seed; 3-seed mean ± SD `ddof=1`, never pooled)

| Condition | Mean Prompt Tok | `gold_drop` | `ans_present` | **3-seed Mean Acc** | `ct_strict` | `ct_neutral` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `answer_only` | `27.4` | `0.0000` | `1.0000` | **`8.83% ± 0.97%`** | `1.58%` | `2.50%` |
| `kv_line` | `31.3` | `0.0000` | `1.0000` | **`8.96% ± 1.39%`** | `1.67%` | `2.42%` |
| `single_sentence` | `50.2` | `0.0000` | `0.9169` | `8.44% ± 1.27%` | `1.33%` | `2.00%` |
| `single_recipe` | `69.4` | `0.0000` | `0.9169` | `8.17% ± 1.84%` | `1.42%` | `1.83%` |
| `recipe_plus_2dist_pos1` | `157.1` | `0.0000` | `0.9175` | `6.60% ± 1.65%` | `1.58%` | `2.08%` |
| `recipe_plus_2dist_pos2` | `157.1` | `0.0000` | `0.9175` | `6.96% ± 1.60%` | `1.33%` | `1.75%` |
| `recipe_plus_2dist_pos3` | `157.1` | `0.0000` | `0.9175` | **`7.31% ± 1.78%`** | `1.83%` | `2.33%` |
| `bm25_top3` | `163.3` | `0.0000` | `0.9169` | **`7.23% ± 1.47%`** | `1.58%` | `2.00%` |

*(Per-seed `answer_only`: `9.94% / 8.44% / 8.13%`; `bm25_top3`: `8.69% / 7.25% / 5.75%`. `recipe_plus_2dist_*` used `max_context_tokens=192` so zero gold recipes were truncated; `bm25_top3` used Step 6's default `max_context_tokens=144, max_context_item_tokens=48`. All timings are `dev-only` on Apple M4 Pro: `9.5–19.3s` per condition.)*

---

## Error Breakdown (`error_breakdown["correct"] == overall["correct"]` asserted on all 24 rows)

| Condition (seed range, `/1,600`) | `ungrounded_hallucination` | `right_unit_wrong_number` | `copied_from_distractor` | `copied_from_gold_wrong_span` | `exact_number_wrong_unit` | `empty` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `answer_only` | `914–1,027` | `415–547` | `0` | `0–5` | `1–6` | `0–22` |
| `kv_line` | `913–1,063` | `386–539` | `0` | `0–3` | `0–5` | `0–23` |
| `single_recipe` | `893–1,042` | `415–531` | `0` | `15–77` | `0–3` | `0–5` |
| `recipe_plus_2dist_pos1` | `880–915` | `432–516` | `70–153` | `6–49` | `0–3` | `0` |
| `recipe_plus_2dist_pos3` | `866–893` | `439–512` | `76–156` | `10–48` | `0–4` | `0–1` |
| `bm25_top3` | `884–957` | `444–526` | `37–83` | `15–70` | `0–4` | `0` |

---

## Key Empirical Findings (L0)

1. **The bottleneck is overwhelmingly failure to copy from context — NOT retrieval, chunking, or distractors:**
   - Even on **`answer_only`** (just `Context:\n[1] <bare answer>\n\nQuestion: ...`), accuracy is only **`8.83%`** (`91.2%` wrong).
   - Full BM25 (`7.23%`) is only **`1.60 pp`** below `answer_only` (`8.83%`) and **`0.94 pp`** below `single_recipe` (`8.17%`).
   - `gold_drop = 0.0000` on all 24 seed×condition rows.
   - `57–64%` of all `answer_only` outputs are `ungrounded_hallucination` (ignoring the bare answer in context) and `26–34%` are `right_unit_wrong_number` (emitting the right unit with a guessed number prior).
2. **`cook_time` EN scored `0.00%` (`0/200`) in ALL 3 seeds × ALL 8 conditions** — even on `answer_only` (`[1] 41 minutes`). Language-neutral `cook_time` EN only reached `0.5–3.0%` on `answer_only`.
3. **Clean recency effect on `recipe_plus_2dist`:** `pos1 (6.60%) < pos2 (6.96%) < pos3 (7.31%)` on 3-seed mean (`pos3` highest in every single seed). Placing the top retrieved chunk **last** (closest to the question) helps slightly.
4. **Distractor copying is measurable and real:** `37–83` probes (`2.3–5.2%`) on `bm25_top3` and `70–156` (`4.4–9.8%`) on `recipe_plus_2dist` copied directly from a distractor instead of gold.
5. **Partial prefix copying persists even on `answer_only`/`kv_line`:** seed 0 matches the gold 3-char prefix on `54.4%` (`answer_only`) / `59.7%` (`kv_line`) of wrong `ingredient_a` predictions, vs `9.3–9.7%` on seed 2 — matching the BPE boundary structure found earlier.

## Implications (informs next step)
- **Do not invest in vector RAG yet.** Better retrieval can gain at most `~1.6 pp` on the current Step 6 generator.
- **To approach `70%+` extractive RAG accuracy (outside frozen Phase 1), fix the reading/copying curriculum first:** explicit copy-from-context training, language-stratified mixed-context SFT, aligned SFT/dev `cook_time` unit cues, and recency ordering (highest-scoring chunk closest to the question).
- **Next Phase 1 step:** `T4` natural pipeline fixes (`B1–B7, B9, B10`) + `SPEC-NAT-GOLD-1` (unblocked by Decision `D1`), or `SPEC-CAP-1` Stage 1A/1B capacity pilot.
