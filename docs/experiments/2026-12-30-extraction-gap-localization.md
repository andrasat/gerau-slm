# Extraction Gap, SFT Retention, and RAG `cook_time` EN Localization (L0, dev-only)

Date: 2026-12-30
Status: Complete (zero pretraining; eval-only + controlled SFT-LR sweep on existing saved checkpoints; `test_splits_evaluated=False`).
Follows Step 1 of `docs/reviews/2026-12-30-research-assessment.md`.
Artifact (git-ignored): `artifacts/capacity_pilot/extraction_gap_localization.json` (`122.8s` dev-only on Apple M4 Pro).
Target checkpoints (SHA-256 verified):
- `artifacts/capacity_pilot/dense_small/stage1a_L150_occ128/seed_0/{ckpt_pretrain.pt,ckpt_post_sft.pt}`
- `artifacts/capacity_pilot/dense_small/stage1a_L300_occ64/seed_0/{ckpt_pretrain.pt,ckpt_post_sft.pt}`
- `artifacts/capacity_pilot/dense_small/stage1a_L600_occ32/seed_0/ckpt_pretrain.pt`
- `artifacts/step6/synthetic/dense_small/seed_0/ckpt_rag_sft.pt`

---

## Diagnostic A — 9-Rung Prompt-Bridge Localization (`dev_seen`, `N=192`, seed `0`)

Holding the `24` `dev_seen` dishes (`192` probes) and candidate pool scoring fixed while changing only the prompt format:

| Rung | `L=150@128` `pre_sft` | `L=150@128` `post_sft` | `L=300@64` `pre_sft` | `L=300@64` `post_sft` |
| --- | ---: | ---: | ---: | ---: |
| `r1` Exact pretrain prefix-0 (no EOS) | **`91.67%`** (`+6.57`) | **`91.15%`** (`+5.41`) | **`90.62%`** (`+4.83`) | **`87.50%`** (`+3.53`) |
| `r2` Exact pretrain prefix-0 (**with EOS**) | `91.67%` (`+6.39`) | `88.54%` (`+5.03`) | `91.67%` (`+4.71`) | `85.42%` (`+3.33`) |
| `r3` Exact pretrain **template-1** (no EOS) | `92.19%` (`+6.17`) | `90.10%` (`+4.93`) | `90.62%` (`+4.67`) | `90.10%` (`+3.64`) |
| **`r4` Dish-only prefix (earlier facts & exact slot removed)** | **`21.35%`** (`-3.19`) | **`29.17%`** (`-2.35`) | **`17.71%`** (`-3.32`) | **`19.27%`** (`-2.77`) |
| `r5` Neutral unseen declarative (`"Ingredient A of X is "`) | `9.90%` (`-3.86`) | `11.46%` (`-2.90`) | `8.33%` (`-4.61`) | `8.33%` (`-3.62`) |
| `r6` **SFT-seen** question template (cloze, with EOS) | `3.12%` (`-5.76`) | **`15.62%`** (`-2.20`) | `3.12%` (`-6.34`) | **`15.10%`** (`-2.80`) |
| `r7` **Held-out dev** question template (cloze, with EOS) | `3.12%` (`-5.72`) | `14.58%` (`-2.49`) | `3.12%` (`-5.83`) | `11.46%` (`-2.85`) |
| `r8` SFT-seen question template (greedy gen) | `0.00%` (`eos=0.70`) | `9.38%` (`eos=1.00`) | `0.00%` (`eos=0.20`) | `8.85%` (`eos=1.00`) |
| `r9` Held-out dev question template (greedy gen) | `0.00%` (`eos=0.58`) | `8.85%` (`eos=1.00`) | `0.00%` (`eos=0.19`) | `4.69%` (`eos=0.99`) |

### Key Localization Findings (L0)
1. **The massive `-62` to `-73 pp` cliff happens at `r1/r3 → r4` (breaking the verbatim pretraining slot pattern), NOT at EOS (`r1 → r2`), NOT at template paraphrase (`r6 → r7`), and NOT primarily at decoding (`r7 → r9`).**
   - On `L=150@128` `pre_sft`, `r1 → r2` (adding EOS) flips `0/192` answers (`ret=176, lost=0`), and `r1 → r3` (switching between the 2 pretraining templates) retains `172/176` (`92.2%`).
   - Removing earlier facts and changing the exact pretraining slot wording (`r1 → r4`, e.g., `"combine {amount_a} of "` → `"combine some "`) drops `pre_sft` accuracy from `91.67% → 21.35%` (`ret=40, lost=136`) — even on `ingredient_a` alone (`97.9% → 22.9%`).
   - Thus, **`~62–70 pp` of the `91%` direct-completion score is brittle verbatim-template continuation**, while **`~15–29%` (`5–9×` chance) is phrasing-independent entity-attribute recall**.
2. **SFT-template vs held-out dev-template shift is modest (`r6 → r7`):** `15.62% → 14.58%` (`-1.0 pp`) on `L=150` and `15.10% → 11.46%` (`-3.6 pp`) on `L=300`. On `L=150` `post_sft`, `ingredient_a` reaches `42%` on `r6` (`sft_q` cloze) and `29%` on `r7` (`dev_q` cloze).
3. **Greedy generation vs cloze (`r6 → r8`, `r7 → r9`):** drops `15.6% → 9.4%` (`-6.2 pp`) and `14.6% → 8.9%` (`-5.7 pp`) at `100%` EOS compliance.

---

## Diagnostic B — Controlled SFT-LR Retention Test on `L=600@32`

Starting from the **exact same saved** `L=600@32` `ckpt_pretrain.pt` (`pre_sft direct = 72.92%`, `margin = +0.71`), running 4 SFT epochs on the `384` SFT pairs:

| SFT LR | `dev_seen` QA LM loss | `post_sft direct` (`ret / gain / lost / wrong`) | `sft_q` cloze | `dev_q` cloze | `dev_q` gen (`EOS`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `3e-5` | `1.898` | **`67.71%`** (`126 / 4 / 14 / 48`) | `5.73%` | `6.25%` | `2.60%` (`1.00`) |
| `1e-4` | `1.634` | **`54.17%`** (`100 / 4 / 40 / 48`) | **`9.38%`** | `7.81%` | `4.17%` (`1.00`) |
| `3e-4` | **`1.623`** | **`29.17%`** (`50 / 6 / 90 / 46`) | `7.29%` | **`9.90%`** | **`6.25%`** (`1.00`) |
| `1e-3` | `1.859` | **`4.17%`** (`8 / 0 / 132 / 52`) | `4.17%` | `4.17%` | `2.60%` (`1.00`) |

- **Confirmed monotonically:** higher SFT LR progressively overwrites pretraining continuations (`72.9% → 67.7% → 54.2% → 29.2% → 4.2%`), while `lr=3e-4` trades away `90/140` stored continuations to gain `+2.1 pp` in `dev_q` cloze/gen over `lr=1e-4`.

---

## Diagnostic C — Step 6 RAG `cook_time` EN (`0/200`) Raw Prediction Inspection

On post-fix Step 6 `dense_small/seed_0/ckpt_rag_sft.pt`, first `50` `dev_seen` probes under `answer_only` (`Context:\n[1] <bare gold answer>\n\nQuestion: ...`):

| Slice | `dev` template exact | `sft` template exact | EOS rate | Unit breakdown on `dev` template | Top `dev` predictions |
| --- | ---: | ---: | ---: | --- | --- |
| `cook_time` EN | **`0 / 50`** | `3 / 50` | `1.00` | **`menit`: `22`**, **`other` (ingredients!): `28`**, **`minutes`: `0`** | `'64 menit'` (6), `'velroot'` (6), `'59 menit'` (3), `'dorherb'` (3), `'54 menit'` (3) |
| `cook_time` ID | `1 / 50` | `3 / 50` | `1.00` | `menit`: `37`, `C`: `7`, `other`: `6` | `'59 menit'` (5), `'51 menit'` (5), `'52 menit'` (4), `'dorherb'` (3), `'69 menit'` (3) |

**Root cause of `0/200` on EN `cook_time` (two concrete prompt-prefix collisions):**
1. **Unseen `"What is..."` collision:** dev template `"What is the cooking time for {dish}? "` starts with `"What is "` — in SFT, `"What is ..."` appeared **only** for `ingredient_a` and `ingredient_b` (`"What is ingredient A/B in {dish}? "`), never `cook_time` (`"How long does..."` / `"How many minutes..."`). So `28/50` (`56%`) of EN `cook_time` predictions emitted an **invented ingredient word** (`"dorherb"`, `"velroot"`).
2. **Unseen `"Tell me how long..."` language slip:** the second dev template `"Tell me how long {dish} cooks: "` never appeared in SFT and elicited Indonesian **`"<num> menit"`** (`22/50 = 44%`).
3. Switching the **same** `answer_only` probes to the SFT template (`"How long does {dish} take to cook? "`) immediately restored `"minutes"` output (`' 51 minutes'`, `' 52 minutes'`, `' 62 minutes'`), though the generator still mostly emitted memorized number priors (`51`/`52`) instead of copying the bare number from `[1]`.
