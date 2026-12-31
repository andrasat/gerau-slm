# SPEC-IMM-WHOLE — Controlled curriculum for whole-name BPE discrimination (seed-0 screen)

- **Spec:** [`docs/superpowers/specs/2026-12-31-whole-name-curriculum.md`](../superpowers/specs/2026-12-31-whole-name-curriculum.md)
- **Script:** [`scripts/immersion_whole_name.py`](../../scripts/immersion_whole_name.py)
- **Tests:** [`tests/spec_immersion_whole_name.py`](../../tests/spec_immersion_whole_name.py) (`4 passed`)
- **Verification levels:**
  - **L1/L2:** `tests/spec_immersion_whole_name.py` (forced + unrestricted top-1 + tie-failure + complete 4-way/8-way counterfactual scorer, 24-frame actor-key parser, 3-way matched packing with zero leaks & balanced collisions, deterministic Hypothesis property check — no counterexample found).
  - **L3:** finite preflight audit over all `3 × 65,536` packed rows (`artifacts/immersion_whole_name/preflight_s0.json`), auditing slot unpredictability, zero duplicates, zero leaks, and decoded `(same_first, same_last, disjoint)` proportions overall and per stage.
  - **L0 (empirical, dev-only):** Apple M4 Pro MPS float32 training (`39m48s` total for 3 arms × 8,192 steps, bit-for-bit identical `step_0` init, identical single 8,192-step cosine LR curve, identical `15,966,352` supervised tokens and frame exposure), CPU BOS evaluation (no EOS, ties fail). Single-seed screen; does not establish multi-seed replication or target Ryzen CPU throughput.

## Question & design

Following Astra's [`SPEC-IMM-MECH`](2026-12-31-query-routing.md) (`4f29740`) falsification of whole-name matching in `SPEC-IMM-CURRIC` (`curric_bind_8192` collapsed on shared-last-token `Rara/Sara`, `flat_bind_8192` collapsed on shared-first-token `Raka/Rani`), we tested whether explicitly introducing balanced BPE collisions (`1/3 same_first`, `1/3 same_last`, `1/3 disjoint`) forces whole-name discrimination under **exact 3-way matched budget, initialization, LR curve, frame exposure, and supervised token counts**:
1. **`curric_control_8192`:** Collision-balanced `(e1, e2)` contexts, disjoint query key from same BPE-length bucket, independent 50/50 value.
2. **`curric_baseline_8192`:** Existing 2-stage developmental curriculum with uniform random non-forbidden actor pairs from the exact same pools.
3. **`curric_whole_8192`:** Balanced `1/3 same_first + 1/3 same_last + 1/3 disjoint` non-forbidden actor pairs in **both** Stage 1 (`0→4,096`) and Stage 2 (`4,096→8,192`).

All `12` evaluation binding banks use **16 complete 8-row counterfactual sets (`128` prompts = `32` four-way sets = `16` eight-way sets; `64 EN + 64 ID`, balanced both query directions)**, reporting both forced-choice and unrestricted full-vocabulary top-1. All `12` trained-actor eval pairs (incl. `Rara/Sara`) are strictly excluded from training co-occurrence, and all `12` zero-shot actors (incl. `Mira/Raka/Rani/Sekar` and `Kira/Jaka/Yani/Lia/Nia/Miko/Kiki/Jason`) never appear anywhere in training.

### L3 preflight verification (`preflight_s0.json`)

| Check (over `65,536` packed rows per arm) | `curric_control_8192` | `curric_baseline_8192` | `curric_whole_8192` |
|---|---:|---:|---:|
| Supervised tokens | `15,966,352` | `15,966,352` (exact) | `15,966,352` (exact) |
| Unique scenes (`Stage 1 / Stage 2`, `duplicates`) | `314,864` (`161,504 / 153,360`, `0`) | `314,864` (`0` dupes) | `314,864` (`0` dupes) |
| Zero-shot actor / forbidden-pair leaks | `0 / 0` | `0 / 0` | `0 / 0` |
| Stage-1 decoded `(same_first / same_last / disjoint)` | `33.3% / 33.4% / 33.3%` | `5.6% / 5.1% / 89.3%` | `33.3% / 33.4% / 33.3%` |
| Stage-2 decoded `(same_first / same_last / disjoint)` | `33.4% / 33.4% / 33.2%` | `6.4% / 0.7% / 92.5%` | `33.4% / 33.4% / 33.2%` |
| Overall `p_slot0` / `p_same_as_prev` | `0.4991 / 0.4987` | `0.5001 / 0.4982` | `0.5001 / 0.4982` |
| All 8 `(prev_slot, prev_lang, prev_key_type)` cells | `[0.4953, 0.5063]` | `[0.4960, 0.5015]` | `[0.4960, 0.5026]` |
| Balanced query direction (`p_lex0_queried`, whole S1/S2) | — (disjoint query) | `[0.4926, 0.5037]` | `[0.4990, 0.5034]` |

## Results at Step 8,192 (seed 0, CPU BOS, L0 dev-only)

Every cell below is `forced / top-1` prompts out of `128`, with complete `4-way (/32)` and complete `8-way counterfactual sets (/16)` for unrestricted top-1 (forced 8-way in parentheses where different). Zero ties across all banks.

| Bank (`128` prompts = `32` fours = `16` eights) | `curric_control_8192` | `curric_baseline_8192` | `curric_whole_8192` |
|---|---:|---:|---:|
| **`tr_same_first`** (trained held-out pairs) | `64 / 64` (`0` 4w, `0` 8w) | `105 / 105` (`17` 4w, **`8`** 8w; EN `4`, ID `4`, `nll=0.547`) | `64 / 64` (`1` 4w, `0` 8w, `nll=0.864`) |
| **`tr_same_last`** (trained held-out, incl. `Rara/Sara`) | `65 / 65` (`0` 4w, `0` 8w) | `79 / 79` (`8` 4w, **`4`** 8w; EN `2`, ID `2`, `nll=1.337`) | `64 / 64` (`0` 4w, `0` 8w, `nll=0.809`) |
| **`tr_disjoint`** (trained held-out pairs) | `64 / 64` (`0` 4w, `0` 8w) | **`128 / 128` (`32` 4w, `16` 8w; EN `8`, ID `8`, `nll=0.004`)** | `65 / 65` (`0` 4w, `0` 8w, `nll=0.755`) |
| **`zs_same_first`** (zero-shot, incl. `Raka/Rani`) | `66 / 66` (`1` 4w, `0` 8w) | `110 / 108` (`20` 4w, **`9`** 8w [f:`10`]; EN `4`, ID `5`) | `66 / 66` (`0` 4w, `0` 8w, `nll=0.888`) |
| **`zs_same_last`** (`Kira/Mira`, `Jaka/Raka`, `Rani/Yani`, `Lia/Nia`) | `64 / 64` (`0` 4w, `0` 8w) | **`64 / 62` (`1` 4w, `0` 8w; `nll=2.746`, `s0=15, s1=47`)** | `65 / 65` (`1` 4w, `0` 8w, `nll=0.895`) |
| **`zs_disjoint`** (zero-shot actors) | `64 / 64` (`1` 4w, `0` 8w) | `113 / 110` (`21` 4w, **`7`** 8w [f:`8`]; EN `3`, ID `4`) | `63 / 63` (`0` 4w, `0` 8w, `nll=0.858`) |
| **`u_stage1`** (unseen Stage-1 scenes) | `61 / 61` (`0` 4w, `0` 8w) | **`128 / 128` (`32` 4w, `16` 8w, `nll=0.007`)** | `75 / 75` (`2` 4w, `1` 8w, `nll=0.725`) |
| **`u_new_actors`** (Stage-2-only actors × 12 frames) | `67 / 67` (`0` 4w, `0` 8w) | **`123 / 123` (`28` 4w, `13` 8w, `nll=0.126`)** | `67 / 67` (`0` 4w, `0` 8w, `nll=0.798`) |
| **`u_entity`** (200 1-tok entity keys × 4 frames) | `64 / 64` (`0` 4w, `0` 8w) | **`128 / 128` (`32` 4w, `16` 8w, `nll=0.008`)** | `65 / 65` (`0` 4w, `0` 8w, `nll=0.806`) |
| **`heldout_1tok_open`** (`cup/bowl/plate/pan × open`) | `63 / 63` (`0` 4w, `0` 8w) | **`125 / 125` (`30` 4w, `14` 8w, `nll=0.101`)** | `63 / 63` (`0` 4w, `0` 8w, `nll=0.928`) |
| **`dbl0_familiar_object`** (`EVAL_ACTORS × EVAL_OBJECTS`) | `62 / 13` (`0` 8w, `m=0.137`) | `83 / 44` (`0` 8w [f:`1`], `m=0.315`) | `62 / 43` (`0` 8w, **`m=0.437`**, `top2=27`) |
| **`heldout_1tok_obj`** (`cup/bowl/plate/pan × EVAL_OBJECTS`) | `64 / 23` (`0` 8w, `m=0.203`) | **`94 / 76` (`7` 4w, `2` 8w [f:`4`], `m=0.606`)** | `66 / 44` (`0` 8w, `m=0.476`, `top2=22`) |

### External regressions & novel-wording transfer (step 8,192)

| Arm (`mean_loss` / `final16`) | `trObj` (`/64`, `4w/32`) | `trIng` (`/32`, `4w/16`) | `SPEC-IMM-R` `h2` (`/208`) | Stage A fresh (`/128`, EN / ID) | `SPEC-IMM-S` order EN (`v,c`) / ID (`v,c`) | `SPEC-IMM-Q` (`copy` / `retr` / `4w`) |
|---|---:|---:|---:|---:|---|---|
| `curric_control_8192` (`0.8069 / 0.6966`) | `8` (`0`) | `6` (`0`) | `22` | `27/128` (`13 / 14`) | `32, 31` / `29, 21` | `2 / 1 / 0` |
| `curric_baseline_8192` (`0.7564 / 0.6241`) | `4` (`0`) | **`15` (`5`)** | `29` | `23/128` (`9 / 14`) | `29, 30` / `29, 24` | `1 / 2 / 0` |
| `curric_whole_8192` (`0.7520 / 0.6247`) | `8` (`0`) | `7` (`0`) | `28` | `22/128` (`8 / 14`) | `28, 28` / `30, 24` | `2 / 0 / 0` |

- **Predeclared decision rules:** **`rule1_trained_whole_name = False`**, **`rule2_zeroshot_trigger_multiseed = False`** (`tr_min_8w_whole_vs_base = [0, 4]`, `zs_min_8w_whole_vs_base_vs_ctrl = [0, 0, 0]`, `no_external_regression = True`). Multi-seed replication is **not** triggered for simultaneous Stage-1 + Stage-2 collision pressure from step 0.

## Mechanistic diagnosis: the Shortcut-Blocking Nucleation Barrier

Comparing the step-by-step NLL trajectory of `curric_baseline_8192` vs `curric_whole_8192` isolates a striking second phase-transition barrier:

| Step | `curric_baseline_8192`: `uS1` top-1 (`8w`, `nll`) | `curric_baseline_8192`: `trSF / trSL / trDJ` NLL | `curric_whole_8192`: `uS1` top-1 (`8w`, `nll`) | `curric_whole_8192`: `trSF / trSL / trDJ` NLL |
|---:|---:|---|---:|---|
| 1,024 | `53` (`0`, `2.054`) | `2.283 / 2.100 / 1.948` | `56` (`0`, `2.148`) | `2.361 / 2.020 / 1.979` |
| 2,048 | `64` (`0`, `1.586`) | `1.861 / 1.771 / 1.499` | `64` (`0`, `1.489`) | `1.525 / 1.554 / 1.497` |
| **3,072** | **`123` (`14`, `0.162`)** | **`0.727 / 1.585 / 0.230`** | `65` (`0`, `1.309`) | `1.234 / 1.316 / 1.280` |
| 4,096 | `126` (`14`, `0.112`) | `0.785 / 1.947 / 0.120` | `76` (`0`, `0.987`) | `1.405 / 1.208 / 1.122` |
| 6,144 | `126` (`15`, `0.043`) | `0.658 / 1.576 / 0.092` | `71` (`0`, `0.814`) | `0.980 / 0.958 / 0.976` |
| **8,192** | **`128` (`16`, `0.007`)** | **`0.547 / 1.337 / 0.004`** | `75` (`1`, `0.725`) | `0.864 / 0.809 / 0.755` |

1. **`curric_baseline_8192` cleanly reproduces and generalizes Astra's `4f29740` shortcut diagnosis:** Across 12 balanced-query banks, uniform-pair curriculum solves `tr_disjoint` (`128/128`, `16/16` 8w), `u_stage1` (`128/128`, `16/16` 8w), `u_entity` (`128/128`, `16/16` 8w), and `heldout_1tok_open` (`125/128`, `14/16` 8w) at near-100% unrestricted top-1, and even lifts novel cooking-ingredient pairs to `15/32 (5/16 4w)` — **yet collapses on `zs_same_last` (`62/128`, `0/16` 8w, `nll=2.746`, defaulting to recency `s0=15, s1=47`) and drops sharply on `tr_same_last` (`79/128`, `4/16` 8w, `nll=1.337`)**. Its Stage-1 nucleation at step `2,048 → 3,072` relied on a single-subtoken (predominantly last-token) induction head that immediately lowered loss on the `~95%` of Stage-1 pairs with distinct last tokens.
2. **Blocking both single-token shortcuts from step 0 blocks Phase-2 nucleation altogether (`curric_whole_8192`):** Placing `33.3% same_first + 33.4% same_last` in Stage 1 made every 1-subtoken induction head fail at chance on a full third of the stream. Rather than nucleating a composite 2-subtoken key circuit from scratch before LR decayed, `curric_whole_8192` stayed in **Phase-1 set-copying** (`top2 = 128/128` on all 10 open-target banks, `m = 0.958–0.986`, and stronger zero-shot OV mass `m = 0.437` on `dbl0_familiar_object`), slowly creeping down to `u_stage1 nll = 0.725` (`75/128`, `1/16` 8w) right at step `8,192` — just above the `ln(2) = 0.693` threshold! Notice also that because Stage 1 never nucleated an induction head, `curric_whole_8192` could not even solve 1-token `u_entity` in Stage 2 (`65/128`, `0/16` 8w vs baseline's `128/128`, `16/16` 8w).
3. **Clear next discriminating test (`SPEC-IMM-WHOLE-S2` — Stage-2-only collision pressure):** This mirrors the exact lesson of `SPEC-IMM-OPEN` vs `SPEC-IMM-CURRIC`! Instead of blocking nucleation at step 0, **nucleate first in Stage 1 (`0→4,096`, uniform pairs as in `curric_baseline_8192`, hitting `126/128` by step 4,096) and introduce `1/3 same_first + 1/3 same_last + 1/3 disjoint` ONLY in Stage 2 (`4,096→8,192`, or Stage 2 + Stage 3)** — testing whether an already-nucleated induction circuit can recruit a second subtoken head to achieve whole-name discrimination without getting trapped in Phase 1.

## Local artifacts (gitignored)

| Arm | `step_8192.pt` SHA-256 |
|---|---|
| `curric_control_8192_s0` | `b0d1d0c30a226e3da8c50a9278a42f9021c4c7720473d30b6b5a24f0267b9b6a` |
| `curric_baseline_8192_s0` | `e2218f1d1a9edc1b99931f57a72adf92264fd7b04b0fcac8be63bc2cf8a15b4a` |
| `curric_whole_8192_s0` | `ebd1dcad441eb04c52996ec054b9142fe673f35dc97ac7ead439e3ed2c74a575` |
