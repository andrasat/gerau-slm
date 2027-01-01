# SPEC-IMM-WS-OPEN — Zero-Aux Stage-2 Natural Medial-Opener Ablation & Joint Three-Way Consistency

Run contract, written before implementation or fitting. Directly follows
[`SPEC-IMM-WHOLE-S2`](../../experiments/2026-12-31-whole-name-stage2.md)
(`a7abebd`) and
[`SPEC-IMM-WS-INV`](../../experiments/2027-01-01-whitespace-invariance.md)
(`ac8b794`), isolating the single causal factor that worked in
`SPEC-IMM-WS-INV` while removing the non-binding auxiliary passages that
diluted binding capacity and degraded held-out `C, H` transfer.

No change to the [canonical design](2026-12-20-cooking-slm-design.md),
model architecture (`Dense-Small`), locked 12k byte-BPE tokenizer, or sealed
recipe splits. All prior negative and positive findings (`SPEC-IMM-WHOLE`,
`SPEC-IMM-WHOLE-S2`, `SPEC-IMM-WS-INV`) remain preserved untouched.

---

## 1. Question

Retaining the **exact original `SPEC-IMM-WHOLE-S2` Stage-2 binding curriculum
with zero auxiliary passages (`0%` aux)** — branching bit-for-bit from the
locked `step_4096.pt` checkpoints (preserving uniform Stage-1 nucleation,
AdamW optimizer state, and uninterrupted `max_steps=8192` cosine LR) — and
comparing matched Stage-2 arms **with** vs. **without** 50/50 non-colliding
natural medial-opener alternation (`"In time, "` EN / `"Di dalam, "` ID on
the 10 non-opener actor frames), backed by a **complete passage-level BPE
token-ID exposure audit**:

1. Does removing the 10% non-binding auxiliary passages recover full
   `tr_same_last` normal-tokenization convergence (`>= 18/20` 8w) while
   achieving high **joint three-way eight-way consistency** (`normal ∧ matched
   ∧ natural_opener`, all `24/24` prompts per example) on identical examples?
2. Does medial-opener alternation generalize from trained non-colliding openers
   (`"In time, "` / `"Di dalam, "`) to **held-out non-colliding natural medial
   openers** (`"In place, "` EN / `"Di luar, "` ID, never used in Stage-2
   binding) on the exact same 10-frame counterfactual examples?
3. Does removing non-binding auxiliary passages preserve zero-shot novel-name
   performance across the **preserved `SPEC-IMM-WHOLE-S2` Tier C novel-name
   split** (`novel_zs_same_first`, `novel_zs_same_last`, `novel_zs_disjoint`),
   **seen-initial × unseen-suffix** (`seen_init_unseen_suf_*`), and Astra's
   full **480-set `all24_novel_same_last`** (`ch_subset`, `np_subset`,
   `ch_x_np`) — and does opener alternation alone unlock cross-token
   novel-name transfer or confirm that `WHOLE-SCALE` subtoken scaling is next?

---

## 2. Clean 1-Factor Experimental Design (`0%` Auxiliary Passages)

- **Locked Stage-1 checkpoints (bitwise reused from `SPEC-IMM-WHOLE-S2`):**
  - `ctrl_step_4096`: `artifacts/immersion_whole_name_s2/curric_control_8192_s0/step_4096.pt` (`sha256 = 8e0b56759fce2a227d0fa2fad8117837904ed6400feab7940bcb4e892de95d74`)
  - `bind_step_4096`: `artifacts/immersion_whole_name_s2/curric_baseline_8192_s0/step_4096.pt` (`sha256 = 1a4cf3b428663e778d5ef798c3e44d35542efe27518b518248c8c2ed3e65ef12`)
- **Original Stage-2 binding stream (`100%` binding, `0` auxiliary passages):**
  - Exact `SPEC-IMM-WHOLE-S2` `10 × 8 = 80`-actor regular grid (`BGJLMRSTWY ×
    ara, udi, ala, ayu, ori, oni, eda, oki`; `356` `same_last`, `276`
    `same_first`, `2,516` `disjoint` allowed pairs; `1/3 same_first + 1/3
    same_last + 1/3 disjoint`; `actor_freq_ratio <= 1.20`;
    `max_partner_prob <= 0.08`) + `200` 1-token entity keys/lang + `240` open
    targets/lang across all 12 EN & 12 ID actor frames and 4 entity frames/lang.
  - `0` auxiliary passages (`aux_scenes == 0`), `0` duplicate binding scenes,
    `0` zero-shot or forbidden pair leaks, balanced 50/50 slot/order/direction
    (all 8 conditional `p_slot0` cells verified within `[0.485, 0.515]`).
- **Three matched `4,096`-step Stage-2 arms (`4,096 → 8,192`, `32,768` packed
  rows each, identical base binding-scene RNG stream):**

| Arm | Starting `step_4096.pt` | Stage-2 Curriculum (`0%` aux) | Non-Opener Actor Frames (`0..7, 10..11`) |
|---|---|---|---|
| `s2_control_openers` | `ctrl_step_4096` | Disjoint-query control on exact same `10×8` contexts + entity contexts | **50/50** unmodified vs. `"In time, "` (EN) / `"Di dalam, "` (ID) (`ws_opener_actor_rate ≈ 5/12`) |
| `s2_no_openers` | `bind_step_4096` | Original `SPEC-IMM-WHOLE-S2` collision binding (`1/3 sf / sl / dj`), `0%` aux | **0%** added openers (`ws_opener_actor_rate == 0.0`; only native frames `8, 9` open medially) |
| `s2_with_openers` | **Identical `bind_step_4096`** | **Exact same** `0%`-aux collision binding stream (identical actor pairs, targets, frames, slots) | **50/50** unmodified vs. `"In time, "` (EN) / `"Di dalam, "` (ID) (`ws_opener_actor_rate ≈ 5/12`) |

### Complete Passage-Level BPE Token-ID Exposure Audit (Non-Colliding Openers)

Retrospective passage-level BPE token-ID auditing of `SPEC-IMM-WS-INV`
(`ac8b794`) revealed two hidden confounders missed by actor-string checks:
1. `"Now, "` (`[78, 379, 44]`) and `"Kini, "` (`[75, 1242, 44]`) injected
   held-out initial token IDs `78 ('N')` (`14,524` binding + `2,023` aux) and
   `75 ('K')` (`14,702` binding + `1,924` aux) in `s2_ws_equiv`.
2. In `SPEC-IMM-WS-INV`'s `AUX_EQUIV_TEMPLATES`, 4 of 8 templates placed both
   mentions after whitespace/punctuation, so only `7,810/15,536` auxiliary
   passages actually contained the actor's own initial in both sentence-initial
   and medial token form.

To guarantee zero token-ID collisions before running `SPEC-IMM-WS-OPEN`:
- **Training openers (`MEDIAL_OPENER`):** `"In time, "` (`[4730, 1166, 44]`)
  and `"Di dalam, "` (`[68, 105, 436, 44]`).
- **Held-out eval openers (`HELDOUT_OPENER`):** `"In place, "`
  (`[4730, 1299, 44]`) and `"Di luar, "` (`[68, 105, 1295, 44]`).
- All four openers are 100% seen in Stage 1A with **zero** BPE token-ID
  overlap against all 17 seen actor initials (`ABCGHJKLMNPRSTUWY`, both `""`
  and `" "`), all 62 actor subtokens across every tier, all 200 entity keys,
  and all 240 open targets, and zero boundary merges.
- L3 preflight audits **every token ID across all complete training passages**
  (`binding_actor`, `binding_entity`, `background`) and asserts **`0`**
  occurrences of `C, H, N, P, K, U` (both `init_id` and `mid_id`) and **`0`**
  occurrences of held-out novel suffixes across 100% of Stage-2 binding
  passages in every arm.

Prior `SPEC-IMM-WHOLE-S2` `curric_whole_s2_8192` is also scored with the exact
same joint 3-way evaluator as a read-only reference check.

---

## 3. Preserved Novel-Name Splits & Joint Three-Way Evaluation on Identical Examples

Every actor evaluation bank below preserves the exact `SPEC-IMM-WHOLE-S2` and
`SPEC-IMM-WS-INV` splits (zero cross-length suffix leaks across all `278`
Stage 1A actors; exact `42/278` `CHNP` background initial overlap audited:
`CH = 15/278`, `NP = 27/278`):

- **Tier A — Trained grid held-out pairs (`10f` = `20` 8w sets + `2f` native
  openers = `4` 8w sets):** `tr_same_first`, `tr_same_last`, `tr_disjoint`.
- **Tier B — Background-seen zero-shot (`10f` = `20` + `2f` = `4`):**
  `bg_zs_same_first`, `bg_zs_same_last`, `bg_zs_disjoint`.
- **Tier C1 — Seen trained initials × genuinely unseen zero-leak suffixes
  (`BGJLMRSTWY × asa, oma, ali, ado`; `10f` = `20` + `2f` = `4`):**
  `seen_init_unseen_suf_sf`, `seen_init_unseen_suf_sl`,
  `seen_init_unseen_suf_dj`.
- **Tier C2 — Preserved `SPEC-IMM-WHOLE-S2` genuinely background-unseen novel
  names (`CHNP × asa, oma, ali, ado`; `10f` = `20` + `2f` = `4`):**
  `novel_zs_same_first`, `novel_zs_same_last`, `novel_zs_disjoint`.
- **Tier C3 — Full Astra 24-pair novel shared-ending benchmark
  (`all24_novel_same_last`, `480` 8w sets / `3,840` prompts across the 10
  non-opener frames):** reported overall (`480`) and split by `ch_subset`
  (`80`), `np_subset` (`80`), and `ch_x_np` (`320`).
- **Coverage & external regressions:** `u_stage1`, `u_entity`,
  `heldout_1tok_open`, `dbl0_familiar_object`, `heldout_1tok_obj`,
  `SPEC-IMM-R` (`trObj`, `trIng`, `primary`), `SPEC-IMM-S`, `SPEC-IMM-Q`, and
  `Stage A /128`.

### Joint Eight-Way Consistency on Identical Examples (CPU, BOS, no EOS, ties fail)

For every 8-way counterfactual set `s` on the 10 non-opener frames (`0..7,
10..11`), the **exact same 8 prompts** (identical actors, targets, frame,
mention order, value assignment, query direction) are scored under **three
primary surface forms** (plus trained-opener diagnostic):

1. **`normal` (`cross-token`):** unmodified sentence-initial prompt
   (`[init_id, *rest]`).
2. **`matched` (`same-token`):** exact 1-token `seq[0]` `init_id → mid_id`
   swap (`[mid_id, *rest]`).
3. **`opener_heldout` (held-out non-colliding natural medial opener):**
   prepending `"In place, "` (EN) / `"Di luar, "` (ID) — 100% seen tokens,
   zero collision with all 17 actor initials and all actor subtokens, zero
   boundary merges, NEVER used on binding frames in any arm.
4. **`opener_trained` (diagnostic):** prepending `"In time, "` (EN) /
   `"Di dalam, "` (ID) to the exact same 8 prompts.

Per set `s`, we report individual forced & unrestricted top-1 prompts, 4w,
and 8w, **plus joint consistency on identical sets**:
- **`joint_3way_top1_8w`** (primary): set `s` passes ALL `24/24` prompts
  (`normal_8w ∧ matched_8w ∧ opener_heldout_8w`) under unrestricted full-vocab
  top-1 (and `joint_3way_forced_8w` under forced-choice, plus `joint_3way_4w`
  over the `2` query-direction halves per set).
- Pairwise intersections on identical sets: `joint_normal_matched_8w`,
  `joint_normal_opener_8w`, `joint_matched_opener_8w`.
- Diagnostic **`joint_3way_trained_opener_top1_8w`** (`normal_8w ∧ matched_8w
  ∧ opener_trained_8w`) and native `frames 8, 9` (`natural_openers_2f`).

---

## 4. Reconciled Decision Thresholds (Single Source of Truth)

### Reconciliation with Prior Specs (`SPEC-IMM-WHOLE-S2` & `SPEC-IMM-WS-INV`)

During review of `SPEC-IMM-WS-INV` (`ac8b794`), we noted a spec-vs-script
threshold mismatch: the markdown spec listed Criterion 1 as
`cross_10f >= 18/20` and `same_10f - std >= +10/20`, and Criterion 2 as
`ch_aligned delta >= +15/80`, whereas `scripts/immersion_ws_invariance.py`
checked `cross_10f >= 18/20, same_10f >= 15/20, delta >= +8` and `ch_aligned
>= 8/80, delta >= +8, ch > np + 4` (neither variant altered `SPEC-IMM-WS-INV`'s
verdict: both Criteria 1 and 2 were `False`).

In `SPEC-IMM-WS-OPEN`, **every threshold below is defined identically in this
spec AND in `DECISION_THRESHOLDS` inside `scripts/immersion_ws_opener.py`
(asserted by L1 tests)**, reconciled directly with `SPEC-IMM-WHOLE-S2` Rule 1
(`>= 75%` / `18/24` 8w, `<= 2` regression on `tr_disjoint`/`u_entity`, `<= 4`
regression on `Stage A`/`SPEC-IMM-S`) and `SPEC-IMM-WS-INV` Criterion 1
(`>= 18/20` `normal` 8w and `>= +10/20` lift over no-openers):

1. **`rule1_trained_joint_ws_invariance`** (primary ablation gate):
   - `s2_with_openers` `tr_same_last` `normal` (`cross-token`) unrestricted
     8w **`>= 18/20` (`90%`)** (matching original `SPEC-IMM-WS-INV` Crit 1),
   - `s2_with_openers` `tr_same_last` **`joint_3way_top1_8w`** (`normal ∧
     matched ∧ opener_heldout`, `24/24` prompts per set) **`>= 15/20` (`75%`)**
     (matching `SPEC-IMM-WHOLE-S2` Rule 1's `75%` 8w bar),
   - `s2_with_openers` beats `s2_no_openers` by **`>= +10/20`** on BOTH
     `tr_same_last` `matched` 8w AND `tr_same_last` `joint_3way_top1_8w`
     (matching original `SPEC-IMM-WS-INV` Crit 1's `+10/20` delta),
   - No regression `> 2/20` on `tr_same_first` or `tr_disjoint`
     `joint_3way_top1_8w`, no regression `> 2/16` on `u_entity` 8w, and no
     regression `> 4` prompts on `Stage A /128` or `SPEC-IMM-S` word order
     (`en_verb + en_color` or `id_verb + id_color`) vs `s2_no_openers`
     (matching `SPEC-IMM-WHOLE-S2` Rule 2's regression guard).
2. **`rule2_novel_preservation`** (zero-aux preservation gate):
   - On `all24_novel_same_last`, `s2_with_openers` retains **`>= 80%`** of
     `s2_no_openers`'s unrestricted top-1 prompt accuracy under `matched`
     (`same-token`), does not regress by `> 2` sets on `joint_3way_top1_8w`
     vs `s2_no_openers`, and beats `s2_control_openers` (`0/480` control) on
     `matched` top-1 prompts and 8w sets.
   - Preserves all 3 `SPEC-IMM-WHOLE-S2` Tier C novel banks
     (`novel_zs_same_first`, `novel_zs_same_last`, `novel_zs_disjoint`) with
     full forced + top-1 + joint 3-way reporting.
3. **`rule3_novel_cross_token_transfer`** (`WHOLE-SCALE` diagnostic gate):
   - Tests whether opener alternation alone (without scaling initial diversity
     beyond 10 initials) lifts `all24_novel_same_last` `normal` (`cross-token`)
     8w OR `joint_3way_top1_8w` by **`>= +24/480` (`+5.0 pp` of complete sets)**
     over `s2_no_openers`.

---

## 5. Verification Ladder

- **L1/L2 (`tests/spec_immersion_ws_opener.py`):** verify exact threshold parity
  with `DECISION_THRESHOLDS`, zero-merge held-out opener concatenation across
  all 10 non-opener frames, joint 3-way 8w scoring logic (exact conjunction of
  `normal ∧ matched ∧ opener_heldout` on identical sets, ties fail), preserved
  `novel_zs_*` + `seen_init_unseen_suf_*` + `all24` splits, `aux_scenes == 0`,
  and identical base scene streams between `s2_no_openers` and `s2_with_openers`.
- **L3 (preflight):** finite audit over all `3 × 32,768` Stage-2 packed rows
  and locked `step_4096.pt` SHA-256 verification.
- **L0 (dev-only):** stored locally in `artifacts/immersion_ws_opener/`
  (gitignored).
