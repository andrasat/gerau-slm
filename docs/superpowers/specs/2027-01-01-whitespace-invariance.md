# SPEC-IMM-WS-INV — Separating same-token identity matching from cross-token whitespace invariance

Run contract, written before implementation or fitting. Follows
[`SPEC-IMM-WHOLE-S2`](../../experiments/2026-12-31-whole-name-stage2.md)
(`a7abebd`) and Astra's independent whitespace-swap finding on the saved S2
checkpoint: replacing ONLY the sentence-initial actor token with its
space-prefixed equivalent across all 24 novel shared-ending partnerships and
10 non-opener bilingual frames lifted `curric_whole_s2_8192` unrestricted
top-1 from `45.2% → 62.8%` and complete eight-way consistency from
`4/480 → 116/480` without retraining, while trained `tr_same_last` collapsed
from `20/20 → 1/20` eight-way sets under the same swap.

No change to the [canonical design](2026-12-20-cooking-slm-design.md),
model architecture (`Dense-Small`), locked 12k byte-BPE tokenizer, or sealed
recipe splits. All prior findings (`SPEC-IMM-WHOLE`, `SPEC-IMM-WHOLE-S2`)
remain preserved untouched.

## Question

Before scaling Stage-2 subtoken diversity (`WHOLE-SCALE`), cleanly separate
**same-token identity matching (`mid_id == mid_id`)** from **cross-token
whitespace invariance (`init_id ↔ mid_id`)** under the locked byte-BPE
tokenizer:
1. Auditing exact Stage 1A background initial-token overlap (`42/278` actors
   for `CHNP`: `C=8, H=7, N=14, P=13`) and cross-length suffix zero-leakage
   across all `278` Stage 1A actors of all BPE lengths (`1, 2, 3, 4+`), how
   much of the S2 zero-shot gap is **same-token identity failure** vs
   **cross-token whitespace mismatch**?
2. Branching bit-for-bit from `SPEC-IMM-WHOLE-S2`'s locked `step_4096.pt`
   nucleated Stage-1 state, does a controlled Stage-2 arm (`s2_ws_equiv`)
   that explicitly teaches equivalence between sentence-initial (`"X"`) and
   medial (`" X"`) representations via:
   - **50/50 sentence-initial vs. natural medial-opener (`"Now, "` / `"Kini, "`)
     alternation** on Stage-2 binding scenes (`80`-actor `10×8` grid), and
   - **Non-binding coreferential initial↔medial auxiliary restatements**
     (`~10%` of Stage-2 stream slots: `"{a} waits. Today, {a} sits."` /
     `"{a} duduk. Kini, {a} berdiri."` over auxiliary suffixes `asi, ese, ile,
     aga` on `BGJLMRSTWY` + aligned held-out initials `C, H`, strictly
     excluding unaligned control initials `N, P` and all eval suffixes
     `asa, oma, ali, ado`),
   (a) eliminate the `20/20 → 1/20` same-token collapse on trained grid pairs,
   (b) close the `cross-token` vs `same-token` gap on **aligned-initial ×
   unseen-suffix** novel names (`C, H × asa, oma, ali, ado` — zero binding
   exposure!), while contrasting cleanly against **unaligned-initial ×
   unseen-suffix** (`N, P × asa, oma, ali, ado` — zero binding and zero
   alignment), and
   (c) preserve bilingual learning and all external regressions (`Stage A /128`,
   `SPEC-IMM-S`, `SPEC-IMM-Q`, `SPEC-IMM-R`)?

## Strictly separated pools & L3 background overlap audit

- **Locked Stage-1 trunk:** exact saved `SPEC-IMM-WHOLE-S2` checkpoints at
  step `4,096`:
  - `curric_baseline_8192_s0/step_4096.pt` (`sha256 = 1a4cf3b428663e778d5ef798c3e44d35542efe27518b518248c8c2ed3e65ef12`)
    shared bit-for-bit (model + AdamW state) by `s2_whole_standard` and
    `s2_ws_equiv`.
  - `curric_control_8192_s0/step_4096.pt` (`sha256 = 8e0b56759fce2a227d0fa2fad8117837904ed6400feab7940bcb4e892de95d74`)
    for `s2_control_ws`.
- **Stage-2 binding pool (`10 × 8 = 80` regular grid, unchanged from `SPEC-IMM-WHOLE-S2`):**
  `BGJLMRSTWY × (ara, udi, ala, ayu, ori, oni, eda, oki)` (`356` allowed
  `same_last`, `276` allowed `same_first`, `2,516` allowed `disjoint` pairs;
  `actor_freq_ratio <= 1.20`, `max_partner_prob <= 0.08`).
- **Auxiliary non-binding orthographic pool (`12 × 4 = 48` names):**
  `BGJLMRSTWYCH × (asi, ese, ile, aga)` — `0` occurrences in Stage 1A
  background, `0` overlap with `GRID_SUFFIXES`, `NOVEL_SUFFIXES`, `BG_ZS`,
  or `IMM_S`, `0` suffix leaks across all `278` Stage 1A actors of all BPE
  lengths.
- **Strictly held-out evaluation tiers (0 occurrences in binding training;
  0 suffix leaks across all 278 Stage 1A actors of ALL BPE lengths for novel
  suffixes `asa, oma, ali, ado`):**
  1. **Trained grid held-out pairs (`tr_same_first`, `tr_same_last`,
     `tr_disjoint`):** `12` pairs inside `S2_GRID`, never co-occurring in
     Stage 1 or Stage 2.
  2. **Seen initials × unseen suffixes (`seen_init_unseen_suf_*`):**
     `BGJLMRSTWY × (asa, oma, ali, ado)` (`0` in Stage 1A bg, `0` cross-length
     suffix leaks; `same_first`, `same_last`, `disjoint`). Isolates unseen-suffix
     whole-name matching with already-aligned initials.
  3. **Aligned held-out initials × unseen suffixes (`aligned_ch_same_last`):**
     `C, H × (asa, oma, ali, ado)` (`Casa/Hasa`, `Coma/Homa`, `Cali/Hali`,
     `Cado/Hado`) — `0` in Stage 1A bg, `0` in binding training, ONLY non-binding
     auxiliary initial↔medial alignment (`C/H` bg overlap `15/278` audited).
  4. **Unaligned held-out initials × unseen suffixes (`unaligned_np_same_last`):**
     `N, P × (asa, oma, ali, ado)` (`Nasa/Pasa`, `Noma/Poma`, `Nali/Pali`,
     `Nado/Pado`) — `0` in Stage 1A bg, `0` in binding training, `0` in auxiliary
     alignment (`N/P` bg overlap `27/278` audited; `CHNP` total `42/278` audited).
  5. **Full Astra 24-pair novel shared-ending benchmark (`all24_novel_same_last`):**
     all `24` shared-ending pairs over `CHNP × (asa, oma, ali, ado)` × all `10`
     non-opener EN/ID frames = **`480` complete 8-way counterfactual sets
     (`3,840` prompts)**, reported overall (`480` sets) and split by `CH`
     (`80`), `NP` (`80`), and `CH×NP` (`320`), under BOTH `cross-token` AND
     `same-token` conditions!
  6. **Background-seen zero-shot (`bg_zs_same_first`, `bg_zs_same_last`,
     `bg_zs_disjoint`)** + **Stage-1/entity/object banks (`u_stage1`,
     `u_entity`, `heldout_1tok_open`, `dbl0_familiar_object`,
     `heldout_1tok_obj`)** + **`SPEC-IMM-R`, `SPEC-IMM-S`, `SPEC-IMM-Q`,
     Stage A (`/128`)**.

## Three matched Stage-2 arms (`4,096` steps: `4,096 → 8,192`, single cosine LR)

| Arm | Starting `step_4096.pt` | Stage-2 binding stream (`90%` of stream) | Stage-2 auxiliary stream (`10%` of stream) |
|---|---|---|---|
| `s2_control_ws` | `curric_control_8192_s0` | Disjoint-query control matching `s2_ws_equiv` exact scene lengths & 50/50 openers | Coreferential `init↔mid` auxiliary passages (exact match to `s2_ws_equiv`) |
| `s2_whole_standard` | `curric_baseline_8192_s0` | Standard S2 collision binding (`1/3 same_first / same_last / disjoint`, standard `10/12` initial + `2/12` opener frames) | **Disjoint-actor** auxiliary passages (`"{a} waits. Today, {b} sits."`, same 48 aux names, exact 0-token length match, NO `init↔mid` equivalence!) |
| `s2_ws_equiv` | **Identical `curric_baseline_8192_s0`** | Exact same S2 collision binding, with **50/50 sentence-initial vs. natural medial opener (`"Now, "` / `"Kini, "`)** on the 10 non-opener frames | **Coreferential** auxiliary passages (`"{a} waits. Today, {a} sits."` / `"{a} duduk. Kini, {a} berdiri."`, teaching `init_id ↔ mid_id` for `BGJLMRSTWY` + `C, H`!) |

## Predeclared evaluation & decision criteria (seed-0 screen)

Every actor bank is evaluated under **BOTH**:
- **`cross-token` (standard):** unmodified sentence-initial `init_id` on the
  10 non-opener frames (`0..7, 10..11`),
- **`same-token` (Astra 1-token swap):** ONLY token 0 (`init_id`) replaced by
  its exact space-prefixed `mid_id` on the same 10 non-opener frames,
- plus **`natural-opener` (`frames 8, 9`)** reported separately.

1. **Trained-grid whitespace invariance:** `s2_ws_equiv` retains `>= 18/20`
   unrestricted 8w on `tr_same_last` (`cross-token`) AND lifts `tr_same_last`
   (`same-token`) by `>= +10/20` unrestricted 8w over `s2_whole_standard`
   (healing the `20/20 → 1/20` collapse).
2. **Orthographic equivalence transfer to never-bound names (`aligned_ch_same_last`):**
   `s2_ws_equiv` improves `aligned_ch_same_last` (`cross-token` top-1 8w) by
   `>= +15/80` sets (and narrows the `same-token − cross-token` gap) over
   `s2_whole_standard`, while `unaligned_np_same_last` tests whether
   cross-token invariance stays localized to aligned initials (`C, H` > `N, P`
   on `cross-token`).
3. **Same-token identity matching separation:** compare `s2_ws_equiv` vs
   `s2_whole_standard` on `all24_novel_same_last` (`same-token`, `/480` eights)
   and `seen_init_unseen_suf_same_last` (`cross-token` & `same-token`) to
   quantify how much residual gap belongs to subtoken scaling (`WHOLE-SCALE`)
   rather than whitespace mismatch.

## Verification ladder

- **L1/L2 (`tests/spec_immersion_ws_invariance.py`):** verify exact 1-token
  whitespace swap (`len` preserved, only `seq[0]` changed `init_id → mid_id`),
  all `24 × 20 = 480` Astra benchmark sets, `42/278` background initial-token
  audit, zero cross-length suffix leaks, disjoint `C,H` vs `N,P` auxiliary
  containment, and deterministic Stage-2 packing.
- **L3 (preflight):** finite audit over all `3 × 32,768` Stage-2 packed rows
  and locked `step_4096.pt` SHA-256 verification.
- **L0 (dev-only):** stored locally in `artifacts/immersion_ws_invariance/`
  (gitignored).
