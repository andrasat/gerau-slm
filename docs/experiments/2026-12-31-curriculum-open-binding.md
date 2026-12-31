# SPEC-IMM-CURRIC — Developmental curriculum vs. equal-compute flat open binding (seed-0 screen)

- **Spec:** [`docs/superpowers/specs/2026-12-31-curriculum-open-binding.md`](../superpowers/specs/2026-12-31-curriculum-open-binding.md)
- **Script:** [`scripts/immersion_curriculum_binding.py`](../../scripts/immersion_curriculum_binding.py)
- **Tests:** [`tests/spec_immersion_curriculum_binding.py`](../../tests/spec_immersion_curriculum_binding.py) (`3 passed`)
- **Verification levels:**
  - **L1/L2:** `tests/spec_immersion_curriculum_binding.py` (disjoint Stage-1/Stage-2-only actor splits, clean Stage-1→Stage-2 row boundary, zero cross-stage duplicates, deterministic packing — no counterexample found).
  - **L3:** finite preflight audit over all `65,536` packed rows per arm (`artifacts/immersion_curriculum_binding/preflight_s0.json`), audited overall and per stage.
  - **L0 (empirical, dev-only):** Apple M4 Pro MPS float32 training (3 arms × 8,192 steps, identical `step_0` init, identical single 8,192-step cosine LR curve with no LR restart), CPU BOS evaluation (no EOS, ties fail). Single-seed screen; does not establish multi-seed replication or target Ryzen CPU throughput.

## Question & design

Following [`SPEC-IMM-IND`](2026-12-31-induction-emergence.md) (`6f8922b`) and
[`SPEC-IMM-OPEN`](2026-12-31-open-key-value-binding.md) (`936452a`), we tested
at **identical 8,192-step compute, identical `step_0` initialization, and an
identical single cosine LR curve** (`55%` of peak LR at step `4,096`, no
restart):
1. **`curric_control_8192`:** Stage 1 (`0→4,096`, `20` actors × `4` frames × `240` targets) → Stage 2 (`4,096→8,192`, `273 EN / 275 ID` keys × `16` frames × `240` targets), disjoint query key, independent 50/50 value.
2. **`curric_bind_8192`:** Bit-for-bit matched Stage-1 & Stage-2 packed schedules and supervised tokens to `curric_control_8192`, with true key–value binding (`target_slot` i.i.d. 50/50).
3. **`flat_bind_8192`:** Equal-compute `8,192` steps from scratch on the full `273/275` keys × `16` frames × `240` targets open stream.

### L3 preflight verification (`preflight_s0.json`)

| Check | `curric_control_8192` | `curric_bind_8192` | `flat_bind_8192` |
|---|---:|---:|---:|
| Supervised tokens (`65,536` packed rows) | `15,971,151` | `15,971,151` (exact) | `15,908,131` |
| Total unique stream scenes (`duplicates`) | `315,118` (`0` dupes) | `315,118` (`0` dupes) | `307,186` (`0` dupes) |
| Stage 1 / Stage 2 unique scenes | `161,532` / `153,586` | `161,532` / `153,586` | — |
| Overall `p_slot0` / `p_same_as_prev` | `0.4994` / `0.4985` | `0.5003` / `0.4993` | `0.5006` / `0.5018` |
| Stage 1 cond cells (4) / Stage 2 cond cells (8) | `[0.4930, 0.5027]` / `[0.4892, 0.5060]` | `[0.4964, 0.5058]` / `[0.4929, 0.5062]` | `[0.4946, 0.5060]` (8) |
| Unseen BPE token IDs (all eval banks) | `0` | `0` | `0` |

## Trajectory results (seed 0, CPU BOS, L0 dev-only)

### 1. Stage-1 nucleation (`0→4,096`) and Stage-2 open expansion (`4,096→8,192`)

| Arm | Step | `u_stage1` (`/64`, `4w/16`, `nll`) | `u_new_actors` (`/128`, `4w/32`, `nll`) | `u_entity` (`/128`, `4w/32`, `nll`) | `tAxhO` (`/64`, `4w/16`, `m`) | `hAxoT` (`/64`, `4w/16`, `m`) | `dbl0Fam` (`/64`, `4w/16`, `m`) | `dbl0_1t` (`/128`, `4w/32`, `m`) | `trObj` (`/64`) | `trIng` (`/32`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `curric_control_8192` | 4,096 | `30` (`0`, `1.227`) | `62` (`0`, `4.987`) | `63` (`0`, `8.976`) | `31` (`0`, `0.116`) | `32` (`0`, `0.874`) | `33` (`0`, `0.094`) | `62` (`0`, `0.001`) | `7` | `2` |
| `curric_control_8192` | **8,192** | **`29` (`0`, `0.883`)** | **`66` (`2`, `0.884`)** | **`61` (`0`, `0.927`)** | **`32` (`0`, `0.178`)** | **`26` (`0`, `0.956`)** | **`32` (`0`, `0.174`)** | **`64` (`0`, `0.163`)** | **`6`** | **`1`** |
| `curric_bind_8192` | 2,048 | `30` (`0`, `1.463`) | `63` (`0`, `5.469`) | `59` (`0`, `8.677`) | `33` (`0`, `0.115`) | `28` (`0`, `0.673`) | `32` (`0`, `0.112`) | `59` (`0`, `0.013`) | `4` | `3` |
| `curric_bind_8192` | 3,072 | `47` (`5`, `0.849`) | `67` (`0`, `5.238`) | `58` (`0`, `8.760`) | `35` (`0`, `0.155`) | `40` (`2`, `0.838`) | `40` (`1`, `0.093`) | `66` (`0`, `0.014`) | `1` | `1` |
| `curric_bind_8192` | 4,096 | `57` (`9`, `0.426`) | `65` (`1`, `5.485`) | `67` (`1`, `9.579`) | `46` (`4`, `0.255`) | `42` (`6`, `0.894`) | `39` (`3`, `0.175`) | `62` (`0`, `0.025`) | `5` | `3` |
| `curric_bind_8192` | 5,120 | `62` (`15`, `0.132`) | `108` (`21`, `0.398`) | `102` (`20`, `0.534`) | `54` (`9`, `0.303`) | `61` (`14`, `0.982`) | `52` (`7`, `0.272`) | `70` (`0`, `0.350`) | `10` | `10` |
| `curric_bind_8192` | 6,144 | `60` (`13`, `0.118`) | `117` (`26`, `0.203`) | `112` (`24`, `0.342`) | `44` (`3`, `0.266`) | **`64` (`16`, `0.993`)** | `40` (`3`, `0.208`) | `66` (`1`, `0.323`) | `2` | `6` |
| `curric_bind_8192` | 7,168 | `61` (`14`, `0.127`) | `118` (`26`, `0.242`) | `114` (`25`, `0.341`) | `48` (`6`, `0.311`) | **`64` (`16`, `0.987`)** | `43` (`4`, `0.328`) | `65` (`0`, `0.443`) | `6` | `8` |
| **`curric_bind_8192`** | **8,192** | **`62` (`15`, `0.100`)** | **`124` (`29`, `0.076`)** | **`116` (`25`, `0.244`)** | **`50` (`5`, `0.334`)** | **`63` (`15`, `0.996`)** | **`52` (`7`, `0.364`)** | **`73` (`1`, `0.411`)** | **`5`** | **`8`** |
| `flat_bind_8192` | 4,096 | `31` (`0`, `1.196`) | `67` (`0`, `1.073`) | `62` (`0`, `1.114`) | `30` (`0`, `0.265`) | `29` (`0`, `0.845`) | `31` (`0`, `0.228`) | `68` (`0`, `0.290`) | `7` | `2` |
| `flat_bind_8192` | 6,144 | `32` (`0`, `1.011`) | `63` (`0`, `0.918`) | `69` (`0`, `0.921`) | `32` (`0`, `0.257`) | `26` (`0`, `0.910`) | `32` (`0`, `0.213`) | `64` (`0`, `0.338`) | `6` | `1` |
| `flat_bind_8192` | 7,168 | `31` (`0`, `0.848`) | `65` (`0`, `0.835`) | `64` (`0`, `0.860`) | `32` (`0`, `0.306`) | `28` (`0`, `0.893`) | `33` (`1`, `0.267`) | `65` (`0`, `0.338`) | `8` | `1` |
| **`flat_bind_8192`** | **8,192** | **`40` (`2`, `0.692`)** | **`109` (`20`, `0.324`)** | **`65` (`0`, `0.837`)** | **`37` (`1`, `0.293`)** | **`63` (`15`, `0.774`)** | **`46` (`5`, `0.342`)** | **`64` (`0`, `0.406`)** | **`20`** | **`3`** |

### 2. Predeclared decision rules & step-8,192 external regressions

| Arm | `open` (`uNewA + uEnt`, `/256`, `4w/64`) | Rule 1 (`open_pass`) | `d_dbl0_fam_4w` (`/16`) | `d_dbl0_1tok_4w` (`/32`) | `d_tr_obj_ing` (`/96`, EN / ID) | Rule 2 (`trig_multiseed`) | Stage A fresh (`/64`) | `SPEC-IMM-S` order EN (`v, c`) / ID (`v, c`) |
|---|---:|:---:|---:|---:|---:|:---:|---:|---|
| `curric_control_8192` | `127` (`2`) | `False` | `+0` | `+0` | `+0` (`+0 / +0`) | `False` | `27/64` | `30, 27` / `27, 26` |
| **`curric_bind_8192`** | **`240` (`54`)** | **`True`** | **`+7`** | `+1` | `+6` (`+2 / +4`) | `False` | `27/64` | `32, 26` / `31, 30` |
| `flat_bind_8192` | `174` (`20`) | `False` | `+5` | `+0` | **`+16` (`+5 / +11`)** | `False` | `24/64` | `30, 32` / `30, 32` |

- **Strict adherence to predeclared rules:** `curric_bind_8192` **passed Rule 1** (`240/256 = 93.8%`, `54/64 = 84.4%` four-way on Stage-2-only actors + 1-tok entity keys) and missed Rule 2 by **one four-way set** on `dbl0_familiar_object` (`+7/16` vs predeclared `+8/16`; prompt accuracy `52/64 = 81.3%`, EN `27/32 (4/8)`, ID `25/32 (3/8)`). `flat_bind_8192` exceeded the `+12` `trObj+trIng` delta (`+16/96`, EN `+5`, ID `+11`, `trObj=20/64, 3/32 4w`) but failed Rule 1 (`174/256, 20/64` — `u_entity = 0/32`). Therefore **`triggered_multiseed = False`** under the frozen rules.
- **External regressions:** Bilingual word order (`SPEC-IMM-S`), Stage A fresh primary (`27/64` in `curric_bind_8192` and `curric_control_8192`, `24/64` in `flat_bind_8192`), and `SPEC-IMM-Q` (`retrieve_four = 0`) remained intact. `SPEC-IMM-S` held-out two-actor recall remained `0/32` four-way in all three arms (novel verbs `pours/cuts/holds/lifts` + held-out actors `Hana/Joko/Dimas/Nisa`).

## Post-hoc eval-only diagnostic: zero-shot 1-token entity keys (`cup/bowl/plate/pan`)

To separate **key generalization** from **target generalization** on single-token entity frames, we scored the saved `step_8192.pt` checkpoints (CPU BOS, read-only, no extra training) on `32` four-way sets combining the completely held-out 1-token keys (`cup/bowl/plate/pan`, `gelas/mangkuk/piring/wajan`) with `open_targets`:

| Arm (step 8,192, post-hoc eval-only) | `heldout_1tok_keys × open_targets` (`/128`, `4w/32`, `nll`, `m`) |
|---|---:|
| `curric_control_8192` | `65/128` (`0/32` 4w, `nll=0.889`, `m=0.967`) |
| **`curric_bind_8192`** | **`107/128` (`83.6%`, `18/32` 4w, `nll=0.397`, `m=0.988`)** |
| `flat_bind_8192` | `66/128` (`0/32` 4w, `nll=0.821`, `m=0.968`) |

## Key mechanistic takeaways (L0, dev-only, seed 0)

1. **Developmental curriculum produces a dramatic Phase-2 advantage at equal compute:** Once Stage 1 nucleated QK induction (`u_stage1=57/64` at step `4,096`), Stage 2 broadened it within just `1,024` steps to `53 EN / 55 ID` brand-new actors (`108/128 → 124/128`, `29/32` 4w) AND `200` brand-new 1-token entity keys (`102/128 → 116/128`, `25/32` 4w), with zero forgetting on Stage 1 (`62/64`, `15/16` 4w). Equal-compute `flat_bind_8192` stayed stuck in Phase 1 until step `7,168`, snapped only on actors in the final `1,024` steps (`109/128`, `20/32` 4w), and never broke symmetry on 1-token entity keys (`0/32` 4w).
2. **Token-agnostic QK key matching snapped on BOTH multi-token actors and 1-token entity keys:** Scaling keys from `20 → 273/275` via curriculum lifted zero-shot held-out actors (`Mira/Raka/Rani/Sekar × open_targets`) from `39/64 (3/16 4w)` in `SPEC-IMM-IND` to **`63/64 (98.4%, 15/16 4w, nll=0.063, m=0.996; peak 64/64 = 100% at steps 6,144–7,168)`**, and lifted zero-shot 1-token entity keys (`cup/bowl/plate/pan × open_targets`) from `0/32` (control & flat) to **`107/128 (83.6%, 18/32 4w)`**. On `dbl0_familiar_object`, `curric_bind_8192` scored `52/64 (81.3%, 7/16 4w)` — matching `train_actors_x_heldout_obj` (`50/64`), showing **essentially zero key-generalization gap** left on actor frames.
3. **Why novel wording (`transfer_object`) was stronger in `flat_bind_8192` (`20/64, m=0.067`) than `curric_bind_8192` (`5/64, m=0.010`):** `curric_bind_8192` spent all 4,096 Stage-1 steps on just 4 narrow SVO frames (`brings/chooses/takes/needs`), anchoring its query trigger tightly to those 4 prefixes (`trObj` copy mass `0.010`). `flat_bind_8192` saw all 16 diverse frames for all 8,192 steps (`2×` frame exposure), yielding `6.7×` higher `trObj` copy mass (`0.067`) and `+14` pairs on novel-wording `transfer_object` as soon as its actor QK snapped at step `8,192`.
4. **Clear next hypothesis:** A **diverse-frame Stage 1** (low key entropy `20` actors for fast QK nucleation, combined with **all 12 diverse actor frames from step 0** instead of 4 narrow SVO frames) or extending Stage 2 should combine `curric_bind_8192`'s rapid dual-key QK snap (`240/256`, `63/64` zero-shot actors, `107/128` zero-shot 1-tok keys) with `flat_bind_8192`'s novel-wording `transfer_object` transfer (`20/64`) and higher zero-shot target OV mass.

## Local artifacts (gitignored)

| Arm | `step_8192.pt` SHA-256 |
|---|---|
| `curric_control_8192_s0` | `0df2590b2a0b4c3a6f80bd62468d5e3ac9ec338752e835196348bfd37f742e5c` |
| `curric_bind_8192_s0` | `ba1a3b3b5f7f39e75156cbcb523a9cc81c398616b02f5f5431f0a42e676a4a58` |
| `flat_bind_8192_s0` | `60c9c1c706c9260bbc9304f63b1f3147a2e9c9d755f3afcb96683e40506247ea` |
