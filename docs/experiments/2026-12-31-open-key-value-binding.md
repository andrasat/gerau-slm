# SPEC-IMM-OPEN — Open-key, open-value, open-frame bilingual binding (seed-0 screen)

- **Spec:** [`docs/superpowers/specs/2026-12-31-open-key-value-binding.md`](../superpowers/specs/2026-12-31-open-key-value-binding.md)
- **Script:** [`scripts/immersion_open_binding.py`](../../scripts/immersion_open_binding.py)
- **Tests:** [`tests/spec_immersion_open_binding.py`](../../tests/spec_immersion_open_binding.py) (`4 passed`)
- **Verification levels:**
  - **L1/L2:** `tests/spec_immersion_open_binding.py` (exhaustive 32-frame scene parser, disjoint pools, deterministic mixed-length packing, synthetic cyclic-row rejection — no counterexample found).
  - **L3:** finite preflight audit over all `32,768` packed rows per arm (`artifacts/immersion_open_binding/preflight_s0.json`).
  - **L0 (empirical, dev-only):** Apple M4 Pro MPS float32 training (`7m20s` total for both 4,096-step arms), CPU BOS evaluation (no EOS, ties fail). Does not establish target Ryzen CPU throughput or multi-seed replication.

## Question & design

Following [`SPEC-IMM-IND`](2026-12-31-induction-emergence.md) (`6f8922b`) — where scaling copy targets `24 → 240` on 20 actor keys × 4 frames snapped `Dense-Small` to **`128/128` (`32/32` four-way, `nll=0.0029`)** on unseen zero-repeat scenes and **`64/64` (`16/16` four-way = `100%`, `m=0.534`)** on zero-shot held-out target objects — we tested whether scaling **keys (`20 → 273 EN / 275 ID`)** and **wording frames (`4 → 16` diverse everyday + cooking frames/lang)** simultaneously from random initialization (`step 0`) inside the same 4,096-step budget snaps **both QK key matching and OV value copying** into token-agnostic circuits.

### L3 preflight verification (`preflight_s0.json`)

| Check | `control_open_4096` | `bind_open_4096` |
|---|---:|---:|
| Disjoint keys/lang (actors + 1-tok entity keys) | `73 + 200 = 273` EN / `75 + 200 = 275` ID | identical |
| Open targets / frames per lang | `240` targets / `12` actor + `4` entity frames | identical |
| Supervised tokens (`32,768` packed rows) | `7,954,060` | `7,954,060` (exact match) |
| Unique stream scenes (`duplicates`) | `153,630` (`0` duplicates) | `153,630` (`0` duplicates) |
| Decoded `p_slot0` / `p_same_as_prev` | `0.4985` / `0.5002` | `0.5009` / `0.5022` |
| All 8 `(prev_slot, prev_lang, prev_key_type)` cells | `[0.4870, 0.5051]` | `[0.4970, 0.5074]` |
| Unseen BPE token IDs (all 32 frames & 6 eval banks) | `0` | `0` |

## Trajectory results (seed 0, CPU BOS, L0 dev-only)

### 1. Unseen stream accuracy, NLL, and Phase-1 copy mass

| Arm | Step | `u_actor` (`/128`, `4w/32`, `nll`, `m`) | `u_entity` (`/128`, `4w/32`, `nll`, `m`) | `tAxhO` (`/64`, `m`) | `hAxoT` (`/64`, `m`) | `dbl0Fam` (`/64`, `4w/16`, `m`) | `dbl0_1t` (`/128`, `4w/32`, `m`) | `trObj` (`/64`, `m`) | `trIng` (`/32`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `control_open_4096` | 0 | `66` (`0`, `9.454`, `0.000`) | `64` (`0`, `9.434`, `0.000`) | `32` (`0.000`) | `33` (`0.000`) | `31` (`0`, `0.000`) | `66` (`0`, `0.000`) | `0` (`0.000`) | `0` |
| `control_open_4096` | 1024 | `65` (`0`, `4.373`, `0.068`) | `61` (`0`, `3.972`, `0.106`) | `33` (`0.005`) | `32` (`0.082`) | `32` (`0`, `0.011`) | `64` (`0`, `0.002`) | `3` (`0.001`) | `1` |
| `control_open_4096` | 2048 | `65` (`0`, `1.619`, `0.627`) | `65` (`0`, `1.688`, `0.687`) | `32` (`0.135`) | `27` (`0.600`) | `31` (`0`, `0.115`) | `66` (`0`, `0.059`) | `8` (`0.009`) | `4` |
| `control_open_4096` | 3072 | `62` (`0`, `1.270`, `0.817`) | `64` (`0`, `1.042`, `0.874`) | `37` (`0.129`) | `30` (`0.784`) | `32` (`0`, `0.137`) | `63` (`0`, `0.129`) | `9` (`0.026`) | `4` |
| `control_open_4096` | **4096** | **`61` (`0`, `1.000`, `0.904`)** | **`63` (`0`, `0.955`, `0.923`)** | **`32` (`0.155`)** | **`26` (`0.880`)** | **`29` (`0`, `0.144`)** | **`65` (`0`, `0.139`)** | **`9` (`0.019`)** | **`4`** |
| `bind_open_4096` | 0 | `66` (`0`, `9.454`, `0.000`) | `64` (`0`, `9.434`, `0.000`) | `32` (`0.000`) | `33` (`0.000`) | `31` (`0`, `0.000`) | `66` (`0`, `0.000`) | `0` (`0.000`) | `0` |
| `bind_open_4096` | 1024 | `69` (`1`, `3.315`, `0.234`) | `54` (`0`, `3.006`, `0.278`) | `35` (`0.050`) | `31` (`0.239`) | `32` (`0`, `0.052`) | `65` (`0`, `0.111`) | `3` (`0.009`) | `5` |
| `bind_open_4096` | 2048 | `64` (`0`, `1.693`, `0.715`) | `63` (`0`, `1.456`, `0.770`) | `31` (`0.307`) | `30` (`0.717`) | `35` (`0`, `0.247`) | `66` (`1`, `0.254`) | `8` (`0.016`) | `2` |
| `bind_open_4096` | 3072 | `68` (`0`, `1.156`, `0.877`) | `67` (`0`, `1.070`, `0.926`) | `33` (`0.353`) | `29` (`0.891`) | `32` (`0`, `0.290`) | `65` (`0`, `0.340`) | `4` (`0.023`) | `3` |
| `bind_open_4096` | **4096** | **`63` (`0`, `1.000`, `0.931`)** | **`61` (`0`, `0.913`, `0.958`)** | **`33` (`0.483`)** | **`28` (`0.947`)** | **`32` (`1`, `0.442`)** | **`62` (`0`, `0.451`)** | **`4` (`0.043`)** | **`1`** |

### 2. Predeclared decision rule & step-4096 external regressions

- **Decision rule:** `unseen_stream_rate = 0.4844` (threshold `>= 0.80`), `d_dbl0_fam_4w = +1/16`, `d_dbl0_1tok_4w = +0/32`, `d_tr_obj_ing = -8/96` (`EN=-8, ID=+0`) → **`triggered_multiseed = False`**. Multi-seed replication on seeds `1, 2` is **not** triggered for flat from-scratch 4,096-step open-key/open-frame training.
- **External regressions at step 4,096 (intact):**
  - `control_open_4096` (`mean_loss=1.0092`, `final16=0.7022`): Stage A fresh `20/64`, `SPEC-IMM-S` order EN `verb=29/32, color=30/32` / ID `verb=30/32, color=32/32`, `SPEC-IMM-S` two-entity four-way `0/32`, `SPEC-IMM-Q` copy `5` / retrieve `0`.
  - `bind_open_4096` (`mean_loss=0.9611`, `final16=0.6345`): Stage A fresh `20/64`, `SPEC-IMM-S` order EN `verb=32/32, color=27/32` / ID `verb=31/32, color=31/32`, `SPEC-IMM-S` two-entity four-way `0/32`, `SPEC-IMM-Q` copy `3` / retrieve `0`.

## Mechanistic diagnosis: why Phase-2 snapped in `SPEC-IMM-IND` but stayed in Phase-1 in `SPEC-IMM-OPEN`

Comparing the exact NLL trajectories at identical 4,096-step compute budget isolates a sharp **nucleation vs. diversity trade-off**:

| Experiment (seed 0, 4,096 steps) | Keys × Frames / lang | Step-1024 NLL | Step-2048 NLL | Step-3072 NLL | Step-4096 NLL | Phase-1 OV copy mass (dbl-0-shot) | Phase-2 QK snap? |
|---|---|---:|---:|---:|---:|---:|---|
| [`SPEC-IMM-IND`](2026-12-31-induction-emergence.md) `bind_2tok_open_4096` | `20 × 4` | `2.043` | **`0.785`** (near `ln 2`) | **`0.008`** | **`0.003`** | `0.358` (`famObj`), `0.534` (`tAxhO`) | **Yes** (`128/128`, `32/32` 4w) |
| **`SPEC-IMM-OPEN`** `bind_open_4096` | `274 × 16` (50/50 split) | `3.315 / 3.006` | `1.693 / 1.456` | `1.156 / 1.070` | **`1.000 / 0.913`** | **`0.442`** (`dbl0Fam`), **`0.451`** (`dbl0_1t`) | **No** (`63/128`, `61/128`, `0/32` 4w) |

1. **Token-agnostic Phase-1 OV set-copying DID emerge:** `bind_open_4096` concentrated `0.931` (`126/128` exact top-2) on `u_actor`, `0.958` (`128/128` exact top-2) on `u_entity`, `0.947` (`64/64` exact top-2) on `heldout_actors × open_targets`, and **`0.442`–`0.451`** on double-zero-shot `dbl0_familiar_object` and `heldout_1tok` (`3.1×–3.2×` higher than `control_open_4096`'s `0.144`/`0.139`). Notably, `bind` also beats `control` by `3×` on zero-shot copy mass (`0.483` vs `0.155` on `tAxhO`, `0.451` vs `0.139` on `dbl0_1t`), showing that binding pressure sharpens token-agnostic OV copying even before Phase-2 breaks symmetry.
2. **Phase-1 never finished before cosine LR decayed:** Jumping straight from `20 keys × 4 frames` to `274 keys × 16 diverse frames` from random initialization diluted per-key/frame exposure by ~`50×`. Whereas `SPEC-IMM-IND` hit the Phase-1 floor (`ln 2 = 0.693`) by step `~2,000` — leaving `2,000` high-LR steps for Phase-2 QK induction to snap — `bind_open_4096` was still at `nll = 1.000 / 0.913` at step `4,096` when cosine LR decayed to `min_lr`.
3. **Behavioral / developmental prediction (`SPEC-IMM-CURRIC`):** Biological learners do not acquire variable binding from scratch at maximum lexical and syntactic entropy simultaneously. This motivates a direct controlled **curriculum vs. flat-training** test: compare a **2-stage developmental curriculum** (Stage 1: low-entropy `20 × 4` nucleation as in `SPEC-IMM-IND` → Stage 2: expand to `274 × 16` `SPEC-IMM-OPEN` stream, with matched `control_ind → control_open` control) against **equal-compute flat training** (`8,192` steps from scratch on `SPEC-IMM-OPEN`).

## Local artifacts (gitignored)

| Arm | `step_4096.pt` SHA-256 |
|---|---|
| `control_open_4096_s0` | `63b5655f6c03cc5698868dc0bdd501a91fe0ef56e3bfba7a06ca7e48b8372eef` |
| `bind_open_4096_s0` | `4913b6f2bc0bca822bfa5a37f19c4721592b084d5c47eb660a025c3140fb35d0` |
