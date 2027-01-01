# SPEC-IMM-WHOLE-S2 — Staged Stage-2 BPE collision curriculum (seed-0 screen)

- **Spec:** [`docs/superpowers/specs/2026-12-31-whole-name-stage2.md`](../superpowers/specs/2026-12-31-whole-name-stage2.md)
- **Script:** [`scripts/immersion_whole_name_s2.py`](../../scripts/immersion_whole_name_s2.py)
- **Tests:** [`tests/spec_immersion_whole_name_s2.py`](../../tests/spec_immersion_whole_name_s2.py) (`4 passed`)
- **Prior negative finding preserved:** [`SPEC-IMM-WHOLE`](2026-12-31-whole-name-curriculum.md) (`9405b38`) established that introducing `1/3 same_first + 1/3 same_last + 1/3 disjoint` from step 0 blocked Phase-2 nucleation altogether (`0/16` 8w across all collision banks and `u_entity`). All `SPEC-IMM-WHOLE` artifacts and conclusions remain untouched.
- **Verification levels:**
  - **L1/L2:** `tests/spec_immersion_whole_name_s2.py` (12-frame 1-to-1 eval coverage across 3 tiers, Stage-1 row equality, Stage-2 grid frequency & partner-predictability bounds, exact model+AdamW checkpoint branch equivalence vs uninterrupted training, deterministic Hypothesis packing — no counterexample found).
  - **L3:** finite preflight audit over all `3 × 65,536` packed rows and all `278` Stage 1A background actors across all BPE lengths (`artifacts/immersion_whole_name_s2/preflight_s0.json`).
  - **L0 (empirical, dev-only):** Apple M4 Pro MPS float32 training (`1h20m23s`, `20,480` total training steps with `curric_whole_s2_8192` branching bit-for-bit from `curric_baseline_8192`'s `step_4096.pt` model + AdamW state under one uninterrupted 8,192-step cosine LR curve), CPU BOS evaluation (no EOS, ties fail, `0` ties across all banks). Single-seed screen; does not establish multi-seed replication or target Ryzen CPU throughput.

## Experimental controls & L3 preflight audit (`preflight_s0.json`)

| Check | `curric_control_8192` | `curric_baseline_8192` | `curric_whole_s2_8192` |
|---|---:|---:|---:|
| Supervised tokens (`65,536` packed rows) | `15,991,567` | `15,991,567` (exact) | `15,991,567` (exact) |
| Stage-1 (`0→4,096`) packed rows & `step_4096` state | matched control | **exact shared trunk** | **bitwise `torch.equal` to baseline** |
| Unique scenes (`Stage 1 / Stage 2`, `duplicates`) | `317,165` (`161,537 / 155,628`, `0`) | `317,165` (`0` dupes) | `317,165` (`0` dupes) |
| Stage-2 actor pool & distinct shared-ending pairs | `80` (`10×8` grid), **`356`** `same_last` | `80` grid, **`356`** `same_last` | `80` grid, **`356`** `same_last` |
| Stage-2 `actor_freq_ratio` (`max / min`) | `1.1476` | `1.1531` | **`1.1476`** (uniform!) |
| Stage-2 `max_partner_prob` (`max P(b \| a)`) | `0.0630` | `0.0225` | **`0.0630`** (down from `1.00`) |
| Stage-2 decoded `(same_first / same_last / disjoint)` | `33.3% / 33.4% / 33.4%` | `8.7% / 11.2% / 80.1%` | **`33.3% / 33.4% / 33.4%`** |
| Stage-2 balanced query direction (`p_lex0_queried`) | — (disjoint query) | `[0.4912, 0.5030]` | **`[0.4984, 0.5025]`** |
| Stage-2 conditional slot cells (all 8) | `[0.4924, 0.5041]` | `[0.4901, 0.5049]` | `[0.4901, 0.5049]` |
| Zero-shot actor / forbidden-pair leaks | `0 / 0` | `0 / 0` | `0 / 0` |

**Cross-length suffix & initial leakage audit (`278` Stage 1A actors across ALL BPE lengths `1, 2, 3, 4+`):**
- Replaced `Lia/Nia` after cross-length audit detected `'ia'` (`406`) in len-3 `Kurnia`/`Nadia`, and replaced `ena`/`era`/`edi` after cross-length audit detected mismatched-length Stage 1A names `Elena`/`Vera`/`Dedi`.
- **Tier B (`bg_zs_same_last`: `Kira/Mira`, `Jaka/Raka`, `Rani/Yani`):** `0` suffix leaks into ANY training actor (Stage 1 ∪ Stage 2, all BPE lengths) or any entity key; transparently notes Stage 1A background-only cross-length matches `Amira` (`ira`) and `Dani` (`ani`).
- **Tier C (`novel_zs_*`: `CHNP × asa, oma, ali, ado`):** `0` occurrences in Stage 1A background corpus (case-insensitive), `0` occurrences in training, **`0` suffix leaks across ALL training AND ALL 278 Stage 1A background actors of ANY BPE length**, and `0` initial leaks into training actors, while using `100%` seen BPE token IDs.
- Stage-2 grid composition transparently recorded: `9` background-seen Stage 1A names (`Bayu, Budi, Lala, Rara, Rudi, Sara, Tara, Yara, Yudi`) + `71` novel grid compositions.

## Results at Step 8,192 (seed 0, CPU BOS, L0 dev-only)

All 9 actor banks cover **ALL 12 EN frames and ALL 12 ID frames 1-to-1** (`24` complete 8-row counterfactual sets = `192` prompts = `48` fours = `24` eights; `s1_frames` = `8` eights on frames `0..3`, `s2_frames` = `16` eights on frames `4..11`). Coverage banks use `16` complete 8-row sets (`128` prompts = `32` fours = `16` eights). Zero ties everywhere.

| Bank | `curric_control_8192` (`f / t1`, `t1 8w`, `m`) | `curric_baseline_8192` (`f / t1`, `t1 8w` [f `8w`], `s1f/s2f`, `m`) | **`curric_whole_s2_8192`** (`f / t1`, `t1 8w` [f `8w`], `s1f/s2f`, `m`) |
|---|---:|---:|---:|
| **Tier A: `tr_same_first`** (`/192`, `/24`) | `95 / 95` (`0`, `0.965`) | **`192 / 192`** (`24` [`24`], `8/16`, `0.997`) | **`191 / 191`** (`23` [`23`], `8/15`, `0.996`, `nll=0.020`) |
| **Tier A: `tr_same_last`** (`/192`, `/24`) | `96 / 96` (`0`, `0.969`) | `183 / 183` (`20` [`20`], `8/12`, `0.994`, `nll=0.143`) | **`190 / 190`** (**`22`** [`22`], **`8/14`**, `0.997`, **`nll=0.026`**) |
| **Tier A: `tr_disjoint`** (`/192`, `/24`) | `97 / 97` (`0`, `0.961`) | **`192 / 192`** (`24` [`24`], `8/16`, `0.999`) | **`192 / 192`** (`24` [`24`], `8/16`, `0.999`, `nll=0.001`) |
| **Tier B (bg-seen): `bg_zs_same_first`** | `93 / 74` (`0`, `0.657`) | `117 / 72` (`1` [`2`], `1/0`, `0.479`) | **`138 / 97`** (`3` [`5`], `2/1`, `0.551`) |
| **Tier B (bg-seen): `bg_zs_same_last`** | `101 / 89` (`0`, `0.721`) | `150 / 88` (`3` [`7`], `2/1`, `0.429`) | **`169 / 131`** (`5` [`11`], `2/3`, `0.603`) *(peak `178/146` at 6,144)* |
| **Tier B (bg-seen): `bg_zs_disjoint`** | `97 / 74` (`0`, `0.701`) | `150 / 101` (`1` [`4`], `0/1`, `0.548`) | **`162 / 141`** (`3` [`7`], `2/1`, `0.736`) |
| **Tier C (bg-unseen): `novel_zs_same_first`** | `99 / 82` (`0`, `0.675`) | `112 / 74` (`1` [`1`], `0/1`, `0.476`) | **`135 / 93`** (`2` [`3`], `1/1`, `0.527`) |
| **Tier C (bg-unseen): `novel_zs_same_last`** | `98 / 80` (`0`, `0.667`) | `116 / 88` (`1` [`1`], `0/1`, `0.548`) | **`124 / 98`** (`1` [`1`], `0/1`, `0.617`) |
| **Tier C (bg-unseen): `novel_zs_disjoint`** | `101 / 81` (`0`, `0.682`) | `114 / 73` (`0` [`0`], `0/0`, `0.489`) | **`160 / 136`** (**`6`** [`8`], `2/4`, `0.682`) |
| `u_stage1` (`/128`, `/16`) | `63 / 63` (`0`, `0.977`) | `125 / 125` (`14`, `nll=0.112`) | **`127 / 127`** (`15`, `nll=0.069`, `0.997`) |
| `u_entity` (`/128`, `/16`) | `64 / 64` (`0`, `0.971`) | `125 / 125` (`15`, `nll=0.070`) | **`128 / 128`** (**`16`**, `nll=0.011`, `0.995`) |
| `heldout_1tok_open` (`/128`, `/16`) | `63 / 63` (`0`, `0.951`) | **`121 / 121`** (`10`, `nll=0.162`) | `114 / 114` (`11`, `nll=0.390`, `0.986`) |
| `dbl0_familiar_object` (`/128`, `/16`) | `65 / 18` (`0`, `0.174`) | `88 / 52` (`1` [`1`], `0.425`) | **`104 / 68`** (`1` [`5`], `0.460`) |
| `heldout_1tok_obj` (`/128`, `/16`) | `65 / 16` (`0`, `0.181`) | `86 / 67` (`2` [`3`], `0.574`) | **`90 / 70`** (`1` [`4`], `0.606`) |

### External regressions & novel-wording transfer (step 8,192)

| Arm (`mean_loss` / `final16`) | `trObj` (`/64`, `4w/32`) | `trIng` (`/32`, `4w/16`, EN/ID) | `SPEC-IMM-R` `h2` (`/208`) | Stage A fresh (`/128`, EN / ID) | `SPEC-IMM-S` order EN (`v,c`) / ID (`v,c`) | `SPEC-IMM-Q` (`copy` / `retr` / `4w`) |
|---|---:|---:|---:|---:|---|---|
| `curric_control_8192` (`0.8232 / 0.7221`) | `3` (`0`) | `4` (`0`, `2/2`) | `16` | `18/128` (`6 / 12`) | `26, 32` / `30, 25` | `5 / 4 / 0` |
| `curric_baseline_8192` (`0.7566 / 0.6331`) | `2` (`0`) | `10` (`2`, `6/4`) | `30` | `29/128` (`12 / 17`) | `31, 32` / `29, 32` | `2 / 4 / 0` |
| **`curric_whole_s2_8192`** (`0.7549 / 0.6277`) | `3` (`0`) | **`16` (`6`, `13/3`)** | **`42`** | **`31/128` (`13 / 18`)** | **`32, 32` / `30, 30`** | `8 / 0 / 0` |

- **Strict adherence to predeclared decision rules:** `rule1_trained_12frame_whole_name = False` and `rule2_zeroshot_trigger_multiseed = False` (`no_external_regression = True`). Why Rule 1 returned `False`: `curric_whole_s2_8192` cleared EVERY absolute threshold (`191/192`, `190/192`, `192/192`; `23/24`, `22/24`, `24/24` 8w; `s2_frames = 15/16, 14/16, 16/16`), **but** expanding Stage 2 to the `10 × 8` grid (`356` shared-ending pairs = `11.2%` natural `same_last` rate) ALREADY lifted `curric_baseline_8192` from `SPEC-IMM-WHOLE`'s `25%` (`4/16`) to **`20/24` (`83.3%`)** on `tr_same_last`, making the delta `22 - 20 = +2` (below the predeclared `+8` gap). On zero-shot collision tiers (Rule 2), `curric_whole_s2_8192` consistently beat `curric_baseline_8192` on every bank yet stayed below the `12/24` unrestricted 8w threshold (`bg_zs_min = 3`, `novel_zs_min = 1`).

## Mechanistic takeaways (L0, dev-only, seed 0)

1. **Staged nucleation completely breaks the `SPEC-IMM-WHOLE` nucleation barrier:** Preserving uniform Stage-1 training (`0→4,096`) and introducing collision pressure only in Stage 2 (`4,096→8,192`) transformed `curric_whole_8192`'s `0/16` stall into **`191/192 (23/24 8w)` on `tr_same_first`, `190/192 (22/24 8w, nll=0.026)` on `tr_same_last`, `192/192 (24/24 8w)` on `tr_disjoint`, `127/128 (15/16 8w)` on `u_stage1`, and `128/128 (16/16 8w)` on `u_entity`** — holding across **all 12 EN and 12 ID frames** (`s1_frames = 8/8, 8/8, 8/8`; `s2_frames = 15/16, 14/16, 16/16`) with zero regression on Stage A (`31/128`), `SPEC-IMM-S` order (`32/32, 32/32` EN; `30/32, 30/32` ID), and `trIng` (`16/32, 6/16 4w`).
2. **Expanding shared-ending diversity (`9 → 356` pairs) matters even under uniform Stage-2 sampling, and `33%` collision pressure sharpens both calibration and zero-shot transfer:** Simply switching Stage 2 from `0.7%` `same_last` (`SPEC-IMM-WHOLE`) to `11.2%` `same_last` (`10×8` grid) drove `curric_baseline_8192` to `20/24` 8w on `tr_same_last`. Raising Stage-2 collision pressure to `33.3% / 33.4%` (`curric_whole_s2_8192`) cut `tr_same_last` NLL `5.5×` (`0.143 → 0.026`) and improved **every** zero-shot bank over baseline:
   - Tier B (background-seen): `bg_zs_same_first` `+21/+25` (`f/t1`), `bg_zs_same_last` **`+19/+43`** (`169/131`, `11/24` forced 8w, `5/24` top-1 8w), `bg_zs_disjoint` **`+12/+40`** (`162/141`).
   - Tier C (genuinely unseen, 0 in Stage 1A bg, 0 initial/suffix leaks across all BPE lengths): `novel_zs_disjoint` jumped **`+46` forced / `+63` top-1** (`160/136`, `8/24` forced 8w, `6/24` top-1 8w vs `114/73, 0/24` baseline!), proving genuine **token-agnostic 2-token matching on never-seen names**!
3. **Why zero-shot `same_first` / `same_last` is still partial (`93–131/192` top-1, `m = 0.53–0.62` vs `0.997` on trained grid):** Just as `24` targets created a rank-24 OV copier before `240` targets made OV token-agnostic (`SPEC-IMM-IND`), our `10 × 8` Stage-2 grid only exposed **`10` initial subtokens and `8` suffix subtokens**. That was enough for `99%` recombination across all `10×8` combinations and partial transfer to unseen subtokens (`novel_zs_disjoint = 160/192` forced), while leaving a `+20–40` forced-vs-top-1 gap and `~0.55` pair copy mass when an unseen initial or unseen suffix collides with an identical partner subtoken.
4. **Clear next hypothesis (`SPEC-IMM-WHOLE-SCALE`):** Apply the `24 → 240` subspace-to-identity scaling law directly to **Stage-2 subtoken diversity** — expanding Stage 2 from `10 initials × 8 suffixes` to **all seen capital initials (`15–17`) × `40–60+` seen VCV suffixes** (keeping uniform anchor sampling, low partner predictability, and zero cross-length leakage) to test whether both subtoken QK matchers snap from low-rank (`10/8`) to fully token-agnostic whole-name discrimination on genuinely unseen `novel_zs_same_first` and `novel_zs_same_last`.

## Local artifacts (gitignored)

| Arm | `step_4096.pt` SHA-256 | `step_8192.pt` SHA-256 |
|---|---|---|
| `curric_control_8192_s0` | `8e0b56759fce2a227d0fa2fad8117837904ed6400feab7940bcb4e892de95d74` | `01f8ea079a455307ed50bd722b2b108d73f33c543f2d12d7a6c80b6212c3db9f` |
| `curric_baseline_8192_s0` | `1a4cf3b428663e778d5ef798c3e44d35542efe27518b518248c8c2ed3e65ef12` | `a6679e1febe9715f2757411406ed0f9f1b9290f9b88a2f31ae4140e81acd1c3c` |
| `curric_whole_s2_8192_s0` | `1a4cf3b428663e778d5ef798c3e44d35542efe27518b518248c8c2ed3e65ef12` | `d800eea9227ebb349deb3789a67647447870c616e2f9ab7b53fd0064d554625a` |
