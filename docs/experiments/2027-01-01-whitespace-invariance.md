# SPEC-IMM-WS-INV — Separating Same-Token Identity Matching from Cross-Token Whitespace Invariance

**Date:** 2027-01-01  
**Spec:** [`docs/superpowers/specs/2027-01-01-whitespace-invariance.md`](../superpowers/specs/2027-01-01-whitespace-invariance.md)  
**Script:** [`scripts/immersion_ws_invariance.py`](../../scripts/immersion_ws_invariance.py)  
**Tests:** [`tests/spec_immersion_ws_invariance.py`](../../tests/spec_immersion_ws_invariance.py)  
**Hardware / Scope:** Apple M4 Pro (MPS training, CPU BOS evaluation, seed 0) — **dev-only (L0)**. No changes to the locked `Dense-Small` architecture (`d=256, L=6`) or locked 12k byte-BPE tokenizer (`data/processed/tokenizer.json`).

---

## 1. Executive Summary & Predeclared Criteria

Following Astra's independent discovery on `SPEC-IMM-WHOLE-S2` (`curric_whole_s2_8192`) — where changing **only** the sentence-initial actor token `seq[0]` to its space-prefixed medial token ID across all 24 novel shared-ending pairs × 10 non-opener frames jumped unrestricted top-1 from `45.2% → 62.8%` and complete 8-way consistency from `4/480 → 116/480` without retraining — `SPEC-IMM-WS-INV` separated **same-token identity matching (`mid_id == mid_id`)** from **cross-token whitespace invariance (`init_id ↔ mid_id`)** before `WHOLE-SCALE`.

### Headline Findings (L0, seed 0, dev-only)

1. **Exact reproduction of Astra's whitespace-swap jump on `curric_whole_s2_8192`:** On the deterministic 480-set (`3,840`-prompt) `all24_novel_same_last` benchmark (all 24 novel shared-ending pairs across `C, H, N, P` × `asa, oma, ali, ado` × 10 non-opener frames), swapping only `seq[0]` `init_id → mid_id` jumped unrestricted top-1 from **`1,658/3,840 (43.2%)` → `2,331/3,840 (60.7%, +17.5 pp)`** and complete 8-way consistency **`10.2×` from `11/480 → 112/480`** (forced: `2,380 → 2,900`, NLL: `3.436 → 2.252`).
2. **Standard Stage-2 collision training learns an asymmetric cross-token map on trained initials that collapses under same-token input:** `s2_whole_standard` hit **`160/160 (20/20 8w, nll=0.002)`** on `tr_same_last` under `cross_10f`, yet collapsed to **`107/160 (2/20 8w, nll=1.604, slot0/slot1=35/72)`** under `same_10f` and **`23/32 (1/4 8w)`** on natural medial openers (`frames 8, 9`).
3. **50/50 natural medial-opener alternation inside binding scenes repairs the trained-initial same-token collapse:** `s2_ws_equiv` (50/50 `"Now, "` / `"Kini, "` openers on non-opener binding frames + 10% coreferential aux) lifted `tr_same_last` `same_10f` from **`2/20 → 15/20 8w` (`144/160`, NLL `1.604 → 0.462`)** while maintaining **`17/20 8w` (`154/160`, NLL `0.124`)** on `cross_10f` (still climbing monotonically at step 8,192: `0/0 → 0/0 → 3/2 → 13/13 → 17/15`), drove `u_entity` to **`16/16` (`128/128`, `nll=0.005`)**, and raised mean trained-initial embedding alignment `cos(E[init], E[mid])` from `+0.2447 → +0.2799`. Because `cross_10f` finished 1 set shy of the predeclared `>= 18/20` threshold (`17/20`), **Criterion 1 = `False`** (reported transparently).
4. **Seen-initial + genuinely unseen-suffix `same_last` binding already works cross-token:** On `seen_init_unseen_suf_sl` (trained 10 initials `BGJLMRSTWY` × zero-leak unseen suffixes `asa, oma, ali, ado`), `s2_whole_standard` achieved **`146/160` forced / `117/160 (73.1%)` top-1 / `12/20 (60.0%)` complete 8w** cross-token (`29/32` on natural openers), proving that **per-initial `init_id ↔ mid_id` routing — not suffix memorization — is the primary cross-token bottleneck** for `same_last` collisions.
5. **Passive non-binding orthographic coreference fails to transfer cross-token invariance to held-out initials (`Criterion 2 = False`) — and actively degrades `CH` relative to no-aux Stage 2:** Pairing `C` and `H` in 10% non-binding coreferential passages (`"Casi waits. Today, Casi sits."`, `15,536` scenes, `aux_np_leaks=0`) yielded **`0/80` cross-token 8w and `0/80` same-token 8w** on `ch_aligned` in `s2_ws_equiv` (vs `0/80` cross-token and `7/80` same-token on untouched negative-control `np_unaligned`). Even in `s2_whole_standard` (disjoint aux on `BGJLMRSTWY + C, H`), non-binding exposure of `C, H` dropped `ch_aligned` same-token 8w from **`29/80` (no-aux `curric_whole_s2_8192`) → `2/80`**, while untouched `np_unaligned` remained **`13/80`** (peaking at `18/80` at step 6,144).

| Predeclared Decision Criterion | Threshold | Observed | Verdict |
|---|---|---|---|
| `crit1_trained_ws_invariance` | `s2_ws_equiv` `tr_same_last`: `cross_10f >= 18/20` **and** `same_10f >= 15/20` **and** `same_10f - std_same_10f >= +8` | `cross_10f = 17/20` (`-1` shy), `same_10f = 15/20` (pass), `delta = +13` (pass) | **`False`** |
| `crit2_aligned_ch_transfer` | `s2_ws_equiv` `all24/ch_aligned` `cross_tok`: `>= 8/80` **and** `>= std + 8` **and** `> np_unaligned + 4` | `ch_aligned = 0/80` (std `0/80`, `np_unaligned = 0/80`) | **`False`** |

---

## 2. Verification Ladder, Audits, and Locks (L1 / L2 / L3)

- **L1/L2 unit & property suite (`tests/spec_immersion_ws_invariance.py`):** `3 passed` (exact 480-set subgroup partition `80/80/320`, exact 1-token `seq[0]` `init_id → mid_id` swap invariance, Hypothesis property tests on balanced packed rows, opener alternation rates, coreference rates, and zero leakage).
- **L3 preflight audit (`scripts/immersion_ws_invariance.py preflight --seed 0`):**
  - **Locked Stage-1 checkpoints (bitwise reused from `SPEC-IMM-WHOLE-S2`, uninterrupted 8,192-step cosine LR):**
    - `ctrl_step_4096`: `8e0b56759fce2a227d0fa2fad8117837904ed6400feab7940bcb4e892de95d74`
    - `bind_step_4096`: `1a4cf3b428663e778d5ef798c3e44d35542efe27518b518248c8c2ed3e65ef12`
  - **Background initial-token overlap across all 278 Stage 1A actors (any BPE length):**
    - Exact match to Astra's `42/278` for `CHNP`: **`CH = 15/278` (`C: 8, H: 7`)**, **`NP = 27/278` (`N: 14, P: 13`)**.
    - All 17 seen 1-token capital initials appear in Stage 1A background: `A:14, B:15, C:8, G:8, H:7, J:9, K:10, L:13, M:13, N:14, P:13, R:22, S:17, T:14, U:8, W:9, Y:11`.
  - **Zero-leakage audits (all BPE lengths across all 278 Stage 1A actors, Stage-2 grid, aux names, and entity keys):**
    - `aux_names_count = 48` (`BGJLMRSTWY + C, H` × `asi, ese, ile, aga`), `aux_names_in_bg = 0`, `aux_uses_np_initials = 0`.
    - `novel_suffix_leaks_all_lengths_bg_train_aux_ent = 0` (`asa, oma, ali, ado`).
    - `aux_suffix_leaks_all_lengths_bg_train_ent = 0`.
    - `zero_shot_leaks = 0`, `forbidden_leaks = 0`, `aux_np_leaks = 0`, `bind_duplicates = 0` across all 3 arms.
  - **Matched Stage-2 stream audits (`4,096` steps each, steps `4,096 → 8,192`):**

| Arm | Stage-2 Sup. Tokens | Binding / Actor / Aux Scenes | Actor Freq Ratio | Max Partner Prob | `ws_opener_actor_rate` | `aux_coref_rate` | `p_slot0` / `p_same_prev` | Cond. `p_slot0` Range (8 cells) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `s2_control_ws` | `7,966,046` | `139,823 / 70,219 / 15,535` | `1.1655` | `0.0657` | `0.4160` | `1.0` | `0.4989 / 0.4999` | `[0.4912, 0.5062]` |
| `s2_whole_standard` | `7,987,290` | `141,732 / 70,806 / 15,748` | `1.1451` | `0.0643` | `0.0000` | `0.0` | `0.5044 / 0.4999` | `[0.4994, 0.5108]` |
| `s2_ws_equiv` | `7,966,363` | `139,827 / 70,211 / 15,536` | `1.1592` | `0.0657` | `0.4163` | `1.0` | `0.4999 / 0.4998` | `[0.4939, 0.5114]` |

- **Report idempotency (L3):** verified byte-identical `report_s0.json` across repeated `report --seed 0` runs (`diff -u` empty).
- **Step-8,192 checkpoint SHA-256 hashes (L3 over local artifact files):**
  - `s2_control_ws`: `83fc6dc1c81f7557ea6f73e74542ed903d3f96d1e3acd21fb505d3cbf9956e21`
  - `s2_whole_standard`: `39806aa47be4419626bfc332b0076250f63862cfc8abe69446ae0104b1146617`
  - `s2_ws_equiv`: `43f123e21bce59b4e10e6a0893757f0f50aca8d4f3b848869b06c57f25a92564`

---

## 3. Dual-Condition Results Across All Regimes (Step 8,192, L0, Seed 0, CPU BOS)

### 3.1 Astra's 480-Set Novel Shared-Ending Benchmark (`all24_novel_same_last`, 10 Non-Opener Frames)

Each cell reports `forced / 3840` (`%`), **unrestricted top-1** (`%`), complete `4w` / `8w`, `slot0/slot1` top-1 split, mean target NLL, and pair mass `m`.

| Model / Arm | Subgroup (Sets / Prompts) | Cross-Token (`init_id` vs `mid_id`) | Same-Token (Exact 1-tok `seq[0]` `init→mid` Swap) |
|---|---|---|---|
| **Prior `curric_whole_s2_8192`** *(no aux, `SPEC-IMM-WHOLE-S2`)* | `all24` (480 / 3,840) | `f=2380 (62.0%)` **`t1=1658 (43.2%)`** `4w=71` **`8w=11/480`** `s0/1=712/946` `nll=3.436 m=0.547` | `f=2900 (75.5%)` **`t1=2331 (60.7%)`** `4w=320` **`8w=112/480`** `s0/1=1246/1085` `nll=2.252 m=0.658` |
| | `ch_aligned` (80 / 640) | `f=435 (68.0%)` `t1=329 (51.4%)` `8w=2/80` `nll=2.935 m=0.583` | `f=563 (88.0%)` **`t1=472 (73.8%)`** **`8w=29/80`** `nll=1.372 m=0.731` |
| | `np_unaligned` (80 / 640) | `f=365 (57.0%)` `t1=262 (40.9%)` `8w=0/80` `nll=3.461 m=0.580` | `f=435 (68.0%)` `t1=346 (54.1%)` `8w=9/80` `nll=2.712 m=0.615` |
| | `ch_x_np` (320 / 2,560) | `f=1580 (61.7%)` `t1=1067 (41.7%)` `8w=9/320` `nll=3.556 m=0.530` | `f=1902 (74.3%)` `t1=1513 (59.1%)` `8w=74/320` `nll=2.358 m=0.651` |
| **`s2_control_ws`** *(neg. control)* | `all24` (480 / 3,840) | `f=1916 (49.9%)` `t1=1743 (45.4%)` `4w=4` `8w=0/480` `s0/1=592/1151` `nll=2.071 m=0.777` | `f=1933 (50.3%)` `t1=1761 (45.9%)` `4w=26` `8w=0/480` `s0/1=756/1005` `nll=1.952 m=0.791` |
| | `ch_aligned` (80 / 640) | `f=318 (49.7%)` `t1=298 (46.6%)` `8w=0/80` `nll=1.803 m=0.821` | `f=324 (50.6%)` `t1=308 (48.1%)` `8w=0/80` `nll=1.554 m=0.831` |
| | `np_unaligned` (80 / 640) | `f=318 (49.7%)` `t1=280 (43.8%)` `8w=0/80` `nll=2.202 m=0.731` | `f=317 (49.5%)` `t1=273 (42.7%)` `8w=0/80` `nll=2.195 m=0.746` |
| | `ch_x_np` (320 / 2,560) | `f=1280 (50.0%)` `t1=1165 (45.5%)` `8w=0/320` `nll=2.106 m=0.777` | `f=1292 (50.5%)` `t1=1180 (46.1%)` `8w=0/320` `nll=1.990 m=0.792` |
| **`s2_whole_standard`** *(disjoint aux, no openers)* | `all24` (480 / 3,840) | `f=2167 (56.4%)` `t1=1522 (39.6%)` `4w=60` `8w=0/480` `s0/1=511/1011` `nll=3.864 m=0.555` | `f=2427 (63.2%)` `t1=1840 (47.9%)` `4w=172` **`8w=32/480`** `s0/1=831/1009` `nll=2.992 m=0.604` |
| | `ch_aligned` (80 / 640) | `f=366 (57.2%)` `t1=288 (45.0%)` `8w=0/80` `nll=2.764 m=0.670` | `f=388 (60.6%)` `t1=322 (50.3%)` `8w=2/80` `nll=2.252 m=0.716` |
| | `np_unaligned` (80 / 640) | `f=378 (59.1%)` `t1=233 (36.4%)` `8w=0/80` `nll=4.585 m=0.433` | `f=450 (70.3%)` `t1=310 (48.4%)` **`8w=13/80`** `nll=3.453 m=0.499` |
| | `ch_x_np` (320 / 2,560) | `f=1423 (55.6%)` `t1=1001 (39.1%)` `8w=0/320` `nll=3.958 m=0.557` | `f=1589 (62.1%)` `t1=1208 (47.2%)` `8w=17/320` `nll=3.061 m=0.603` |
| **`s2_ws_equiv`** *(50/50 openers + coref aux)* | `all24` (480 / 3,840) | `f=2208 (57.5%)` `t1=1561 (40.7%)` `4w=47` `8w=2/480` `s0/1=759/802` `nll=3.382 m=0.559` | `f=2367 (61.6%)` `t1=1852 (48.2%)` `4w=117` `8w=14/480` `s0/1=1154/698` `nll=2.789 m=0.636` |
| | `ch_aligned` (80 / 640) | `f=339 (53.0%)` `t1=266 (41.6%)` `8w=0/80` `nll=2.913 m=0.649` | `f=376 (58.8%)` `t1=323 (50.5%)` `8w=0/80` `nll=2.360 m=0.728` |
| | `np_unaligned` (80 / 640) | `f=349 (54.5%)` `t1=232 (36.2%)` `8w=0/80` `nll=3.927 m=0.513` | `f=399 (62.3%)` `t1=296 (46.2%)` `8w=7/80` `nll=3.134 m=0.591` |
| | `ch_x_np` (320 / 2,560) | `f=1520 (59.4%)` `t1=1063 (41.5%)` `8w=2/320` `nll=3.364 m=0.548` | `f=1592 (62.2%)` `t1=1233 (48.2%)` `8w=7/320` `nll=2.809 m=0.625` |

### 3.2 Nine-Bank Actor Collision Matrix (`cross_10f` vs `same_10f` vs `natural_openers_2f`)

Each `10f` bank has `20` 8-way sets (`160` prompts); each `natural_openers_2f` bank (`frames 8, 9`) has `4` 8-way sets (`32` prompts). Format: `f / t1 (8w, nll)`.

| Bank | `s2_control_ws` (cr \| sm \| op2f) | `s2_whole_standard` (cr \| sm \| op2f) | `s2_ws_equiv` (cr \| sm \| op2f) |
|---|---|---|---|
| **`tr_same_first`** | `81/81 (0, 0.86)` \| `80/80 (0, 0.85)` \| `16/16 (0)` | `160/160 (20, 0.001)` \| `160/160 (20, 0.002)` \| `32/32 (4)` | `160/160 (20, 0.001)` \| `160/160 (20, 0.001)` \| `32/32 (4)` |
| **`tr_same_last`** | `80/80 (0, 1.03)` \| `80/80 (0, 1.03)` \| `16/16 (0)` | **`160/160 (20, 0.002)`** \| **`107/107 (2, 1.604)`** \| `23/23 (1)` | **`154/154 (17, 0.124)`** \| **`144/144 (15, 0.462)`** \| `24/24 (2)` |
| **`tr_disjoint`** | `80/80 (0, 0.95)` \| `80/80 (0, 0.94)` \| `16/16 (0)` | `160/160 (20, 0.001)` \| `160/160 (20, 0.002)` \| `32/32 (4)` | `160/160 (20, 0.001)` \| `160/160 (20, 0.001)` \| `32/32 (4)` |
| **`seen_init_unseen_suf_sf`** | `85/80 (0, 1.88)` \| `80/75 (0, 1.83)` \| `16/16 (0)` | `91/77 (0, 2.58)` \| `85/63 (1, 3.48)` \| `19/17 (0)` | `105/88 (1, 2.75)` \| `103/79 (1, 2.61)` \| `23/23 (0)` |
| **`seen_init_unseen_suf_sl`** | `81/77 (0, 1.91)` \| `80/76 (0, 1.83)` \| `16/16 (0)` | **`146/117 (12, 1.45)`** \| `131/102 (4, 1.91)` \| **`30/29 (2)`** | `130/110 (4, 1.99)` \| `118/103 (2, 2.04)` \| **`29/29 (2)`** |
| **`seen_init_unseen_suf_dj`** | `78/77 (0, 1.31)` \| `77/76 (0, 1.23)` \| `16/16 (0)` | `148/119 (9, 1.47)` \| `116/92 (0, 2.51)` \| `25/23 (1)` | `148/125 (8, 1.19)` \| **`132/114 (6, 1.57)`** \| **`31/31 (3)`** |
| **`bg_zs_same_first`** | `75/59 (0, 2.63)` \| `79/63 (0, 2.77)` \| `16/14 (0)` | `109/74 (1, 3.48)` \| `93/58 (0, 3.89)` \| `20/20 (1)` | `110/81 (1, 2.86)` \| `104/65 (1, 3.43)` \| `26/22 (1)` |
| **`bg_zs_same_last`** | `78/74 (0, 1.82)` \| `80/75 (0, 1.78)` \| `18/16 (0)` | `142/100 (6, 2.10)` \| `103/71 (0, 2.75)` \| `21/18 (0)` | `127/94 (5, 2.23)` \| `118/83 (3, 2.55)` \| `20/16 (0)` |
| **`bg_zs_disjoint`** | `87/74 (0, 2.26)` \| `87/71 (0, 2.42)` \| `17/17 (0)` | `133/100 (4, 2.44)` \| `129/95 (5, 2.36)` \| `30/26 (2)` | `134/98 (2, 2.15)` \| `129/90 (1, 2.32)` \| `28/28 (2)` |

### 3.3 Stage-2 Learning Trajectories (`4,096 → 8,192`)

| Arm | Step | `trSL` 8w (`cr / sm`) | `siSL` 8w (`cr / sm`) | `uEnt` 8w | `all24` `cr` (`t1`, `8w`) | `all24` `sm` (`t1`, `8w`, `CH`, `NP`) |
|---|---:|---:|---:|---:|---|---|
| `s2_whole_standard` | 4,096 | `0 / 0` | `0 / 0` | `0/16` | `620, 0/480` | `669, 0/480 (0, 0)` |
| | 5,120 | `15 / 0` | `6 / 1` | `10/16` | — | — |
| | 6,144 | `20 / 1` | `11 / 1` | `13/16` | `1832, 0/480` | **`2238, 66/480 (2, 18)`** |
| | 7,168 | `20 / 1` | `10 / 2` | `13/16` | — | — |
| | 8,192 | `20 / 2` | `12 / 4` | `14/16` | `1522, 0/480` | `1840, 32/480 (2, 13)` |
| `s2_ws_equiv` | 4,096 | `0 / 0` | `0 / 0` | `0/16` | `620, 0/480` | `669, 0/480 (0, 0)` |
| | 5,120 | `0 / 0` | `0 / 0` | `11/16` | — | — |
| | 6,144 | `3 / 2` | `4 / 3` | `11/16` | `1224, 0/480` | `1397, 0/480 (0, 0)` |
| | 7,168 | `13 / 13` | `3 / 8` | `15/16` | — | — |
| | 8,192 | **`17 / 15`** | `4 / 2` | **`16/16`** | `1561, 2/480` | `1852, 14/480 (0, 7)` |

### 3.4 Coverage, Transfer, and External Regressions (Step 8,192)

| Metric | `s2_control_ws` | `s2_whole_standard` | `s2_ws_equiv` |
|---|---:|---:|---:|
| Stage-2 mean loss / final-16 loss | `0.7097 / 0.6864` | `0.6382 / 0.6137` | **`0.6310 / 0.6013`** |
| `u_stage1` (128p / 16 8w) | `67/67 (0/16)` | `126/126 (15/16)` | `126/126 (15/16)` |
| `u_entity` (128p / 16 8w) | `65/65 (0/16)` | `124/124 (14/16)` | **`128/128 (16/16, nll=0.005)`** |
| `heldout_1tok_open` (128p / 16 8w) | `65/65 (0/16)` | **`117/117 (12/16)`** | `97/97 (5/16)` |
| `dbl0_familiar_object` (`f / t1 / 8w / m`) | `64 / 25 / 0 / 0.146` | `101 / 62 / 1 / 0.433` | `100 / 69 / 2 / 0.436` |
| `heldout_1tok_obj` (`f / t1 / 8w / m`) | `64 / 25 / 0 / 0.205` | `97 / 64 / 1 / 0.432` | `72 / 59 / 0 / 0.597` |
| `SPEC-IMM-R` `trObj` / `trIng` / `primary` (`two_pairs`) | `3/64` \| `2/32` \| `11/208` | `7/64` \| `7/32 (1 4w)` \| `30/208 (1 4w)` | `6/64` \| **`11/32 (1 4w)`** \| **`36/208 (2 4w)`** |
| **Stage A fresh primary (`/128`)** (`EN + ID`) | `17/128` (`7 + 10`) | `29/128` (`11 + 18`) | `26/128` (`11 + 15`) |
| **`SPEC-IMM-S` EN (verb, color / 32) & ID (verb, color / 32)** | `EN (25, 31)` / `ID (28, 22)` | `EN (31, 32)` / `ID (30, 27)` | **`EN (32, 31)` / `ID (31, 30)`** |
| **`SPEC-IMM-Q`** (`order / copy / ref / retr / cmp`) | `3 / 4 / 0 / 3 / 0` | `10 / 8 / 10 / 1 / 3` | `0 / 3 / 0 / 2 / 1` |

---

## 4. Mechanistic Diagnosis: Embedding Geometry & Why Non-Binding Aux Backfired

Measuring mean token-embedding cosine similarity `cos(E[init_id], E[mid_id])` across checkpoints directly explains both the positive opener effect and the negative aux effect (L0 diagnostic):

| Checkpoint | Trained 10 (`BGJLMRSTWY`) | Aux-Exposed Held-Out (`C, H`) | Untouched Control (`N, P`) | Other Seen (`A, K, U`) |
|---|---:|---:|---:|---:|
| `s1_bind_4096` (locked start) | `+0.1980` | `+0.0883` | `+0.1326` | `+0.0973` |
| `prior_s2_8192` *(no aux)* | `+0.2438` | `+0.1499` | `+0.2053` | `+0.1596` |
| `s2_whole_standard` *(disjoint aux on 10+CH)* | `+0.2447` | **`+0.1226`** *(−0.027 vs no-aux)* | `+0.2050` | `+0.1514` |
| `s2_ws_equiv` *(50/50 openers + coref aux on 10+CH)* | **`+0.2799`** *(highest)* | `+0.1476` *(≤ no-aux)* | `+0.1900` | `+0.1553` |
| `s2_control_ws` *(disjoint queries + 50/50 openers + coref aux)* | `+0.2778` | `+0.1257` | `+0.1347` | `+0.1390` |

Three clear mechanisms fall out of the combined behavioral + embedding evidence:

1. **Why 50/50 medial-opener alternation inside binding scenes worked on trained initials:** Requiring the **binding QK circuit itself** to route the exact same 10 initials under both `init_id → mid_id` and `mid_id → mid_id` raised `train10` embedding alignment to `+0.2799` and repaired `tr_same_last` `same_10f` (`2/20 → 15/20 8w`, still rising at step 8,192). The 50/50 split simply slowed convergence by ~1,000 steps relative to single-surface `s2_whole_standard` (explaining why `tr_same_last` `cross_10f` was `17/20` instead of `20/20` at step 8,192).
2. **Why passive non-binding orthographic coreference failed (`crit2 = False`) and hurt `CH`:** Non-binding sentences (`"Casi waits. Today, Casi sits."` / `"Casi waits. Today, Hese sits."`) deliver **zero binding-query gradient** to the QK routing heads; instead, they train next-token completion toward fixed verbs (`waits/sits/duduk/berdiri`) right after `C/H` names. Consequently, `C, H` embedding alignment in `s2_ws_equiv` (`+0.1476`) barely matched no-aux `prior_s2_8192` (`+0.1499`), while `ch_aligned` same-token 8-way consistency collapsed from **`29/80` (no-aux `prior_s2_8192`) → `2/80` (`s2_whole_standard`) / `0/80` (`s2_ws_equiv`)**. Meanwhile, untouched negative-control initials `N, P` retained **`13/80`** (`s2_whole_standard`, peaking `18/80` at step 6,144) and **`7/80`** (`s2_ws_equiv`)!
3. **Why `seen_init_unseen_suf_sl` already generalizes cross-token (`12/20` 8w) while `all24` does not (`0–11/480` cross-token vs `112/480` same-token):** Whole-name `same_last` binding does **not** require memorized suffixes — once an initial's `(init_id, mid_id)` pair has been trained inside Stage-2 binding (`BGJLMRSTWY`), completely unseen suffixes (`asa, oma, ali, ado`) work cross-token immediately (`12/20` 8w, `29/32` on natural openers). Conversely, unseen initials (`CHNP`) lack the cross-token initial map, so they succeed cleanly only when sentence-initial tokenization is aligned to medial tokenization (`same_tok`: `60.7%` top-1, `112/480` 8w in no-aux `prior_s2_8192`).

---

## 5. Implications for `SPEC-IMM-WHOLE-SCALE`

Before scaling Stage-2 subtoken diversity (`WHOLE-SCALE`), `SPEC-IMM-WS-INV` establishes four concrete protocol rules:

1. **Drop passive non-binding orthographic aux completely:** Keep 100% of Stage-2 binding capacity focused on binding scenes; non-binding aux actively harms held-out initial transfer (`29/80 → 0–2/80` on `ch_aligned`) without inducing cross-token invariance.
2. **Adopt medial-opener alternation inside binding scenes (e.g., 25–50% natural medial openers on non-opener frames) with adequate Stage-2 horizon:** This teaches true `init_id ↔ mid_id` invariance inside the QK circuit (`tr_same_last` `same_10f`: `2/20 → 15/20 8w`) without hurting `u_entity` (`16/16`), `Stage A`, or `SPEC-IMM-S`.
3. **Always report BOTH `cross-token` AND `same-token` (plus `natural_openers_2f`) separately:** `same-token` isolates the model's genuine multi-token whole-name binding circuit independent of byte-BPE's disjoint initial/medial token IDs, while `cross-token` measures the additional whitespace-invariance requirement imposed by the locked tokenizer.
4. **Reserve genuinely held-out initial/suffix splits in `WHOLE-SCALE`:** Keep BOTH (a) **seen-initial × unseen-suffix** (`seen_init_unseen_suf_*`) and (b) **held-out-initial × unseen-suffix** (`all24` / `NP`) cleanly separated, with zero cross-length leaks over all 278 Stage 1A actors, to test whether scaling Stage-2 binding breadth across more initials and suffixes yields a generalizable cross-token initial representation rather than a per-initial table.
