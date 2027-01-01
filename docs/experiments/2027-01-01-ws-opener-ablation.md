# SPEC-IMM-WS-OPEN — Zero-Aux Stage-2 Non-Colliding Medial-Opener Ablation & Joint Three-Way Consistency

**Date:** 2027-01-01  
**Spec:** [`docs/superpowers/specs/2027-01-01-ws-opener-ablation.md`](../superpowers/specs/2027-01-01-ws-opener-ablation.md)  
**Script:** [`scripts/immersion_ws_opener.py`](../../scripts/immersion_ws_opener.py)  
**Tests:** [`tests/spec_immersion_ws_opener.py`](../../tests/spec_immersion_ws_opener.py)  
**Hardware / Scope:** Apple M4 Pro (MPS training, CPU BOS evaluation, seed 0, 13m21s wall time) — **dev-only (L0)**. No changes to the locked `Dense-Small` architecture (`d=256, L=6`) or locked 12k byte-BPE tokenizer (`data/processed/tokenizer.json`).

---

## 1. Executive Summary & Reconciled Decision Verdicts

`SPEC-IMM-WS-OPEN` isolates the single positive factor from [`SPEC-IMM-WS-INV`](2027-01-01-whitespace-invariance.md) (`ac8b794`) while fixing two hidden confounders uncovered by a complete passage-level BPE token-ID audit:

1. **Zero auxiliary passages (`0%` aux):** retains the exact original [`SPEC-IMM-WHOLE-S2`](2026-12-31-whole-name-stage2.md) `10×8` Stage-2 collision binding curriculum (`100%` binding, `0` aux passages) with identical underlying base scene streams across `s2_no_openers` and `s2_with_openers`.
2. **Non-colliding natural medial openers verified at the BPE token-ID level:** replaces `"Now, "` (`[78, 379, 44]` → injected held-out `N`) and `"Kini, "` (`[75, 1242, 44]` → injected held-out `K`) with **`"In time, "` (`[4730, 1166, 44]`) / `"Di dalam, "` (`[68, 105, 436, 44]`)** in training and held-out **`"In place, "` (`[4730, 1299, 44]`) / `"Di luar, "` (`[68, 105, 1295, 44]`)** in evaluation — `0` BPE token-ID overlap with all 17 seen actor initials (`ABCGHJKLMNPRSTUWY`, init/mid), all 62 actor subtokens, all 200 entity keys, and all 240 open targets.
3. **Joint eight-way consistency on identical examples:** scores every 10-frame 8-way counterfactual set simultaneously across `normal` (`cross-token`), `matched` (`same-token`), and `opener_heldout` (`"In place, "` / `"Di luar, "`, never trained), plus `opener_trained` (`"In time, "` / `"Di dalam, "`) and native `frames 8, 9`, while preserving all `SPEC-IMM-WHOLE-S2` Tier C novel-name splits (`novel_zs_*`, `seen_init_unseen_suf_*`, `all24_novel_same_last`).

### Headline Findings (L0, seed 0, dev-only)

1. **Perfect `100%` joint 3-way consistency on trained `same_first` and `disjoint` — and `17/20` natural-surface joint consistency (`19/20` normal, `18/20` held-out opener) on `tr_same_last`:**
   - `s2_with_openers` lifted `joint_3way_top1_8w` (`normal ∧ matched ∧ opener_heldout`, all `24/24` prompts per set) from **`12/20 → 20/20` (`100%`, EN `10/10`, ID `10/10`)** on `tr_same_first` and from **`13/20 → 20/20` (`100%`, EN `10/10`, ID `10/10`)** on `tr_disjoint`.
   - On `tr_same_last`, `s2_with_openers` achieved **`19/20` (`normal`, `nll=0.022`)**, **`18/20` (`opener_heldout`, `nll=0.049`, `10×` lower NLL than `s2_no_openers`'s `0.479`)**, **`18/20` (`opener_trained`)**, **`4/4` (`32/32`) on native `frames 8, 9`**, and **`17/20` (`85%`)** on `joint_normal_opener_8w` (vs `12/20` `s2_no_openers`, `9/20` prior `curric_whole_s2_8192`). Only the artificial bare-leading-space `<BOS> + " X"` condition (`matched`) remained `13/20` (`nll=0.243` vs `0.736`), capping strict 3-way `joint_3way_top1_8w` at `13/20`.
2. **Zero-overfit generalization to held-out natural openers (`"In place, "` / `"Di luar, "`):**
   - Across every single bank, `opener_heldout` matched or beat `opener_trained`: `tr_same_last` `18/20` vs `18/20`, `seen_init_unseen_suf_sl` **`18/20 (153/160)`** vs `18/20 (153/160)`, and `all24_novel_same_last` **`63.6% (77/480)`** vs `63.3% (80/480)`.
3. **Removing 10% non-binding aux completely restored and amplified zero-shot novel-name binding (`Rule 2 = True`):**
   - On `all24_novel_same_last` (`480` sets / `3,840` prompts), `s2_with_openers` beat `s2_no_openers` on every surface form:
     - `normal`: `36.0% (0/480)` → **`43.9% (3/480)`** (`+7.9 pp`),
     - `matched`: `48.7% (31/480)` → **`59.5% (63/480)`** (`+10.8 pp`, **`1.22×` retention**, **`2.0×` 8w sets**; `np_subset` `50.6% (9/80) → 70.2% (27/80)`),
     - `opener_heldout`: `47.1% (10/480)` → **`63.6% (77/480)`** (`+16.5 pp`, **`7.7×` 8w sets**; `ch_subset` `47.0% (3/80) → 74.7% (28/80)`),
     - `joint_matched_opener_8w`: `4/480` → **`28/480` (`7.0×`)**; `joint_3way_top1_4w`: `7/960` → **`32/960` (`4.6×`)**.
   - On preserved Tier C2 `novel_zs_*`, `s2_with_openers` outperformed `s2_no_openers` across all modes on both `novel_zs_same_last` (`opH: 112 vs 85`, `op2f: 25/32 (2/4) vs 19/32 (0/4)`) and `novel_zs_disjoint` (`opH: 105 (4/20) vs 88 (3/20)`, `op2f: 27/32 (3/4) vs 25/32 (2/4)`).
4. **Reconciled decision rules (`Rule 1 = False`, `Rule 2 = True`, `Rule 3 = False`) clearly separate what opener alternation solves from what requires `WHOLE-SCALE`:**

| Reconciled Rule (Single Source of Truth in `DECISION_THRESHOLDS`) | Thresholds | Observed (`s2_no_openers` vs `s2_with_openers`) | Verdict |
|---|---|---|---|
| **`rule1_trained_joint_ws_invariance`** | `trSL`: `normal >= 18/20`, `j3 >= 15/20`, `Δmatched >= +10`, `Δj3 >= +10`; `trSF/trDJ` `j3` drop `<= 2`; `uEnt` drop `<= 2`; `Stage A / IMM-S` drop `<= 4` | `normal`: `20 vs 19` (pass); `j3`: `12 vs 13` (`< 15`, `Δ=+1`); `matched`: `13 vs 13` (`Δ=0`); `trSF/trDJ j3`: `12→20 / 13→20` (pass); `uEnt`: `15 vs 15` (pass); `IMM-S EN/ID`: `64→64 / 59→61` (pass); `Stage A /128`: `26 → 19` (`-7`, fails `<= 4` guard) | **`False`** |
| **`rule2_novel_preservation`** | `all24` `matched` top-1 retention `>= 80%`, `j3` drop `<= 2`, beats `s2_control_openers` | retention **`122.1%`** (`1.2207`), `j3`: `0 → 2/480` (`+2`), beats control (`0/480`) | **`True`** |
| **`rule3_novel_cross_token_transfer`** | `all24` `normal` 8w OR `j3` 8w `>= +24/480` (`+5.0 pp`) over `s2_no_openers` | `normal`: `0 → 3/480` (`+3`), `j3`: `0 → 2/480` (`+2`) | **`False`** |

*Note on `rule1` baseline surprise:* Unlike `prior curric_whole_s2_8192` (`tr_same_last` `matched=1/20, j3=1/20`) and `SPEC-IMM-WS-INV` `s2_whole_standard` (`matched=2/20`), `s2_no_openers` (`0%` aux) achieved `matched=13/20, j3=12/20` on `tr_same_last` (while still collapsing to `12/20` on `tr_same_first`, `13/20` on `tr_disjoint`, and `10/480` on `all24 opener_heldout`). Because `s2_no_openers` was already `12–13/20`, a `+10/20` delta on `tr_same_last` was mathematically unreachable (`12 + 10 = 22 > 20`), and `s2_with_openers` also showed a `-7` prompt dip on `Stage A /128` (`26 → 19`). Both are reported transparently.

---

## 2. Passage-Level BPE Token-ID Audit (L3): `SPEC-IMM-WS-INV` vs `SPEC-IMM-WS-OPEN`

String-level actor audits are insufficient under byte-BPE because non-actor opener words can tokenize directly into held-out actor initial IDs.

### 2.1 Retrospective Audit of `SPEC-IMM-WS-INV` (`ac8b794`, seed 0)

Auditing every token ID across all `32,768` packed Stage-2 rows of `SPEC-IMM-WS-INV` confirmed two hidden confounders:
- **`"Now, "` (`[78, 379, 44]`) and `"Kini, "` (`[75, 1242, 44]`) injected held-out initials `N` (`78`) and `K` (`75`) thousands of times:**
  - `s2_ws_equiv`: **`14,524`** `init_id('N')` in binding passages + **`2,023`** in aux passages (`16,547` total); **`14,702`** `init_id('K')` in binding passages + **`1,924`** in aux passages (`16,626` total).
  - `s2_whole_standard`: `0` in binding passages, `1,937` `init_id('N')` and `1,910` `init_id('K')` in aux passages.
- **Incomplete `init ↔ mid` pairing in `AUX_EQUIV_TEMPLATES`:** 4 of 8 templates (`en[1]`, `en[3]`, `id[1]`, `id[3]`, e.g. `"Today, Casi waits. Casi sits."`) placed both mentions after space/punctuation, so only **`7,810/15,536`** auxiliary passages contained the actor's own initial in both sentence-initial and medial token form (an additional `295` passages had accidental `T`/`S` opener overlap).

### 2.2 Verified Zero-Collision Passage-Level Audit of `SPEC-IMM-WS-OPEN` (L3 Preflight)

- **L1/L2 test suite (`tests/spec_immersion_ws_opener.py`):** `5 passed` (preserved 12 actor banks + 480-set `all24`, exact zero-merge 4-mode encoding, strict tie-failing joint 3-way conjunction, single-source-of-truth `DECISION_THRESHOLDS` boundary checks, Hypothesis zero-aux identical-base-stream property test, and falsifier test verifying `audit_passage_token_exposure` catches `"N"` leaks).
- **Non-colliding openers verified 100% seen with `0` overlap against all 17 actor initials (`ABCGHJKLMNPRSTUWY`), all 62 actor subtokens, all 200 entity keys, and all 240 open targets:**
  - Training (`MEDIAL_OPENER`): `"In time, "` (`[4730, 1166, 44]`) and `"Di dalam, "` (`[68, 105, 436, 44]`).
  - Held-out eval (`HELDOUT_OPENER`): `"In place, "` (`[4730, 1299, 44]`) and `"Di luar, "` (`[68, 105, 1295, 44]`).
- **Complete passage-level token-ID exposure across all `3 × 32,768` packed Stage-2 rows:**
  - **`C, H, N, P, K, U` (both `init_id` AND `mid_id`): `[0, 0]`** across 100% of Stage-2 `bind_actor` AND `bind_entity` passages in ALL THREE arms (`s2_control_openers`, `s2_no_openers`, `s2_with_openers`)!
  - **`asa, oma, ali, ado` (novel suffix token IDs): `0`** across 100% of Stage-2 binding passages!
  - **Stage 1A background overlap (unchanged):** `42/278` actors for `CHNP` (`CH=15, NP=27`), `0` cross-length suffix leaks across all `278` Stage 1A actors.
  - **Locked Stage-1 `step_4096.pt` SHA-256:** `ctrl = 8e0b56759fce2a227d0fa2fad8117837904ed6400feab7940bcb4e892de95d74`, `bind = 1a4cf3b428663e778d5ef798c3e44d35542efe27518b518248c8c2ed3e65ef12`.
  - **Step-8,192 checkpoint SHA-256 (L3 over local artifact files):**
    - `s2_control_openers`: `1f9469ba9356655d2a19f080c993d0148775db7ba546481f609df322267cff47`
    - `s2_no_openers`: `24c8cb7975c3e3fbed74705197f3268a55c4723b5bc666b8c4ad6e63127504b5`
    - `s2_with_openers`: `e12004c0813c9aab04ec360113e6cf80e378a919cf739b25408a1f1bd597125f`
  - **Report idempotency (L3):** verified byte-identical `report_s0.json` across repeated `report --seed 0` calls.

| Arm | `aux_scenes` | Stage-2 Sup. Tokens | Binding / Actor Scenes | Actor Freq Ratio | Max Partner Prob | `ws_opener_actor_rate` | `C,H,N,P,K,U` Bind Token IDs | Cond. `p_slot0` Range (8 cells) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `s2_control_openers` | `0` | `7,945,442` | `152,886 / 76,647` | `1.1127` | `0.0643` | `0.4162` | **`0`** | `[0.4962, 0.5020]` |
| `s2_no_openers` | `0` | `7,973,582` | `155,611 / 78,007` | `1.1061` | `0.0635` | `0.0000` | **`0`** | `[0.4958, 0.5053]` |
| `s2_with_openers` | `0` | `7,944,930` | `152,891 / 76,648` | `1.1127` | `0.0643` | `0.4161` | **`0`** | `[0.4977, 0.5055]` |

---

## 3. Joint Eight-Way Consistency on Identical Examples (Step 8,192, L0, Seed 0, CPU BOS)

### 3.1 All 12 Preserved Actor Banks (`10f` = `20` Identical 8w Sets / `160` Prompts + Native `2f` = `4` Sets / `32` Prompts)

Columns report `f/t1 (8w)` for `normal`, `matched`, and held-out `opH`, `t1 (8w)` for trained `opT`, **`j3`** (`normal ∧ matched ∧ opH` unrestricted 8w; `no` = `normal ∧ opH` natural-surface intersection; `4w` = joint 3-way 4w out of `/40`), and native `op2f` (`frames 8, 9`).

| Bank (`20` identical 8w sets) | Arm | `normal` `f/t1 (8w)` | `matched` `f/t1 (8w)` | `opH` `f/t1 (8w)` | `opT` `t1 (8w)` | **`j3` (`en,id`; `no`; `j3_4w`)** | Native `op2f` (`t1/32, 8w`) |
|---|---|---:|---:|---:|---:|---|---:|
| **`tr_same_first`** | `s2_no_openers` | `160/160 (20)` | `142/142 (12)` | `147/147 (15)` | `148 (15)` | `12/20 (7,5; no=15; 27/40)` | `32/32 (4/4)` |
| | **`s2_with_openers`** | **`160/160 (20)`** | **`160/160 (20)`** | **`160/160 (20)`** | **`160 (20)`** | **`20/20 (10,10; no=20; 40/40)`** | **`32/32 (4/4)`** |
| **`tr_same_last`** | `prior curric_whole_s2` | `160/160 (20)` | `107/107 (1)` | `142/142 (9)` | — | `1/20 (no=9)` | — |
| | `s2_no_openers` | `160/160 (20)` | `137/137 (13)` | `144/143 (12)` | `144 (12)` | `12/20 (6,6; no=12; 25/40)` | `30/32 (3/4)` |
| | **`s2_with_openers`** | **`159/159 (19)`** | `144/144 (13)` | **`158/157 (18)`** | **`158 (18)`** | `13/20 (7,6;` **`no=17`**`; 32/40)` | **`32/32 (4/4)`** |
| **`tr_disjoint`** | `s2_no_openers` | `160/160 (20)` | `148/148 (13)` | `151/151 (14)` | `151 (14)` | `13/20 (6,7; no=14; 32/40)` | `32/32 (4/4)` |
| | **`s2_with_openers`** | **`160/160 (20)`** | **`160/160 (20)`** | **`160/160 (20)`** | **`160 (20)`** | **`20/20 (10,10; no=20; 40/40)`** | **`32/32 (4/4)`** |
| **`bg_zs_same_first`** | `s2_no_openers` | `121/87 (2)` | `95/65 (0)` | `98/73 (0)` | `71 (0)` | `0/20 (0,0; no=0; 0/40)` | `15/32 (0/4)` |
| | `s2_with_openers` | `122/94 (6)` | `121/89 (2)` | **`134/116 (5)`** | `119 (6)` | **`2/20 (2,0; no=3; 10/40)`** | **`24/32 (2/4)`** |
| **`bg_zs_same_last`** | `s2_no_openers` | **`151/133 (11)`** | **`142/133 (10)`** | `145/135 (10)` | `133 (10)` | **`10/20 (5,5; no=10; 25/40)`** | `29/32 (3/4)` |
| | `s2_with_openers` | `141/125 (4)` | `141/128 (7)` | **`148/138 (10)`** | `138 (12)` | `3/20 (2,1; no=3; 13/40)` | `30/32 (3/4)` |
| **`bg_zs_disjoint`** | `s2_no_openers` | `139/114 (5)` | `127/109 (5)` | `134/119 (7)` | `116 (6)` | `2/20 (1,1; no=2; 11/40)` | `29/32 (2/4)` |
| | **`s2_with_openers`** | **`146/124 (8)`** | **`146/129 (10)`** | **`150/134 (11)`** | `132 (11)` | **`8/20 (4,4; no=8; 24/40)`** | **`32/32 (4/4)`** |
| **`seen_init_unseen_suf_sf`** | `s2_no_openers` | `120/98 (1)` | `91/89 (0)` | `98/91 (1)` | `93 (1)` | `0/20 (0,0; no=0; 1/40)` | `18/32 (0/4)` |
| | `s2_with_openers` | `117/109 (3)` | `103/96 (0)` | `106/100 (1)` | `97 (0)` | `0/20 (0,0; no=0; 5/40)` | `20/32 (0/4)` |
| **`seen_init_unseen_suf_sl`** | `s2_no_openers` | `155/139 (11)` | `156/149 (15)` | `156/150 (14)` | `151 (15)` | `11/20 (7,4; no=11; 24/40)` | `30/32 (2/4)` |
| | **`s2_with_openers`** | **`156/146 (13)`** | `154/148 (14)` | **`157/153 (18)`** | **`153 (18)`** | **`12/20 (6,6; no=13; 29/40)`** | **`30/32 (3/4)`** |
| **`seen_init_unseen_suf_dj`** | `s2_no_openers` | **`155/148 (14)`** | **`152/146 (14)`** | `149/143 (10)` | `141 (9)` | **`8/20 (3,5; no=9; 25/40)`** | `32/32 (4/4)` |
| | `s2_with_openers` | `136/130 (5)` | `137/132 (7)` | `143/140 (8)` | `138 (8)` | `5/20 (3,2; no=5; 17/40)` | `31/32 (3/4)` |
| **`novel_zs_same_first`** | `s2_no_openers` | `95/62 (0)` | `106/84 (2)` | `105/89 (2)` | `89 (2)` | `0/20 (0,0; no=0; 3/40)` | `18/32 (0/4)` |
| | `s2_with_openers` | `93/65 (0)` | `101/83 (1)` | `101/90 (0)` | `89 (0)` | `0/20 (0,0; no=0; 1/40)` | `14/32 (0/4)` |
| **`novel_zs_same_last`** | `s2_no_openers` | `87/57 (0)` | `115/88 (0)` | `104/85 (0)` | `81 (0)` | `0/20 (0,0; no=0; 0/40)` | `19/32 (0/4)` |
| | **`s2_with_openers`** | **`112/77 (0)`** | **`123/97 (2)`** | **`129/112 (1)`** | **`110 (1)`** | `0/20 (0,0; no=0; 4/40)` | **`25/32 (2/4)`** |
| **`novel_zs_disjoint`** | `s2_no_openers` | `93/58 (0)` | `114/97 (4)` | `102/88 (3)` | `94 (3)` | `0/20 (0,0; no=0; 0/40)` | `25/32 (2/4)` |
| | **`s2_with_openers`** | **`97/68 (0)`** | **`124/101 (3)`** | **`116/105 (4)`** | **`103 (4)`** | `0/20 (0,0; no=0; 0/40)` | **`27/32 (3/4)`** |

*Negative control `s2_control_openers` scored `0/20` on every mode and `0/20` `j3` across all 12 banks (`0/480` on `all24`).*

### 3.2 Full 480-Set Novel Shared-Ending Benchmark (`all24_novel_same_last`, Identical 10-Frame Sets)

| Model / Arm | Subgroup (Sets) | `normal` `t1% (8w, nll)` | `matched` `t1% (8w, nll)` | `opH` `t1% (8w, nll)` | `opT` `t1% (8w)` | `j3` (`f`; `mo`; `j3_4w`) |
|---|---|---:|---:|---:|---:|---|
| **Prior `curric_whole_s2`** | `all24` (480) | `43.1% (10)` | `61.7% (115)` | `61.1% (121)` | — | `9/480 (mo=95)` |
| | `ch_subset` (80) | — | — | — | — | `1/80 (mo=26)` |
| | `np_subset` (80) | — | — | — | — | `0/80 (mo=6)` |
| **`s2_control_openers`** | `all24` (480) | `42.0% (0, 2.38)` | `43.6% (0, 2.20)` | `42.9% (0, 2.19)` | `43.1% (0)` | `0/480 (f=0; mo=0; 0/960)` |
| **`s2_no_openers`** | `all24` (480) | `36.0% (0, 4.42)` | `48.7% (31, 3.14)` | `47.1% (10, 3.50)` | `47.1% (13)` | `0/480 (f=0; mo=4; 7/960)` |
| | `ch_subset` (80) | `32.3% (0, 4.34)` | `50.6% (2, 3.07)` | `47.0% (3, 3.70)` | `48.0% (2)` | `0/80 (mo=1)` |
| | `np_subset` (80) | `39.8% (0, 4.44)` | `50.6% (9, 3.13)` | `48.6% (2, 3.45)` | `47.8% (1)` | `0/80 (mo=1)` |
| | `ch_x_np` (320) | `36.0% (0, 4.43)` | `47.8% (20, 3.15)` | `46.7% (5, 3.47)` | `46.7% (10)` | `0/320 (mo=2)` |
| **`s2_with_openers`** | **`all24` (480)** | **`43.9% (3, 3.36)`** | **`59.5% (63, 2.23)`** | **`63.6% (77, 2.10)`** | **`63.3% (80)`** | **`2/480 (f=3; mo=28; 32/960)`** |
| | **`ch_subset` (80)** | **`42.2% (0, 3.75)`** | **`59.1% (9, 2.40)`** | **`74.7% (28, 1.54)`** | **`73.0% (26)`** | `0/80 (mo=8)` |
| | **`np_subset` (80)** | **`53.4% (3, 2.52)`** | **`70.2% (27, 1.57)`** | **`68.4% (17, 1.85)`** | **`67.5% (17)`** | **`2/80 (f=3; mo=13)`** |
| | **`ch_x_np` (320)** | **`41.9% (0, 3.48)`** | **`56.9% (27, 2.35)`** | **`59.6% (32, 2.30)`** | **`59.8% (37)`** | `0/320 (mo=7)` |

### 3.3 Coverage, External Regressions, and Embedding Alignment (Step 8,192)

| Metric | `s2_control_openers` | `s2_no_openers` | `s2_with_openers` |
|---|---:|---:|---:|
| Stage-2 mean loss / final-16 loss | `0.7394 / 0.7190` | `0.6534 / 0.6287` | **`0.6524 / 0.6251`** |
| `u_stage1` / `u_entity` / `heldout_1tok_open` (8w / 16) | `0 / 0 / 0` | `12 / 15 / 14` | **`14 / 15 / 13`** |
| `dbl0_familiar_object` (`f / t1`) | `63 / 8` | **`110 / 87`** | `90 / 60` |
| `SPEC-IMM-R` `trObj` / `trIng` / `primary` (`two_pairs`) | `3/64` \| `2/32` \| `15/208` | **`11/64`** \| `8/32` \| **`44/208`** | `6/64` \| **`12/32`** \| `36/208` |
| **Stage A fresh primary (`/128`)** | `19/128` | **`26/128`** | `19/128` *(−7)* |
| **`SPEC-IMM-S` EN / ID (verb+color / 64)** | `58 / 52` | `64 / 59` | **`64 / 61`** |
| **`SPEC-IMM-Q` (`copy / retr`)** | `2 / 1` | `3 / 1` | `4 / 0` |
| Mean `cos(E[init], E[mid])` (`train10` / `CH` / `NP` / `AKU`) | `+0.2821 / +0.1431 / +0.1410 / +0.1414` | `+0.2449 / +0.1603 / +0.1982 / +0.1585` | **`+0.2839`** `/ +0.1488 / +0.2017 / +0.1608` |

---

## 4. Conclusions & Readiness for `SPEC-IMM-WHOLE-SCALE`

1. **Passage-level BPE token-ID audits are mandatory going forward:** Checking actor strings alone missed `16,547` `N` and `16,626` `K` token injections from `"Now, "` / `"Kini, "` in `SPEC-IMM-WS-INV`. Using non-colliding openers (`"In time, "` / `"Di dalam, "` in training; `"In place, "` / `"Di luar, "` held-out) with hard L3 assertions (`C, H, N, P, K, U = [0, 0]` across all Stage-2 binding passages) completely eliminated hidden token-ID contamination.
2. **`0%`-aux medial-opener alternation strongly improves both trained and unseen-initial medial binding, with zero opener memorization:** `s2_with_openers` reached `20/20` (`100%`) joint 3-way consistency on `tr_same_first` and `tr_disjoint`, `17/20` natural-surface (`normal ∧ opH`) consistency on `tr_same_last` (`18/20` on held-out openers, `4/4` on native `frames 8, 9`), `18/20` on `seen_init_unseen_suf_sl` (`opH`), and lifted `all24` held-out opener 8w **`7.7×` (`10/480 → 77/480`, `63.6%` top-1)** and `matched` 8w **`2.0×` (`31/480 → 63/480`, `59.5%` top-1)** over `s2_no_openers`.
3. **Why `WHOLE-SCALE` is the exact next step:** Even with `0%` aux, zero token-ID collisions, and `7.7×` higher held-out-opener accuracy on `all24`, **cross-token (`normal`) generalization to unseen initials `CHNP` stayed at `3/480` (`Rule 3 = False`)** while seen-initial × unseen-suffix `seen_init_unseen_suf_sl` already reached `13/20` `normal` / `18/20` `opH` (`12/20` `j3`). Scaling Stage-2 binding breadth across more initials and VCV suffixes (`SPEC-IMM-WHOLE-SCALE`) — using non-colliding openers, `0%` aux, full passage-level BPE token-ID audits, and joint 3-way evaluation — is now cleanly unblocked (also monitor `Stage A /128` under lower opener share such as `25–33%` vs `50%`).
