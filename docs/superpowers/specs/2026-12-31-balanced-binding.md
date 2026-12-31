# SPEC-IMM-BIND2 — shortcut-free balanced-order content-addressed binding

Run contract, written before implementation or fitting. Follows
[`SPEC-IMM-ACQ`](../../experiments/2026-12-31-acquisition-threshold.md),
which discovered that `Dense-Small` reached `144/144` on two-entity training
slots via a Clever-Hans fixed mention-order shortcut (`entity → slot 1/2`),
collapsing to `13–24/144` (`83–91%` backwards) when `S1 ↔ S2` were swapped.
No change to the [canonical design](2026-12-20-cooking-slm-design.md),
model architecture, tokenizer, or sealed recipe splits.

## Question

When the mention-order shortcut is eliminated completely — so every training
entity occurs 50% in sentence 1 and 50% in sentence 2, and every query entity
maps equally often to slot 1 and slot 2 — can `Dense-Small` acquire genuine
**content-addressed entity-matching binding** over 2,048 updates, and does
that circuit transfer to:
1. Unseen pairings of familiar training entities/objects,
2. Completely held-out actors, objects, vessels, and number pairs on familiar
   frames,
3. Completely held-out novel wording and bilingual cooking-fact binding
   (`SPEC-IMM-R` primary bank, `four /104`), and
4. Frozen external diagnostics (`SPEC-IMM-S`, `SPEC-IMM-Q`, Stage A)?

## Matched shortcut-free corpora (`1,744` passages)

Keep all 1,024 intact Stage 1A passages (`pilot_lock.json`) as shared
bilingual background (`512 EN + 512 ID`). Add **720 matched intervention
passages** (`360 EN + 360 ID`, ~41% of passages):

- **Two-entity object binding (`128` passages/lang = `256` total):**
  4 training object pairs × 2 actor-group pairs × **2 mention orders
  `(e1, e2)` and `(e2, e1)`** × 2 value assignments × 2 queried entities
  × 2 training frames per language.
- **Two-entity amount binding (`160` passages/lang = `320` total):**
  5 training number pairs (5-cycle `{(2,3),(3,4),(4,5),(5,6),(6,2)}`) × 2
  vessel-group pairs × **2 mention orders `(v1, v2)` and `(v2, v1)`** × 2
  value assignments × 2 queried vessels × 2 training frames per language.
- **Single-entity restatement (`32` object + `40` amount = `72` passages/lang
  = `144` total):** balanced single-entity restatement across the same
  training entities, objects, and 5-cycle number pairs.

**Exact shortcut-elimination invariants (L3 verified before training):**
1. In `bind`, for **every** training entity `e` (actor or vessel) in
   two-entity passages:
   - `e` appears in slot 1 exactly 50% and slot 2 exactly 50%;
   - when `e` is queried, its answer comes from slot 1 exactly 50% and slot 2
     exactly 50%;
   - when `e` is queried, each value in its pair is the answer exactly 50%.
   Hence **zero** entity-to-slot, entity-to-value, or slot-to-value shortcut
   exists.
2. In `control`, the **exact same multiset of context sentences, follow-up
   sentences, words, numerals, and BPE tokens** is paired across disjoint
   entity groups (`Group A ↔ Group B`, zero contradictions, 0-token per-slot
   length difference) such that for every disjoint query entity `ce` in
   two-entity passages:
   - `ce` matches slot 1's value exactly 50% and slot 2's value exactly 50%;
   - `ce` matches context-entity-0's value (`partner 0`) exactly 50% and
     context-entity-1's value (`partner 1`) exactly 50%;
   - `ce` takes value `x` exactly 50% and `y` exactly 50%;
   - single-entity `control` passages match the context value exactly 50%
     (`72/144`).
   Hence **zero** positional, cross-group-partner, or lexical shortcut exists
   in `control` either.

## Three matched seed-0 arms (2,048 steps × 8 × 256)

All three arms start from identical seed-0 `Dense-Small` weights (verified via
`torch.equal`), share bit-for-bit identical packed schedules, supervised
tokens, and padding tokens, use standard packed attention, AdamW peak `1e-3`,
50 warmup steps, cosine decay over 2,048 steps (`min_lr_ratio=0.1`), float32,
MPS training (`--device cpu` supported), and CPU BOS evaluation at checkpoints
`0, 256, 512, 1024, 1536, 2048`:

| Arm | Corpus | Softmax vocabulary | Variable isolated |
|---|---|---|---|
| `control_bal_2048` | Shortcut-free balanced `control` (`1,744` passages) | Full 12,000 | Matched non-binding baseline |
| `bind_bal_2048` | Shortcut-free balanced `bind` (`1,744` passages) | Full 12,000 | True content-addressed binding |
| `bind_bal_active_2048` | Exact same `bind` corpus & schedule | Active training IDs only (`~2,512`; inactive masked to `-inf`) | Unused tied-embedding / 12k softmax drag |

## Evaluation ladder (CPU, BOS, no EOS, ties fail)

1. **Order-balanced training acquisition (`288` reversible two-entity pairs =
   `576` prompts, 50% `(e1, e2)` + 50% `(e2, e1)`, plus `72` single-entity
   pairs):** report prompt accuracy, reversible-pair accuracy, and **four-way
   order-invariant set accuracy** (`/144` two-entity 4-prompt sets where BOTH
   mention orders and BOTH assignments must be correct — impossible for any
   slot-position shortcut!).
2. **Recombined familiar-entity generalization (`64` four-way sets = `128`
   pairs, `32` EN + `32` ID):** familiar training actors/vessels paired in
   **unseen combinations** (e.g., cross-group actor pairs `(Anisa, Gilang)`
   and cross-assigned training objects/frames never seen together in training).
   Tests whether training acquisition generalized beyond exact 3-sentence
   string memorization.
3. **Held-out entity familiar-template transfer (`SPEC-IMM-R` `familiar_*`:
   `32` four-way sets = `64` two-entity pairs):** completely unseen actors,
   objects, vessels, colors, and held-out number pairs on familiar frames.
4. **Held-out novel-wording + cooking transfer (`SPEC-IMM-R` primary bank:
   `104` four-way sets = `208` two-entity pairs + `104` single-entity pairs):**
   completely unseen wording, entities, number pairs, and bilingual cooking
   ingredient/duration binding.
5. **External regressions at step 2048:** `SPEC-IMM-S` (word order & recall),
   `SPEC-IMM-Q` (copy, order, reference, retrieve, compare), and Stage A fresh
   primary (`128` pairs, BOS).

## Predeclared decision rule (seed-0 screen)

- **Content-addressed acquisition:** `>= 85%` (`>= 490/576`) prompt accuracy
  AND `>= 70%` (`>= 101/144`) order-invariant four-way accuracy on the
  balanced two-entity training sets (while `control_bal_2048` remains near
  50% prompt / ~0% four-way).
- **Transfer trigger for multi-seed replication (seeds 1, 2):** if a `bind`
  arm passes content-addressed acquisition AND beats `control_bal_2048` by
  at least `+10` four-way sets on recombined/familiar-entity transfer OR
  `+15` two-entity pairs (`/208`, with positive gains in both EN and ID) on
  held-out novel-wording transfer, replicate that arm + `control_bal_2048` on
  seeds `1, 2`.

## Verification ladder

- **L1/L2 (`tests/spec_immersion_balanced_binding.py`):** verify zero
  entity-to-slot, zero partner, and zero value shortcuts in both `bind` and
  `control`; verify exact sentence multiset, BPE histogram, and 0-token
  per-slot length match; verify zero training collisions in recombined sets;
  verify four-way order-invariant scoring (ties fail, slot-copy shortcut
  scores `0/144` four-way!).
- **L3 (preflight):** finite audit over all 1,744 passages, all eval banks,
  and identical packed 2,048-step schedules across all 3 arms.
- **L0 (dev-only):** stored locally in `artifacts/immersion_balanced_binding/`
  (gitignored).
