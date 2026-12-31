# SPEC-IMM-STREAM — zero-repeat combinatorial bilingual binding stream

Run contract, written before implementation or fitting. Follows
[`SPEC-IMM-BIND2`](../../experiments/2026-12-31-balanced-binding.md), which
closed the mention-order shortcut and showed `Dense-Small` reached `256/256`
(`64/64` four-way) on 256 repeated `two_object` training passages while
collapsing to `0–2/32` four-way on recombined pairs of the exact same actors
and objects — diagnosing **finite-exemplar string memorization** (~80× repeats
of 576 cards). No change to the [canonical design](2026-12-20-cooking-slm-design.md),
architecture, tokenizer, or sealed recipe splits.

## Question

When exemplar memorization is made mathematically impossible by training on a
**zero-repeat combinatorial bilingual binding stream** (every 3-sentence
binding passage appears **at most once** across all 2,048 updates, with exact
50/50 mention-order and target-slot balance), does `Dense-Small` spontaneously
form a genuine **content-addressed entity-matching induction circuit** — and
does that circuit transfer to:
1. Unseen zero-repeat stream sets (`64` four-way sets from the same training
   pools, strictly excluded from training),
2. Cross-group recombined familiar sets (`64` four-way sets),
3. Completely held-out actors, objects, vessels, colors, and novel number
   pairs on familiar frames (`32` four-way sets),
4. Completely held-out novel wording and bilingual cooking-fact binding
   (`SPEC-IMM-R` primary bank: `104` four-way sets = `208` pairs), and
5. Frozen external diagnostics (`SPEC-IMM-S`, `SPEC-IMM-Q`, Stage A)?

## Matched zero-repeat training stream (`2,048` steps × `8 × 256`)

Interleave **50% intact Stage 1A bilingual immersion background** (all 1,024
locked `pilot_lock.json` passages shuffled in rounds so 100% of Stage 1A
vocabulary and language structure remain intact) with **50% unique
non-repeating two-entity binding scenes** (~`72,000` scenes total, ~`36,000`
EN + ~`36,000` ID; 2/3 object binding + 1/3 amount binding):

- **Disjoint training pools (all 100% seen BPE IDs, zero overlap with
  `SPEC-IMM-R`, `SPEC-IMM-S`, or `SPEC-IMM-Q` held-out entities/values):**
  - **20 length-`(2, 2)` training actors** (`Anisa, Arman, Bambang, Bayu,
    Bela, Gilang, Jaya, Jihan, Kiki, Mega, Miko, Rara, Sinta, Surya, Tono,
    Umar, Wawan, Yani, Yudi, Yuni`) → `380` ordered actor pairs.
  - **24 single-token training objects/ingredients** (`rice/nasi` ..
    `banana/pisang`) → `552` ordered object pairs.
  - **16 length-2 training vessels** (`4` colors `red/green/white/yellow` ×
    `4` single-token containers `jar/box/pot/bottle`; ID:
    `merah/hijau/putih/kuning` × `toples/kotak/panci/botol`) → `240` ordered
    vessel pairs.
  - **5-cycle training number pairs** `{(2,3), (3,4), (4,5), (5,6), (6,2)}`
    → `10` ordered pairs (disjoint from held-out complementary 5-cycle).
  - **4 EN + 4 ID object frames** and **4 EN + 4 ID amount frames**, all
    disjoint from held-out novel-wording frames.
  Combinatorial space per language: `1,678,080` unique object passages and
  `19,200` unique amount passages — far exceeding the ~`36,000` stream draws
  per language (`24,000` object + `12,000` amount).

**Exact matched arms (`control_stream_2048` vs `bind_stream_2048` vs `bind_stream_active_2048`):**
- Sample binding scenes **without replacement** (guaranteed unique `(lang,
  kind, frame, e1, e2, v1, v2, target_slot)` keys; strictly disjoint from all
  held-out stream eval sets!).
- In `bind_stream`, the final sentence queries `e1` (50%) or `e2` (50%) with
  its true context value (`v1` or `v2`).
- In `control_stream`, every single scene keeps the **exact same context
  `(c1, c2)`** and replaces only the queried entity with a **disjoint entity
  `ce ∉ {e1, e2}`** of identical BPE length from the same pool, with value
  `cv` chosen 50/50 independently from `{v1, v2}` (zero contradiction, exact
  0-token per-slot BPE length match → **bit-for-bit identical packed rows,
  padding, supervised tokens, and Stage 1A background placement** across all
  three arms!).
- `bind_stream_active_2048` uses the exact same `bind_stream` packed rows with
  active-only softmax masking (`inactive_emb_max_abs_drift == 0.0`).

## Training setup & trajectory checkpoints

Fresh seed-0 `Dense-Small` (identical `step_0.pt` across all 3 arms), locked
12k tokenizer, standard packed attention, 2,048 updates × 8 × 256 positions
(`4,194,304` input positions), AdamW peak `1e-3`, 50 warmup steps, cosine
decay (`min_lr_ratio=0.1`), float32, MPS training (`--device cpu` supported),
CPU BOS evaluation at steps **`0, 256, 512, 1024, 1536, 2048`**.

## Evaluation ladder (CPU, BOS, no EOS, ties fail)

1. **Held-out zero-repeat stream sets (`64` four-way order-invariant sets =
   `256` prompts: `32` object + `32` amount, `32` EN + `32` ID):** same
   training vocabulary & frames, strictly excluded from the training stream!
   Beating 50% here is mathematically impossible via exemplar memorization.
2. **Cross-group recombined familiar sets (`64` four-way sets = `256` prompts).**
3. **Held-out entity familiar-template transfer (`SPEC-IMM-R` `familiar_*`:
   `32` four-way sets = `64` two-entity pairs, `32` single-entity pairs).**
4. **Held-out novel-wording + bilingual cooking transfer (`SPEC-IMM-R` primary
   bank: `104` four-way sets = `208` two-entity pairs, `104` single-entity
   pairs, incl. cooking ingredient & duration binding).**
5. **External regressions at step 2048:** `SPEC-IMM-S` (word order & recall),
   `SPEC-IMM-Q` (copy, order, reference, retrieve, compare), Stage A fresh
   primary (`128` pairs, BOS).

## Predeclared decision rule (seed-0 screen)

- **True induction-head emergence:** `>= 85%` (`>= 218/256`) prompt accuracy
  AND `>= 70%` (`>= 45/64`) four-way order-invariant accuracy on the **unseen
  stream sets** (while `control_stream_2048` remains near 50% / ~0% four-way).
- **Multi-seed replication trigger (seeds 1, 2):** if a `bind_stream` arm
  crosses induction-head emergence AND beats `control_stream_2048` by at least
  `+10` four-way sets on held-out entity transfer (`familiar_four /32`) OR
  `+15` two-entity pairs (`heldout_two /208`, positive in both EN and ID),
  replicate that arm + `control_stream_2048` on seeds `1, 2`.

## Verification ladder

- **L1/L2 (`tests/spec_immersion_stream_binding.py`):** verify zero repeats
  in generated streams, disjointness between stream and held-out stream sets,
  exact 0-token per-slot length match, zero contradictions, 50/50 slot balance
  and control chance balance, and active-vocab zero-drift invariants.
- **L3 (preflight):** finite audit over all 16,384 packed rows across 2,048
  steps verifying **zero duplicate binding texts**, identical packed schedules
  across all 3 arms, zero unseen words/BPE IDs, and zero collisions with all
  held-out eval banks.
- **L0 (dev-only):** stored locally in `artifacts/immersion_stream_binding/`
  (gitignored).
