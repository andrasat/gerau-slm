# SPEC-IMM-ACQ — reversible-binding acquisition threshold diagnostic

Run contract, written before implementation or fitting. Follows the
[SPEC-IMM-R checkpoint](../../experiments/2026-12-31-restatement-binding.md),
which showed `Dense-Small` stayed at chance (`52.1%`/`52.9%`) even on its own
reversible two-entity training passages at 512 steps (~22% share, 12k vocab).
No change to the [canonical design](2026-12-20-cooking-slm-design.md),
model architecture, tokenizer, or sealed recipe splits.

## Question

What prevents `Dense-Small` from crossing the reversible two-entity binding
acquisition threshold (`>85%` on its own reversible training passages) — and
once training acquisition succeeds, does it trigger held-out novel-wording
transfer (induction-head emergence) or only training-set memorization?

## Four matched seed-0 diagnostic arms (2,048 steps × 8 × 256)

All four arms start from the **exact same seed-0 `Dense-Small` initialization**
(verified via `torch.equal`), use the locked 12k byte-BPE tokenizer, standard
packed attention, AdamW peak `1e-3`, 50 warmup steps, cosine decay over 2,048
steps (`min_lr_ratio=0.1`), grad clip `1.0`, weight decay `0.1`, float32, no
autocast, MPS training (`--device cpu` supported), and CPU evaluation.

| Arm | Training corpus | Softmax vocabulary | Variable isolated |
|---|---|---|---|
| `control_2048` | `SPEC-IMM-R` `control` (1,024 Stage 1A + 288 `control`) | Full 12,000 | Matched 2,048-step non-binding baseline |
| `bind_2048` | `SPEC-IMM-R` `bind` (1,024 Stage 1A + 288 `bind`) | Full 12,000 | 4× training horizon alone (`512 → 2,048`) |
| `bind_active_vocab_2048` | Exact same `SPEC-IMM-R` `bind` rows & packing | Active training IDs only (~2,513 IDs; inactive logits masked to `-inf` in training loss) | Unused tied-embedding / 12k softmax drag (Roadmap B isolation with zero tokenization change) |
| `bind_dense_2048` | 1,024 Stage 1A + 4× upsampled 288 `bind` (2,176 records, ~53% bind passages) | Full 12,000 | Reversible-binding signal density (`22% → 53%`) while retaining 100% Stage 1A vocab coverage |

`control_2048`, `bind_2048`, and `bind_active_vocab_2048` share **bit-for-bit
identical packed row lengths, record_id schedules, supervised tokens, and
padding tokens**. `bind_active_vocab_2048` leaves unused embedding rows
untouched (zero gradient verified in L1/L2 tests) and evaluates with the exact
same unmodified `model(x)` forward pass on CPU.

## Trajectory checkpoints & measurements (CPU, BOS, no EOS, ties fail)

Evaluate every arm at steps **`0, 256, 512, 1024, 1536, 2048`** on:
1. **Training-slot acquisition (`288` exact `bind` passages):** single-object
   (`/64`), single-amount (`/80`), two-object (`/64`), two-amount (`/80`),
   plus exact **reversible pair accuracy** (both opposite assignments of each
   reversible pair correct: `/32` `single_object`, `/40` `single_amount`,
   `/32` `two_object`, `/40` `two_amount`).
2. **Held-out novel-wording transfer (`SPEC-IMM-R` primary bank):**
   `single` (`/104`), `two_pairs` (`/208`), `four` (`/104`), positive
   direction, constant choice, cooking transfer (`ing`/`dur`), and seen vs
   novel number pairs.
3. **Familiar-template sanity check (`SPEC-IMM-R` familiar bank):**
   `single` (`/32`), `two_pairs` (`/64`), `four` (`/32`), kept strictly
   separate from transfer.
4. **Endpoint (step 2048) external regressions:** `SPEC-IMM-S` (bilingual word
   order & recall), `SPEC-IMM-Q` (copy, order, reference, retrieve, compare),
   and Stage A fresh primary (`128` pairs, BOS).

## Predeclared decision rule (seed-0 screen)

- **Acquisition threshold:** `>= 85%` (`>= 123/144`) individual accuracy and
  `>= 75%` (`>= 54/72`) reversible-pair accuracy on the 144 two-entity `bind`
  training slots (`two_object + two_amount`).
- **Transfer trigger for multi-seed replication (seeds 1, 2):** if any `bind`
  arm crosses the acquisition threshold AND beats `control_2048` by at least
  `+15` held-out novel-wording two-entity pairs (`/208`) with positive gains in
  both EN and ID, propose replicating that arm + `control_2048` on seeds `1, 2`
  before making any multi-seed claim.
- If an arm crosses training acquisition (`>= 85%`) **without** held-out
  novel-wording transfer, classify it as **reversible-pair memorization /
  overfitting without induction-head generalization**.
- If **no** arm crosses the acquisition threshold even at 2,048 steps, inspect
  target-token loss dynamics and optimization / model-depth limits before
  trying more corpus tweaks.

## Verification ladder

- **L1/L2 (`tests/spec_immersion_acquisition.py`):** verify active-vocab
  logit masking gives finite loss, exact zero gradients and zero parameter
  drift on all inactive tied-embedding rows, exact loss equivalence to
  restricted-class cross-entropy, reversible training-pair grouping & scoring
  (ties fail, constant choice scores 0 pairs), and dense-upsampling coverage.
- **L3 (preflight):** verify locked Stage 1A + `SPEC-IMM-R` hashes, identical
  packed schedules across the 3 matched arms, 100% active-vocab coverage of
  all training targets and eval continuations, and step-0 parameter equality
  across all 4 arms.
- **L0 (dev-only):** all training and evaluation numbers, stored locally under
  `artifacts/immersion_acquisition/` (gitignored).
