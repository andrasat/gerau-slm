# SPEC-IMM-A — matched story boundaries

Run contract, written before fitting. Implements [roadmap A](../../2026-12-31-learning-foundation-roadmap.md)
only. No architecture, tokenizer, recipe split or default inference changes.

**Question.** Does preventing attention to earlier, unrelated stories improve
both-correct reversals on independently worded familiar situations? Primary:
step 512, with BOS, fresh bank, 64 pairs per language. Strictly prefer the
intended option on both sides using summed conditional log probabilities
without EOS. Ties fail. For each seed subtract standard from blocked counts
across 128 pairs. Recommend blocked training for subsequent immersion work
only if all three differences are positive and each language has a positive
aggregate difference. Otherwise retain standard as the reference pending
investigation. This is a practical screen, not a significance test. Report
all differences and language regressions; prefix gains alone do not qualify.

**Arms.** Use `pilot_lock.json` and its original 1,024 training texts, fresh
Dense-Small initializations paired by seed 0, 1, 2, identical shuffle and
packing, MPS float32 (CPU supported), 512 updates of 8 × 256, original
optimizer, clipping and schedule. Keep RoPE positions, padding, shifted
targets, row shape and model parameters unchanged. No reused training runs.
Standard is the existing lower triangle. Blocked additionally requires
the same cumulative BOS count. Padding is a separate segment with at
least self attention, always ignored in loss. Reuse this boolean mask
across layers. Opt-in, uncached full sequence only; no change to decoding.

**Bank.** Freeze before fitting. Local `configs/immersion_stage_a/<domain>.json`
uses the same family → en/id → two prompts, ordered A then B, as SPEC-IMM-1A.
New wording for all 64 familiar and 32 reserved families, reversed evidence
with matching subject and ending. No direct answer echo, exact normalized
reuse of earlier assessments or training substrings. Independent review
before scoring. Report unfamiliar words and BPE IDs separately using the
actual training token inventory. Never train on these probes.

**Pre-freeze amendment after human review.** The first draft allowed a
threshold on the queried quantity alone to predict all 24 pairs. Reject
this draft. In each language and partition, verify the queried descriptor
against the two vessel mentions and the answer key after counterbalancing.
Require amounts 3, 4 and 5 to occur with both answers, swaps of amounts
only, equal first/second query counts, and both queried and nonqueried
plain vessels. This rules out a perfect single-amount rule, not all
numerical heuristics. Require zero unseen primary words and BPE IDs.

**Secondary.** Score both fresh and original regression banks with and
without BOS at step 512 on CPU. Retain original prefix controls only.
Report both-correct, single-prompt accuracy, unchanged choices, mean
signed shift (average correct-minus-other log score), equal-length and
coverage slices by domain and language. Transfer is separate. Never pick
the better scoring convention or checkpoint after the fact.

**Checks before full runs.** L1 compare logits, loss and gradients against
independent scenes, exercise MPS and CPU reload. L2 vary preceding content
and check later outputs for counterexamples, including variable lengths
and padding. L3 enumerate all rows for all seeds: validate IDs, BOS, EOS,
padding, causal and segment boundaries, nonempty attention rows, counts,
hashes and prompt tokenization. Compare actual initialization, schedule,
budget and exposures per pair. Stop on mismatch or nonfinite values.
L0 for all empirical results, dev-only. Keep new material and per-item
results local in `artifacts/immersion_stage_a/`; do not overwrite earlier
work. No new training if a prerequisite fails.

## Reproduction

Requires the [local pilot and control inputs](../../../configs/immersion_1a/README.md),
the pilot `report.json`, the rendered controls bank and the eight local
Stage A prompt files. The new prompts are AI-assisted synthetic material
for internal review and this comparison only, not for redistribution.
Use `.venv/bin/python scripts/immersion_stage_a.py` with these arguments:

1. `draft` renders `artifacts/immersion_stage_a/review.md` for review.
2. After review, `freeze --device mps` checks the rows, does a two-step
   fixture run and records `configs/immersion_stage_a_lock.json`.
3. `run --device mps` repeats the preflight and requires matching hashes.
   It refuses existing fit directories. Use `--device cpu` for CPU runs.
4. `report` checks checkpoint and assessment hashes and recomputes the
   decision from per-prompt scores. Each cell in `scores.json` records
   pair count, both correct, correct prompts, unchanged winners, tied
   prompts and mean margin. Ignore cells with zero observations.
