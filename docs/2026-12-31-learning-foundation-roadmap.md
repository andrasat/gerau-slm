# Learning foundation: retrain before redesigning Gerau

**Decision, 2026-12-31.** Keep Dense-Small and the locked tokenizer fixed.
Test how training boundaries and evaluation conventions affect learning
before changing the architecture. Start each comparison from fresh weights,
not from an earlier immersion checkpoint. Preserve those checkpoints as
evidence. This is a research roadmap, not a change to the
[canonical design](superpowers/specs/2026-12-20-cooking-slm-design.md).

## Why this comes first

The [pilot](experiments/2026-12-31-immersion-seed-0.md) gained six successful
new-wording pairs per language, short of the planned eight. A pair counts
only when the preferred answer changes correctly with the evidence.
The [diagnostics](experiments/2026-12-31-immersion-diagnostics.md) showed
that the scores could move in the right direction without changing the winner.

The [follow-up controls](experiments/2026-12-31-immersion-controls.md)
separated changes to training from changes to measurement:

| Seed 0, original bank | Familiar prefixes /128 | New wording /128 | Transfer /64 |
|---|---:|---:|---:|
| Packed training, original scoring | 83 | 22 | 6 |
| Same weights, score with beginning-of-sequence (BOS) token | 111 | 24 | 5 |
| Isolated training, original scoring | 120 | 30 | 9 |
| Isolated training, score with BOS | 123 | 34 | 12 |

These are **L0 observations, dev-only**. Adding BOS at evaluation cannot
change what a checkpoint learned. Isolating stories during training can:
the original causal mask lets later stories attend to earlier ones. The
isolated replay also changed tensor shapes, positions and padding. It used
the same supervised tokens but more compute slots, and ran on one seed.
No target-shift, label-mapping or score-indexing bug was found.

On a separate bank, varied evidence beat repetition on only one of three
paired seeds (47 vs 54 new-wording successes across 96 pair-seed observations).
That tests a specific way of recombining cues, not all educational diversity.
Do not compare those percentages directly to the table above.

## A. Establish a training baseline — complete

[Stage A results](experiments/2026-12-31-stage-a-packed-attention.md):
retain standard attention as the reference; blocking did not clear the
three-seed screen.

1. **Separate the stories without changing batch shape.** Compare the
   existing causal mask with a block-diagonal causal mask: a token may
   attend only to its own story and never to future tokens. Keep the same
   packed rows, position convention and loss mask. Handle padding without
   fully masked attention rows or nonfinite activations.
2. **Match the runs.** Train both arms from scratch on the same 1,024
   passages, paired seeds 0, 1 and 2, identical initial weights within each
   pair, 512 updates of 8 × 256 positions, unchanged optimizer, schedule,
   tokenizer, precision and backend. Match active targets and exposures.
   Equal shapes do not guarantee equal elapsed time.
3. **Freeze measurement before training.** Use BOS consistently for the
   new comparison. Retain the old no-BOS scores as a separate bridge to
   earlier work. Report both-correct pairs, individual accuracy, signed
   preference shifts, unchanged choices and equal-token-length slices by
   language and domain. Audit actual BPE IDs as well as words. Keep the
   existing bank for regression; use independently reviewed new prompts
   for claims beyond the examples that informed this design.
4. **Check the implementation first.** L1: compare isolated and masked
   examples and gradients. L2: vary earlier stories and look for any
   change to later-story predictions with isolation enabled. L3: check
   finite row inventories, attention boundaries, labels, hashes and budgets.
   L0: report every paired seed at the fixed endpoint, not the best run.

Before fitting, write a run specification with the primary measure and
decision rule. If only prefix recall improves, do not claim better transfer.
If effects vary by seed or language, investigate that variation before
adopting a new default.

## B. Investigate representation — separate approval required

The pilot used 2,510 of 12,000 vocabulary IDs in its texts. Even with
familiar word forms, 68/128 primary pairs included unfamiliar token IDs.
Unused rows of the tied embedding matrix changed during optimization.
Restoring their initial input values did not improve the endpoint.

First compare the unchanged 12k baseline against a controlled treatment
of unused tokens. Only then consider separately trained 4k and 2k
tokenizers. Report changes in segmentation, context coverage, embedding
parameters, training positions and passage repetitions. Specify which
budget is matched; changing vocabulary changes more than one variable.

## C. Revisit architecture only if the evidence warrants it

If repeatable limitations remain after A and B, isolate one architectural
question at a time: depth versus width, attention heads, FFN capacity,
embedding dimension or weight tying. Preserve the planned dense, routed
and retrieval comparisons, their budget constraints and the CPU target.
Do not use this roadmap to authorize a model change or a training run.

## Evidence and access

The repository contains experiment reports, source code, tests, the
[pilot lock](../configs/immersion_1a/pilot_lock.json) and the
[control lock](../configs/immersion_controls/lock.json). The locks identify
inputs; they cannot reconstruct them. See the [input access notes](../configs/immersion_1a/README.md)
before attempting to reproduce a run. Raw training and assessment text,
model weights and generated per-item outputs are not part of this publication.
