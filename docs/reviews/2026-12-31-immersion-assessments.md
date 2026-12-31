# Stage 1A assessment review

**Approved and frozen for [seed 0](../experiments/2026-12-31-immersion-seed-0.md).**
No model responses were used to write or select prompts.
The assessment bank is never training data.

From the repository root with the locked tokenizer and [local inputs](../../configs/immersion_1a/README.md):

```sh
.venv/bin/python scripts/immersion_corpus.py --review
.venv/bin/python scripts/immersion_probes.py --review
```

Open `artifacts/immersion_1a/probes.md`. Read each contrast before revealing
the answer key. Flag both plausible answers, unnatural completions or
irrelevant shortcuts by item ID. The local prompts in `configs/immersion_1a/probes/`
use canonical order; the review copy counterbalances both orders.

## What the comparisons can tell us

- **Primary:** 64 familiar applications per language in new wording. Both
  prompts must be correct. A model that always prefers one option gets no
  credit for the pair. All primary word forms occur in the corresponding
  training language. This is not a guarantee of familiar meanings.
- **Transfer:** 32 held-out applications per language. Only 11 EN and 15 ID
  pairs use entirely familiar word forms. Report those separately from the
  remaining 21 EN and 17 ID pairs. The latter combine a change of context
  with new vocabulary (e.g. `clay` or `alpukat`). Do not treat the combined
  score as familiar-vocabulary transfer, or compare the two subsets as if
  domain coverage were matched.
- **Prefix:** 64 exact training continuations per language. Even perfect
  performance could reflect memorized phrases. Some clues are weak or
  correlated with a verb or tense. These are not tests of generalization.
  Three Indonesian sample pairs (`seat_cushion`, `apple_slice`, `lemonade`)
  use r1 instead of r0 because evidence followed the target in r0.

## Independent review findings

The first numerical comparisons could be solved by looking only at the
amount in the blue vessel: 4–6 always meant more, 2–3 always meant less.
Swapping numbers within a pair was not enough to prevent that shortcut.
The revised pairs query both plain and blue vessels. Three, four and five
can each be the smaller or larger amount in both languages and partitions.
The regression test checks that the two amounts swap, the word bag stays
fixed, and the ranges overlap. Extremes can still be informative.

Spatial contrasts now vary location evidence instead of always saying
“beside” on one side. Pressure replaces bounce for the toy ball, and several
Indonesian time prompts now end in `tugas` or `langkah` so both `pertama`
and `terakhir` fit. The review here is AI-assisted, not native-speaker sign-off.

## Prompt checks

L3 for this rendering: 320 pairs, 640 distinct normalized prompts, zero
earlier literal answer echoes, all continuations checked at tokenizer
boundaries. No authored prompt exactly matches training text. The word-set
similarity screen (Jaccard ≥ 0.60) found 71 close prompt comparisons,
none against the prefix controls. 60 come from quantity: the order of
the vessels is held fixed within each pair and only the amounts switch.
The rest involve needs (8) and transformations (3). Similarity
does not establish leakage, but repeated frames limit the diversity of
the test. The review file links these comparisons by ID.

L1/L2 fixture checks: `.venv/bin/python -m pytest -q tests/spec_immersion*.py`
reported 73 passed; with a missing tokenizer simulated, 72 passed and
one real-tokenizer CLI test skipped.

## Post-review changes and packing

After the [timing fixes](2026-12-30-immersion-expansion.md#timing-control-corrections-after-review),
matched spatial verbs and added evidence before the location word in the
six non-sample r0 families in both languages. Also clarified heating in two
Indonesian broth passages and used lemon juice rather than zest for one
English yogurt contrast. The original 64 sample passages remain unchanged.

L3, current finite corpus: 16,637 EN and 15,754 ID text tokens. All 149
similarity flags are within contrasts. Dry packing the seed-0 order produces
4,096 rows of length 256, with 979,416 supervised positions (including
30,015 EOS) and 69,160 padding positions. Text shares are 51.35% EN and
48.65% ID. 705 passages appear 29 times and 319 appear 30 times. These
are packing counts, not training results.

L1, dev-only: `scripts/immersion_pilot.py --device mps --smoke-only` ran
two fixture steps and reloaded the checkpoint on CPU with finite logits.
No `pilot_lock.json` should be issued until the review is resolved.
