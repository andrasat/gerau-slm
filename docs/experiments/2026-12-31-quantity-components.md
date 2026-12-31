# Quantity: training coverage and component checks

[Diagnostic specification](../superpowers/specs/2026-12-31-quantity-components.md)
following the [Stage A target swap](2026-12-31-stage-a-response-diagnostics.md).
Post-hoc, local CPU scoring only. No retraining or changes to the Stage A
bank or decision.

## What examples were available?

The 1,024 training stories include 128 quantity passages, organized as
64 opposite-outcome pairs. Count each unique story once here, not its
repetitions during fitting. The text is the training signal: family IDs,
outcome labels and other metadata are not prediction targets.

| Quantity stories (overlapping categories) | EN /64 | ID /64 |
|---|---:|---:|
| Explicit more/less phrase | 48 | 48 |
| Two numerical amounts or yields | 12 | 10 |
| Two direct content amounts, excluding yields | 6 | 4 |
| Two numerical amounts followed by explicit comparison | 2 | 0 |
| Explicit comparison of the second vessel after both counts | 0 | 0 |

**L1 semantic review, L3 counts on the annotated inventory.** The numeric
stories swap assignments across outcomes. Some compare derived yields
(flatbreads made, tea sweetened or pans filled), not measured contents.
Milk for two cups versus none is excluded: it supplies only one explicit
number. Counts of containers and pronoun uses of *one* are not amounts.
All 32 realization-3 texts lack the explicit comparative phrase. The one
exception linking two numbers to an explicit comparison in the other
realizations is EN oil bottles, realization 0: three versus one and the
reverse, always concluding about the first vessel. The reviewed numeric
stories do not give both counts and then restate either requested count.

The explicit two-count training contrasts are {1,3}, {1,4}, {2,5},
{2,6}. **None** of the seven distinct number pairs on the fresh primary
quantity assessment occurs as a two-amount contrast in training. The
words themselves are familiar. For example, *five* and *lima* each
appear just twice, both in the same family. A count of word occurrences
alone can be misleading: in some passages *two* counts the vessels.
The assessment therefore asks for transfer to new number combinations
even though the families are familiar. This does not establish that more
examples would by themselves solve the problem.

The separate ordering and restatement diagnostics cover all ten pairs
from 2–6. Two of those ten, {2,5} and {2,6}, occurred in training in both
languages, but neither was followed by an explicit comparison label.

## What the models selected — L0, dev-only

All six step-512 checkpoints, BOS, two alternatives, no EOS. Each cell
combines three seeds; these are repeated observations, not independent
questions. Each pair has opposite correct choices. Accuracy alone can
be misleading: always choosing the same option gives 50% on balanced
pairs and never gets both right.

| Task | Individual correct standard → blocked | Both correct | Positive direction |
|---|---:|---:|---:|
| Exact training prefix, second count | 66 → 66 /66 | 33 → 33 /33 | 33 → 33 /33 |
| Restate one amount | 121 → 117 /240 | 4 → 2 /120 | 56 → 63 /120 |
| Order two amounts | 127 → 119 /240 | 20 → 18 /120 | 58 → 60 /120 |
| Change reference only | 115 → 116 /240 | 7 → 8 /120 | 47 → 61 /120 |
| Retrieve a named vessel's amount | 96 → 96 /192 | 2 → 2 /96 | 46 → 54 /96 |
| Compare the two vessels | 97 → 98 /192 | 4 → 6 /96 | 47 → 47 /96 |

Positive direction means that the two correct-minus-incorrect log margins
sum to more than zero, even if both prompts favor the same option. No
ties. The exact prefix control was added **after** seeing weak copying.
It asks for the second amount versus the first where the training passage
actually supplied it. It is not repetition of a number just given. Cues
like "only", story identity and memorization can all solve it. The copy
task instead gives a single amount, then asks for the same number after
a short continuation, with an unmentioned alternative. It was intended
as a positive control but did not work reliably. This prevents attributing
the two-vessel failure specifically to entity binding.

The ordering test compares the likelihood of true and false continuations
including the reference amount. It does **not** ask the model to predict
the comparative before seeing its reference. Both orderings of each pair
are scored. The reference-only check fixes a middle value and changes the
comparison from a smaller to a larger reference. It reuses statements from
the ordering test in different pairs; it is not independent evidence.

### Individual correct by language and seed

Each row gives EN and ID totals, then pooled seeds 0/1/2. Denominators
per language and per seed are shown in the task column where equal.

| Task (per language; per seed) | Standard EN, ID | Blocked EN, ID | Standard seeds | Blocked seeds |
|---|---:|---:|---:|---:|
| Exact prefix (36 EN, 30 ID; 22) | 36, 30 | 36, 30 | 22, 22, 22 | 22, 22, 22 |
| Restate (120; 80) | 61, 60 | 57, 60 | 42, 39, 40 | 40, 39, 38 |
| Order (120; 80) | 68, 59 | 64, 55 | 39, 44, 44 | 43, 40, 36 |
| Reference (120; 80) | 54, 61 | 64, 52 | 28, 42, 45 | 38, 42, 36 |
| Retrieve (96; 64) | 48, 48 | 49, 47 | 32, 32, 32 | 31, 32, 33 |
| Compare (96; 64) | 46, 51 | 50, 48 | 34, 30, 33 | 31, 34, 33 |

### What happens when only the requested vessel changes?

For each of 16 primary examples, swap the two amounts and ask about
each vessel. Hold the four stems fixed across retrieval and comparison.

| Across 48 four-prompt sets | Standard | Blocked |
|---|---:|---:|
| Retrieve: all four correct | 0 | 0 |
| Retrieve: positive direction for both vessels | 2 | 7 |
| Compare: all four correct | 0 | 0 |
| Compare: positive direction for both vessels | 4 | 2 |
| Retrieve: same numeral chosen all four times (post-hoc) | 45 | 42 |

Switching the requested vessel alone changed the retrieval winner on
2/96 standard and 8/96 blocked prompts. The last-mentioned number won
96/192 and 92/192 times, respectively. This looks more like a persistent
preference within each set than consistently copying the last number.
It does not show which internal representations the model has learned.

**Post-hoc position split.** Each arm has 48 sets, 96 target-specific
pairs and 192 prompts. Each position below contributes 48 pairs.

| Task and arm | Positive direction first / second | Median signed shift first / second (nats) |
|---|---:|---:|
| Retrieve, standard | 22 / 24 | −0.016 / +0.008 |
| Retrieve, blocked | 36 / 18 | +0.067 / −0.042 |
| Compare, standard | 25 / 22 | +0.005 / −0.002 |
| Compare, blocked | 21 / 26 | −0.013 / +0.006 |

Blocked retrieval moved more often in the intended direction for the
first vessel, but accuracy was still only 50/96 first versus 46/96 second.
The asymmetry did not carry over to comparison. These shifts pool original
and alternate targets, unlike the original-only Stage A summary.

## Implication and next control

The problem appears even without comparing or tracking two objects.
The current texts scarcely demonstrate the required behavior, and the
test frames themselves are unfamiliar. Do not conclude that the
architecture cannot represent numbers or that adding examples will
necessarily fix it. First test whether a small matched curriculum
teaching restatement generalizes across names, objects and wording,
with a control that sees the same numerals equally often. Reserve
two-vessel retrieval and comparison as transfer checks. No such run
has been started.

## Reproduction

With the local Stage A files, run `.venv/bin/python scripts/immersion_components.py`.
L3 on fixed inputs: verified locked probe and checkpoint hashes, original
comparison replay, both target orders and token boundaries. All generated
frames use familiar words and token IDs. Number answers are single tokens;
ordering alternatives have matching lengths (four EN tokens, five ID tokens).
An independent shifted-logit calculation reproduced the individual counts
for the exact prefix, restatement, ordering and reference tasks. Direct
next-token selection reproduced retrieval accuracy and last-number counts.
L1/L2 tests cover frame construction, counterbalancing, ties and key reversal.
