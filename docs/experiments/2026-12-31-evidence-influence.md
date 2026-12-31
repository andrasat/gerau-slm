# When a value changes, does it matter whose value it is?

**Decision:** on the original 512-step models, don't treat following a
single stated value as evidence of matching that value to the requested
entity. Of the 26 pairs the bind models solved, **19 still followed the
cue when it described a different entity**. Repetition and subtracting a
neutral preference did not fix this. Keep the wrong-entity comparison as
a secondary check, separate from any balanced-order experiment.

[Specification](../superpowers/specs/2026-12-31-evidence-influence.md) ·
[Trajectory](2026-12-31-binding-trajectory.md) · [Original runs](2026-12-31-restatement-binding.md).
Exploratory L0 dev-only; CPU, BOS, next-token choices. Same 104 held-out
single pairs at each seed (0–2), not 312 independent examples. No new fits.

## Evidence versus a cue about another entity

Keep the completion and both alternatives fixed. In E, state A and then
B in separate prompts about the requested entity. D uses the other
entity from the same test instead. A pair follows the cue if the model
chooses A in the first prompt and B in the second. **D has no supported
answer**; following it is not accuracy. Even in E some template verbs
suggest rather than logically imply the completion.

| Condition | Control follows /312 | Bind follows /312 | Bind per seed /104 | Mean movement, control / bind |
|---|---:|---:|---|---:|
| E | 9 | 26 | 18, 2, 6 | 0.016 / 0.078 |
| D | 9 | 29 | 17, 7, 5 | 0.015 / 0.074 |
| E twice | 10 | 19 | 11, 5, 3 | 0.022 / 0.069 |
| D twice | 11 | 13 | 9, 0, 4 | 0.024 / 0.064 |

Bind E vs D: EN 10 vs 10 /156; ID 16 vs 19 /156. Cooking subset:
3 vs 5 /96; all three E successes were seed 0. Excluding the six sets
where an option is also a word in an entity name gives 26 vs 28 /294.
Repeating E rescued 14 pairs but lost 21. These are small, variable
counts, not an equivalence test or evidence that D helps.

## What the preferences show

Let a and b be log odds A over B after stating A or B. Movement is
(a−b)/2; the residual preference is the midpoint (a+b)/2. A pair follows
the cue only if movement exceeds the absolute midpoint. Among bind E
pairs, 209/312 moved toward the cue, but 279/312 chose the same option
both times, 26 followed it and 7 reversed it. Mean absolute midpoint
was 1.131 nats. D gave 206 positive movements and the same mean absolute
midpoint to three decimals. E minus D mean movement was negative for seed
0 and positive for seeds 1 and 2.

Use a neutral door sentence F before the query as a no-answer reference.
Of the 279 constant E decisions, 223 agreed with its winner. Mean
absolute log odds were 1.320 after F and 1.375 for the bare query; the
two winners agreed 251/312 times. Bare queries had unseen training BPE
IDs in 36/104 sets, so F is the cleaner reference, not a pure model prior.
Post-hoc subtracting F's log odds from each score difference changed
E from 26 to 24 and D from 29 to 27. A fixed preference alone does not
account for the errors.

## Moving evidence farther from the query

Putting F before E versus between E and the query gave bind 22 vs 11
and control 16 vs 5 /312. **54/104 sets changed BPE length** with this
reordering. On the remaining 50, bind scored 7 vs 8 /150. This subset
also changes language and template composition.

Post-hoc, prefix both orders with F to match BPE multisets across all
sets. Near (F F E) vs far (F E F): bind 16 vs 8 /312, control 14 vs 6.
Bind seeds gave 10:1, 1:5, 5:2; cooking alone gave 4:5 /96. The pooled
near advantage is not stable across seeds. Moving a repeated filler is
not a pure manipulation of memory distance.

## Reproduction

Run `.venv/bin/python scripts/evidence_influence.py`. First JSON line:
finite inventory audit. Remaining lines: summed metrics per seed, arm,
slice and condition. Pool `group=all` rows only for overall counts; divide
movement and bias sums by `n`. Slices overlap. L3 checks cover original
bank and corpus hashes, six endpoints, original single-pair counts by
language, single-token options and context limit. E/D lengths matched
throughout, all non-bare conditions used seen IDs and there were no ties.
No restricted per-item scores or prompts are written.
