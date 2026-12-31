# Which part of the binding prompt controls the answer?

[Spec and post-hoc checks](../superpowers/specs/2026-12-31-binding-factors.md) ·
[Partner audit](2026-12-31-relationship-coverage.md) ·
[BIND2](2026-12-31-balanced-binding.md) · [STREAM](2026-12-31-nonrepeating-binding-stream.md).
L0 exploratory, seed 0, step 2,048, dev-only CPU, BOS. Six existing
checkpoints; no training or changes to IND. These are template completions,
not necessarily logical entailments.

**Result:** on the BIND2 object task, changing just the first object left
the original answer ranked first on **512/512 prompts in each bind arm**.
When the first actor was queried, the answer was a word no longer in the
prompt. STREAM instead recovered the two visible objects almost perfectly
but still failed to assign them consistently to the right actors.

## The missing object — post-hoc position split

In BIND2 each of eight objects always has one partner in two-actor training.
For a familiar pair X/Y, replace X with Z from a different pair used with
the same actors. Keep the other actor's Y and both verbs fixed. Compare
the highest-scoring token across the full 12k vocabulary with a rule:

1. If queried about the last actor, return the last object.
2. Otherwise return the last object's usual training partner.

| BIND2 top-1 agreement with rule /256 | First changed, ask first | First changed, ask second | Second changed, ask first | Second changed, ask second |
|---|---:|---:|---:|---:|
| Control | 128 | 130 | 62 | 47 |
| Bind | 256 | 256 | 171 | 102 |
| Active vocab bind | 256 | 256 | 196 | 135 |

**Agreement is not accuracy.** In the first and third columns the rule
returns an absent object. In the other two it is correct. An independent
scorer rebuilt all first-change cases from the original training slots,
reproducing 128/128 agreement per language × query position in each bind
arm. No top-1 ties. Do not extrapolate the perfect agreement to changing
the second object.

This is more than a fixed favorite. Hold the new first clause and its
query fixed. Change only the second actor's object from X to Y. Both
bind arms returned Y when X was visible and X when Y was visible on
**128/128 such pairs** (64 EN, 64 ID). When querying a replacement in
second position, neither arm followed the missing partner both ways in
any of 128 pairs. This split was found after pooling both positions.

Negative control: change just the first actor's name to an actor from
another group, leaving the first actor's original query unsupported.
The absent-object preference persisted in 228/256 same-index and 159/256
opposite-index trials for bind, 256/256 and 243/256 for active bind.
There is no correct answer here. First-name sensitivity is not proof of
identity matching, nor does agreement with the rule identify a circuit.

## What transfers under isolated changes?

Forced choice between the **two visible words**. Each cell is individual
hits / solved fours / solved eights. A four fixes the queried actor across
both sentence orders and assignments; an eight requires both actors.
Each row has 256 prompts, 64 fours and 32 eights. The first three rows
reproduce the prior partner check; no independent new training seeds.

| BIND2 | Control | Bind | Active vocab bind |
|---|---:|---:|---:|
| Original | 129 / 0 / 0 | 256 / 64 / 32 | 256 / 64 / 32 |
| New partners, same roster index | 128 / 0 / 0 | 205 / 34 / 14 | 139 / 1 / 0 |
| New partners, opposite index | 128 / 0 / 0 | 204 / 35 / 11 | 255 / 63 / 31 |
| First evidence verb changed | 128 / 0 / 0 | 256 / 64 / 32 | 255 / 63 / 31 |
| Both evidence verbs changed | 126 / 0 / 0 | 254 / 62 / 30 | 255 / 63 / 31 |

Both verb changes use another familiar frame for the same object pair.
No completed altered passage was in BIND2 training. These results rule
out needing an exact three-sentence match on these cases, **not** the
reuse of familiar clauses. Partner identity matters, especially in the
active arm, but only within the narrow object inventory tested.

## Object changes: pair of words versus assignment

Each row below covers 1,024 replacements, balanced across languages,
positions, changed vs unchanged target and two replacement choices.
Forced hits compare only the visible words. Top-1 is unrestricted.
Top-2 requires exactly the visible pair in either order. No forced ties.

| Seed-0 model | Forced hits | Fours /256 | Eights /128 | Top-1 correct | Exact top-2 |
|---|---:|---:|---:|---:|---:|
| BIND2 control | 514 | 0 | 0 | 247 | 18 |
| BIND2 bind | 586 | 0 | 0 | 393 | 9 |
| BIND2 active bind | 587 | 0 | 0 | 416 | 11 |
| STREAM control | 510 | 0 | 0 | 510 | 1,024 |
| STREAM bind | 511 | 1 | 0 | 511 | 1,023 |
| STREAM active bind | 512 | 0 | 0 | 512 | 1,024 |

On the 512 **changed-target** prompts, BIND2 bind ranked the new target
first 102 times, the absent word 285, the other visible word 26, another
token 99. STREAM bind: 241, 0, 271, 0. The STREAM control also recovers
the visible set, so that result alone cannot be attributed to binding
supervision. Training regimens differ, and the [packed-row caveat](2026-12-31-relationship-coverage.md)
applies to STREAM training, not these isolated prompts.

### Are unfamiliar individual clauses enough to explain the failure?

Repeat each replacement with a familiar predicate for the new object.
Both evidence sentences were then individually present in BIND2 training
on 1,024/1,024 prompts, versus 128/1,024 before. No completed mixed
passage occurred in either regimen. BIND2 bind and active bind still got
**0/256 fours** each; exact top-2 was 11/1,024 and 15/1,024. When changing
the first object, the absent word still won 255/256 and 254/256 times.
STREAM bind and active bind got 1,011 and 1,024 exact top-2 and zero
fours. Familiar evidence fragments alone are insufficient.

Mixed evidence permits changing only the query verb while keeping the
requested actor and correct answer fixed. Of 512 such contrasts, BIND2
bind kept the same winner 246 times, was correct both ways 83 times,
and followed the query verb's associated object pair both ways 115 times.
Active bind: 311, 133, 104. The query verb alone does not consistently
determine the outcome. Only 576/1,024 completed answer sentences were
individually familiar in BIND2. The test does not fully disentangle
pair structure, verb–value associations and output preferences.

## Reproduction and decision

Run `.venv/bin/python scripts/binding_factors.py --audit --score`.
Aggregate JSON lines only. The L3 inventory pins 3,328 distinct primary
prompts, plus 512 unsupported queries. Checkpoint and training inventory
hashes are checked locally. STREAM bind included 21/1,024 exact replacement
passages and 42/1,024 matching evidence contexts; the mixed condition
has zero of either. These are not reserved STREAM scores. Compare spelling
and punctuation exactly; context overlap counts consecutive sentences.

**For future evaluations:** report visible-set recovery, unrestricted
missing-partner predictions by position, and both-query eights separately.
Keep actor and verb changes distinct from changing a fixed object pair.
Do not classify correct set recovery or familiar-pair answers alone as
general binding. No architecture decision from this one seed.
