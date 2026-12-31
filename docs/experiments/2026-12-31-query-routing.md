# What changes when the question names the other actor?

[SPEC-IMM-MECH](../superpowers/specs/2026-12-31-query-routing.md).
Independent review through `eb223f9`. L0, seed 0, dev-only CPU evaluation
with BOS, no EOS, no training. All counts below concern next tokens, not
generated sentences. A forced win beats the other named value; unrestricted
top-1 must beat every other token in the 12k vocabulary. Ties fail.

## IND: one head can redirect the answer

On the [IND](2026-12-31-induction-emergence.md) two-token-key endpoint,
take each of the 128 original prompts and ask about the other actor too.
The two sentences stay fixed. Only the name in the final query changes.
These are 128 paired contexts, not 256 independent trials.

Rank all 48 heads by English mean correct-minus-other margin drop when
exchanging just their last-position output before `wo` between queries.
Zero-based block 2, head 6 won (12.26 → −9.48 logits; runner-up 4,7
left 8.87). Freeze that selection for Indonesian (12.72 → −9.17).

| Intervention | EN correct /128 | ID correct /128 | Both queries correct /128 contexts |
|---|---:|---:|---:|
| Clean or self patch | 128 | 128 | 128 |
| Swap head output | 0 | 0 | 0 |
| Zero head output | 66 | 65 | 3 |
| Swap attention weights only | 78 | 81 | 31 |

Forced and unrestricted counts coincide here. **The other actor's value
became unrestricted top-1 on all 256 swaps.** An independent implementation
added `(donor − recipient) @ wo[:, 192:224].T` after projection instead;
same winners in both languages. Self patches preserved logits bit-for-bit.
Swapping the top two or four heads together also left zero correct.

Post-hoc, mean attention to the query name was 62.7% EN / 63.7% ID,
versus 0.079% / 0.180% to the correct value and 0.044% / 0.0075% to
the other value. This is consistent with carrying query information
forward, not simply reading the answer word at this head. The weight-only
patch leaves recipient value vectors intact. Neither intervention identifies
the full circuit, proves a rank, or shows that the head encodes grammar.

### Follow-up: name, position or answer word?

The first swap changed all three at once. Cross the donor's queried name,
actor order and value order within each eight-row set, keeping the
recipient fixed. L3: each combination had exactly one donor per recipient;
checked query token spans, answer positions and identities. L0: each cell
below counts unrestricted wins for the **recipient's original answer**
out of 256 (128 EN + 128 ID). Every loss was the other visible value.

| Donor queried name | Donor actor order | Same value order | Reversed value order |
|---|---|---:|---:|
| Same | Same | 256 | 256 |
| Same | Reversed | 0 | 0 |
| Other | Same | 0 | 0 |
| Other | Reversed | 256 | 256 |

**The output follows the donor's answer position, using the recipient's
word at that position.** For example, if the donor asks about the second
actor, the recipient returns its own second value, even when the donor
would return a different word. The two alternatives (follow the donor
name or copy its answer) each disagree on half the interventions.
These are repeated interventions on the same prompts, not 2,048 new
examples. Two fixed clauses cannot distinguish an ordinal selector from
relative distance, a first-vs-last flag or other correlated features.
This locates a usable selection signal, not necessarily its computation.

| IND step / bank | Forced / n | Top-1 / n | Clean wins flipped to losses by swap |
|---|---:|---:|---:|
| 1024 | 129/256 | 125/256 | 5 |
| 2048 | 239/256 | 237/256 | 221 |
| 4096 | 256/256 | 256/256 | 256 |
| 4096, held-out values | 251/256 | 179/256 | 232 |
| 4096, held-out actors and values | 40/64 | 22/64 | 15 |

Earlier steps are retrospective, not independent discovery. Original-only
forced counts match the recorded 64, 115 and 128 /128. The values bank
cycles four held-out pairs per language (EN 128 forced / 94 top-1,
ID 123 / 85); the last row uses restatement `familiar_object` two-actor
rows, a different bank. Held out from stream roles does not mean absent
from background stories. IND's original copy-mass gate failed (0.3576
on familiar objects vs 0.50 required), as did the replication trigger.
Its control was matched to the one-token arm, not the successful arm.

### Replacing the first object

On [FACTORS](2026-12-31-binding-factors.md) first-object replacements,
unrestricted correct /256 when asking about the changed vs retained word:
BIND2 0 / 256, STREAM 105 / 150, IND at 1024, 2048 and 4096 respectively
102 / 142, 214 / 196 and 256 / 256. All 16 object words were in IND's
target pools. Projecting each block through the final norm and tied output
gave BIND2 **missing** word wins 103,129,137,191,256,256 on changed
queries; IND endpoint **correct** wins 0,0,60,228,256,256. This readout
does not establish where the information first became available.

L3 finite checks: locked bank hashes, aligned token positions and checkpoint
digests; regenerated IND stream matched the preflight row digest. Zero exact
completed-scene matches for the 576 probe rows, 256 original FACTORS rows
or 512 replacement rows. This does not exclude partial overlap.

## Independent OPEN and CURRIC endpoint review

L3: matched the saved endpoint hashes and all synthetic bank hashes.
L0: rescoring all five endpoints reproduced every recorded forced prompt
and four-way count on these banks. A four requires both mention orders
and both value assignments for **one** queried key, not both questions.

* [OPEN](2026-12-31-open-key-value-binding.md) at 4096: bind recovered
  both values as exact top two on 254/256 but picked correctly on only
  124/256, zero complete fours. Control also scored 124/256. No trigger.
* [CURRIC](2026-12-31-curriculum-open-binding.md) at 8192: curriculum
  240/256 (54/64 fours), flat 174 (20), control 127 (2), even unrestricted.
  **51 of the 66 extra wins over flat came from single-token entity keys.**
  This is a gain on new combinations of trained keys and frames. Equal
  steps do not mean identical examples or token counts. Training changes
  key and frame diversity together, so the cause is not isolated.

| CURRIC bank | Curriculum forced → top-1 (top-1 fours) | Flat forced → top-1 (top-1 fours) |
|---|---:|---:|
| Held-out actors, open targets | 63 → 63 /64 (15/16) | 63 → 57 /64 (12/16) |
| Familiar actors, held-out values | 50 → 26 /64 (3/16) | 37 → 26 /64 (0/16) |
| Held-out actors and values | 52 → 28 /64 (3/16) | 46 → 28 /64 (0/16) |
| Held-out single-token keys and values | 73 → 44 /128 (0/32) | 64 → 43 /128 (0/32) |

The curriculum advantage is much narrower when the answer words are held
out. On novel wording, object / ingredient pairs were 5/64 and 8/32 vs
flat 20 and 3, control 6 and 1. Curriculum missed the three transfer
thresholds (+7 vs +8, +1 vs +12, +6 vs +12); flat missed acquisition.
Neither triggered replication. No evidence here for vocabulary-wide
matching, general cooking QA or the same head in a different model.

**Reporting corrections:** both `report` commands sum two Stage A `both`
counts but print `/64` instead of `64 + 64 = 128`. OPEN arms each scored
20/128. CURRIC control 27/128 (10 EN + 17 ID), curriculum 27/128 (6 + 21),
flat 24/128 (9 + 15). Both commands also raise `FileExistsError` on
re-saving an existing report; the recount below never writes artifacts.

### Review follow-up: which part of a name matters?

L3: OPEN and CURRIC both couple pair selection and query selection to
index parity. Each held-out-actor bank asks about Mira 32 times and Sekar
32 times, never Raka or Rani. Adding those opposite questions **does not**
erase the curriculum result. But replacing names while preserving all 16
CURRIC frame/value combinations reveals a different failure. Each row
below includes both queries; BPE overlap checked in initial and medial
positions. L0 post-hoc unrestricted wins /128 (complete fours /32).

| Names | Curriculum | Flat | Curriculum control |
|---|---:|---:|---:|
| Original pairs, both queries | 127 (31) | 121 (28) | 62 (1) |
| Raka / Rani, same first token | 128 (32) | 64 (0) | 64 (0) |
| Rara / Sara, same last token | 78 (1) | 85 (7) | 62 (0) |
| Rara / Miko, neither shared | 128 (32) | 128 (32) | 62 (0) |

This contradicts robust whole-name matching on these examples. It does
not establish that either model uses only one token. Names and their
exposure also vary. Next test many frequency-matched pairs sharing each
piece, including both query directions, before treating name transfer
as solved. These CURRIC/flat behavioral tests are separate from the IND
head swaps.

Two further limits: flat lacks an 8192-step flat control; curriculum
packed 7,932 more scenes (+63,020 supervised tokens). Novel wording also
shares lexical fragments with training (e.g. `puts ... by the sink` vs
`puts ... on the table`). Distinct full templates do not imply unseen
verbs or unseen constructions.

## Reproduce with local locked artifacts

```sh
.venv/bin/python scripts/query_routing.py
.venv/bin/python scripts/binding_endpoint_check.py
.venv/bin/python -m pytest -q tests/spec_query_probes.py tests/spec_query_routing.py
```

Routing emits sums (divide attention, mass and margin by `n`). A repeat
matched all original fields across 278 JSON lines. Endpoint tuples are
`(correct prompts, complete fours)`, forced then unrestricted. L1 toy
checks cover interventions, hook cleanup, ties and counting.
