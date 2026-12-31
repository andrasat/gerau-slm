# Grammar, named relationships and the balanced-binding control

[SPEC-IMM-COV](../superpowers/specs/2026-12-31-relationship-coverage.md).
Read-only on the locked immersion corpus and the [original](2026-12-31-restatement-binding.md)
and [balanced](2026-12-31-balanced-binding.md) interventions (`61f0f3b`).
No training. Count records, not how many times the optimizer saw them.

**Finding:** the background stories strongly constrain how a sentence
starts but never put two different roster names in one story. The balanced
intervention changes order and values without changing partners. Performance
on those examples alone cannot distinguish name matching, a much coarser
classification rule, and memorization.

## Base corpus — L3 surface counts, not a grammar parser

| Count | EN | ID |
|---|---:|---:|
| Passages / sentences | 512 / 1,437 | 512 / 1,444 |
| Distinct recorded actor names | 156 | 148 |
| Start with the recorded name | 512 | 512 |
| Distinct words immediately after that name | 105 | 105 |
| Open with name + and/dan | 2 | 2 |
| Contain two different names from that language's roster | 0 | 0 |
| Repeat the name in a later sentence | 0 | 18 |
| Later sentence begins He/She/They or Ia/Dia/Mereka | 305 | 263 |

Names are case-sensitive whole words. A pronoun is not necessarily a
reference to the actor. A name count misses unnamed people such as siblings
and cooks. The corpus is not devoid of human interactions.

For a narrow action contrast, take sentence-initial `Name + word +
[optional English article] + noun`, using the 20 distinct nouns per
language in the union of IMM-S and IMM-R training and held-out object lists.
The middle word is a surface proxy, not a part-of-speech annotation.
EN had 63 occurrences of 36 distinct triples; ID 66 of 41. **None of the
36 EN or 41 ID actor–noun pairs occurred under two different middle words**
in this frame. This excludes intervening adjectives and pronouns. It
does not test whether the same noun appears with other actors or actions.

### Word order and adjective placement

Neither the preferred nor swapped full sentences from [IMM-S](2026-12-31-order-and-recall.md)
occurred in either language (32 verb and 32 color cases each). Only 1/8
EN and 4/8 ID distinct complete predicate strings occurred consecutively
anywhere (including English `the`); for the tested color–noun or noun–color
strings, 1/8 EN and 2/8 ID. All four English `verb + the` starts were
present. Ordinary-order preferences need not be exact sentence replay.
These small contrasts do not establish abstract syntax or role understanding.

### A verb count is not a role count

| Selected cue, sentences containing it | EN | ID |
|---|---:|---:|
| holds / memegang | 50 | 12 |
| carries / membawa | 18 | 20 |
| sees / melihat | 21 | 20 |
| gives / memberi | 14 | 14 |
| gets / mendapat | 6 | 7 |
| receives / menerima | 0 | 0 |

Manual reading (L0 interpretation) found that `gives` includes yielding
surfaces and container quantities. All 14 `memberi` sentences describe
allocating quantities to containers. The `HANDOFF` list in the runner
records selected family/word combinations for human sharing and passing:
7 EN sentences in 5 passages and 6 ID sentences in 6 passages, including
inflected forms and indirect recipients. These include repeated descriptions
of an event; they are **not** exhaustive event counts. Offers and requests
alone were not counted. No examples in this slice show reciprocal transfers
between two roster names. See the [separate role test](2026-12-31-reciprocal-roles.md).

## What balanced order adds — L3

Per language, considering bind object slots only:

| Coverage | Original | Balanced |
|---|---:|---:|
| All evidence + follow-up sentence occurrences, singles included | 160 | 448 |
| Distinct name–word–noun triples | 128 | 184 |
| Distinct actor–noun pairs with multiple middle words | 64 | 64 |
| Two-actor passages | 32 | 128 |
| Distinct two-actor evidence sentences | 32 | 64 |
| Different unordered actor pairs out of 28 possible | 4 | 4 |

Multiple verbs here come from same-answer templates, not systematic
contrasts such as seeing versus possessing the same object. Eight actors
each have exactly one training partner. Balanced mention order removes a
fixed first/second slot lookup, not every shortcut.

**Explicit counterexample.** Give partners opposite binary labels. Use the
first clause whose subject label matches the query label and copy its last
word. All 16 assignments of opposite labels to the four pairs get **256/256**
object training prompts and **64/64** fours. On the published recombination
test, four mappings get 0/32 fours, eight get 16/32 and four get 32/32.
No exact passage lookup is needed. This does **not** show which strategy
the model used.

Gemini's original recombination changes more than partners. Comparing each
completed three-sentence example to the **entire** balanced bind corpus,
only 24/64 per language have all three sentences individually present;
32/64 have none and 8/64 have partial coverage. Familiar words and frames
are not necessarily familiar combinations. All tested cross pairs also
join actors with equal indices in their original pairs. The original
negative transfer result stands, but attributing it uniquely to verbatim
memorization is not warranted.

Reproduce the finite audit: `.venv/bin/python scripts/relationship_coverage.py`.
The corpus, intervention and recombination hashes are checked locally.

## Changing only the partner — L0 dev-only, post-hoc

Take two training pairs `(A,B)` and `(C,D)`. Keep the same objects and
the same frames each actor saw with those objects. Compare original
partners to `(A,C)` and `(B,D)` (same list index), then `(A,D)` and
`(B,C)` (opposite index). The index is a property of the generator's
roster, **not** the first/second mention in a prompt. Vary both mention
orders, both value assignments and both query names. A four requires
all orders and assignments for one query; an eight requires both queries.

| Seed 0, step 2048 | Original | Same index | Opposite index |
|---|---:|---:|---:|
| Control hits /256 | 129 | 128 | 128 |
| Full vocab bind hits /256 | 256 | 205 | 204 |
| Full vocab fours /64 | 64 | 34 | 35 |
| Full vocab eights /32 | 32 | 14 | 11 |
| Active vocab bind hits /256 | 256 | 139 | 255 |
| Active vocab fours /64 | 64 | 1 | 63 |
| Active vocab eights /32 | 32 | 0 | 31 |

Control solved no fours or eights. Active-vocab same vs opposite hits:
EN 69 vs 128, ID 70 vs 127, each /128. Full-vocab: EN 101 vs 103,
ID 104 vs 101. No ties. L3: all 512 new combinations absent, all their
individual sentences present in the same frame, all 256 original examples
present in bind. An independent scorer rebuilt the combinations from
the training slots and reproduced both bind tables. Run
`.venv/bin/python scripts/binding_partner_check.py` for CPU BOS scoring.

**Interpretation:** the full-vocabulary model got 409/512 individual
cross-partner choices and 25/64 complete eights. It can reuse familiar
sentences in new combinations, not necessarily match arbitrary identities.
The active-vocabulary split is consistent with a binary distinction,
not proof of any particular internal circuit. The original groups' index
orientations are arbitrary; the training data alone cannot identify them.
One seed cannot establish that vocabulary masking causes this difference.
The earlier held-out failures remain important. Preserve those results
alongside this narrower test, not as interchangeable estimates.

### Additional checks prompted by review

* **Control is predictable.** In the 576 two-entity control records,
  grouping by language, kind, frame and queried entity gives 96/96
  groups where the correct slot never varies. For the 144 singles,
  language, kind and queried entity alone determine match vs mismatch
  in 32/32 groups. These are L3 conditional counts. Pooled 50/50 balance
  does not make the control independent of the question.
* **The control's reported 293/576 is on bind prompts**, not its own
  training targets. At step 2048 it ranked the correct next token first
  in the full vocabulary on 576/576 of its own two-entity slots and
  140/144 singles (L0). This does not identify the algorithm. It does
  mean the control learned a highly predictable alternative task.
* **Amounts differ by language.** On bind training amounts, full vocab
  EN 132/160 (20/40 fours), ID 80/160 (0/40); active vocab EN 106/160
  (5/40), ID 80/160 (0/40). Do not extrapolate the actor results to
  vessels. This does not isolate modifier order from other differences.
* The BIND2 report's 4.72M describes non-embedding parameters. The saved
  model has 7,793,920 total including 3,072,000 tied embedding parameters.

## Separate review: STREAM draft has predictable target order

L3 over the local seed-0 packed rows only. Source snapshot
`immersion_stream_binding.py` SHA-256
`ef563ba40c38152ff4fc3751184b1b3e2b943f70167c7f42c3d4ab4ab71bc982`.
This check does not apply automatically to later generators. Run
`.venv/bin/python scripts/stream_order_check.py` with that draft and its
preflight; the runner pins both packed row hashes.

The target slot switches after six intervention scenes. Each block ends
in an Indonesian amount example. **Use the previous completed intervention's
answer position, flipping it after an Indonesian amount scene.** The rule
uses row boundaries and intervention membership, reads no current query
and abstains on the first intervention per row. It got **58,885/58,885**
eligible bind positions right (control 29,279/58,885), abstaining on
16,384 of 75,269. Packed bind positions were 37,637 vs 37,632. There were
zero repeated bind texts and 319 duplicate control occurrences beyond the
first appearances. The preflight breakdown counts one extra generated
but unpacked scene.

Ordinary packed attention can see preceding scenes. This is an available
training shortcut, **not evidence the model learned it**, and the rule
cannot operate on isolated evaluation prompts. For the next controlled
run, randomize the order of balanced target labels independently of
language and task. Count the packed scenes, check prior-slot prediction
again, and preserve the original run as a separate condition. Nonrepeating
full texts alone do not rule out repeated fragments or shortcut learning.
