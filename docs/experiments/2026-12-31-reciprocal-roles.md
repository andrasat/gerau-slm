# Reciprocal transfers: even direct repetition failed

[SPEC-IMM-ROLES](../superpowers/specs/2026-12-31-reciprocal-roles.md) follows
the [shortcut audit](2026-12-31-recall-shortcuts.md). Bank locked before
scoring Option A; no fitting. Dev-only CPU, Stage A step
512, seeds 0–2. The two people exchange different kitchen objects. A
matching verb asks for the object in the named subject's own clause; a
changed verb requires retrieving the object in the other person's clause.

## L3 — fixed inventory and deterministic controls

128 distinct prompts per language, hashes pinned in the runner before
scoring. Both languages passed word, BPE, single-token answer, assignment
token-bag, key balance and exact training sentence overlap checks. Used
`gets`/`mendapat` because `receives`/`menerima` contained unseen token IDs.

Each cell below counts complete fours (two assignments × two queried
subjects) **per language**. EN and ID had identical rule results.

| Rule | Same verb /16 | Changed verb /16 |
|---|---:|---:|
| Last object | 0 | 0 |
| Repeated suffix | 16 | 0 |
| Clause word overlap | 0 | 0 |
| Copy matching subject's object | 16 | 0 |

Overlap tied throughout. Suffix abstained on all changed-verb prompts;
subject copying gave the wrong answer on all of them. Recency got half
the individual prompts in each condition. No rule solved a full group.
This defeats the earlier overlap shortcut, not all shortcuts: switching
between subject copying and its opposite on verb mismatch would suffice.

## L0 — checkpoint observations

BOS, higher next-token logit wins, no ties. Each row pools three seeds
on the same bank, not independent new items. Constant means choosing the
same object for all four prompts despite the required answer reversals.

| Arm | Language | Same hits /192 | Changed hits /192 | Same constant /48 | Changed constant /48 |
|---|---|---:|---:|---:|---:|
| Standard | EN | 90 | 98 | 37 | 42 |
| Standard | ID | 97 | 97 | 46 | 45 |
| Blocked | EN | 94 | 99 | 33 | 34 |
| Blocked | ID | 95 | 96 | 43 | 42 |

**Every row: 0/48 complete fours in each condition, 0/24 complete
16-prompt groups.** No seed solved even one four. A forced choice near
50% often reflected a fixed preference, not tracking the exchange.

Post-hoc L3 exposure check: split training passages at periods, then
count segments with the preposition anywhere after the first matching
verb. `gives … to` 0/14, `gets … from` 2/6, `memberi … kepada` 0/14,
`mendapat … dari` 0/7. The two English hits describe flavor sources.
This loose check is not a count of all possible ways to express transfer.

## Option A extension — secondary, same locked bank

The [primary result](2026-12-31-restatement-binding.md) was already
known. Both reconstructed corpus hashes and all six endpoint hashes
matched the saved metadata. L3 overlap and coverage checks passed.
The first preflight stopped before scoring: the assumption that even
individual verb counts would be unchanged was false. Both arms added
16 English segments with `gets` (6 → 22), but no additional `gets …
from`. We printed verb counts and checked unchanged verb–preposition
counts instead. No prompts or scoring rules changed.

| Arm | Language | Same hits /192 | Changed hits /192 | Same constant /48 | Changed constant /48 |
|---|---|---:|---:|---:|---:|
| Control | EN | 95 | 96 | 40 | 39 |
| Control | ID | 96 | 95 | 41 | 40 |
| Bind | EN | 98 | 96 | 30 | 32 |
| Bind | ID | 98 | 97 | 44 | 40 |

L0, dev-only, same protocol. No ties. Again every row had 0/48 complete
fours per condition and 0/24 full groups. Fewer constant English choices
in bind did not translate into consistent correct reversals.

**Decision:** retain this as a secondary diagnostic. The direct control
failed too, so this result cannot isolate a semantic-role deficit from
copying failure or unfamiliar phrasing. Before adding harder tests,
measure when reversible binding emerges on training examples themselves.

Reproduce locally with `.venv/bin/python scripts/reciprocal_roles.py`
for preflight and controls; append `--score` for Stage A or
`--restatement --score` for Option A.
