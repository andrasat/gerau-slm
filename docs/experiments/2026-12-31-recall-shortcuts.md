# What can simple copying solve on the previous recall tests?

**Decision:** keep the previous tests as direct recall checks. Do not
interpret passing them alone as evidence of general role tracking.
This [audit](../superpowers/specs/2026-12-31-recall-shortcuts.md) uses
`d627cca` inputs, **not** the new matched curriculum or its assessment.
No model scores, fits, or changes to that experiment.

## L3 — finite prompt inventory

Each set reverses the object or amount assignment and asks for each of
two targets. Success requires all four choices correct. Count each set
once, not once per training seed. Ties and abstentions fail.

| Prompt-only rule | Actor EN /16 | Actor ID /16 | Amount EN /8 | Amount ID /8 |
|---|---:|---:|---:|---:|
| Last candidate mentioned | 0 | 0 | 0 | 0 |
| Longest repeated suffix before a candidate | 16 | 16 | 0 | 0 |
| Candidate from clause sharing most distinct words with final clause | 16 | 16 | 8 | 8 |

The last-candidate rule got every second target and no first target
right: 50% of individual two-target prompts. The suffix rule abstained
on all 64 amount prompts. Clause overlap got 128/128 two-actor prompts
and 64/64 amount prompts right. On the separate single-actor test, all
three rules scored 32/32 opposite-assignment pairs across languages.
Swapping choice order changed no predictions. Quantities here test
**which number**, not whether it is larger.

## L0 interpretation and handoff

The [actor frames](2026-12-31-order-and-recall.md) repeat the exact stem
before the missing object. The [vessel frames](2026-12-31-quantity-components.md)
retain a distinguishing vessel descriptor in the clause containing its
amount. Matching those words is sufficient. The rules were designed
knowing the earlier templates; this is a sufficiency demonstration, not
a blind comparison or evidence that a Transformer uses these rules.
Held-out names alone do not defeat a rule that matches any repeated name.

**One proposed follow-up, separate from the live evaluation:** use
reciprocal transfers of two objects between the same two people. Both
clauses mention both names; the recipient rather than just the name
identifies the object. Reverse assignments and query both recipients.
Independently check both languages for unambiguous roles, token coverage
and balanced order. Run the same shortcuts before any model scoring.
If the new evaluation already contains this kind of control, use that
instead. If it is frozen, do not revise it or change its success criterion.
A drop on a separate control could also reflect unfamiliar constructions.

Reproduce locally: `.venv/bin/python scripts/recall_shortcuts.py` with
the locked Stage A probes; `.venv/bin/python -m pytest -q tests/spec_recall_shortcuts.py`
for the L1 fixtures. No raw experimental text is copied to this report.
