# Stage 1A: bilingual scene review

**Editorial review, not a training result.** The user accepted the
initial sample for expansion. The 64 original
passages are unchanged. The remaining 960 are new AI-assisted drafts. No
model was trained during corpus construction. The user subsequently accepted
these passages for the pilot. The following original snapshot is preserved
for comparison with the assessment preparation edits.

Run `.venv/bin/python scripts/immersion_corpus.py --review` on a checkout
with the locked synthetic tokenizer and [local inputs](../../configs/immersion_1a/README.md). Open `artifacts/immersion_1a/review.md`
for the bilingual review queue, or `artifacts/immersion_1a/corpus.json` for
the entire local manifest. For new drafts edit `configs/immersion_1a/scenes/`
and regenerate; both outputs are local only.

## What to read first

Start with `after_play` in `scenes/needs.json`. In the
sample, English had a request for a snack and Indonesian had a child eating.
The expansion adds Adam eating toast and Agus requesting rice. The fourth
pair in each language shows behavior without saying hungry or thirsty.
These are plausible associations, not proof of a person's internal state.

Then review the flagged contrasts. `r0` names the association, `r1` shows
a clue, `r2` shows a response, and `r3` relies on the scene. Check for
unnatural language, implausible consequences or an incidental cue that
predicts the answer. Report edits as `family / language / r0–r3 / A or B`.

## Audit snapshot

| Text only, one pass | English | Indonesian |
|---|---:|---:|
| Passages | 512 | 512 |
| Word forms | 1,373 | 1,325 |
| Tokens | 16,709 | 15,854 |
| Token share | 51.31% | 48.69% |

L3 (this finite manifest only): 1,024 distinct passage hashes and IDs,
640 food and 384 everyday passages, 64 training families and no reserved
family IDs. The 32 transfer families remain separate. Each domain, language,
outcome and realization combination has eight passages. Each of the 32
language-specific target expressions occurs literally on its assigned side
in at least eight passages. Two renders gave identical JSON and review text.
Manifest SHA-256: `09a367e45b8fb8538005400acd0c48f0699fd839f163abd4ab06bc86fa0c70d6`.

The queue groups flags into 106 family/realization sections:

- 144 word-set similarity flags (Jaccard ≥ 0.60), all within the intended
  A/B pair. No unrelated pairs exceeded the threshold.
- 29 substring matches such as `cuts` for `cut` or `mencair` for `cair`.
  All are in r0–r2. No literal target or flagged inflection in r3.
- No actor, opening, color, position or language-share warnings under the
  implemented heuristics. This does not rule out semantic shortcuts.

Each family/language has a candidate pair with different words before the
two target expressions. This does **not** establish that the clues are
sufficient. Reject ambiguous prefixes before scoring. With the locked
tokenizer, `hungry/thirsty` and `memotong/melipat` have unequal continuation
lengths; inspect equal-length results separately as planned.

L1/L2 and finite fixture checks: `.venv/bin/python -m pytest -q tests/spec_immersion*.py`
reported 36 passed locally. With the test tokenizer path pointed to a
nonexistent file, 35 passed and the real-tokenizer CLI integration skipped.

### Timing-control corrections after review

Eight family/language combinations could not supply an exact prefix control
without repeating one of the two answers or changing case. Revised only
`time.json`: `wash_rice_chop_onion` (ID r1), `set_table_fill_pitcher` (ID r0),
and `peel_pear_slice_melon`, `brew_tea_make_toast`, `weigh_sugar_crack_eggs`
(EN and ID r0). The order of events now precedes a statement with the
target word. The 64 original sample passages are unchanged. This replaces
16 passages without adding examples or exposing assessment scores.

Re-render: 16,688 EN and 15,822 ID tokens (51.33% / 48.67%). All 149
similarities are within pairs, with 29 substring flags, no explicit echoes
in r3, and no actor, opening, color or position warnings. All 128 families
× languages have distinct prefixes without earlier literal target words.

**Before fitting:** complete editorial and rights review, freeze independently
worded probes, audit their vocabulary and leakage, and run the CPU checkpoint
reload smoke check in [SPEC-IMM-1A](../superpowers/specs/2026-12-30-stage1a-synthetic-immersion.md).
