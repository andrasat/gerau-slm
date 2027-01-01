# Does a second person break retrieval, or does the question change it?

[SPEC-IMM-SHAPE](../superpowers/specs/2026-12-31-clause-shape.md) follows
the [reciprocal role screen](2026-12-31-identity.md). L0 seed 0,
dev-only CPU. Frozen CURRIC step 8192, no training, BOS/no EOS. We score
the object in the named subject's own clause. A mixed-verb completion
is a diagnostic, not a claim that bringing something entails giving it.
English `gives the` includes an article; this is a query-stem contrast,
not an isolated verb or a comparison of grammatical competence.

## Identical transfer evidence, different query

Hold fixed two reciprocal giving statements, the order, the objects,
the queried actor and even the BPE input length. Change only the end of
the query. Example structure (illustrative names):

> A gives the flour to B. B gives the butter to A. A **brings** …
>
> A gives the flour to B. B gives the butter to A. A **gives the** …

Primary curriculum result: `brings` 202/256 unrestricted top-1 versus
`gives the` **3/256**. Indonesian `membawa` 163/256 versus `memberi`
**2/256**. On the latter prompts `piring` was the top choice 208 times;
neither offered object was a plate. L3 raw background check: ` piring`
follows ` memberi` 4/14 times in the unweighted Stage 1A corpus.
English ` gives the` is followed by ` blue`, ` glass`, ` tray` twice
each. These counts don't identify the origin of any prediction.
An important asymmetry: `brings` and `membawa` were both actor query
stems in training frame 4 as well as statement verbs in frame 1. Neither
`gives the` nor `memberi` was a query stem in the 12 OPEN actor frames.
The result is consistent with dependence on familiar query wording;
it does not establish whether the model recognizes who received what.

## One-head intervention (post-hoc)

Use block 1, head 2 selected in IDENTITY, no search here. Replace only
its last-position output before `wo` in the giving query with its output
from the bringing query on identical evidence. The donor can name either
the same actor or the other actor. Self patches are bit-identical.
This tests one head's contribution, not where the entire association
is stored. A successful patch is not an unassisted generation result.

Same transfer statements throughout. Each cell is **forced correct ·
unrestricted correct · unrestricted other** out of 256. Other tokens
can outrank both words, so the last two need not sum to 256.

| Bank | Original give query | Bring donor, same actor | Bring donor, other actor |
|---|---:|---:|---:|
| EN primary | 129 · 3 · 3 | 196 · 93 · 15 | 60 · 12 · 96 |
| ID primary | 136 · 2 · 1 | 195 · 51 · 10 | 64 · 11 · 44 |
| EN diverse | 129 · 1 · 1 | 194 · 99 · 30 | 60 · 27 · 90 |
| ID diverse | 145 · 0 · 0 | 222 · 45 · 2 | 34 · 1 · 41 |

The same-actor patch partially restores selection. The other-actor patch
favors the other value, so the effect is not just raising the scores of
both visible nouns. Recovery remains incomplete: on ID diverse, 222
forced wins yield only 45 unrestricted wins. The unchanged bringing
queries themselves scored 204/256 EN and 166/256 ID on the diverse bank.
An independent implementation added the projected head difference after
`wo` instead of replacing a pre-projection slice. Using IDENTITY-ROLES
prompts it reproduced all primary counts: 5/512 clean correct, 144/512
same-actor, 23/512 opposite-actor (140/512 other value). This intervention
imports a signal from a different prompt; it does not show that this
signal was already present in the failing run.

Across both banks and languages (1024 per row), the reverse intervention
also hurts. Counts are forced correct · correct top-1 · other top-1.
The donor always uses the other stem with the same evidence.

| Recipient (statement/query) | Self | Same actor | Other actor |
|---|---:|---:|---:|
| Short bring/bring | 976 · 976 · 48 | 553 · 549 · 469 | 467 · 462 · 554 |
| Short bring/give | 539 · 15 · 2 | 880 · 365 · 51 | 140 · 39 · 366 |
| Reciprocal give/bring | 880 · 735 · 93 | 541 · 184 · 159 | 474 · 153 · 201 |
| Reciprocal give/give | 539 · 6 · 5 | 807 · 288 · 57 | 218 · 51 · 271 |

## Sentence edits

L3: two banks of 32 pairs per language, both orders, both assignments and
both queries. Use the same names across conditions. Each language/bank
has 4096 unique inputs in 16 conditions, including the original repeated
bring and reciprocal gives→gives prompts. Single-word edits add two
tokens per prompt and symmetric tails add six. The query stem change
preserves length. Two values per language only; not a vocabulary survey.

Curriculum L0 pooled over both banks. Each cell is **forced · top-1 ·
either visible noun top-1** /512, then **complete top-1 eights** /64.
The final columns show unrestricted hits for the other arms pooled over
languages and banks /1024. All conditions use the bring query except
where noted. A forced win only compares the two values' logits.

| Edit | EN | ID | Flat | Control |
|---|---:|---:|---:|---:|
| Base | 476 · 476 · 512 · 49 | 500 · 500 · 512 · 58 | 671 | 515 |
| fresh / segar | 414 · 357 · 429 · 2 | 495 · 0 · 0 · 0 | 254 | 255 |
| home / pulang | 415 · 324 · 387 · 5 | 499 · 324 · 328 · 1 | 250 | 511 |
| now / langsung before verb | 417 · 413 · 502 · 27 | 501 · 501 · 512 · 58 | 632 | 515 |
| Kitchen | 436 · 393 · 464 · 14 | 487 · 311 · 324 · 0 | 517 | 499 |
| Friend | 432 · 409 · 479 · 20 | 484 · 226 · 233 · 0 | 618 | 510 |
| Third name | 447 · 442 · 505 · 32 | 470 · 208 · 215 · 0 | 533 | 509 |
| Other actor | 445 · 441 · 505 · 31 | 450 · 212 · 220 · 0 | 519 | 524 |
| Other actor, first clause only | 468 · 468 · 512 · 44 | 403 · 330 · 387 · 0 | 608 | 502 |
| Other actor, second clause only | 428 · 428 · 512 · 30 | 484 · 327 · 332 · 3 | 612 | 502 |
| Short give | 466 · 464 · 510 · 47 | 482 · 481 · 511 · 47 | 514 | 455 |
| Reciprocal give | 433 · 406 · 481 · 21 | 447 · 329 · 347 · 8 | 349 | 399 |
| Base → give query | 251 · 0 · 0 · 0 | 288 · 15 · 17 · 0 | 19 | 42 |
| Other actor → give query | 254 · 3 · 6 · 0 | 297 · 0 · 0 · 0 | 5 | 41 |
| Short give → give query | 269 · 5 · 9 · 0 | 292 · 9 · 14 · 0 | 36 | 64 |
| Reciprocal give → give query | 258 · 4 · 8 · 0 | 281 · 2 · 3 · 0 | 18 | 40 |

The predicted special penalty for repeating the other actor did **not**
materialize relative to a third name: 441 vs 442 EN, 212 vs 208 ID.
Third labels share pieces with the subjects, so this is not a control
for all name interference. ID has a position effect: on the other-actor
condition, 186/256 correct for the first subject but 26/256 for the
second (EN 231 and 210). Adding the tail only to clause one yielded ID
74 and 256; only to clause two, 219 and 108. Equal token length alone
does not predict these differences.

## Post-hoc modifier position test

The ID adjective prompt returned `segar` on all 512 trials. Move the
same token across the noun, keeping token inventories constant. Try two
other words per language too. Some orders are deliberately unnatural.
Each cell is **forced noun · unrestricted noun · modifier top-1** /512.
`Target` means the modifier itself was in the stream's answer pool;
`key` means in the one-token entity pool instead.

| Modifier | Pool | Before noun | After noun |
|---|---|---:|---:|
| fresh | key | 414 · 357 · 7 | 420 · 345 · 46 |
| warm | target | 419 · 119 · 389 | 423 · 1 · 511 |
| sweet | target | 433 · 244 · 244 | 431 · 0 · 512 |
| segar | target | 490 · 352 · 148 | 495 · 0 · 512 |
| hangat | key | 499 · 485 · 16 | 455 · 127 · 385 |
| manis | target | 398 · 393 · 4 | 267 · 0 · 512 |

All four target-pool modifiers won **2047/2048** times after the noun.
But `fresh` won only 46/512 in the same position. A universal last-word
rule is insufficient. Pool membership is confounded with word identity
and frequency. The evidence supports testing whether training the same
words as modifiers vs answers changes the result, not assuming that
the model represents a grammatical distinction. A modifier can also
be a plausible first token of a longer reply; we scored one token only.

## Reproduction

```sh
.venv/bin/python scripts/clause_shape.py
.venv/bin/python -m pytest -q tests/spec_clause_probes.py tests/spec_clause_shape.py
```

Uses the locked local artifacts. The repeat with modifier checks added
matched all 214 previous records exactly. The JSON includes per-bank
slot splits, most frequent non-noun alternatives, and intervention
totals. L1 tests cover renderings, score ties, positions and alignment.
