# Can Gerau distinguish the food from its description?

[SPEC-IMM-WORD-ROLES](../superpowers/specs/2027-01-01-word-roles.md)
follows [clause shape](2026-12-31-clause-shape.md). L0 diagnostic,
dev-only CPU, one parent initialization. No changes to the parent or
Gemini's experiments. A correct prediction must uniquely beat every
other vocabulary token. A forced choice compares only two logits.

## Before adaptation: when does a modifier start winning?

Retrospective, same 256 diverse-name prompts per language at each
checkpoint. Two subjects bring different foods, both modified by
`fresh` (EN before the noun) or `segar` (ID after the noun). The query
repeats the subject and verb. Cells: **correct noun over other noun ·
correct noun top-1 · modifier top-1**.

| Step | CURRIC bind EN | CURRIC bind ID | Control EN | Control ID |
|---|---:|---:|---:|---:|
| 0 | 129 · 0 · 0 | 128 · 0 · 0 | 129 · 0 · 0 | 128 · 0 · 0 |
| 2048 | 126 · 29 · 0 | 124 · 10 · 213 | 123 · 47 · 0 | 128 · 0 · 256 |
| 4096 | 131 · 33 · 0 | 146 · 0 · 254 | 143 · 45 · 0 | 124 · 0 · 169 |
| 6144 | 195 · 183 · 0 | 199 · 1 · 255 | 125 · 117 · 0 | 128 · 0 · 256 |
| 8192 | 215 · 181 · 3 | 255 · 0 · 256 | 124 · 123 · 0 | 128 · 0 · 256 |

The control, which lacks a reliable actor-to-answer link, already picks
`segar` on every example at step 2048. In the bind arm, preferring the
right noun over the wrong noun emerges later **without** displacing the
modifier from first place. This is not evidence of a language-wide
difference. `fresh` and `segar` occupy different positions and had
different stream roles. One token is not a generated phrase.

## Controlled role lessons

Give each actor a distinct noun and descriptor, and ask for both fields
of each actor. `food` / `bahan` asks for the food; `taste` / `rasa`
asks for the description, including temperature and texture. The tags
are synthetic. They remove ambiguity about whether a modifier alone is
a valid answer. They do not test spontaneous parsing of natural questions.

* **Natural:** English modifier first, Indonesian noun first. A position
  rule can be perfect here.
* **Role:** reverse the order within both phrases in half the lessons.
  Keep the requested word class fixed.
* **Slot:** exactly the same prompts as role, but keep the requested
  position fixed instead. The label changes only on reversed lessons.

Each update has 8 EN and 8 ID queries. All arms see the same tokens and
the same answer frequencies per step. Only the final answer is supervised.
Two draws of training examples, not two independently pretrained models.
Reversed phrases are artificial diagnostics, not suggestions for how to
write in either language.

## Familiar words are not the same as familiar positions

Each cell below gives **top-1 hits /1024 · complete sets /64** for
one draw, pooled EN + ID. A complete set needs both actor orders,
both whole-phrase assignments and all four queries each time. New
synthetic actor labels in every evaluation condition. Recombined words
occurred in lessons but **not** in the evaluated noun–descriptor pairs.
Held-out words were excluded from the short lessons only; all words
were open targets in the original curriculum.

| Arm, draw | Recombined natural | Recombined reversed | Held out natural | Held out reversed |
|---|---:|---:|---:|---:|
| Parent | 112 · 0 | 102 · 0 | 1 · 0 | 14 · 0 |
| Natural 0 | 983 · 47 | 572 · 0 | 853 · 11 | 30 · 0 |
| Natural 1 | 988 · 54 | 606 · 0 | 799 · 7 | 51 · 0 |
| Role 0 | 971 · 46 | **975 · 47** | 302 · 0 | 353 · 0 |
| Role 1 | 969 · 46 | **975 · 46** | 286 · 0 | 336 · 0 |
| Slot 0 | 974 · 48 | 0 · 0 | **961 · 41** | 1 · 0 |
| Slot 1 | 986 · 50 | 3 · 0 | **951 · 33** | 0 · 0 |

The two arms with identical mixed-order training inputs diverge almost
completely on reversed familiar vocabulary. The slot model follows its
assigned rule: it selects the *other* field of the correct actor on
978/1024 and 976/1024 reversed recombinations. The role model does so
**zero times** on both draws. It selects the correct field of the
wrong actor 48 and 44 times. This is not an inability to optimize
the positional task. Across arms, 249–255/256 early training prompts
were correct at the end against each arm's assigned labels.

The natural arm can look successful on new words until position changes.
For held-out reversed queries, it picks the other field of the right
actor 886 and 845 times. In contrast, role supervision improves reversal
but sacrifices held-out canonical performance. **The intended combination
of position robustness and held-out transfer did not emerge.**

### Language and learning trajectory

Endpoint top-1 correct, each number out of 512, draw 0 / draw 1:

| Arm | Language | Recombined natural | Recombined reversed | Held out natural | Held out reversed |
|---|---|---:|---:|---:|---:|
| Natural | EN | 473 / 478 | 254 / 285 | 409 / 389 | 23 / 45 |
| Natural | ID | 510 / 510 | 318 / 321 | 444 / 410 | 7 / 6 |
| Role | EN | 468 / 469 | 469 / 473 | 142 / 165 | 188 / 182 |
| Role | ID | 503 / 500 | 506 / 502 | 160 / 121 | 165 / 154 |
| Slot | EN | 464 / 476 | 0 / 2 | 456 / 452 | 1 / 0 |
| Slot | ID | 510 / 510 | 0 / 1 | 505 / 499 | 0 / 0 |

At 40 → 80 → 160 updates on reversed recombinations (EN + ID /1024):

| Arm | Draw 0 | Draw 1 |
|---|---|---|
| Natural | 667 → 572 → 572 | 621 → 627 → 606 |
| Role | 901 → 926 → 975 | 900 → 928 → 975 |
| Slot | 67 → 19 → 0 | 118 → 1 → 3 |

Role already separates the familiar fields by step 40, while slot
increasingly obeys the opposite instruction. On canonical held-out
words at step 160, role ranks the target above the same field of the
other actor 940 and 956 times /1024. It ranks the target above the
**other field of the queried actor** only 403 and 403 times. The
field decision is weak even when the actor contrast is strong.

An important alternative explanation is a short vocabulary list. L3:
each draw contained all 56 allowed noun–descriptor edges per language.
Every training word occurred in 61–100 clauses per draw in its language.
A rule that finds the named clause, then checks which of its two words
is in a list of eight known foods, could solve every recombination in
either order. No word ever switches category. On the other hand, simply
taking the English second word or Indonesian first word for the food
would solve every canonical case, including all held-out words, and fail
every reversed case. Neither upper bound requires general syntax.

### Untagged retention is a separate problem

The original single-word frame remained strong: EN 220–239/256 versus
237 before, ID 256/256 throughout. But on the separate repeated-verb
adjective test, all six adaptations lost EN noun top-1 accuracy (52–154
vs 181/256). In ID, role recovered just 2 and 21 noun wins /256;
`segar` still won 254 and 235 times. A new tag-based skill did not
reliably repair the original untagged failure. These prompts also use
the same modifier twice, unlike the lessons.

Retention is **not** a clean position test: `segar` was an answer in
the lessons, while `tepung` and `madu` were not. In EN, `butter` was
an answer, but `flour` and `fresh` were not. Keep the original probes
for comparability, not as a controlled comparison across languages.

## Post-hoc: does one familiar word help?

Accuracy was higher with a familiar descriptor. All 41
original JSON records matched exactly on rerun. For each language, cross
four foods with four descriptors, cycling all 16 combinations in each
condition. Only the first four familiar words of each class are used;
12/16 both-familiar combinations appeared in lessons. Each cell below
is **correct /1024 · complete sets /64**, pooled EN + ID. `C` denotes
canonical, `R` reversed. This is a sensitivity check, not a fresh test
of the primary hypothesis.

| Arm, draw | Familiar fields | C | R |
|---|---|---:|---:|
| Role 0 | Both | 978 · 49 | 980 · 48 |
| Role 1 | Both | 978 · 50 | 979 · 49 |
| Role 0 | Food only | 668 · 0 | 672 · 0 |
| Role 1 | Food only | 657 · 0 | 670 · 0 |
| Role 0 | Descriptor only | 857 · 19 | 841 · 17 |
| Role 1 | Descriptor only | 827 · 10 | 839 · 11 |
| Role 0 | Neither | 341 · 0 | 382 · 0 |
| Role 1 | Neither | 306 · 0 | 369 · 0 |

The comparison that matters is answering **about the held-out word**,
not just retrieving the familiar one. Pooling orders and draws, a
familiar descriptor raised held-out food wins from 809 to 1,543 /2,048
(EN 506 → 780; ID 303 → 763, each /1,024). A familiar food raised
held-out descriptor wins from 589 to 831 /2,048 (EN 265 → 425; ID
324 → 406). In contrast, on reversed phrases with neither word familiar,
the natural arm scored 41 and 71 /1,024 and slot scored 1 and 0;
on canonical phrases they scored 800 and 755, and 960 and 951.

**Review follow-up, frozen parent.** On the same 8,192 prompts
(`0bcb962f59bbefd7…`), before lessons, pooling both orders and languages
once, each field /1,024:

| Words later used in lessons | Food correct | Descriptor correct |
|---|---:|---:|
| Both | 5 | 313 |
| Food only | 3 | 24 |
| Descriptor only | 1 | 300 |
| Neither | 0 | 21 |

The parent already favored the selected descriptors. In ID, all 208
correct answers in the descriptor-only cell were descriptors. The
parent did **not** already retrieve the corresponding held-out foods
well. The post-lesson food contrast is substantial, but the fixed
word lists confound lesson exposure with pre-existing preferences.
To isolate familiarity, counterbalance which words enter lessons and
compare exactly the same prompts across adaptations.

Both clauses change familiarity together. A model could exclude known
descriptors from the possible answers without learning that the other
word is a food. The inventories also differ in pretraining exposure.
These counts reuse actors and vocabulary across draws; they are not
independent trials. Next, hold the queried phrase fixed while changing
only the other actor's descriptor, then do the converse. That separates
a local cue from a prompt-wide effect.

## Reproduce with locked local artifacts

```sh
.venv/bin/python scripts/word_roles.py
.venv/bin/python -m pytest -q tests/spec_word_roles.py tests/spec_word_role_probes.py
```

Run from the repository root. The script prints aggregate JSONL, never
saves adapted weights and uses the same two CPU threads throughout. Seed
in the output denotes the data draw. Each clone starts with fresh AdamW
and 160 steps, 16 answers per step (2,560 total), 8 warmup steps then
cosine decay from 1e-4 to 1e-5. See the spec for the fixed word lists.

L3: hash-checked CURRIC parent `ba1a3b3b5f7f39e7…`, same 4,096 primary
evaluation rows `5485760dd0cea90e…` in both draws. Training digests
(natural, role, slot) `47ed1f8426f59065`, `86629b7a4fb9850a`,
`7773d0183e38b95c` for draw 0; `9f35b8e577e9db80`, `b4e18fb0e96f7ec9`,
`eb60f958979e1802` for draw 1. Each arm used 320 distinct scenes per
language, 4 prompts each. The exact role and slot inputs match in order,
and 4 of 8 labels per language change at every step. Repeated measurement
of the same small vocabulary is not evidence of broad bilingual grammar.
