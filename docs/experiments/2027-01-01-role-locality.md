# Does a familiar word help in the right clause?

[Protocol](../superpowers/specs/2027-01-01-role-locality.md) ·
[Prior role lessons](2027-01-01-word-roles.md). L0, dev-only CPU.

The earlier experiment changed the vocabulary of **both** clauses at
once. It also used a fixed list of descriptors the parent already
favored. Here we vary which list is taught and which actor gets the
familiar word. The answer and competing answer are always held out of
these short lessons, not the original curriculum.

For example, ask for the first actor's food in `sweet flour ... chilled
lime`. One model practiced `sweet`, the other `chilled`. The prompt and
correct answer `flour` are identical across models. Then test the same
models on `crunchy flour ... warm lime`, where the second model has the
local advantage. This is the **matched** comparison. As a separate
check, swap `sweet` and `chilled` within a prompt and compare predictions
from the **same** model. Both clauses still contain the same two foods
and the prompt contains the same two descriptors. Run both directions
(ask for food or descriptor), both languages and both phrase orders.

The three adaptations per draw are A (original lessons), D (four
descriptors replaced per language), F (four foods replaced). A vs D
tests food retrieval; A vs F tests descriptor retrieval. A word counts
as local when it occurs in the queried actor's clause. The task uses
field tags, not natural questions; some combinations are deliberately
odd. Only a unique vocabulary-wide top prediction counts as correct.

## The familiar word helps more in the queried clause

L0. Pooled over draws and both directions of vocabulary replacement.
Each entry is correct /4,096. For food questions the cue is a descriptor;
for descriptor questions the cue is a food. Here familiar means practiced
in that model's lessons, not merely present in the parent corpus.

| Requested field | Neither cue familiar | Other actor only | Queried actor only | Both |
|---|---:|---:|---:|---:|
| Food | 1,967 | 2,012 | **2,697** | 2,699 |
| Descriptor | 1,105 | 1,091 | **1,588** | 1,722 |

Matched comparisons on identical inputs, **local vs remote** top-1:

| Field | Draw 0 /2,048 | Draw 1 /2,048 | Gains vs losses /4,096 | EN /2,048 | ID /2,048 |
|---|---:|---:|---:|---:|---:|
| Food | 1,405 vs 1,017 | 1,292 vs 995 | 835 vs 150 | 1,469 vs 1,030 | 1,228 vs 982 |
| Descriptor | 808 vs 605 | 780 vs 486 | 650 vs 153 | 794 vs 485 | 794 vs 606 |

The contrast was positive in canonical and reversed phrases (food
+350 and +335, descriptor +241 and +256, each /2,048), and for both
queried positions (food +328 and +357, descriptor +239 and +258).
Both directions of replacement gave positive pooled contrasts.
The frozen parent on the raw AB vs BA lists scored 1 vs 0 food and
25 vs 18 descriptor answers /1,024 each.

**Exact cue swaps**, same weights and same words: food 2,713 vs
1,984 (1,081 gains, 352 losses), descriptor 1,562 vs 1,076 (796 gains,
310 losses), each /4,096. This effect was not uniform. On Indonesian
food questions the original model A favored local 728 vs 321, but
the replacement model D favored remote 529 vs 644 (each /1,024).
The same-input comparison was positive in ID in both directions.
The particular words and pairings still matter.

## Post-hoc: does Gerau just follow the familiar word?

Keep both clauses identical and change only the name in the question.
Each mixed scene has one familiar cue. The two questions have different
correct answers. A strategy ignoring the query cannot get both right.
Direction asks whether the logit difference between the two potential
answers shifts toward the requested actor on switching names. It does
not require either answer to win.

| Requested field | Direction correct | Same unique top-1 | Both correct | Local only | Remote only | Neither |
|---|---:|---:|---:|---:|---:|---:|
| Food /4,096 | 4,029 | 431 | **1,274** | 1,423 | 738 | 661 |
| Descriptor /4,096 | 3,982 | 523 | **471** | 1,117 | 620 | 1,888 |

The frozen parent got both right on 0/1,024 and 3/1,024 respectively.
With both cues familiar the adapted models got 890 and 336 pairs right
/2,048; with neither familiar, 445 and 139. On mixed prompts, forcing
a choice between the two foods gives 3,861 vs 3,700 /4,096 local vs
remote; for descriptors, 3,709 vs 3,542. A frequent unrestricted error
is emitting the queried actor's **other field**: 239 vs 897 times on
food questions and 1,105 vs 1,824 on descriptor questions.

This rules out an exclusively query-blind shortcut, not a mixture of
shortcuts. A model could select the actor's two adjacent words and
avoid emitting a familiar wrong-field word. The task does not distinguish
that behavior from parsing a noun phrase. Test intervening words before
claiming a more general rule.

## Reproduction

```sh
.venv/bin/python scripts/role_locality.py
.venv/bin/python -m pytest -q tests/spec_role_local*.py tests/spec_word_role*.py
```

Requires the original locked local corpus, tokenizer and CURRIC checkpoint.
No model weights written. JSONL includes aggregate cell counts, training
and evaluation hashes, and paired changes. A gain means only the model
with the local cue familiar got the answer; a loss means the reverse.
The same prompts recur across draws; these are not independent trials.

L3: 40 cells × 256 rows, ordered prompts and targets `4976237a8771df8a…`
for both draws. Training hashes A/D/F: `86629b7a4fb9850a`,
`4146c26637851639`, `b40b96965645cda4` and `b4e18fb0e96f7ec9`,
`9f4a4035e562fa89`, `562166036c0c09fd`. All 15 original records matched
on adding the switch check and repeating the runs. All 32 overlapping
field counts for A on AA and BB matched the earlier WORD-ROLES run.
