# Behavioral and bilingual baselines — 30 December 2026

[Research question and specifications](../2026-12-30-language-first-curriculum.md).
L0 empirical, synthetic dev checkpoints only. No curriculum training.
The same prompts recur across seeds; these are not independent samples of new
language. No target-device performance claims.

## SPEC-CUE-1 v2: changing the evidence versus changing the question

**On all three Step 6 Dense-Small RAG checkpoints, zero of 96 changed-time
pairs had both answers correct.** Even ignoring units, none had both numbers
right. But changing the passage sometimes changed the prediction. The model
is not simply insensitive to the input; the changes did not reliably follow
the stated value.

| Paired test: both strictly correct | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Change the stated duration only | 0/96 | 0/96 | 0/96 |
| Ask for temperature instead of duration | 0/48 | 0/48 | 0/48 |
| Rephrase the duration question | 0/48 | 1/48 | 0/48 |
| Change only an irrelevant temperature | 4/96 | 4/96 | 1/96 |

After the duration changed, normalized answers stayed identical on 73, 62
and 61 of 96 pairs (68.1% mean). The 96 pairs come from **24 dishes**, two
languages and two question forms. Repeated zeros in a small fixed set are not
a population bound. The Step 6 fine-tuning seed is fixed across model seeds.

### Which part of the answer follows the question?

Original passage, 24 duration prompts per form. Counts in model seed order.

| Question form | Familiar from QA training? | Correct unit / 24 | Correct number / 24 |
|---|---|---:|---:|
| English `How long …` | Yes | 24 / 23 / 24 | 2 / 3 / 1 |
| English `What is …` (time) | No | 0 / 1 / 0 | 0 / 1 / 0 |
| Indonesian `Berapa …` | Yes | 24 / 24 / 24 | 2 / 1 / 0 |
| Indonesian `Sebutkan …` | No | 0 / 24 / 8 | 0 / 1 / 0 |

Familiar questions often elicit the correct unit but the wrong value.
The forms differ in more than their first word; Indonesian also changes
register and punctuation. Compare within each language, not a pooled opening
effect. On the **same** 144 dish/language/field/wording combinations per seed,
base passages yielded 8 / 13 / 4 correct and bare answers 9 / 13 / 4.
Removing the surrounding prose alone made little difference here.

**Review and replay.** V2 uses in-range times and temperatures distinct from
the original dish facts, `180 C` formatting, four field orders per exposure
bucket, and both time wordings in the bare and irrelevant controls. No prompt
was truncated. The original answer-only ladder replay matched the overall
and per-language [reference counts](../2026-12-30-language-first-curriculum.md).
These revised items are not an independent replication of v1.

Reproduce: `.venv/bin/python scripts/cue_eval.py` →
`artifacts/cue/synthetic_dev_cue_v2.json`. For both v2 screens and the reference
ladder, `.venv/bin/python -m pytest -q tests/spec_language_probe.py tests/spec_cue.py tests/spec_rag_ladder.py`
reported 64 passed. These implementation checks do not establish model ability.

## SPEC-LANG-1 v2: revised bilingual screen

**Changing the sentence rarely changed the preferred word.** Each seed saw
the same 48 pairs. Counts are both prompts correct, with the expected word
reversed. The v2 items address wording issues identified during review;
they are revisions after seeing v1 results, not a new independent sample.

| Both correct, seeds 0 / 1 / 2 | Before QA fine-tuning | After QA fine-tuning |
|---|---:|---:|
| English sentence frames (8) | 2 / 0 / 0 | 2 / 0 / 0 |
| Indonesian sentence frames (8) | 0 / 0 / 0 | 0 / 0 / 1 |
| Object and action (8 per language) | 0 in each | 0 in each |
| Stated property (8 per language) | 0 in each | 0 in each |

With no ties, one correct answer per pair means a constant choice. On the
27 pairs with alternatives of equal token length, constant choices occurred
24 / 24 / 22 times before fine-tuning and 21 / 26 / 25 after. On all 21
unequal-length pairs every checkpoint chose the same word twice. Summing log
probabilities can favor short alternatives; that alone cannot explain the
equal-length result. The color prompts are unchanged from v1 and their
vocabulary exposure limitation below still applies. Neither language shows
reliable transfer on this screen. Do not infer which language is stronger.

Reproduce: `.venv/bin/python scripts/language_eval.py` →
`artifacts/language_probe/language_probe_v2_report.json`. L1/L2 checks:
`.venv/bin/python -m pytest -q tests/spec_language_probe.py` (32 passed).

## Recommendation after both screens

Start with exercises where the same question has a different correct number
on every presentation, and where the same opening asks for different fields.
First test copying a single supplied value, then introduce a second competing
field. Check transfer with unseen wording and familiar vocabulary. Compare
against a matched prose-only arm before attributing improvement to explicit
practice. Neither screen tests the effect of training order.

## Appendix: SPEC-CUE-1 initial item set (v1, exploratory)

Review caught four overlaps with original facts, numbers outside training
ranges, a field order tied to exposure, and missing alternate wording in the
bare-answer control. These initial results are retained for transparency.
The familiar time question is `How long …` in English and `Berapa …` in
Indonesian; pooling opening contrasts across languages is misleading.

**The wording often elicited the right unit without the right number.**
On 24 synthetic `dev_seen` dishes we changed just the stated duration, once
per question form in each language. Each of the 96 pairs per seed required
two correct answers. The same dishes appear in several contrasts.

| Both answers strictly correct | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Change the stated time | 0/96 | 0/96 | 0/96 |
| Ask for temperature instead of time | 0/48 | 0/48 | 0/48 |
| Rephrase the same question | 0/48 | 0/48 | 1/48 |
| Change an irrelevant temperature | 0/48 | 0/48 | 1/48 |

The model gave the **same normalized response** after the duration changed
on 67, 68 and 63 of 96 pairs. Even ignoring units, no pair contained both
correct numbers. For example, when Kazor's stated time changed from 12 to
27 minutes, seed 0 answered `rusgrain` twice in English (`What is …`) and
`56 menit` twice in Indonesian (`Berapa …`). Some responses changed, so
zero correct pairs should not be read as zero sensitivity. A bootstrap of
all zeros cannot establish that future successes are impossible.

### Wording and value are different tests

Secondary check from the raw predictions: **original passage only**, 24
duration questions per form. Counts in seed order, not pooled.

| Question form | Correct unit / 24 | Correct number / 24 |
|---|---:|---:|
| English `What is …` | 0 / 1 / 0 | 0 / 1 / 0 |
| English `How long …` | 24 / 24 / 24 | 1 / 0 / 0 |
| Indonesian `Berapa …` | 24 / 24 / 24 | 1 / 0 / 1 |
| Indonesian `Sebutkan …` | 2 / 24 / 13 | 0 / 1 / 1 |

The whole question changes, not just its first word. This shows sensitivity
to phrasing, not which word caused it. In the new bare-answer control, strict
accuracy was 4/96, 3/96 and 4/96. Those items differ from the original
1,600-item ladder; they are not a before/after comparison. A fresh replay
of the original ladder's answer-only condition matched 159, 135 and 130
correct out of 1,600. No new prompt was truncated.

Original local output:
`artifacts/cue/synthetic_dev_cue.json` (`runs[seed].summary.raw_predictions`).
For the wording table filter `role=passage`, `passage_variant=base`,
`field=cook_time` and group by `opening`. For the changed-time check match
each row to `alt_time` on dish, language and opening.

## Appendix: SPEC-LANG-1 initial item set (v1, exploratory)

Review found ambiguous actions (a car can also carry things), unnatural
wording (“a soap”) and Indonesian word-root cues (`sapu` / `menyapu`).
The counts here preserve the first run, not a clean comparison between
languages. Revised items must be versioned separately.

**On most pairs Gerau picked the same word twice.** For example, the correct
completion of “Maya's cup is …” switches from red to blue when we swap the
colors in “Maya has the red cup. Tom has the blue cup.” Always choosing red
would score 50% on prompts but zero on pairs. This is why both-correct pairs,
not individual prompts, are the primary measure.

Step 5 synthetic Dense-Small, before and after supervised QA fine-tuning
(SFT). Each cell is the **count out of eight pairs** for seeds 0 / 1 / 2.

| Language | Contrast | Before SFT | After SFT |
|---|---|---:|---:|
| English | Sentence frame | 2 / 0 / 0 | 2 / 0 / 0 |
| Indonesian | Sentence frame | 1 / 0 / 1 | 1 / 0 / 1 |
| English | Object and action | 0 / 0 / 0 | 1 / 0 / 0 |
| Indonesian | Object and action | 0 / 0 / 0 | 0 / 0 / 0 |
| English | Stated property | 0 / 0 / 0 | 0 / 0 / 0 |
| Indonesian | Stated property | 0 / 0 / 0 | 0 / 0 / 0 |

### Could token length explain this?

Summing log probabilities can favor a shorter completion. As a secondary
check, split the 48 pairs by whether the two alternatives have equal token
counts. With no ties, exactly one correct response means the preferred word
did not change. Counts below are per checkpoint, again in seed order.

| Same word chosen twice | Before SFT | After SFT |
|---|---:|---:|
| Equal lengths (26 pairs) | 23 / 24 / 22 | 21 / 25 / 24 |
| Unequal lengths (22 pairs) | 22 / 22 / 21 | 22 / 22 / 22 |

Unequal lengths are a real limitation, but the pattern also occurs on most
equal-length pairs. A stable winner does not imply unchanged probabilities.
The items are few and some words have several grammatical uses. This is a
screen for sensitivity to these contrasts, not a general language score.

**Vocabulary exposure matters.** In a whole-word check of the [synthetic
training sources](../../src/slm/data.py), none of the 18 distinct EN/ID
color alternatives appeared in the pretraining templates, filler clauses,
ingredient pools, amounts or SFT question templates. The colors do appear in
the probe passages. This tests binding unfamiliar labels to entities, not
using familiar color vocabulary. The check does not cover subword exposure.
Before attributing failure to reasoning, compare with familiar labels.

Original local output:
`artifacts/language_probe/language_probe_report.json`. The [fixed items and
scoring](../../src/slm/language_probe.py) use summed conditional log probability
without an end token. [Tests](../../tests/spec_language_probe.py) include
direct forward-pass comparison (L1) and reordering invariance (L2).
