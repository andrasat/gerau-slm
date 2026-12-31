# Teaching Gerau to use language before adding more facts

**30 December 2026 · Research direction and first experiment brief**

**Update:** Both baseline screens have run. See the [v2 results and review
notes](experiments/2026-12-30-language-and-cue-baselines.md) before planning
training. V1 counts are retained separately.

We want a small model that can understand ordinary English and Indonesian
cooking questions and give short, useful answers. Start by testing whether
Gerau responds to **what the person asks and what the passage says**, even
when familiar wording points to the wrong answer.

The user endorsed exploring a language-first curriculum. The two baseline
diagnostics below supplement the [approved design](superpowers/specs/2026-12-20-cooking-slm-design.md);
they do not replace the routing comparison, authorize new data, or change the
sealed evaluation. Neither baseline requires new training.

## Agreed direction for the next pilot: immersion first, bilingual from day one

Start English and Indonesian together, but delay explicit concept exercises
and supervised QA. Use ordinary next-token learning on separate, natural
passages covering overlapping objects, actions and experiences (A + C).
Balance exposure by measured tokens and concept coverage, not sentence count.
Alignment means shared subject matter, not mandatory sentence translations.

**Agreed scope:** Give Gerau a small, coherent everyday world with an emphasis
on food and cooking. Include non-kitchen scenes when they provide another
way to encounter a useful relationship. For example, a towel drying in the
sun and washed lettuce drying on a rack both illustrate moisture loss.
Reserve some new applications of familiar relationships for transfer checks.

**Agreed corpus choice: hybrid.** The proposed order is synthetic first,
then human-written text. Start with varied original EN/ID scenes, not one
template per concept. Introduce short, source-checked human passages about
the same experiences, increasing their share while retaining some earlier
scenes for review. Both stages are immersion, not supervised QA.

Measure association on fresh wording before and after the transition.
Keep assessment passages, translations and close variants out of training.
To isolate the effect of order, compare against the same passages mixed from
the beginning at equal token and exposure budgets. The mix, transition
point and budget remain open. Check provenance, permitted uses and human
authorship before including any natural source.

See the [Stage 1A synthetic immersion specification](superpowers/specs/2026-12-30-stage1a-synthetic-immersion.md)
for the approved corpus, assessment and training budget.

**Review decision:** The [initial 32 pairs](reviews/2026-12-30-immersion-expansion.md)
were accepted as simple, realistic material for the controlled phase.
Indonesian can sound like schoolbook prose here; do not take this as a
target for conversational usage. Preserve four perspectives across languages:
explicit association, observation, behavior and implied consequences. A
hungry child may request a snack in one passage and eat rice in another.
Both languages should cover both responses, not assign one to each language.

### Starter concept inventory (draft)

Design the experiences first, then derive English and Indonesian vocabulary
from natural passages. These rows are for corpus authors, not lessons or QA
examples to show the model. They do not prescribe a teaching order.

| Relationship | Everyday scene | Kitchen scene | What to vary |
|---|---|---|---|
| Temperature and change | A warm bath cools over time | Soup cools in a bowl | Same object, different starting temperatures |
| Texture and pressure | A cushion yields under a hand | Cooked apple yields under a spoon | Same fruit, fresh or cooked |
| Moisture and drying | A wet towel dries in the breeze | Washed lettuce dries on a rack | Same material, wet or dry |
| Location and containment | A pencil moves from a bag to a desk | A spoon moves from a bowl to a drawer | Reverse the direction of movement |
| Quantity and transfer | A child pours water between cups | A cook pours milk from a jug into a pan | Swap the source and receiving containers |
| Sequence and duration | Two children take turns on a swing | Garlic and rice cook for different lengths of time | Vary which action starts first and which lasts longer |

For each relationship reserve a separate application for assessment before
writing training passages. Track which entity has which property, what changed
and what stayed fixed. Vary names, surface wording and incidental properties
independently of the outcome where plausible. Review coverage in both languages.

**Proposed sensory-description contrast:** describe a fresh apple resisting
pressure, then softened apple yielding under a spoon. Vary color and taste
independently so color alone is not a reliable shortcut. Compare lists of
properties with short scenes containing the same facts at matched exposure.
Use unseen wording to test whether changing the object's state reverses
the preferred continuation. Test each language separately; withhold selected
associations in one language to distinguish transfer from repeated exposure.
These are text associations, not evidence of perception or infant-like learning.
This records a preference and test idea, not a training run or design change.

## The behavioral question

Suppose a learner reads: “Fry the garlic for 2 minutes, then cook the rice
for 5 minutes.” Getting “2 minutes” right once tells us little. The learner
could just be repeating the first number. Change one thing at a time:

| Change | Expected behavior | Skill being tested |
|---|---|---|
| Replace 2 with 7 | The garlic answer changes to 7 minutes | Following the evidence |
| Ask about rice instead | The answer changes to 5 minutes | Discriminating between two actions |
| Ask “How long does the garlic need?” | The garlic answer stays the same | Generalizing across wording |
| Ask “Berapa lama bawang putih ditumis?” | The same duration, expressed in Indonesian | Transfer across languages |
| Remove the garlic duration | Say it isn't given, if instructed to use only the passage | Recognizing missing information |

This borrows the experimental method of behavioral science, not an assumption
that neural networks develop like children. Rewarding a familiar response can
produce excellent performance on one exercise and poor transfer to a new one.
**Transfer is the test.**

How much reasoning do we need? Repeating a bare answer requires no inference.
Picking the right duration requires connecting an action to its duration and
ignoring competing values. Adding both durations is a different skill. Teach
and test the first two before introducing arithmetic or multi-step planning.
Fluent sentences alone are not evidence of grounded answers.

## Why investigate language now? (L0, synthetic dev only)

- **Language exposure is narrow.** In the [documented Step 5 run](experiments/2026-12-29-step5-dense-baseline.md),
  80.6% of the 4M training tokens were filler. The [synthetic generator](../src/slm/data.py)
  pairs clauses from fixed lists. That is useful for controlling a memory
  experiment, but it is not broad experience with everyday bilingual language.
  This motivates a comparison; it does not establish that filler caused the failures.
- **The gap persists across seeds.** At 300 dishes × 64 exposures the
  [three-seed pilot](experiments/2026-12-30-spec-cap-1-stage1ab.md) averaged
  92.88% familiar completion after SFT, 13.54% held-out candidate accuracy
  and 4.86% generated QA. Changing exposure also changed load; these numbers
  do not establish that a language curriculum will help.
- **The biggest loss came before asking a question.** In the [prompt diagnostic](experiments/2026-12-30-extraction-gap-localization.md)
  (Dense-Small, 150 dishes × 128 exposures, seed 0, after QA fine-tuning),
  candidate accuracy fell from **91.15% to 29.17%** when the familiar recipe
  prefix was shortened and reworded. A new declarative statement scored
  11.46%; a held-out question scored 14.58%. Earlier clues and wording changed
  together. We cannot assign the whole drop to either, or interpret 91% as
  independent factual recall.
- **The opening words may predict the answer type.** In the same diagnostic,
  with the answer supplied, 28 of 50 English cooking-time responses were
  ingredient words and 22 used Indonesian `menit`. In training, “What is …”
  introduced only ingredient questions. Familiar wording restored English
  units but only 3/50 exact answers. Choosing the right kind of answer and
  using the supplied value appear to be separate problems.
- **Better search alone is unlikely to suffice.** The [RAG ladder](experiments/2026-12-30-rag-ladder-diagnostic.md)
  averaged 7.23% with retrieved passages and 8.83% with the bare answer across
  three seeds. RAG means giving the model reference text at answer time.
  Following a passage and recalling a fact without one need separate tests.

## First experiment: does the answer follow the cue? (`SPEC-CUE-1`)

**Start here.** Use the existing Step 6 Dense-Small RAG checkpoints, seeds
0–2, in evaluation mode. Reuse the [RAG ladder](../src/slm/rag_ladder.py)
prompt format, tokenizer, checkpoint checks, generation settings and grading.
Use only synthetic `dev_seen` dish names and a separate diagnostic namespace.
Keep the original manifests, gold answers and reports unchanged.

For each dish, build a short passage in each language with an ingredient,
a cooking time and a temperature. Use distinct values and balance field order.
For example: “Gorava uses rice. Cook it for 15 minutes at 180°C.”

| Paired probe | Hold fixed | Change | Expected result |
|---|---|---|---|
| Evidence | Dish, wording, question | 15 → 37 minutes | Both answers follow the stated duration |
| Question | Entire passage and opening “What is …” | “… the cooking time?” → “… the temperature?” | Correct value and unit for each field |
| Wording | Passage and requested field | “How long …?” → “What is the cooking time …?” | Both answers give the same correct duration |
| Irrelevant detail | Cooking-time question and duration | Temperature only | Correct duration stays unchanged |

Use natural Indonesian equivalents, not literal translations. Cross question
openings with multiple fields where grammatical. Include a bare-answer copying
control and a no-context control. For the latter, record default guesses rather
than expecting the model to know an invented value. Vary values across dishes;
do not let one position, number or unit predict the target. Check rendered
prompts for truncation. These substitutions are diagnostic, not corrections
to the original recipes.

**Primary measure:** fraction of evidence pairs with **both** answers correct.
Changing from one wrong number to another is not success. Report the other
pair types separately, plus strict accuracy, correct number, correct unit and
answer type. Keep raw output examples. Break down by language, opening, field
and seed; cluster uncertainty by dish, not by repeated phrasings. Reproduce
the original answer-only counts before interpreting new contrasts.

**Reference counts (L0, not new probe results).** From the saved [RAG
ladder](experiments/2026-12-30-rag-ladder-diagnostic.md) `answer_only`
condition, not BM25 top three. Use these as the replay check:

| Model seed | English / 800 | Indonesian / 800 | Total / 1,600 |
|---|---:|---:|---:|
| 0 | 77 | 82 | 159 |
| 1 | 63 | 72 | 135 |
| 2 | 63 | 67 | 130 |

Step 6 varies the pretrained model seed but holds the recorded fine-tuning
seed at 0. Seed spread therefore does not measure independent variation in
every part of training.

**Checks before running:** L1 examples for bilingual prompts, expected values
and unit grading; L2 generated pairs checking only the intended field changes,
the gold follows it, and no sealed split enters the diagnostic. Record model
behavior as L0. A successful pair demonstrates behavior on that pair, not a
particular internal reasoning process.

**How the result changes our next move:**

- If bare copying fails, inspect token boundaries, raw decoding and grading;
  then teach copying with changing values before adding longer passages.
- If copying works but the opening controls the answer type, practice multiple
  properties under the same opening and multiple openings for the same property.
- If answers follow the right property but not changed values, practice pairs
  where only the evidence changes. If distractors alone break performance,
  introduce competing fields gradually.
- If these probes work but closed-book recall stays poor, return to recipe
  phrasing and retention. Do not assume more reading practice fixes memory.

## Second experiment: basic bilingual language (`SPEC-LANG-1`)

Before adding prose, measure whether **changing a sentence changes which
continuation the model prefers**. Use the Step 5 synthetic Dense-Small
pretraining and post-SFT checkpoints for seeds 0–2. No retrieval or question
format. Use a small original, fixed, parallel EN/ID diagnostic set outside
all recipe splits, including everyday non-cooking examples. Use constructions
natural to each language rather than imposing English grammar on Indonesian.

Test three skills separately: choosing a word class that fits a sentence
frame (noun vs action), matching a familiar object to a plausible action,
and tracking a stated property across two entities. For example, after
“Rina has the red cup. Budi has the blue cup. Rina's cup is …” compare
`red` with `blue`; swap the colors and expect the preference to reverse.
Use several distinct items per skill and language. For each pair keep two
identical alternatives across both prompts, reverse the expected answer,
and avoid ambiguous readings. Inspect examples before interpreting scores.

Score complete alternative continuations by summed conditional token log
probability with the same boundary convention for both options (no EOS).
Report per-prompt accuracy, both-correct pairs (primary), ties as failures,
and signed preference shift toward the expected alternative. A constant word
preference gets half the prompts but **zero pairs**. Report counts by skill,
language, stage and seed, not pooled as independent replications. Keep item
scores and token lengths to inspect segmentation effects. This measures
specific contrasts, not conversation, a human language level or translation.

L1: hand-check examples, scoring against a direct model forward pass, ties
and constant preference. L2: property tests of pair alignment and scoring
invariance to reordering alternatives. L0: observed checkpoint behavior.
Both probes are CPU-only diagnostics; validate checkpoint/tokenizer identity,
write separate local reports, and never load sealed probes or update weights.

## Reading the two baselines together

These are small diagnostic screens, not pass/fail examinations. Use the
same items across seeds, inspect errors on individual pairs, and flag a
directional difference as tentative if it reverses between seeds. Report
both-correct counts alongside prompt accuracy even if the latter looks good.
Do not tune wording after seeing scores without versioning the changed set.

- If sentence-frame and action choices also fail **before** QA training,
  compare richer everyday prose against the synthetic filler baseline.
- If everyday choices work but stated properties and changed evidence fail,
  prioritize exercises that connect entities to changing values over simply
  adding prose. If only generation fails, test answer formatting separately.
- If earlier preferences deteriorate after QA training, include retention
  measures in any follow-up. A change in preference is not proof of erasure.

Step 5 and Step 6 differ in fine-tuning and response format. Never subtract
their scores to estimate a causal effect of retrieval or language teaching.
These baselines can prioritize the next comparison; only a matched training
experiment can establish whether the curriculum helps.

## Proposed education, not a fixed training recipe

1. **Functional language.** Short, varied everyday English and Indonesian:
   actions, objects, pronouns, negation, requests and conversational questions.
   Prefer clean, already permitted text after checking source, split and license.
2. **Properties and units.** Connect objects to attributes and actions to
   durations. Use unfamiliar names so prior associations cannot do all the work.
3. **Reading comprehension.** Progress from copying to one sentence, several
   fields, then irrelevant passages. Include missing-information examples
   explicitly limited to what the passage says.
4. **Elementary reasoning.** Try comparisons, sequence and negation separately.
   Keep these diagnostic; don't let an arithmetic score replace cooking QA.
5. **Cooking knowledge.** Present facts in varied declarative forms. Revisit
   earlier skills while learning recipes, and check recall before and after
   supervised question-answer training (SFT) to detect forgetting.
6. **Natural short answers.** Practice ordinary requests such as “Masaknya
   berapa lama?” and concise replies such as “Masak selama 15 menit.”
   Ask for clarification when the dish is missing. Open-ended chat is outside
   this pilot.

## How to tell whether teaching order helps

Start with Dense-Small. Keep the original benchmark intact and design a
separate dev pilot. Replace filler rather than silently giving an intervention
more training. Freeze tokenizer, total tokens, recipe exposures, optimizer
and tuning budgets, final cooking QA examples and evaluation across arms.
Keep any extra skill practice on disjoint training entities. Preserve
Train+SFT / Seen-only / Unseen; never teach QA for seen-only dishes.

| Arm | Training change | Question |
|---|---|---|
| A | Existing synthetic baseline | Where do we start? |
| B | Replace filler with varied bilingual prose | Does richer text help? |
| C | Replace some prose with comprehension exercises, mixed throughout | Does explicit practice help? |
| D | **Exactly the same examples and counts as C**, easier skills earlier, with review | Does order help beyond content? |
| E, optional | Replace matched practice with simple relational exercises | Does elementary reasoning transfer? |

**D versus C is the curriculum test.** If both improve equally over B, the
evidence favors practice, not a special teaching order. Track held-out wording,
paired context use and pre/post-SFT retention alongside primary seen-fact QA.
Confirm promising differences across seeds. Set the budget and decision
thresholds before training; don't change corpus, order and scale all at once.

Background ideas: [TinyStories](https://arxiv.org/abs/2305.07759) and
[BabyLM](https://babylm.github.io/) motivate studying simpler language and
limited-data learning. Neither establishes a sufficient token budget or a
guarantee of bilingual QA for Gerau.
