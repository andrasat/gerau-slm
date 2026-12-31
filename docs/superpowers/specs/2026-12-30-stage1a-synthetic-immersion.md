# SPEC-IMM-1A — Can Gerau learn associations from bilingual stories?

**Approved 2026-12-30 · [seed 0 completed](../../experiments/2026-12-31-immersion-seed-0.md).**
This is the immersion pilot, not the earlier `SPEC-CAP-1` load experiment.
It follows the [curriculum discussion](../../2026-12-30-language-first-curriculum.md)
and leaves the [approved comparison](2026-12-20-cooking-slm-design.md) intact.

**Question:** After reading short scenes in English and Indonesian, will
Gerau change its preferred word when the situation changes, even in unfamiliar
wording? Use ordinary next-token prediction only. No explicit definitions,
exercises, question-answer training, retrieval, natural text or architecture
changes. The human-written part of the hybrid corpus comes later.

## 1. What a passage looks like

Illustrations for review, not training records or scored prompts:

> Lina presses a spoon against a slice of fresh apple. It leaves only a small
> mark. After the slice cooks for a while, the spoon goes through easily.

> Bima merebus beberapa potong apel sampai lunak. Ia menekan satu potong
> dengan sendok. Apel itu langsung hancur. Potongan yang belum direbus
> masih keras.

Both scenes link cooking to texture. They differ in actor, wording and order.
Now imagine two new endings: “She picked up the slice **before cooking**.
It felt …” versus “She picked up the slice **after cooking it until tender**.
It felt …”. A preference for *firm* should give way to *soft*. Always picking
*soft* earns half the individual answers but **zero successful pairs**.
For scored items, remove giveaways such as “until tender” and check that
both versions still have a clear answer. Text describes touch; this test
does not establish sensory perception.

## 2. Concept inventory before vocabulary

One concrete contrast per domain keeps the first pilot interpretable.
The words below are anchors, not an exhaustive dictionary. Write fluent
passages first, then inventory actual forms, including Indonesian affixes.

| Domain | Everyday / kitchen scenes | EN anchors | ID anchors |
|---|---|---|---|
| Physical properties | Soft toy and wooden block / fresh and cooked fruit | firm, soft, press | keras, lunak, tekan |
| Sensory properties | Sweet and sour drinks / sugar and lime in a dressing | sweet, sour, taste | manis, asam, rasa |
| Space | Pencil and case / spoon and drawer | inside, outside, put | di dalam, di luar, menaruh |
| Quantity | Water in cups / flour in bowls | more, less, pour | lebih banyak, lebih sedikit, menuang |
| Time | Taking turns / preparing two ingredients | first, last, wait | pertama, terakhir, menunggu |
| Actions | Wrapping a gift / slicing bread | cut, fold, slice | memotong, melipat, mengiris |
| Transformations | Ice in a glass / water in a freezer | liquid, solid, melt | cair, padat, mencair |
| Needs and interaction | Returning from play / sharing a meal | hungry, thirsty, offer | lapar, haus, menawarkan |

Use 2–5 connected sentences per passage, one main relationship and an
observable consequence. Vary actors, objects, settings, clause order and
incidental details. Avoid universal claims about variable properties,
unsafe food advice, and implausible combinations. Use natural Indonesian,
not English word order with substituted words. No labels or metadata in text.

## 3. Build and freeze the small world

1. **Define families before rendering.** A family is one concrete application
   of a relation (e.g. cooking apple slices changes their firmness). Group both
   outcomes, paraphrases, EN/ID counterparts and near-duplicates together.
   For each domain propose 8 training families (5 food, 3 everyday) and
   4 transfer-only families (2 each). Reserve transfer families before writing
   training prose. This separate dev namespace never uses Phase 1 recipe
   families, manifests or sealed questions.
2. **Produce 1,024 distinct training passages:** 8 domains × 8 families ×
   2 contrasting outcomes × 4 realizations × 2 languages. Each realization
   must differ by more than a name or number. Include multiple sentence
   patterns per outcome; cross the same patterns with both outcomes. Use
   human-authored scene rules and deterministic rendering, not downloaded
   text. Freeze one corpus seed (0) separately from model seeds.
3. **Audit before training.** Store family, domain, setting, outcome, language,
   realization, actor and wording IDs, text, token count and hash. Record
   generator revision, provenance, rights and permitted use. Reject normalized
   duplicates and cross-split family overlap; flag near-duplicates for review.
   Check actor, color, position and sentence opening against outcome within
   each language. Remove systematic shortcuts. Review at least one contrast
   per domain, setting and language (32 pairs), including native Indonesian
   review, plus all flagged records. Stop for corrections before scaling.
4. **Count actual exposure.** Use the locked 12k synthetic tokenizer, not a
   refitted one. Report unique word forms, token lengths, most frequent
   passages and counts per concept, outcome and language. Require both
   evaluation alternatives in at least four distinct training passages per
   language, outside any withheld application. Check content words as well:
   unfamiliar scenes should combine familiar words, not introduce unknown
   nouns. Report exceptions separately, never silently drop them.

## 4. What counts as learning?

Freeze paired continuations before fitting. No training feedback from these
items. Use a separate wording bank and independent review for naturalness
and ambiguity. Both versions must have the same alternatives, reversed
correct choice and no direct answer echo. Balance target position.

| Dev measure | Pairs per language | Purpose |
|---|---:|---|
| Familiar application, new wording **(primary)** | 64, one per training family | Does the association survive a paraphrase? |
| New application, familiar vocabulary | 32, one per reserved family | Does it transfer beyond the original setting? |
| Familiar passage prefix | 64, one per training family | Did the model learn the training continuations at all? |

The last row deliberately reuses training prefixes; never report it as
generalization. Use [SPEC-LANG-1 scoring](../../../src/slm/language_probe.py):
sum conditional log probabilities, no EOS, ties fail. Check boundaries with
the real tokenizer. Report both-correct pairs, single-prompt accuracy,
unchanged choices, signed preference shifts and equal-token-length slices
by language, domain and seed. Inspect individual reversals. Keep the original
[v2 baseline](../../experiments/2026-12-30-language-and-cue-baselines.md)
as a separate descriptive reference, not a matched control.

### Assessment construction contract (SPEC-IMM-1A-EVAL)

Author separate JSON files `configs/immersion_1a/probes/<domain>.json`.
Each maps the domain's 12 family IDs to `{"en": [prompt_a, prompt_b],
"id": [prompt_a, prompt_b]}`. A prompt is the unfinished sentence, without
a blank marker or trailing space. Both alternatives must fit grammatically.
Keep cues different and the focal item and closing frame fixed within a pair.
An example format (not a scored item): “A thumb leaves a deep dent in the
cushion. The cushion feels” → `soft`. No questions, direct answer echoes,
or embedded instructions. Use natural, simple wording in each language.
Use the assigned alternatives above in A/B order; the renderer counterbalances
option slots and prompt order within each domain, language and measure.

Derive the **prefix** control from complete training records only. Require
the literal continuation, distinct nonempty prefixes, no prior answer echo,
and matching token boundaries. Keep source IDs and inspect the clues; a
different string is not necessarily informative. Never substitute a different
measure when no candidate qualifies.

L3 on the finite bank: check 320 unique pairs (640 prompts), partition
membership, outcome reversals, balance, distinct prompts, exact target
exposure and lossless tokenizer boundaries. Reject normalized prompt reuse
or training-text matches outside the intentional prefix control. Flag close
wording and all unmatched word forms for review by language/measure; mark
items with unseen words separately rather than dropping them or treating
them as evidence of familiar-vocabulary transfer. Check content nouns by
hand, including morphology. L1/L2: test errors and invariants on fixtures.
Only the local immersion draft is an input, never recipe tests.
Keep versioned source and corpus hashes in the local manifest. Review changes
invalidate a prior draft. Freeze only after independent review and resolution
of open issues; no training or prompt tuning on assessment scores here.
For reproducibility `pilot_lock.json` binds the exact corpus and assessment
record hashes, source inventory and tokenizer to a single seed-0 screening
run. A draft rendering alone is never a release. Use separate CPU scoring
of saved checkpoints after fitting, without feeding results back into training.

## 5. Training budget and decision rules

- Fresh Dense-Small, CPU or optional dev-only Apple GPU (PyTorch MPS),
  context 256, batch 8, existing AdamW schedule,
  peak learning rate `1e-3`, 50 warmup steps. Seed 0 first. Evaluate at
  initialization and steps 128, 256 and 512. Hard cap: **1,048,576 input
  positions** (512 × 8 × 256); no tuning sweep. Report padding and actual
  supervised tokens separately. Dev-machine timings are dev-only.
- Prefer MPS for local training on the M4 Pro. Keep CPU support mandatory
  and use CPU for checkpoint evaluation. Initialize on CPU before moving to
  the selected device. Record device, precision and library versions; keep
  the backend fixed across matched runs. Do not assume bitwise parity.
  Require a CPU checkpoint reload smoke test before the pilot. The Ryzen
  target remains authoritative for inference.
- Shuffle complete passages in rounds so each is seen once before repeating.
  Mark document boundaries, never split a scene, mask padding and report
  realized repetitions. Target 45–55% of non-padding text tokens per language.
  If missed, adjust prose before freezing, not by duplicating one outcome.
- Use the fixed endpoint, not the best checkpoint. As a **screening rule**,
  if each language gains at least 8 net successful primary pairs out of 64
  over initialization, propose repeating seeds 1 and 2. Otherwise inspect
  errors before extending the run. The cutoff is a practical trigger, not a
  statistical test or a mastery standard. Report transfer separately even
  if the primary improves.
- Strong familiar-prefix scores alone suggest memorization. If paraphrases
  improve but new applications do not, diversify settings before increasing
  repetitions. If even familiar prefixes fail, inspect vocabulary, packing
  and exposure first. Do not infer that teaching order helped without a
  later equal-budget comparison using identical material in a different order.

## 6. Acceptance checks for the implementation after approval

- **L1:** reviewed bilingual examples, known correct and constant-choice
  scoring cases, tokenizer boundary checks and a CPU smoke run.
- **L2:** generated cases for intended outcome reversals, option-order
  invariance, deterministic regeneration and intact passage packing.
- **L3, finite manifest only:** enumerate all IDs, required counts, membership,
  exact duplicate hashes, outcome balance, vocabulary coverage and budget.
  Semantic equivalence and translation quality still require human review.
- **L0:** all model results. Write isolated artifacts under
  `artifacts/immersion_1a/`; record hashes, seeds, settings and failures.
  No changes to existing checkpoints, recipe splits or the tokenizer.

### Sample decision and expansion contract

The user reviewed the 32 contrast pairs and accepted the simple, fairly
textbook-like Indonesian for controlled immersion. Preserve the original
sample as the first realization. Match the underlying experience, not each
sentence: a hungry child can ask for food or eat a meal. Across realizations
cover both seeking and consuming in **both** languages. Natural human-written
language remains a later phase. Review flagged passages before training.

For each domain, `configs/immersion_1a/scenes/<domain>.json` maps each of
the eight training family IDs to `{"en": [...], "id": [...]}`. Each list
contains four ordered `[a, b]` pairs of complete 2–5 sentence passages.
For the two sampled families **only**, put JSON `null` instead of the first
pair: the renderer must insert the reviewed pair from `en.json` or `id.json`.
No transfer entries. Use the same named actor in both sides, starting both
with that name. Vary the actor across realizations. Keep everyday standard
Indonesian, not literal translations. Use original, AI-assisted scene drafts
under editorial review, no external material. This is a review corpus only.

| Index | Focus in both languages | Direction |
|---|---|---|
| 0 | Explicit association | Name the property or action in a concrete scene. |
| 1 | Observation | Show a sensory or situational clue before describing the outcome. |
| 2 | Behavior | Show a choice, interaction or response to the situation. |
| 3 | Context | Imply the contrast through consequences without naming either target. |

The four matched perspectives are editorial categories, not model inputs
or a training sequence. For each new family include a literal target per
side in index 0 after a meaningful clue where possible, to support prefix
controls. Use domain alternatives EN as in `families.json`, ID in order:
`keras/lunak`, `manis/asam`, `di dalam/di luar`, `lebih banyak/lebih sedikit`,
`pertama/terakhir`, `memotong/melipat`, `cair/padat`, `lapar/haus`.
Audit missing anchors and implicit echoes, not just passage hashes. Full
assessment and training require a separate frozen probe bank and review.

### Device selection evidence (L0, dev-only)

M4 Pro, PyTorch 2.16.0, FP32, `slm.train.train_steps` with Dense-Small,
batch 8 × 256, 64 disposable random sequences, no file logging. After a
three-step warm-up, median wall time across three fresh ten-step runs was
1.206 s on eight CPU threads vs 0.452 s on MPS (synchronized, unsupported-op
CPU fallback disabled). Losses were finite. This checks the training path,
not real-corpus throughput, end-to-end speed or model quality.
