# Gerau research assessment — 2026-12-30

**Advisory opinion for agents planning the next experiments.** This is not an
approved change to the [design](../superpowers/specs/2026-12-20-cooking-slm-design.md)
or a new run authorization. All results below are **L0 empirical, synthetic
dev-only**. The three saved reports record `test_splits_evaluated=False`.

**My recommendation: investigate why familiar recipe completions succeed while
questions about the same facts fail, before expanding the architecture grid.**
The project has made strong progress as an experimental platform. It has not
yet demonstrated reliable cooking QA or a recall advantage for learned routing.

## What the evidence changes

### 1. Separate learning an association from answering a question

In the [capacity pilot](../experiments/2026-12-30-spec-cap-1-stage1ab.md),
the same post-SFT Dense-Small checkpoint at 150 dishes × 128 occurrences scored
**91.15% direct completion, 14.58% held-out cloze, and 8.85% free-form QA**
on 192 probes from just 24 seen dishes (seed 0). These are not interchangeable
measures of memory. [Direct completion](../../src/slm/capacity_pilot.py) ranks
candidates after a familiar recipe prefix that can include earlier facts.
It does not establish that 91% of facts can be recalled independently.

- **Exposure matters.** At 75 dishes, increasing repetitions from 16 to 256
  raised pre-SFT direct completion from 28.65% to 88.02%. At 16 repetitions,
  cutting load from 1,200 to 75 dishes raised it from 17.71% to 28.65%.
  Exposure is the stronger lead here, but the recipe-token share also changes
  (1.4% vs roughly 23%). This does not rule out capacity limits.
- **Retention needs a control.** At 600 dishes × 32, direct completion fell
  from 72.92% to 29.17% after SFT. Compare learning rates starting from the
  same pretrained checkpoint before attributing the drop to learning rate.
- **Bilingual transfer is promising but narrow.** At 300 dishes × 64, pre-SFT
  direct completion was 100% for matched-language and bilingual cases versus
  71.9% cross-language. Shared names, numbers and templates remain possible
  cues. Inspect first-ingredient probes separately to reduce earlier-fact cues.

### 2. Learned routing has not earned a preference

In the [post-fix Step 7 grid](../experiments/2026-12-30-step7-synthetic-dev-results.md)
(4M tokens, three seeds), seen generative QA averaged **3.48% learned**,
4.19% Dense-Small, 3.27% Dense-Large, 4.17% random, 2.96% hash and 7.23% BM25
RAG. Learned routing trailed the equal-active dense baseline and barely led
the equal-storage one. The positive expert-removal loss changes for learned
and hash routing show sensitivity to ablation, not useful factual specialization.

Many facts received few exposures. The capacity pilot makes a better-exposed
comparison worth trying, not a future routing win likely by default. Keep both
dense comparisons and both routing controls. The pilot uses a separate dataset;
do not compare its percentages directly against Step 7 as an architecture effect.

### 3. Test the generator before improving retrieval

BM25 found the correct document at rank one on 100% of synthetic seen queries.
The [RAG diagnostic](../experiments/2026-12-30-rag-ladder-diagnostic.md)
found **7.23%** accuracy with BM25 top three versus **8.83%** with only the
correct answer in context (three seeds). English cook-time scored **0/200**
in every condition on every seed. Inspect raw predictions, token boundaries,
units, stopping and grading for that slice first. Supplying the answer is a
diagnostic prompt, not a mathematical upper bound on retrieval improvements.
The RAG and closed-book failures may have different causes.

## Suggested order of work, not a change to the plan

1. **Localize the gap without retraining.** On a high-completion checkpoint,
   hold dishes, facts and candidate scoring fixed while changing only the
   prompt: original prefix → paraphrase → declarative blank → question.
   Then hold the question fixed and compare candidate ranking with generation.
   Track which individual answers flip, by language and fact type. A drop
   before generation points toward prompt sensitivity; a drop only at
   generation points toward decoding or answer formatting.
2. **Repeat the informative capacity contrasts on seeds 1 and 2.** Report
   seed variation separately from dish-clustered uncertainty. A bootstrap
   over 24 dishes cannot establish stability across training runs.
3. **Use Stage 1C to test routing at 300 × 64 and 600 × 32.** Compare
   pre-SFT acquisition, post-SFT retention and QA separately under matched
   budgets. Keep seen-fact QA primary even if a diagnostic favors routing.
4. **Preserve the remaining gates.** The reviews caught issues including
   tokenizer leakage and test-derived priors. Consult the [T4/T4b audit](../experiments/2026-12-30-t4-natural-pipeline-audit.md)
   rather than assuming the [earlier review](2026-12-30-t4-review.md) describes
   the current tree. A smoke run does not replace the 200-item human audit
   or clean natural rerun. Keep sealed tests closed until dev decisions are
   final. Only the Ryzen target protocol can support authoritative speed claims.

Prefer small diagnostics using existing checkpoints over new infrastructure.
Revisit this recommendation if multi-seed evidence contradicts the pilot.

**Evidence trail:** spot-checked saved reports, not fresh training runs:
`artifacts/step7/synthetic_dev_report.json`,
`artifacts/rag_ladder/synthetic_dev_ladder.json`, and
`artifacts/capacity_pilot/capacity_pilot_1ab_report.json` (local, git-ignored).
The capacity report's `runs[].params` records **4,721,920 non-embedding**
and **7,793,920 total** parameters for Dense-Small.
