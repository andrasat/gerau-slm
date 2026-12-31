# SPEC-IMM-CONTROL — repetition, diversity and implementation

Exploratory dev experiments, separate from the completed SPEC-IMM-1A.
Never overwrite that run or change the canonical comparison. No held-out
recipe data. All outcomes L0, no checkpoint selection or tuning.

## Code controls

Audit target shifts, padding, EOS, causal attention, optimizer and summed
log probabilities. On the original 320 pairs rescore step 512 on CPU with
and without an initial BOS. Match the saved no-BOS scores first. Only the
context changes, not the continuation or labels. A difference is a scoring
effect, not a training effect.

Training ablation: one fresh seed-0 replay of the original corpus with
the same shuffled batches, supervised tokens, optimizer, MPS precision,
schedule and 512 updates. Instead of allowing cross-scene attention in a
packed row, unstack complete shifted segments into independently padded
examples within each batch. Same mean loss over all active tokens. Record
extra ignored compute slots separately. Check initial weights against the
original. Compare endpoint on the original primary, prefix and transfer
pairs, also with BOS. This changes tensor shapes and positions as well as
available context; one seed cannot establish stability.

## Curriculum intervention

Keep all 64 training families and reserve. Target physical properties and
needs (the two contrasting bilingual cases); hold the other six domains
fixed as background. In each target domain, language and outcome, assign
four cue variants across eight families. Repeat: one cue per family in all
four slots. Vary: rotate all four through each family. Each cue appears
equally often in both arms per round. Match opening and closing frames
slot by slot including balanced endings across outcomes. Require equal
encoded lengths per corresponding record, identical token histograms per
round, same IDs, batch order, exposure counts and supervised budget per
seed. Log any marginal token differences from the final partial round.
This isolates recombination of evidence and contexts, not arbitrary prose
diversity. Both arms use ordinary packed training; no pooling with ablation.

Train fresh paired seeds 0, 1, 2 with the same Dense-Small configuration
as the pilot. Freeze new independently written probe pairs and both input
arms before fitting. No assessment feedback. Primary: both-correct pairs
on new wording for all 16 target families × 2 languages, step 512, summed
log scores without BOS as before. Secondary: signed shifts, exact shared
training prefixes, eight reserved families × 2 languages, unseen forms
separately, and BOS sensitivity. Report per-seed paired differences and
language breakdowns; a consistent positive difference on all three seeds
would support a follow-up, not prove a universal effect.

L1: small CPU fixtures, compare scoring against saved results. L2: generated
batch isolation checks. L3: finite input inventories, order and target
accounting, prompt identities, token boundaries and frozen hashes.
Use local `artifacts/immersion_controls/` only. Source texts are project
authored synthetic experimental material, not for external distribution.

### Additional post-hoc tokenizer check

After the main runs, count unseen input token IDs separately from unseen
word forms. Inspect tied embedding norms and alignment, and rescore the
original endpoint without BOS, replacing only the input lookups of unseen
IDs with their step-0 values in memory. Keep the output head untouched.
Require unchanged scores for fully covered items. This is a sensitivity
check, not a proposed fix or a new primary metric.
