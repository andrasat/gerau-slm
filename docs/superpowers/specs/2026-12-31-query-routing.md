# SPEC-IMM-MECH — causal query routing on the saved IND checkpoints

Independent of OPEN. No training or model source edits. The published
IND endpoint and trajectories are known. Seed 0 CPU, BOS, no EOS. Check
Gemini's original unseen_2tok scores, then ask the other actor as well
for every identical two-sentence context. Include both mention orders,
both noun assignments. Each paired forward contains both queries. Only
the queried name changes; the final query verb is identical.

L3 inventory: audit locked bank and saved checkpoint hashes, original
and added queries, single-token values, both names two tokens at their
positions, matched length, answers and locations. Report forced choices
and unrestricted top-1 separately. L1 toy intervention and cleanup checks.

L0 dev-only:

1. Project the final-position residual through final norm and tied output
   weights after each block. These intermediate readouts (logit lens)
   do not test all information recoverable from a layer.
2. Discover on English only, at bind_2tok_open_4096 step 4096: for each
   attention head, exchange its **last-position output before wo** between
   paired queries, leaving every other head unchanged. Rank by mean drop
   in correct-minus-other logit margin. Use the top head unchanged on
   Indonesian, not a new search. Compare patching the last-position
   attention **weights** instead of head outputs, zeroing the head at that
   position and a no-op. Report attention to target vs distractor value.
   If a single head is insufficient, show cumulative top 2 and top 4
   output swaps in discovery order. For multiple layers, use clean donor
   outputs from the unmodified forward. No fitted probes or tuning.
3. Check the selected head at earlier available IND steps (1024, 2048),
   and on familiar-template held-out actor/object probes. Separately
   evaluate familiar actors with held-out nouns by swapping the noun
   pair per set, cycling through all four held-out pairs per language.
   This secondary bank is not the reported zero-shot test. Held-out is
   relative to stream targets, not to background stories. Contrast with
   STREAM and BIND2 endpoints on original and first-object-change prompts
   from IMM-FACTORS. Do not assume head indices align across models.

Counterfactual dependence is localized to this intervention and bank.
Neither attention weights nor a swap effect alone identifies an induction
circuit, its mathematical rank, or an abstract grammatical mechanism.

Post-hoc endpoint review (after seeing Gemini's OPEN and CURRIC reports):
L3 check all frozen synthetic bank hashes, endpoint digests, and sum the
two recorded Stage A denominators. L0 rescore all rows from each endpoint
on CPU with BOS, compare strict forced choices and complete fours against
the trajectory, and count unique full-vocabulary top-1 wins and fours.
No threshold changes. L1 test ties and four-way aggregation.

Follow-up after the 256/256 query swap: separate donor name, slot and
answer. Within each locked eight-row IND set, choose the unique donor
by toggling queried identity, evidence actor order and value order
independently. L3 check all eight combinations, slot and answer mappings;
L1 toy permutations. L0 count unrestricted recipient-target and foil wins
for the same head, both languages. Pure name routing predicts flips only
when identity changes; pure slot routing when identity XOR actor order
changes; donor answer copying when identity XOR actor order XOR value
order changes. Mixed outcomes need not support any pure rule.

Post-review falsification (after seeing collision examples): L3 count
queried names in OPEN/CURRIC heldout_actors_x_open_targets. L0 replay
the CURRIC contexts with the opposite query and replace the two names
with Raka/Rani (same first piece), Rara/Sara (same last piece), or
Rara/Miko (neither). Use both queries in every set, retaining the
original frames, values and orders. L3 check actual BPE collisions in
both positions. This tests specific counterexamples, not prevalence.
