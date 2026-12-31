# SPEC-IMM-S-C — how much does the previous recall screen require?

Independent of Option A. Audit only the earlier actor–object and primary
quantity retrieval prompts at `d627cca`. No new prompts, training, model
inference, data selection, or changes to any experiment. This tests what
the instruments can distinguish, not how Gerau computes an answer.

Run three deterministic rules given the prompt and both choices, without
the expected key. (1) Return the last mentioned candidate. (2) Find the
longest suffix of the prompt that previously preceded a candidate, and
return that candidate. Require at least one matching word. (3) Split at
periods, commas, and standalone `and` or `dan`. Return the candidate in
the earlier clause sharing the most distinct words with the final clause,
requiring positive overlap. Lowercase word tokens, ignore punctuation
within matches, no stemming or language model. Abstentions and ties fail.

L3 over fixed inventory: verify lock, candidate and key swaps, test both
option orders, report prompt, opposite-assignment pair and complete
four-prompt successes separately by language, no multiplying by seeds.
L1 examples include missing evidence, ambiguity and unequal overlaps.
L0 interpretation: a perfect rule shows sufficiency on these prompts,
not that the model learned the rule. Never tune the live Option A bank
on results. Recommend at most one additional independent control.
