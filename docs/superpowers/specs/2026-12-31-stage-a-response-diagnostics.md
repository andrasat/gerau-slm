# SPEC-IMM-A-D — evidence direction and answer preference

Post-hoc L0, dev-only. No training, tuning or change to the [Stage A
screen](2026-12-31-stage-a-packed-attention.md). Use all six step-512
checkpoints. Main view: 128 fresh primary pairs with BOS; plain scoring
as sensitivity only. Treat repeated seeds as paired observations.

1. Canonicalize options and prompts by meaning. Let `a` be log P(A) minus
   log P(B) where A is correct, `b` the same difference where B is correct.
   Evidence response `d=(a-b)/2`; midpoint `m=(a+b)/2`. Report positive
   direction, median `|d|` and `|m|`, unchanged, correct and backwards
   reversals, and matched outcome transitions. `d>0` is movement in the
   intended direction, not comprehension; `|m|>|d|` forces an unchanged
   choice. The midpoint includes the shared frame, not just a word prior.
   Split time by whether before/sebelum implies first or last and quantity
   by which vessel is queried. Inspect domain, language and seed variation.
2. Quantity only: change the last vessel descriptor to the other vessel
   in both prompts, reversing both keys. Keep evidence, units, order and
   all other words fixed. Score on CPU with BOS. Report four correct out
   of four, positive response for both targets (versus exactly one or
   neither), and changes of winner on switching target alone. A fixed
   preference for the first-mentioned amount cannot pass both directions.
   This is a derived diagnostic, not an independent test of arithmetic.
3. L1/L2 synthetic checks for signs, ordering, targets and ties. L3 on
   local finite inputs: validate locks, checkpoint hashes, score margins
   and alignment, number/descriptor swaps and familiar token coverage,
   and replay original quantity scores before interpreting edited prompts.
   Do not publish prompt text, weights or per-item artifacts.
