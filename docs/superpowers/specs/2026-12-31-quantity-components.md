# SPEC-IMM-Q — where does quantity comparison fail?

Post-hoc L0, dev-only. The [vessel swap](../../experiments/2026-12-31-stage-a-response-diagnostics.md)
was inconsistent. Separate direct number order, retrieving an amount and
comparing amounts. No fitting, selection, architectural or assessment changes.
Use six local Stage A step-512 checkpoints, CPU, BOS, no EOS, summed
conditional log probabilities; report both arms, all seeds and languages.

**Corpus.** Audit all 128 locked quantity texts for explicit two-count
evidence (exclude counts of vessels, pronouns and implicit zero), swapped
assignments, position and presence of an explicit comparative label.
Report numeral exposure and whether the assessed contrasts occurred.
L3 for finite counts on reviewed annotations, L1 for semantic coding.

**Ordering without vessel tracking.** For each language test all ten pairs
from 2–6 in both orders, two frames (spoonfuls of water, cups of milk).
After the first amount, compare continuations containing the comparative
and a common reference amount through the unit, no final punctuation.
Both orders must favor the true statement. To separate genuine dependence
on the reference from just preferring "more" for high initial numbers,
also hold each middle number fixed while varying the reference below/above
it (all ten increasing triples per frame). This tests sentence preference,
not arithmetic in isolation.

**Binding without comparison.** Keep all 16 fresh primary quantity stems
and alternate targets from SPEC-IMM-A-D. Instead of more/less predict the
named vessel's number from the two numbers in the story (one token each).
Use the same four prompts for the comparison task. Require four correct
or, separately, a correct preference shift for *both* targets when amounts
swap. Measure winner changes when only the target switches and how often
the last mentioned amount wins. Positive control: repeat one amount
immediately in a one-vessel continuation using the same two ordering frames
and number pairs. This tests copying without competing numbers.

**Checks.** L1/L2 synthetic reversals, ties and distractors. L3 check
locked inputs and checkpoints, expected keys, number swaps, BPE boundaries,
coverage and original score replay. No test prompts enter training.
Report strict wins and direction separately: positive direction means
the correct-minus-incorrect log margins sum to a positive value across
the opposing prompts. Ties never count as wins. Compare within tasks;
different continuation types and unfamiliar syntax limit cross-task
claims. Repeated templates and seeds are not independent samples.

**Additional post-hoc control after weak copying results.** Score the
second amount in each of the 22 two-count training passages, given the
exact training prefix, against the other number in that passage. Group
opposite outcomes by language, family and realization. Report both
correct and individual choices, not as evidence of generalization:
memorized contexts and cues such as "only" can predict the smaller count.
