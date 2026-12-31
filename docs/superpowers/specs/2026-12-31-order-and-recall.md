# SPEC-IMM-S — local order versus actor–object recall

Question raised at the [quantity checkpoint](../../experiments/2026-12-31-quantity-components.md):
does weak restatement also occur without numbers, and does the model
prefer ordinary local word order? Earlier SPEC-LANG-1 used other models.
Exploratory L0, dev-only, no fitting or changes to frozen evaluations.

Use both Stage A arms, seeds 0–2, step 512, CPU, BOS, summed log likelihood
through the period (no EOS). Per language, cross four familiar names with
eight verb/object combinations: pour milk/water, cut bread/mango, hold
cup/bowl, lift plate/pan. Use definite objects in EN, bare in ID.
Compare SVO with subject–object–verb (move the whole object phrase).
Separately cross four names with cup, bowl, plate, pan and blue/red,
holding or lifting as above. Contrast adjective–noun with noun–adjective,
reversing the preferred order for Indonesian. Count strict wins /32
per contrast, per language and seed. These are ordinary reading preferences,
not universal grammaticality judgments.

Compare to a simple local baseline: add-one word bigram probabilities
from each language's 512 training passages, same sentence start and
period, no cross-passage pairs. Report wins, ties and training adjacency
coverage. Bigram success would limit any claim of abstract syntax.

Recall: for each verb, two disjoint name pairs, both name orders, both
object assignments. After one statement repeat its actor and verb frame;
after two statements repeat each actor's frame separately. Compare the
two possible single-token objects. For each of 16 sets per language,
require both assignments correct for one actor, then all four correct
for both actors. Report first/second and fixed-choice behavior. This
measures preference for repeating an association, not a logically
required answer, free generation, or a test of reasoning in general.
Names and sentence frames repeat; do not count seeds as independent items.

Before scoring check text/ID coverage, no complete test sentence in
training, equal token multisets, alternative boundaries, actor and
object balance and checkpoint hashes (L3 finite inventory). L1/L2:
synthetic scoring, order and assignment tests. Report all outcomes.
If order is preferred but recall weak, do not infer that teaching syntax
alone fixes recall. If local order is weak, inspect linguistic coverage
before adding more difficult tasks. Either way avoid architecture changes
on this diagnostic alone.
