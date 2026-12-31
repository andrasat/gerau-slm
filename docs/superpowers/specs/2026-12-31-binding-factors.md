# SPEC-IMM-FACTORS — which pieces survive recombination?

Read-only, separate from IND. Seed 0 step 2048 CPU BOS, both bind arms
and control for BIND2 and STREAM. Original partner results and earlier
exploratory reviewer results on new frames and value pairs are known.
No new fitting, no adoption rule. L0 observational comparison across
training regimens, not a causal test of a single training change.

Re-use the BIND2 partner bank (two languages, four object pairs, two
frames each, two actor pairs per cell). For each group cross order,
assignment and both queries. A four fixes a query across both orders and
assignments. An eight requires both queries. Score:

* Original, same-index and opposite-index new partners as in IMM-COV.
* With original actors/objects and query verb, change just the first
  evidence verb or both evidence verbs to the other familiar frame for
  that object pair. The individual clauses remain familiar. Changing
  both evidence verbs is equivalent over the bank to changing only the
  query verb. These probe the taught associations, not logical entailment.
* Keep actors, query and verbs fixed. Replace **one** member of the
  familiar object pair with either member of the other pair used with
  the same actors (pair index +2 modulo 4). Cross all four choices of
  removed and inserted word. Score queries for retained vs inserted
  objects separately, including how often the absent original partner
  wins. Replacement also breaks the frame–value combination; do not
  attribute a failure uniquely to pair association.
* To separate evidence-clause familiarity from pair changes, repeat the
  replacement but use a familiar verb for the inserted word (other pair,
  same frame offset). Now both evidence sentences are familiar; the
  query verb still favors the original pair. Test whether changing **only**
  the query verb to the inserted word's frame reverses the preferred pair.
  This is a conflicting-cues diagnostic, not a fair generalization score.

L3: hash inputs, check single-token answers, both targets, orders and
assignments, duplicates, evidence/answer sentence exposure and full-text
overlap per corpus. Keep STREAM's scheduling caveat; these prompts are
not its reserved test bank. L1 fixtures: rendered keys, substitutions,
missing partner and scoring. Report two-choice hits/fours/eights and
unrestricted top-1 and exact top-2 set recovery; ties fail. Compare
query effects on identical evidence, distinguish behavior from mechanisms.

Post-hoc after seeing frequent absent-partner predictions: in the existing
replacement and mixed groups, pair the two inserted-target prompts with
identical query, order and queried sentence but different other-person
objects (the two members of the old pair). Count pairs where unrestricted
top-1 follows the **missing** partner both ways, the other person's visible
word both ways, or the correct fixed target twice. No new prompts. The
stronger complement test separates a systematic reversal from a fixed bias.

After observing exactly half of these pairs follow the absent partner in
both bind arms, split by requested mention. Compare unrestricted winners
with the post-hoc rule: copy the last object if its actor is queried;
otherwise return the last object's fixed partner in TRAIN_OBJECTS. Report
separately when the last object is retained vs inserted. This checks
behavioral agreement only; the model may implement something else.

Final post-hoc negative control: where the inserted word is first and
queried, replace only that first actor with an actor from the other
trained group (same index or opposite index). Keep the now-absent
actor's query. Count how often the missing partner still wins. This is
not accuracy: there is no answer for an absent actor. A change implies
sensitivity to the first name, not necessarily matching the query.
