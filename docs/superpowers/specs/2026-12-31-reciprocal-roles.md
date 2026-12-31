# SPEC-IMM-ROLES — reciprocal kitchen transfers

Separate exploratory evaluation, no training or changes to Option A. Use
the six locked Stage A step-512 endpoints first. Do not select prompts on
model scores. Later checkpoints require a separate exposure audit.

Two people each transfer one different object to the other. Render both
events with either `gives the … to` or `gets the … from` (ID `memberi …
kepada` or `mendapat … dari`). Ask for either person's given or obtained
object by completing the corresponding verb stem. Use IMM-S name pairs,
both subject orders, cup/bowl and plate/pan, both assignments. Each
language has eight groups × two evidence frames × two query frames ×
two subjects × two assignments. Holding subjects and objects fixed while
switching evidence verbs reverses the relation; swapping subjects too
expresses the same events in the other voice of the exchange.

L3 fixed inventory: unique prompts, familiar same-language words, seen
training BPE IDs, no exact evidence sentence in training, equal token bags
across assignments, single-token alternatives, balanced keys. Hash before
scoring. Run prior last/suffix/overlap rules and a subject-only rule
(copy object of matching grammatical subject regardless of verb).
L1 tests check rendered bilingual keys, swaps, and scoring.

L0 dev-only: BOS next-token forced choice, ties fail. Separate matching
verb (direct repetition) from changed verb (other person's clause).
Report prompt hits, complete fours (both subjects × both assignments),
constant choices per four, and groups with all 16 correct. No adoption
criterion. Even perfect scores could reflect a positional rule gated by
verb equality; failure could reflect unfamiliar language or poor copying.

Extension after Stage A scoring, before scoring the now available
SPEC-IMM-R control/bind endpoints: use identical locked banks and metrics
on seeds 0–2 at step 512. Verify reconstructed corpus hashes, repeat
coverage and overlap checks per arm, and check frame exposure against
the original corpus. Secondary only; the primary Option A outcome was
already known when adding this extension.
