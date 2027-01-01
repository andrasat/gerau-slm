# SPEC-IMM-LOCAL — Does the familiar word help its own actor?

Follow-up to [WORD-ROLES](2027-01-01-word-roles.md). L0 CPU dev-only,
same frozen CURRIC parent, actor bank, synthetic tags and simultaneous
EN/ID. No WHOLE materials, new data, persistent weights or tuning.

## Counterbalance the cue, not the answer

Use the original mixed-order role schedule (160 updates, two data draws
0, 1; same optimizer, batches, reset for every run). Per draw:

* A = original role adaptation.
* D = replace the first four descriptors in each language by the four
  held-out descriptors, index for index, throughout inputs and labels.
* F = analogous substitution of foods only.

Compare A vs D on food questions (both foods always held out of both
adaptations); A vs F on descriptor questions (both descriptors always
held out). The other field is the cue. Its list A = first four words
in the original training inventory, list B = original held-out four.
All other words, actor draws and order flags unchanged. These comparisons
change four words per language together, not one word in isolation.

## Fixed evaluation

Use WORD-ROLES `cross00` as template: 32 synthetic actor pairs × both
actor orders × both assignments × both queried actors × two phrase orders
× two languages per field. Keep each prompt's answer and competitor
unchanged. Independently choose A or B for the queried actor's cue and
the other actor's cue, preserving the original index. Same ordered prompts
across models, including unadapted parent. For example, when asking
about the first food, compare `sweet flour ... chilled lime` with
`crunchy flour ... warm lime`. Also test swapping the **exact same**
two cues between clauses in the mixed case, holding the token bag fixed.
Use the original mixed orientation (A local, B remote) vs its exact swap
for this secondary contrast. Report by language and order.

L3: check disjoint training/evaluation answers for the relevant contrast,
token lengths, BPE round trips, cue position, label preservation, exact
swap token bags, uniqueness within cells, hashes across draws. L1 tests
of examples and paired counts. L0 endpoints only. Strict unrestricted
top-1; track forced preference over other actor's answer and cue copying.
Primary: on identical mixed prompts (AB and BA), does training the local
cue list beat training the remote list after pooling both directions?
Report wins/losses and per-draw effects. Also compare neither vs local
only vs remote only vs both. For parent report raw list effects, not
familiarity. A positive contrast supports local use of learned vocabulary,
not a general parse. Never treat repeated prompts as independent trials.

Secondary before endpoint scoring: split matched contrasts by queried
actor slot. In the original diverse pairs the first token changes with
leading space, but the final token is stable and distinguishes each pair.
Compare directions, not a causal estimate of whitespace effects.

### Post-hoc after both draws: actor-blind shortcut

A positive local contrast also fits “always copy the neighbor of the
known cue”. Pair AB row i with BA row i XOR 1: identical evidence,
opposite queried actor, answers exchanged. L3 assert this alignment.
L0 count both answers correct, each direction alone, neither, unchanged
unique top-1, and positive movement of the A-side vs B-side logit margin
when switching from B to A. For AA and BB compare adjacent rows once.
Rerun the same lessons and check previous aggregates. No selection.
