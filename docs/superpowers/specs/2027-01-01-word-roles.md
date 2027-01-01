# SPEC-IMM-WORD-ROLES — noun, modifier, or position?

Follow-up to [clause shape](../../experiments/2026-12-31-clause-shape.md).
Short supervised diagnostic only, not a change to the architecture, training
recipe, or sealed splits. All arms clone the same CURRIC `curric_bind_8192`
seed-0 step-8192 checkpoint, CPU only. No Gemini WHOLE materials. No
downloads, persistent model updates or weight exports. L0, dev-only.

## Intervention

Two actors each bring a different food with a different descriptor. Ask
for either field of either actor with a short tag, e.g. `A brings sweet
chocolate. B brings warm butter. A food` or `B taste`; ID `A membawa
teh manis. B membawa sup panas. A bahan` or `B rasa`. `taste`/`rasa`
denotes the descriptor including temperature/texture, not necessarily
a literal taste. These are field tags, not natural questions. Some
combinations may be odd. EN adjective–noun, ID noun–adjective. Reversal
is an artificial position control, not a proposed grammar.

One training unit = four queries in fixed order: first food, first
descriptor, second food, second descriptor. All four answers occur once.
Every step uses two units per language. Same actors, words, tags, query
order and output token histogram across arms, no slot or word omitted:

* `natural`: both units in each language use canonical order.
* `role`: one canonical and one reversed unit per language, answers follow
  word class, not position.
* `slot`: exact `role` inputs, answers always follow canonical position
  (food = second word in EN, first in ID). Only reversed-unit labels differ.

Use the first 20 CURRIC actors per language (two tokens), distinct last
pieces within pairs. Uniform ordered draws without replacement within a
unit. Use `random.Random(seed)` for seeds 0,1 (data draws, **not**
independent pretraining seeds); ensure unique evidence within language
even ignoring order of noun and descriptor. For each language assign
the reversed unit by a fair random bit per step. Supervise only final
next-token cross entropy over 12k, all parameters, fresh repo AdamW
per arm, `TrainConfig(lr=1e-4, warmup_steps=8, max_steps=160,
batch_size=16, seed=seed)` with usual cosine/clip/decay defaults.
Average the two language losses equally. No sweep or checkpoint selection.

| Language | Role training foods / descriptors | Held out from this adaptation |
|---|---|---|
| EN | chocolate butter yogurt cheese pudding coconut noodles chicken / sweet warm sour creamy soft hot dry mild | flour lime potato stew / crunchy chilled smooth crispy |
| ID | teh sup pisang keju kopi ketan kacang ikan / manis panas asam dingin segar kental kering harum | tepung madu jeruk beras / beku tawar lembek putih |

All are single-token stream targets in the parent. Training excludes
food/descriptor edges where their indices in the table match. Draw
two distinct foods and two distinct descriptors, rejecting any excluded edge.

## Evaluation and audit

Use the 32 neither-shared synthetic pairs of the IDENTITY diverse bank
per language, never used for adaptation. Each pair gets one set per
vocabulary bank. `recombined`: food indices i and (i+1)%8, descriptors
with matching indices (excluded edges). `heldout`: same cycle modulo 4
in held-out lists. i is the zero-based pair index. Both actor orders,
both assignments of whole phrases to slots, all four queries, both
orders within phrases separately. 32 × 16 prompts per language, bank,
order. These test unfamiliar actor strings, not unseen tokenizer IDs.
Fixed word partners in evaluation make the reverse order and controlled
training exclusions important. Also test the original short-frame
`identity_check.eight` (frame 0) as a retention check, not general QA.

L3: verify checkpoint hash, known IDs and actual lengths, equal exposures,
disjoint actor strings, training exclusions, query slots, no evaluation
duplicates, matched inputs for slot vs role and identical token bags
across arms. L1 hand-checked bilingual labels and strict scoring examples.
L0 strict unrestricted top-1 (ties fail), both fields by actor, complete
16s, wrong field/right actor vs right field/wrong actor, and retention.
Report unchanged parent, final endpoints, and training accuracy on a
fixed first 16 steps of each schedule under its own labels. Score all
evaluation prompts by **word class**, even for `slot`. Also score
agreement with positional labels on reversed prompts. Primary question:
does mixed role supervision improve reversal over natural and slot
in *both* languages/draws, including held-out words, without losing
canonical performance? Failure on held-out words bounds transfer.
Success on recombinations alone is compatible with lexical tagging.

Secondary before training: score original SHAPE `adj` (fresh/segar)
on the diverse pairs, untagged repeated-verb query, compared to parent.
For trajectory report intermediate steps 40 and 80 on evaluation only.
Steps are descriptive, never select an endpoint. Record hashes of
ordered input IDs and labels; output only aggregate JSON lines.

L0 retrospective parent trajectory: before any adaptation, trace
clause-shape adjective prompts on the same diverse labels at saved
steps 0, 2048, 4096, 6144, 8192 of CURRIC bind and matched control.
Count forced and unrestricted noun wins and exact modifier wins.
This tests whether modifier dominance already occurs without a
reliable actor signal. Final bind counts are known.

Secondary diagnostic, before adaptation: separate role lookup from
actor selection. Alongside exact target report forced field choice
(target logit above the same actor's other field), forced actor choice
(target above opposite actor's same field), plus top-1 belonging to
the right actor irrespective of field and vice versa. To test whether
a result merely copies the final token, also track the untagged ID
`segar` and EN `fresh` output counts after training.

L2 property: on generated predictions including ties (-1) and tokens
outside the four options, the five error/success counts partition each
quartet and agree with independent actor/field coordinate comparisons.

## Post-hoc falsification after the six endpoints

Both-held-out performance was weak; fixed evaluation partners could be
misleading. Repeat the same training runs, comparing all prior outputs.
At step 160 test a 2×2 cross: both familiar, familiar food only, familiar
descriptor only, neither familiar. For this check restrict familiar lists
to the first four words to balance counts. Each language, order and cell
uses the same 32 synthetic actor pairs. Cycle all 16 food × descriptor
combinations twice as the first phrase; the other phrase advances both
indices by one modulo four. Use the same phrase assignments, actor orders
and queries as primary. Some both-familiar edges were in the lessons;
not a new generalization score. L3 verify Cartesian coverage and distinct
targets. L0 only: report canonical/reversed accuracy and complete sets
separately. If one familiar field suffices this is compatible with using
the known word to identify the other by elimination, not direct evidence
of learning a new word's class. Never use these scores to choose weights.
