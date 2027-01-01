# SPEC-IMM-SHAPE — which edits disrupt subject–object retrieval?

Follow-up to IDENTITY-ROLES. Frozen seed-0 CURRIC three endpoints, step
8192, CPU BOS/no EOS. No training, no COLLISION or WHOLE materials.
The old frame and reciprocal endpoints are known. L0 dev-only, not a test
of logical entailment: score the value in the named subject's own clause.

Use primary IDENTITY neither-shared pairs (32/lang) then repeat on the
disjoint diverse bank. Same first-frame open values flour/butter and
tepung/madu. Eight variants per pair (both orders, both assignments,
both queries). Fixed query `{name} brings` / `{name} membawa` except
the last condition. Baseline `{name} brings {value}.` / `{name} membawa
{value}.` Apply edits symmetrically to both statements:

| key | English | Indonesian |
|---|---|---|
| base | unchanged | unchanged |
| adj | fresh before value | segar after value |
| home | home after value | pulang after value |
| pre | now before verb | langsung before verb |
| place | to the kitchen | ke dapur itu |
| friend | to a friend | kepada teman itu |
| third | to C | kepada C |
| other | to the other actor | kepada the other actor |
| give | other with `gives the` replacing `brings` | other with `memberi` replacing `membawa` |
| echo | give plus query `gives the` | give plus query `memberi` |

The three-token tails begin after the value. C is one fixed additional
synthetic label per pair, used by both actors, from the same square and
outside the pair (thus may share a piece). Also append the `other` tail
only to clause one (`only1`) or only to clause two (`only2`).
`give` is a cross-verb diagnostic, not a natural paraphrase. English
`gives the` and `brings` both take two tokens; ID verbs each take one.
`base` and `echo` must reproduce the corresponding IDENTITY-ROLES inputs.

L3 finite checks: single-token values, known IDs, unique inputs,
counterbalanced answers and query slots, unchanged evidence within
query pairs, equal token lengths for `adj/home/pre` and separately
`place/friend/third/other/give/echo`. L1 rendering and metric tests.
L0: report strict forced hits, unrestricted top-1, top-1 any of the two
values, complete top-1 eights, first/second target split. Report the
dominant alternative token if neither value wins. Primary contrast:
does adding another evidence actor after the value hurt more than an
equal-length place or unrelated name? Does the `give` → `echo` change
restore accuracy? Compare both languages, report counterexamples; do
not attribute a word-specific effect to all adjectives or syntax.

Secondary L0 after inspecting previously known `echo` errors, before
scoring the new shape ladder: complete the 2×2×2 contrast of evidence
stem (bring/give), reciprocal tail (absent/present), query stem
(bring/give). Add `base_query`, `other_query` (query-only change),
`bare_give` (give stem, no tail, bring query), `bare_echo` (give stem
in evidence and query, no tail). Same subject-object score; mixed verbs
are diagnostic, not literal questions. L3 equal length per tail and
identical evidence within each query contrast. Check dominant next-token
alternatives against raw, unweighted Stage 1A background continuations
for ` memberi` and ` gives the` (descriptive, not causal).

Post-hoc L0 intervention after the primary query-stem contrast: on the
curriculum arm only, freeze previously selected block 1/head 2. Patch its
last-position output from a `bring` query into the corresponding `give`
query, holding evidence and named subject fixed; also use the opposite
subject and test the reverse direction. Test `base` vs `base_query` and
`give` vs `echo`, both banks/languages. Self must be bit-identical.
Report strict correct and foil top-1 plus forced choices. This tests
sufficiency of one intervention, not absence of information on failure.

Post-hoc after all 512 ID adjective prompts produced `segar`: test
`fresh/warm/sweet` and `segar/hangat/manis` before vs after the noun
on the same primary and diverse labels. Noncanonical order is a token
position control, not a grammaticality test. L3 single-token edits and
equal token bags by order. Report open-target vs entity-key membership;
L0 curriculum only, count modifier and correct noun unrestricted wins
and forced noun wins, keeping both clauses' modifier identical.
