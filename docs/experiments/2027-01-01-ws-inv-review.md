# Independent check of WS-INV (ac8b794)

[Report](2027-01-01-whitespace-invariance.md) ·
[run contract](../superpowers/specs/2027-01-01-whitespace-invariance.md).
Read-only checkpoint review, seed 0, L0 dev-only CPU. No fitting.

**Finding:** the combined intervention improves consistency on familiar
names. It does not establish a general whitespace-invariant matcher.

L3 artifact checks: rebuilt the 15 evaluation bank hashes, checked the
locked S1 hashes and all nine WS checkpoint digests. Independently
recomputed forced and strict vocabulary-wide wins and complete consecutive
fours/eights on 11,488 inputs per WS endpoint (34,464 total), including
the all24 subgroup counts. All matched the saved aggregates. On the prior
S2 checkpoint the new all24 bank reproduced 1,658 → 2,331 top-1 /3,840
and 11 → 112 eights /480. This replicates the **effect**, not the identical
prompts of our earlier 1,736 → 2,413 and 4 → 116 check: WS draws new
answers per pair/frame, whereas we reused S2 `novel_zs_disjoint` answers
per language/frame for every pair.

## Post-hoc joint consistency on the same sets

Rebuild `build_ws_eval_banks(build_ws_pools(base, tok))` in
`scripts/immersion_ws_invariance.py`. Use `tr_same_last` excluding
frames 8 and 9, and the complete all24 bank. For each stored prompt
encode `BOS + tok.encode(prefix + prompt)` without EOS. Prefix is empty,
one space, or `MEDIAL_OPENER[language]` (`Now, ` / `Kini, `). Use
`query_routing.checkpoint` at 8192, eval mode, CPU, two threads, batch by
length (48). Require `alternatives[row["key"]]` as a leading-space
token to beat every other logit strictly. AND across all eight rows
per set, then intersect the **same set IDs** across prefix conditions.
The opener adds context and changes positions, unlike the one-ID swap.

| Names | Endpoint | Empty | Space | Opener | Empty AND space | All three |
|---|---|---:|---:|---:|---:|---:|
| Trained /20 | prior S2 | 20 | 3 | 1 | 3 | 1 |
| Trained /20 | standard | 20 | 2 | 2 | 2 | 2 |
| Trained /20 | equiv | 17 | 15 | 16 | 15 | 15 |
| Novel /480 | prior S2 | 11 | 112 | 50 | 11 | 7 |
| Novel /480 | standard | 0 | 32 | 15 | 0 | 0 |
| Novel /480 | equiv | 2 | 14 | 20 | 1 | 0 |

## Review notes

- Both gates failed. The written contract calls for cross ≥18 and
  same-token improvement ≥10 on trained names; the report table says
  ≥18, same ≥15 and improvement ≥8. The contract requires ≥15 additional
  C/H cross-token eights and a narrower gap; the code only checks the
  ≥15 gain and the report lists different ≥8 thresholds. Observed:
  17 cross and +13 same on trained names, zero gain on C/H.
- The standard and equiv arms change opener frequency **and** whether
  auxiliary passages repeat a name. Equiv also had 1,905 fewer binding
  scenes and 20,927 fewer supervised tokens. Prior S2 is not a matched
  no-auxiliary control. A causal claim about either component or a
  particular attention circuit is premature. Compare opener on/off at
  fixed auxiliary policy, preferably no auxiliary passages in either arm,
  with identical binding scenes and recorded token budgets.
- For 16/160 `bg_zs_disjoint` same-token prompts, the first-token edit
  does not reproduce encoding a leading space. `Sekar` changes both IDs
  `[83,7546] → [4150,266]`. Separate split-changing names from the
  single-ID test. The trained and all24 results above are unaffected.

## Follow-up: held-out actor strings are not held-out token IDs

L3: rebuilt `pack_ws_stage2_arms` at seed 0; all three `_rows_sha256`
digests matched preflight. Split `input_ids[:supervised_tokens]` at BOS
using `record_ids`. Count initial token IDs in `open/` and `aux/` only
(not background). In auxiliary passages, classify both name mentions
by matching adjacent ID pairs to the 48 initial and 48 medial encodings
of `AUX_NAMES`. These are input occurrences, not optimizer steps.

| Arm | N | P | K | C | H | Initial → medial | Medial → medial |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 16,525 | 0 | 16,635 | 657 | 677 | 7,811 | 7,724 |
| Standard | 1,937 | 0 | 1,910 | 644 | 648 | 7,856 | 7,892 |
| Equiv | 16,547 | 0 | 16,626 | 655 | 674 | 7,810 | 7,726 |

`Now,` begins with ID 78 (`N`), `Kini,` with 75 (`K`). This is not
exposure to held-out binding answers or to N/P as auxiliary actors.
It does invalidate treating N and P as equally untouched embeddings.
In equiv only 7,810/15,536 auxiliary scenes present the name in both
forms. A period followed by a space still gives a medial token. No
auxiliary scene presents medial then initial. Audit actual token pairs
and reserve opener IDs separately before testing alignment again.

The reported trained-initial embedding cosines are similar for control
(0.2778) and equiv (0.2799), despite 0/20 vs 15/20 trained same-token
eights. Cosine similarity is not a diagnostic of successful binding.
Also retain the standard → equiv regressions: seen-initial/unseen-suffix
shared-ending cross-token eights 12/20 → 4/20 and `heldout_1tok_open`
12/16 → 5/16. Neither the benefit nor the harm isolates one intervention.
