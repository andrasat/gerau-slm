# Stage A: packed story boundaries

**Decision: retain standard packed attention as the reference.** The
[predeclared screen](../superpowers/specs/2026-12-31-stage-a-packed-attention.md)
required strictly positive differences in all three seeds and in both
languages overall. Blocking helped two seeds and tied on the third.
This does not establish equivalence or superiority of standard attention.

## Results — L0, dev-only

All six Dense-Small fits started from scratch on the same 1,024 bilingual
passages. Each pair matched starting weights, row hashes, exposures, optimizer,
schedule, precision and 512 updates of 8 × 256 positions. Only the attention
boundary changed. MPS float32 training, CPU scoring at step 512. All runs
reported finite losses, gradient norms and parameters.

**Primary: fresh wording with BOS.** Both prompts must be correct. Each
language has 64 pairs per seed. Loss is the supervised-token-weighted mean
over training, not a held-out score.

| Seed | Standard EN + ID | Blocked EN + ID | Change /128 | Mean loss standard → blocked |
|---|---:|---:|---:|---:|
| 0 | 8 + 4 | 11 + 8 | +7 | 2.1565 → 1.7620 |
| 1 | 11 + 3 | 10 + 14 | +10 | 2.1309 → 1.7766 |
| 2 | 4 + 10 | 4 + 10 | 0 | 2.1419 → 1.7908 |

The 384 pair-seed observations reuse 128 prompt pairs, not 384 independent
questions. English gained 2 pairs overall (−1 on seed 1), Indonesian 15.
The mean correct-minus-other margin rose from 0.137 to 0.200 nats in EN
and 0.057 to 0.127 in ID. With equal-length answers only, EN went from
21 to 20 of 168 and ID from 15 to 30 of 168.

| Fresh primary outcomes with BOS | Standard | Blocked |
|---|---:|---:|
| Both correct | 40 | 57 |
| Same choice on both prompts | 321 | 288 |
| Both wrong | 23 | 39 |
| Individual prompts correct | 401/768 | 402/768 |

No ties. The model reversed its preference more often, but both correct
and backwards reversals increased. This explains why individual accuracy
barely changed even though the primary measure rose from 10.4% to 14.8%.

| Bank and measure | With BOS standard → blocked | Without BOS standard → blocked |
|---|---:|---:|
| Fresh primary /384 | 40 → 57 | 35 → 58 |
| Fresh reserved applications /192 | 17 → 30 | 18 → 22 |
| Original training prefixes /384 | 328 → 360 | 269 → 341 |
| Original primary /384 | 57 → 80 | 59 → 78 |
| Original reserved applications /192 | 18 → 33 | 20 → 31 |

Fresh transfer with BOS improved in each seed (7→13, 6→10, 4→7),
including gains in both the covered-token slice (8→16 of 114) and
the unseen-token slice (9→14 of 78). This is secondary evidence; the
no-BOS result is weaker. Do not replace the primary screen with it.

| Fresh primary by domain, each /24 | EN standard → blocked | ID standard → blocked |
|---|---:|---:|
| Physical | 5 → 3 | 1 → 7 |
| Sensory | 5 → 7 | 3 → 9 |
| Space | 7 → 6 | 6 → 4 |
| Quantity | 1 → 2 | 0 → 1 |
| Time | 0 → 0 | 1 → 1 |
| Actions | 3 → 2 | 2 → 2 |
| Transformations | 0 → 0 | 2 → 2 |
| Needs | 2 → 5 | 2 → 6 |

Next diagnostic: inspect unchanged versus backwards choices on time and
quantity using these saved scores, before considering a new fit or model.
No automatic change to architecture, tokenizer or training defaults.

## Assessment review

The user identified a perfect queried-amount threshold in the first
draft. Before fitting, we corrected that and ambiguity in event order,
spatial references, needs and state changes. After human approval we
[locked the inputs](../../configs/immersion_stage_a_lock.json). L3 on
the frozen inventory: in each language and split, 3, 4 and 5 occur as
both larger and smaller queried amounts. First/second position is balanced;
plain vessels are queried in 2/5 primary and 1/2 reserved cases where
present per language. Neither a single amount nor a fixed vessel position
perfectly determines the answer. Other lexical correlations may remain.

All 128 fresh primary pairs had familiar words and BPE IDs. Of 64 fresh
reserved pairs, 35 contained unfamiliar words and 26 contained unfamiliar
IDs. No near-wording flags or one-sided word flags at 7/8. Full cells by
language, domain, length and coverage are local in each `scores.json`.
The `report` command recomputed cells and the decision from saved scores;
a separate direct count from option scores reproduced the pair totals.

## Preflight

**L3, finite CPU row inventory.** Compared every entry of the blocked
mask with spans reconstructed from the original text lengths. Checked
input and target tokens, padding and nonempty attention rows. Each seed
has 4,096 packed rows of 256 positions.

| Seed | Scenes | Supervised positions |
|---|---:|---:|
| 0 | 30,015 | 979,416 |
| 1 | 30,019 | 979,599 |
| 2 | 30,011 | 979,257 |

**L1/L2.** CPU examples compared logits, loss and gradients with separate
stories. Generated examples found no counterexample to causality or story
isolation. Both CPU and MPS completed a two-update blocked fixture, CPU
checkpoint reload and earlier-content perturbation check.

**L1, trained model, dev-only.** An independent check used the original
standard seed-0 step-512 checkpoint on CPU, not a new Stage A fit. On rows
0–7, 17, 63, 127, 256, 511, 1024, 2047 and 4095, changing preceding
content at fixed offsets changed no last-story logits under blocking
(maximum absolute difference 0). Compared with the last story alone at
position zero, standard attention differed by 2.714–4.069 at the largest
logit difference per row. Blocked differences were 0.0000143–0.0000467.

Those differences exceed an absolute tolerance of 0.00001 when the story
is moved. On row 2, replacing earlier stories with padding at the same
offset gave zero difference. Recomputing rotary position tables in double
precision reduced the standalone discrepancy to 0.000000477. This points
to position-dependent rounding, not earlier-content leakage. Do not
claim bitwise equivalence across offsets or change the model for this
comparison. The two training arms keep offsets fixed.
