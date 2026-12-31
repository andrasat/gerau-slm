# Stage 1A immersion — seed 0

**L0, dev-only.** Both languages gained 6/64 primary pairs at the fixed
endpoint, short of the predeclared +8 in each. Stop here for error analysis.
No additional seeds, tuning or recipe tests. This single run does not
establish an effect of teaching order.

The user approved the [assessment draft](../reviews/2026-12-31-immersion-assessments.md)
for this run. Fresh renders matched all 1,024 training records and 320
assessment pairs before [freezing](../../configs/immersion_1a/pilot_lock.json).
Ran `.venv/bin/python scripts/immersion_pilot.py --device mps` after the
fixture reload check. Dense-Small from scratch, float32, PyTorch 2.16.0,
Python 3.12.16, AdamW peak 0.001, 50 warmup steps, 512 × 8 × 256 positions.
CPU scoring after training; no checkpoint selection. The local
`artifacts/immersion_1a/seed_0/report.json` holds the lock, training log,
checkpoint hashes, individual scores and per-domain slices.

979,416 supervised positions including 30,015 EOS, 69,160 padding.
487,527 EN and 461,874 ID text tokens. Each passage appeared 29–30 times.
Training loss averaged 8.689 over the first 16 steps and 0.374 over the
last 16. All reported finite checks passed. This is not held-out loss.

## Pairs with both choices correct

| Step | Primary EN /64 | ID /64 | Prefix EN /64 | ID /64 | Transfer EN /32 | ID /32 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 5 | 1 | 2 | 1 | 3 |
| 128 | 1 | 0 | 14 | 9 | 1 | 0 |
| 256 | 5 | 1 | 26 | 22 | 1 | 1 |
| 512 | 11 | 11 | 44 | 39 | 4 | 2 |

At step 512, familiar-word transfer was 1/11 EN and 1/15 ID (initially
0/11 and 1/15). With unseen forms it was 3/21 and 1/17 (initially 1/21
and 2/17). These small subsets cover different domains.

| Endpoint | Single prompts correct | Same winner on both | Mean signed shift | Equal-length pairs correct |
|---|---:|---:|---:|---:|
| Primary EN | 74/128 | 52/64 | 0.232 | 11/56 |
| Primary ID | 72/128 | 50/64 | 0.276 | 11/56 |
| Prefix EN | 106/128 | 18/64 | 1.635 | 37/56 |
| Prefix ID | 103/128 | 25/64 | 1.926 | 32/56 |
| Transfer EN | 33/64 | 25/32 | 0.061 | 4/28 |
| Transfer ID | 32/64 | 28/32 | 0.086 | 2/28 |

## Error inspection

Primary successes per domain at 512 (EN/ID, each out of eight): physical
5/2, sensory 1/2, space 3/2, quantity 1/0, time 1/0, actions 0/0,
transformations 0/0, needs 0/5. Only one initial EN success and no initial
ID successes remained correct at 512. Net gains mask substantial turnover.

In English a shallow vs deep dent in the toy ball flipped the answer from
`firm` to `soft`. The analogous cushion prompts both got `soft`. Indonesian
also got both cushion prompts wrong as a pair by preferring `lunak` twice,
but switched correctly from `keras` to `lunak` for the pear. Unequal answer
lengths cannot explain the cushion failure. Inspect the two candidate scores
on unchanged choices before deciding whether to diversify training examples.
The large prefix advantage is consistent with learning familiar wording;
prefix accuracy is not evidence of generalization.
