# Acquisition at four saved checkpoints

[SPEC-IMM-TRAJ](../superpowers/specs/2026-12-31-binding-trajectory.md) ·
[Original intervention](2026-12-31-restatement-binding.md) · `af3c126`.
Exploratory L0, dev-only CPU scoring. No training. These are the original
512-step schedules, not early checkpoints of a longer schedule.

**Decision:** keep single-entity copying and two-entity binding separate.
Between the 256 and 512 snapshots all three bind seeds gained on single
training pairs. Two-entity training pairs also improved, but no seed got
both targets consistently right, and held-out two-entity pairs did not
beat control at 512. No onset step or mechanism is identified.

## What was counted

Each cell below is control / bind, pooling three seeds on the same prompts.
A pair requires two correct choices when the values swap. A four requires
both targets' pairs on the same evidence. Use the same bind passages for
both models, **not** each arm's own training questions. The control sees
the same sentence inventory but different combinations. Prefix is the
shared [exact second-count control](2026-12-31-quantity-components.md);
its 22 choices per seed are 11 pairs, not 22 pairs. Tasks differ in wording,
difficulty and answer pools, so their order is not a developmental law.

| Correct pairs | Step 0 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|
| Exact background prefix /33 | 2 / 2 | 16 / 19 | 27 / 23 | 32 / 33 |
| Single training /216 | 12 / 12 | 5 / 1 | 7 / 11 | 10 / 81 |
| Two training /216 | 6 / 6 | 0 / 3 | 6 / 6 | 9 / 23 |
| Single held-out /312 | 11 / 11 | 0 / 2 | 6 / 10 | 9 / 26 |
| Two held-out /624 | 8 / 8 | 1 / 2 | 6 / 6 | 18 / 16 |

Zero complete fours at **every** snapshot for both arms (108 training
and 312 held-out per arm per snapshot). No ties. A model that always
chooses one word gets exactly half the prompts and zero pairs.

| Bind individual hits | Step 0 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|
| Single object /192 | 96 | 97 | 96 | 133 |
| Single amount /240 | 116 | 120 | 128 | 163 |
| Two objects /192 | 98 | 97 | 94 | 100 |
| Two amounts /240 | 121 | 121 | 120 | 127 |
| Held-out single /624 | 318 | 313 | 321 | 331 |
| Held-out two /1248 | 624 | 624 | 621 | 617 |

Bind training pair wins per seed (0,1,2), step 256 → 512: single
`0,3,8 → 30,31,20` and two `0,2,4 → 9,6,8`, each /72. Single hits
EN/ID `108/116 → 147/149` and two `106/108 → 111/116`, each /216.
Held-out two hits went `311/310 → 310/307`, each /624. These are
descriptive changes on reused prompts, not independent replications.

## Score movement versus committing to an answer

Subtract foil log probability from correct log probability. A positive
sum over opposite assignments means a shift in the right direction, not
necessarily a change in the winner. Bind single training pairs with that
shift: `115,122,147,212` /216; control `115,81,86,114`. At 512 the bind
seed counts were `71,71,70` /72, but only 81/216 pairs actually succeeded.
For two training targets **both** sums were positive on `0,2,0,12` /108
bind groups and `0,2,8,6` control groups.

| Bind, mean nats (0 → 128 → 256 → 512) | Target NLL, full vocabulary | Wrong choice's lead on errors only |
|---|---|---|
| Single training | 9.45 → 2.10 → 1.55 → 0.99 | 0.28 → 0.55 → 0.39 → 0.25 |
| Two training | 9.48 → 2.21 → 1.51 → 1.15 | 0.36 → 0.46 → 0.51 → 0.41 |
| Single held-out | 9.44 → 5.37 → 5.45 → 6.01 | 0.36 → 0.89 → 0.98 → 1.15 |
| Two held-out | 9.45 → 5.41 → 5.49 → 6.13 | 0.36 → 0.91 → 1.01 → 1.29 |

Training target probabilities improved substantially even where the model
could not choose between plausible values. On held-out two-entity errors
the average gap widened in control too (`0.36,0.91,0.96,1.15`). This is
relative preference, not calibrated confidence; the set of errors changes.

## Post-hoc: which position wins?

At step 512 the 23 bind training pair wins were split **12 first / 11
second**, with 7 / 5 backwards pairs (wrong on both assignments).
The gains were not confined to the last target. But the smaller score
movements often favored the same position regardless of whom we asked
about. Classify each four by the signs of its two pair sums:

| Step 512 | Toward first (+,−) | Toward second (−,+) | Both right (+,+) | Both backwards (−,−) |
|---|---:|---:|---:|---:|
| Training control /108 | 43 | 56 | 6 | 3 |
| Training bind /108 | 32 | 63 | 12 | 1 |
| Held-out control /312 | 110 | 139 | 35 | 28 |
| Held-out bind /312 | 94 | 177 | 19 | 22 |

Held-out bind favored the second mention more often than the first in
all seeds at 256 (`57:29,58:34,63:29`) and 512 (`58:33,54:36,65:25`).
This is consistent with a recency effect, not proof of a copying rule.
These signs include tiny shifts. They are **not** correct-choice counts.
For the longer runs, check whether fours increase alongside individual
accuracy rather than treating a larger position effect as binding.

## Reproduction

L3 checks: reconstructed corpora and per-record text hashes, primary bank
and all 24 checkpoint digests, step IDs, identical initial candidate scores
within seed, boundaries and balanced keys. All published endpoint slot
hits and saved primary pair/four counts matched. An independent scorer
also reproduced all four bind two-entity training snapshots. The 288 bind
slots contain 280 distinct passages (eight repeated single-amount texts);
retain original slot weighting. None of the 288 complete texts was in
the matched control intervention. Isolated BOS prefixes differ from
packed training context.

Run `.venv/bin/python scripts/binding_trajectory.py` for aggregate JSON
lines (audit text on stderr). Select `lang=all` **or** language-specific
rows, never sum both. Pool counts across seeds before dividing; use `n`
for NLL/margin and `wrong` for `wrong_gap`. Sum object and amount rows
within single or two for pooled training metrics.
