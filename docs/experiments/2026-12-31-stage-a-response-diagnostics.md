# Does Gerau change its answer in the right direction?

**Post-hoc L0, dev-only.** [Diagnostic contract](../superpowers/specs/2026-12-31-stage-a-response-diagnostics.md)
using the six [Stage A](2026-12-31-stage-a-packed-attention.md) checkpoints.
No retraining or change to the original screen. Use BOS unless noted.
Counts reuse the same 128 fresh primary pairs across three seeds.

## Sensitivity, direction and choice

Compare the log odds of A versus B when A is correct and when B is
correct. Half their difference (`d`) measures how far preference moves
with the evidence. Positive means the intended direction. Their midpoint
(`m`) captures a shared preference across the two prompts, which can
include wording, token length and answer frequency. It is not a direct
measurement of an unconditional word prior.

| Fresh primary, 384 pair-seed observations per arm | Standard | Blocked |
|---|---:|---:|
| Median absolute response, nats | 0.157 | 0.354 |
| Median absolute midpoint, nats | 0.666 | 0.948 |
| Positive direction | 209 | 226 |
| Positive direction without changing winner | 169 | 169 |
| Correct on both | 40 | 57 |
| Wrong on both | 23 | 39 |

The score moves further under blocking, but shared preferences also grow.
In each arm 169 responses moved correctly but not enough to change the
winner. This is a count, not necessarily the same 169 observations.
When `|m| > |d|` both prompts select the same answer. Subtracting the
midpoint using both questions would leak the paired structure; these
direction counts are **not** corrected accuracy.

Among the 321 unchanged standard choices, 241 stayed unchanged under
blocking, 44 became correct reversals and 36 became backwards reversals.
Only 8 of 40 standard successes were also successes under blocking.
The remaining 30 became unchanged and 2 reversed incorrectly.

| Domain, each /48 | Positive standard → blocked | Both correct | Both wrong |
|---|---:|---:|---:|
| Physical | 28 → 36 | 6 → 10 | 5 → 2 |
| Taste | 38 → 42 | 8 → 16 | 1 → 1 |
| Space | 28 → 26 | 13 → 10 | 7 → 8 |
| Quantity | 23 → 27 | 1 → 3 | 1 → 2 |
| Time | 18 → 21 | 1 → 1 | 3 → 4 |
| Actions | 24 → 20 | 5 → 4 | 1 → 11 |
| Transformations | 22 → 19 | 2 → 2 | 0 → 7 |
| Needs | 28 → 35 | 4 → 11 | 5 → 4 |

Taste shows directional information even where the winner does not flip.
Time and quantity show much less: median absolute responses were 0.063
and 0.025 nats under standard attention and 0.079 and 0.037 under blocking.
When the earlier event was indicated by *before/sebelum* rather than
*after/setelah*, positive time responses were 5 vs 13 of 24 for standard
and 13 vs 8 for blocked. Different families populate the two groups;
there is no consistent advantage. Without BOS, time direction counts
change to 26→23, quantity 24→28 and taste 40→42. These are exploratory
comparisons, not independent estimates of a general reasoning ability.

## Does the quantity response depend on which vessel is queried?

For each of 16 primary quantity pairs, keep both amounts fixed but
ask about the other vessel. Repeat for the reversed amounts. The correct
answer changes whenever either the target alone or the amounts alone
change. These four prompts form a matched set, repeated across three
seeds. This is a derived stress test, not a new held-out bank.

| Quantity with BOS | Standard | Blocked |
|---|---:|---:|
| Winner changes when only the target changes | 21/96 | 14/96 |
| Correct on original pair | 1/48 | 3/48 |
| Correct on alternate-target pair | 3/48 | 3/48 |
| All four answers correct | 0/48 | 0/48 |
| Positive direction for both targets | 4/48 | 2/48 |
| Positive direction for just one target | 39/48 | 43/48 |
| Positive direction for neither | 5/48 | 3/48 |

The two targets require opposite responses to the same number swap.
In 39 and 43 sets respectively, the direction was right for only one
target. This is consistent with reacting to the number order without
reliably relating it to the named vessel. It does not identify whether
the cause is number ordering, tracking which amount belongs to which
vessel, the final wording, or several of these. A target-only flip can
itself be wrong. Neither arm got all four right in either language or
any seed.

**Next:** separate ordering from vessel tracking. Audit the training
examples for both query positions and amount reversals. Compare number
ordering without vessels against tracking which vessel has a specified
amount, before changing architecture or training again.

## Reproduction and checks

Run `.venv/bin/python scripts/immersion_response.py` with local Stage A
artifacts and original tokenizer and corpus. L3 over these files: checked
probe and endpoint hashes, score alignment, margins and summaries; all
original quantity scores replayed exactly on CPU. Each edit changes one
descriptor, is reversible, preserves familiar token IDs and passes the
quantity audit with flipped keys. An independent recount reproduced
the original outcome and direction totals. L1/L2 synthetic tests check
descriptor edits, order swaps, ties and signs. No model writes.
