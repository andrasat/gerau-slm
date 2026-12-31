# Seed 0: exploratory diagnostics

Post hoc, L0 throughout. No fitting, new selection threshold or changes to
the frozen screen. Use only local Stage 1A data. Recompute scores as sums
of continuation log probabilities, without EOS. L1 check arithmetic and
example identities, L3 check finite inventories and hashes.

Reproduce from the local seed-0 report with `.venv/bin/python scripts/immersion_diagnostics.py`.
The separate grid script below needs the saved checkpoints as well.

1. Compare correct-minus-other margins at 0/128/256/512. Separate errors
   persisting from initialization from newly wrong prompts. Within pairs
   measure direction even if neither winner changes. Report lengths separately.
2. Match family IDs across languages. Inspect domain effects, training target
   counts, token lengths and winner biases; wording and language are confounded.
3. Cross object and evidence independently in a new small physical-property
   grid using matched frames and neutral controls. Score on CPU at steps
   0 and 512. Compare changes holding object vs evidence fixed. These are
   diagnostic contrasts, not more test items or causal claims about internals.
4. Compare prefix vs primary trajectories and within-family lexical variation
   vs primary performance. A single training arm cannot identify a diversity
   effect; specify a matched follow-up without running it.

## Context sensitivity is not the same as a correct answer

For each prompt the margin is the log probability of the intended answer
minus that of the other candidate. The average of the two margins is half
the change in log odds across the contrast. Positive means the model moves
in the right direction, **not** necessarily far enough to switch winners.
These are relative preferences, not calibrated probabilities of correctness.

At step 512, 37/64 EN and 39/64 ID primary pairs moved in the expected
direction, versus 32 and 28 at initialization. Among same-winner pairs
only 26/52 EN and 28/50 ID moved that way. Median shifts across all 64
were +0.037 and +0.068 nats, well below the means (+0.232 and +0.276).
Small positive signs alone give weak evidence: even the random checkpoint
responds to wording.

| Primary prompts, 0 → 512 | Wrong → right | Right → wrong | Wrong at both | Margin improved among persistent errors | Median change |
|---|---:|---:|---:|---:|---:|
| EN | 38 | 31 | 23 | 13/23 | +0.289 |
| ID | 29 | 23 | 33 | 14/33 | −0.223 |
| EN equal-length only | 38 | 31 | 15 | 5/15 | −0.185 |
| ID equal-length only | 28 | 22 | 26 | 7/26 | −0.401 |

No consistent softening of persistent errors. The EN improvement depends
on including needs, where `thirsty` takes one extra token. All eight
English thirst errors became less one-sided but stayed wrong. Conditioning
on failure at both endpoints does not describe all prompts.

## A bilingual example: hunger versus thirst

Follow-up after inspecting the training bigrams: change only the last word
of each English primary needs prompt from `feels` to `is`, preserving the
subject, evidence and alternatives. Compare frozen steps 0 and 512.
This post-hoc intervention is not a replacement for the primary score.

The primary `after_play` prompts end in “She feels” or “Ia merasa”.
At 512, replacing a growling stomach with a dry throat changed the
`hungry` minus `thirsty` gap from +8.12 to +4.02 nats. The model still
chose `hungry`. In this example the score of `hungry` fell (−3.18 to
−7.57); `thirsty` did not rise (−11.30 to −11.59). Indonesian changed
from +1.56 to −2.55 for `lapar` minus `haus`, a correct reversal.

Across all eight needs pairs the direction was positive on 6 EN and 8 ID.
The trained model chose `hungry` on all 16 EN prompts, but `lapar` on
11/16 ID prompts. The alternatives take 3 vs 4 tokens in EN and 2 vs 2
in ID. On average, 3.21 of the 4.16 nats favoring `hungry` already arose
at the first token (` h` vs ` th`), with +0.95 from the remaining tokens.
This is not simply a penalty accumulated on the fourth token. It does not
identify the cause: word fragments have many uses, and prompts and
training contexts differ. First-token results are diagnostic only.

Each of the four needs words appeared in nine assigned training passages.
The local frames were very different: `feels hungry` 2, `feels thirsty` 0,
`is hungry` 7, `is thirsty` 9; `merasa lapar` 8 and `merasa haus` 9.
All 16 English primary prompts ended in `feels`, all 16 Indonesian ones
in `merasa`. With familiar training prefixes, English got 7/8 pairs and
Indonesian 8/8. Neither word frequency alone nor inability to produce the
longer continuation explains this pattern.

| English ending | Step | `hungry` wins /16 | Direction /8 | Both /8 | Mean gap | First-token part |
|---|---:|---:|---:|---:|---:|---:|
| feels | 0 | 16 | 0 | 0 | 9.41 | 0.43 |
| is | 0 | 16 | 0 | 0 | 10.47 | 1.23 |
| feels | 512 | 16 | 6 | 0 | 4.16 | 3.21 |
| is | 512 | 14 | 7 | 2 | 1.98 | 0.01 |

Changing one word recovered `school_recess` and `buffet_choice`. The dry
throat in `after_play` came close (+0.12) but still failed. The intervention
shows wording sensitivity; it does not show that changing training counts
will fix it.

Across 64 primary families, four succeeded in both languages, seven only
in EN, seven only in ID and 46 in neither. Physical pairs moved in the
right direction on 7/8 in **each** language, but crossed the decision
boundary on 5 EN vs 2 ID. Each physical adjective had 24 assigned exact
passages and took one token. Actions failed all eight primary pairs per
language despite 8/8 EN and 7/8 ID prefix successes. English `cut` and
`fold` each take one token, so token length cannot explain all failures.

## Object × wording intervention

Run `.venv/bin/python scripts/immersion_grid.py` for raw log odds and
summaries. Eight nouns × five cue states (none, small/deep dent, slight/deep
sinking) × two endings × two languages × two checkpoints = 320 contexts.
The two alternatives have equal token counts. Do not pool these highly
related templates into a new benchmark.

| Step 512 ending | Right direction /16 | Both correct /16 | Mean cue shift | Mean across-noun SD |
|---|---:|---:|---:|---:|
| EN `It feels` | 8 | 8 | 0.109 | 0.116 |
| EN `The [noun] feels` | 14 | 2 | 0.145 | 0.513 |
| ID `Permukaannya terasa` | 8 | 0 | 0.021 | 0.132 |
| ID `[noun] itu terasa` | 12 | 3 | 0.109 | 0.698 |

SD is calculated across objects with the cue fixed, then averaged over
the four non-neutral cues. At initialization the corresponding SDs were
0.049, 0.061, 0.100 and 0.103. Initial both-correct counts were 0, 0, 1
and 6 respectively. Not every frame improved.

With `It feels`, the small/deep dent distinction worked for all eight
objects; the sinking contrast worked for none. Repeating the noun after
the dent cue, `The ball feels` favored `firm` for both depths (+0.70,
+0.34), while `The cushion feels` favored `soft` for both (−0.82, −1.15).
Both tracked depth in the intended direction. Repeating the object
increased variation across nouns, but changing the ending also changes
position and syntax. These results show sensitivity to **both** the noun
and the wording of the cue, not a general object-only strategy.

## Variation versus repetition

For each family, take the mean word-set Jaccard distance among its four
training realizations, separately per outcome, then average both sides.
Split the eight families in each domain and language into lower and higher
halves. No midpoint ties. This measures lexical variation (including actor
names), not the number of distinct experiences.

| Group | Mean distance | Primary 0 → 512 /32 | Mean primary shift at 512 | Prefix 512 /32 |
|---|---:|---:|---:|---:|
| EN lower | 0.785 | 2 → 4 | 0.161 | 24 |
| EN higher | 0.834 | 3 → 7 | 0.302 | 20 |
| ID lower | 0.793 | 3 → 4 | 0.192 | 20 |
| ID higher | 0.837 | 2 → 7 | 0.361 | 19 |

The difference is small and concentrated. Excluding space removes the EN
endpoint advantage entirely (4 vs 4) and leaves 5 vs 4 in ID. As a
sensitivity check, dropping the opening word before recomputing distances
reduces EN to 6 vs 5. Using adjacent word pairs after that removal reduces
ID to 6 vs 5. Nor did
repetition obviously stop helping: from step 256 to 512, primary successes
rose from 5 to 11 EN and 1 to 11 ID while prefix successes rose from 26
to 44 and 22 to 39. More optimization, the learning-rate schedule and
repetition all changed together.

**Proposed, not run:** compare repeated vs varied settings at fixed budget.
Use the same families and reserve, paired initializations, optimizer, target
counts, language shares and supervised tokens. Balance sentence endings
against outcomes in both arms. Hold the number of unique settings fixed
in the repeat arm and replace repeat slots with independently authored
experiences in the varied arm. Keep objects crossed with both outcomes.
Use a new independently authored and frozen evaluation because these
examples have now informed design. Check both familiar and novel wording
and separate unfamiliar vocabulary. Do not change the approved pilot.
