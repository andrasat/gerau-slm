# Stage 1A follow-up: cue diversity and code controls

**L0, dev-only.** The [specified comparison](../superpowers/specs/2026-12-31-immersion-controls.md)
did not support a consistent benefit from varying cue assignments. The
training and scoring conventions did affect outcomes. This does not
invalidate the [original run](2026-12-31-immersion-seed-0.md), which is
unchanged. The two experiments below use **different banks**.

## 1. Repeated versus varied evidence

All six fresh Dense-Small fits used MPS float32, 512 updates × 8 × 256,
the original optimizer and schedule, ordinary packed attention, and CPU
endpoint evaluation. The two arms differed in 192 of 1,024 slots. Six
domains were unchanged background. In physical and needs, the repeat arm
paired each family with one clue per outcome across four actor/ending
frames. The varied arm rotated four clues through those same frames.
For example, the same object could be described using resistance, retained
shape or a slight indentation. This tests recombining familiar evidence,
not whether expanding the entire world or adding natural prose would help.

L3 on the [locked inputs](../../configs/immersion_controls/lock.json):
paired runs had identical starting parameters, scene IDs in each batch,
per-slot token lengths, full-round token histograms, per-ID exposures
and supervised positions (987,895 / 987,990 / 987,717 by seed).
EN text shares were 51.53–51.56%. The last incomplete round left 102,
130 and 123 token-count substitutions respectively (half L1 histogram
distance), not a difference in total positions. The independent bank
contains 32 new-wording pairs, 32 shared training-prefix pairs, and
16 reserved applications. No primary prompt had an unseen word form.

**Primary, both prompts correct.** Original summed log probabilities,
without BOS. The shift is the mean correct-minus-other log score over
prompts, in nats. Positive shift need not mean both winners were right.

| Seed | Repeat EN + ID | Vary EN + ID | Difference /32 | Shift repeat → vary |
|---|---:|---:|---:|---:|
| 0 | 9 + 4 | 8 + 8 | +3 | 1.420 → 1.954 |
| 1 | 11 + 9 | 8 + 7 | −5 | 2.274 → 1.492 |
| 2 | 12 + 9 | 8 + 8 | −5 | 2.285 → 2.203 |

Aggregate repeat 54/96 vs vary 47/96. EN physical accounts for most of
the difference (13 vs 5 of 24); EN needs 19 vs 19, ID physical 6 vs 6,
ID needs 16 vs 17. The 96 observations reuse 32 questions; do not treat
them as 96 independent trials. With BOS the primary totals were 50 vs 46.
Both arms got all shared prefixes right under either convention.

Reserved applications: repeat 21/48 vs vary 22/48 (with BOS 19 vs 22).
Only two reserved pairs per seed had fully familiar word forms: 6/6 vs
5/6 correct without BOS, leaving 15/42 vs 17/42 with unseen words.
All reserved pairs had at least one unseen BPE token. These small, mixed
results do not establish that either strategy wins generally.

## 2. Original seed-0 bank: learning versus measurement

The original training loop shifts each scene independently with a BOS
input and EOS target. Padding is ignored, but the causal mask does not
reset at a BOS. A later scene can attend to earlier ones. The isolated
replay splits those same segments into separate sequences within each
optimizer update. Separately, the original scorer omits BOS; the BOS
column below is an inference-only change to the same saved weights.

| Training | Scoring | New wording EN, ID /64 | Prefix EN, ID /64 | Transfer EN, ID /32 |
|---|---|---:|---:|---:|
| Packed | Original | 11, 11 | 44, 39 | 4, 2 |
| Packed | BOS | 10, 14 | 56, 55 | 2, 3 |
| Isolated | Original | 15, 15 | 59, 61 | 3, 6 |
| Isolated | BOS | 15, 19 | 61, 62 | 6, 6 |

Same starting parameters, order, 30,015 scenes, 979,416 supervised tokens,
512 updates, optimizer and precision. Isolation used 1,618,944 compute
slots vs 1,048,576 packed due to extra ignored padding; not a matched
compute comparison. Positions, tensor shapes and floating-point trajectories
can also change. One seed suggests an effect, not a reliable effect size.
Under original scoring EN needs improved 0→3 while ID needs fell 5→3.
Do not apply the pilot's screening rule retroactively to this replay.

## 3. Logic and token checks

- **L3, original finite schedule:** reconstructed all input/target shifts,
  EOS and padding positions, exposure counts and learning rates. Independent
  teacher-forced scoring using truncated inputs reproduced the saved 1,280
  endpoint continuation scores within 1e-4. No label or off-by-one error
  found. **L1/L2:** 179 targeted tests passed, including generated isolation
  invariants. These checks are not proof of general correctness.
- **L0:** The original training texts used 2,510 token IDs. Despite familiar
  word forms, 68/128 primary and 54/64 reserved pairs contained unseen
  token IDs. Leading spaces and sentence position can change segmentation.
  Both new curriculum arms used the same 2,246 IDs; 11/32 primary pairs
  had unseen IDs (1 EN, 10 ID). This complicates language comparisons.
- Input and output weights are tied. The output softmax can update rows
  never used as input. The 9,487 unused non-special rows had mean norm
  0.320→1.777 and mean cosine to their centroid 0.010→0.990. Temporarily
  substituting their original input vectors only changed 15 primary and
  13 transfer prompt winners. Affected pair successes fell 11→8 and 4→3.
  Covered prompts were unchanged. This is sensitivity, not evidence that
  resetting or pruning embeddings helps.
- In the original primary and transfer bank, the shorter continuation won
  46/48 unequal-length prompts. Summed log likelihood measures the whole
  continuation; length and word identity are confounded. Keep the frozen
  metric, show signed shifts and equal-length slices alongside it.

**Next decision:** replicate isolated versus packed attention across seeds
before adopting a change. A block-diagonal mask at fixed shape would better
isolate cross-scene context. Audit BPE coverage before freezing the next
bank. No change to canonical model, tokenizer or primary scoring proposed here.

## Reproduction

Requires the original local seed-0 files and tokenizer. On a clean output
directory, run with `.venv/bin/python`:

```sh
python scripts/immersion_controls.py baseline
python scripts/immersion_controls.py isolated --device mps
python scripts/immersion_recombine.py --freeze
for seed in 0 1 2; do
  for arm in repeat vary; do
    python scripts/immersion_controls.py "$arm" --seed "$seed" --device mps
  done
done
python scripts/immersion_token_check.py
python -m pytest -q tests/spec_immersion*.py tests/spec_train.py tests/spec_model.py tests/spec_language_probe.py
```

Outputs under `artifacts/immersion_controls/` include `baseline.json`,
the two training manifests, paired bank, and per-fit `training.json`,
`scores.json` and checkpoints. Do not overwrite completed runs.
