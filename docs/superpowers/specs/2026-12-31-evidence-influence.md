# SPEC-IMM-EI — how much can evidence move the answer?

Independent of balanced-order training. Use all 104 original SPEC-IMM-R
held-out single pairs (52 per language) and its six 512-step endpoints.
The original scores are known. No fitting, filtering or threshold tuning.
These are template completions; some queries are not logically entailed.

For each fixed query Q and options A/B, change only the stated answer
within each pair. E is the original evidence sentence. D substitutes the
other entity from the same set in E, leaving Q untouched. D is a cue,
not a valid answer key. F is "A door is open." / "Pintu itu terbuka."
Use bare Q and F Q as reference preferences, then E Q, D Q, E E Q,
D D Q, F E Q and E F Q. The last two move the filler, matching words,
not necessarily BPE positions. Repetition vs F E also changes length.

L3 check bank and checkpoint hashes, entity substitutions, one-token
options, context length, original pair wins against saved scores. Report
collisions of options with entity words and unseen prompt IDs separately;
do not silently remove affected cases. L1 fixtures check sign convention,
swaps, ties, construction and decomposition.

L0 dev-only CPU, BOS. Let a and b be log odds A vs B after stating A or B.
Half-difference (a−b)/2 measures movement toward the cue; midpoint (a+b)/2
is residual preference, not necessarily the no-evidence preference. A pair
wins iff movement exceeds absolute midpoint. Report pair wins, movement,
absolute preferences, agreement with neutral winner when not flipping,
and how often repetition rescues or loses a pair. Compare E vs D and
F E vs E F within seed. Report language and cooking slices. An unmatched
cue moving scores does not establish use of a fact; template effects,
tokenization and positional changes limit causal interpretation.

Post-hoc after first pass: subtract the F Q log odds from both a and b
without tuning a multiplier. Count resulting cue-following pairs on E
and D. This is a diagnostic, not a deployed correction. Also split
F E versus E F by equal total BPE lengths, as 54/104 lengths differed.

The length-matched subset did not reproduce the pooled gap pattern.
Additional sensitivity check: prepend F to both orders (F F E Q vs
F E F Q) to hold initial tokenization fixed; require identical BPE
multisets per comparison. This still moves the filler and repeats it.
