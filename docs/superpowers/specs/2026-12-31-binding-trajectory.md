# SPEC-IMM-TRAJ — acquisition before transfer

Exploratory L0 dev-only, read-only on SPEC-IMM-R at `af3c126`. Endpoint
results known. Both arms and all three seeds at 0, 128, 256 and 512 only.
Do not train, alter the primary screen, select a best step or infer what
happens between snapshots. BOS, isolated prompts, CPU next-token log
probabilities. Ties fail. Compare:

1. Shared background exact-prefix quantity control from IMM-Q (not a
   pure memorization test).
2. Same 288 bind prompts for both arms. These are training examples for
   bind, not generally for control. Separate objects/amounts and single/two.
3. Original held-out primary bank, single vs two, including cooking.

Score opposite assignments in pairs; two targets make a four. Report
hits, pairs, fours, and whether both targets' signed margins sum positive
**separately** across assignments. This last measure cancels a fixed
answer bias but can reward tiny movements. Also track mean signed margin,
mean absolute margin on errors (binary log odds, not calibration), and
mean full-vocabulary target NLL. Split by language and seed. Look for
reproducible changes across seeds, not just pooled endpoint differences.

L3: verify corpus, bank, training checkpoint hashes and step IDs; identical
paired initial predictions; check assignment and target balance, token
boundaries, endpoint reproduction vs published slot hits and saved
held-out counts. L1 fixtures for scoring including ties and directional
movement without correct choices. Keep generated per-item data local.

Post-hoc after seeing 23/216 training pairs but no fours at 512: on
two-entity groups count first vs second target wins, backwards pairs,
and joint directions. A positive first but negative second pair sum is
consistent with moving toward the first mention regardless of query;
the reverse is consistent with the last mention. This cannot establish
the model's algorithm. Repeat on both arms and held-out groups.
