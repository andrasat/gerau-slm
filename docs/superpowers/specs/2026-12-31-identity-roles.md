# SPEC-IMM-IDENTITY-ROLES — can the selector change roles?

L0 dev-only secondary screen on three frozen CURRIC endpoints (seed 0,
8192, BOS no EOS), separate from any training. Use all neither-shared
name pairs in SPEC-IMM-IDENTITY and its first value pair per language.
Both subject orders, both object assignments, both queried names. Render
four conditions with identical names and values:

1. First Stage-1 frame (positive control, same as IDENTITY).
2. Same first Stage-1 statement and repeat its verb as query.
3. Reciprocal transfers using the exact bilingual stems and prepositions
   in `reciprocal_roles.FRAMES`. Both statements use the same direction;
   query the same direction. Include both gives and gets.
4. Identical transfer evidence, reverse query direction (correct object
   comes from the other subject). Include both gives and gets.

L3 per bank: validate name and value reuse, no duplicate inputs, known
token IDs and single-token answers, both queries, reverse answer for each
change of direction. Synthetic names absent from background and actor
pools; transfer frames absent from OPEN actor templates. No claim that
individual verbs were absent. L1 hand-checked EN/ID renderings.

Count strict forced hits and unrestricted top-1 hits, complete eights
per direction and combined all-32 transfer wins per name pair. Failure
on (3) precludes attributing (4) specifically to role reversal. Even
perfect (3–4) could reflect a same-verb vs different-verb shortcut.
