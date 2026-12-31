# Stage 1A review inputs

The [SPEC-IMM-1A](../../docs/superpowers/specs/2026-12-30-stage1a-synthetic-immersion.md)
pilot used original AI-assisted synthetic material, not downloaded passages
or recipe splits. Approval to run the local experiments did not clear the
texts for redistribution. Only the family inventory, hashes and documentation
are published here. Do not treat the material as human-written text.

To reproduce the experiments, restore the authorized local `en.json`,
`id.json`, `scenes/` and `probes/` under this directory, and `cues.json`
and `probes.json` under `configs/immersion_controls/`. Check the files
against `pilot_lock.json` and `../immersion_controls/lock.json`. A public
checkout alone can run fixture tests, not reproduce the full training runs.

`families.json` assigns each application to one domain and partition. The
first `everyday` and `food` entries in each domain are the review fixtures.
Keep their order stable. The remaining training entries also have scenes.
`transfer_everyday` and `transfer_food` are reserved: do not write their
stories into the training corpus in either language. Check semantic overlap
as well as literal IDs before freezing the full inventory.

`en.json` and `id.json` are parallel by family and outcome, not translation.
`a` and `b` correspond to the two `contrast` labels in order. Labels, actor
metadata and pair order are review aids. They must not be appended to text
or used to sequence the training stream. The review sample intentionally
weights both settings equally; the full plan weights food 5:3.

### Expansion and review status

The user accepted the sample for expansion: realistic, simple and useful,
with a somewhat textbook-like Indonesian register appropriate for this
controlled stage. The expanded corpus was subsequently accepted. See the
[assessment review](../../docs/reviews/2026-12-31-immersion-assessments.md)
for post-review edits and outstanding checks. `probes/` contains assessment
prompts only; never pack these into the training stream. Keep the
reviewed inputs unchanged. In `scenes/<domain>.json`, a `null` first slot
refers back to those inputs. The other slots vary the perspective, from a
named association to sensory clues, behavior and implied consequences.
The [expansion contract](../../docs/superpowers/specs/2026-12-30-stage1a-synthetic-immersion.md#sample-decision-and-expansion-contract)
defines order and scope. Record edits in the inputs, not generated artifacts.

For `after_play`, check that **both languages** include asking for something
and consuming something across the four pairs. Do not force each sentence
to match across languages. Seeking a snack can suggest hunger, but is not
proof of it; such examples are exposure, not unambiguous test questions.

**Prefix-control caution:** do not automatically turn every explicit scene
into a scored prefix. For example, both original English `after_play` stories
are identical up to “and is …”. No model can select opposite answers to
identical prompts. Keep the approved prose as exposure. Before freezing the
probe bank, select prefixes with distinct evidence and the same alternatives
for both sides; use other realizations where needed. If none qualify, flag
the family for a new realization before fitting. Do not drop it silently.

This first realization usually names the property to provide vocabulary
exposure. For later realizations also show consequences without naming the
property, in both directions of a contrast. Do not let one fixed sentence
position predict the property. In held-out assessment, avoid direct answer
echoes. Different cooking methods (baking vs steaming an apple) are fine if
the same relationship holds. Shared actions across settings are intentional;
check that reserved scenes require a new application, not a renamed actor.

### Review decisions

Run `.venv/bin/python scripts/immersion_sample.py --report docs/reviews/2026-12-30-immersion-sample.md`
from the repository root after editing the JSON. The detailed local audit
is `artifacts/immersion_1a/sample.json`.

- Can a reader tell **which object or person** changes or is compared?
  For quantity, follow the same container in both stories. For time, follow
  the same person or action. For needs, check that the response is a choice,
  not a claim that hunger and thirst cannot coexist.
- Does each language describe the intended relation naturally? The same
  result can be expressed with a different actor, setting detail or sequence.
- Would the contrast still work if names and incidental details changed?
  Similar wording within a pair may be deliberate. Repeated text across
  unrelated families needs investigation.
- Record requested edits by family, language and side (e.g. `apple_slice`,
  `id`, `b`). Re-render after edits. No automatic sample check replaces
  human review or the full-corpus exposure and assessment audits.
