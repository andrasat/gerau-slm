# Local word order versus actor–object recall

[Diagnostic specification](../superpowers/specs/2026-12-31-order-and-recall.md)
following the [quantity component checks](2026-12-31-quantity-components.md).
Exploratory L0, dev-only, CPU scoring at step 512. No fitting or changes to
Stage A checkpoints, tokenizer, or frozen assessments.

**Summary:** Both Stage A arms strongly preferred ordinary local word order
in both languages — including opposite English adjective–noun (`94/96`
standard, `88/96` blocked) and Indonesian noun–adjective (`88/96` standard,
`82/96` blocked) order, where an add-one training word bigram scored only
`4/32` (`2` ties) in Indonesian. On the exact same checkpoints, single-actor
object restatement (`7/96` standard, `8/96` blocked) and two-actor binding
(`0/96` four-way in both arms) failed just like single-amount restatement.
Weak in-context restatement is not specific to numbers.

## Preflight and baseline — L3 finite inventory

Using the locked 1,024-passage corpus and 12k tokenizer, L3 preflight caught
one exact training collision with the initial actor list (`Adit menuang air.`).
Replacing `Adit` with `Dimas` (6 EN and 6 ID training passages, familiar words
and BPE IDs) passed all L3 checks in both languages: 32 verb-order and 32
color-order pairs per language, equal token multisets across each contrast,
zero complete contrast or recall sentences in training, 16 balanced recall sets
per language, and single-token lossless boundaries for all object options.

| Language | Seen adjacency (`verb` / `color`, /32) | Word bigram wins (`verb` / `color`, /32) | Bigram ties (`verb` / `color`) |
|---|---:|---:|---:|
| EN | 32 / 4 | 32 / 32 | 0 / 0 |
| ID | 16 / 8 | 28 / 4 | 4 / 2 |

For `verb`, seen adjacency checks `(verb, "the")` in EN and `(verb, noun)` in
ID; for `color`, it checks `(color, noun)` in EN and `(noun, color)` in ID.
In English, word bigrams solve all 64 contrasts (`the + color` and `noun + .`
carry unseen color–noun pairs). In Indonesian, unseen `(noun, color)` pairs
lose to the higher `noun + .` bigram count, leaving the bigram at `4/32`
(`2` ties) on `color`.

## Local word order — L0, dev-only

Strict wins out of 32 per seed (`seeds 0 / 1 / 2`), BOS through final period,
no EOS. Zero ties across all 768 contrast evaluations.

| Contrast | Standard EN (0/1/2; total /96) | Standard ID (0/1/2; total /96) | Blocked EN (0/1/2; total /96) | Blocked ID (0/1/2; total /96) |
|---|---:|---:|---:|---:|
| SVO vs SOV (`verb`) | 31 / 32 / 32 (95) | 32 / 31 / 32 (95) | 29 / 29 / 29 (87) | 30 / 30 / 30 (90) |
| Modifier order (`color`) | 30 / 32 / 32 (94) | 30 / 32 / 26 (88) | 31 / 31 / 26 (88) | 31 / 26 / 25 (82) |

Both arms generalize reversed EN adjective–noun versus ID noun–adjective order
to unseen modifier–noun combinations well beyond the local word bigram baseline
in Indonesian (`88/96` standard, `82/96` blocked vs `4/32` bigram). Standard
attention slightly led blocked attention on both order contrasts across seeds.
These are ordinary reading preferences on fixed frames, not general
grammaticality benchmarks.

## Actor–object recall — L0, dev-only

16 sets per language per seed (`48` per language per arm; `96` pooled across
languages and seeds; repeated frames across seeds are not independent items).
Zero ties on all 1,152 recall prompts.

| Measure (pooled /96 sets; prompts /192) | Standard | Blocked |
|---|---:|---:|
| Single-actor both correct (`/96`) | 7 | 8 |
| Single-actor individual correct (`/192`) | 99 | 99 |
| Single-actor positive direction (`/96`) | 62 | 64 |
| Single-actor constant choice (`/96`) | 85 | 83 |
| Two-actor first-actor both correct (`/96`) | 2 | 3 |
| Two-actor second-actor both correct (`/96`) | 1 | 2 |
| Two-actor all four correct (`/96`) | 0 | 0 |
| Two-actor individual correct (`first` / `second`, `/192`) | 95 / 95 | 95 / 95 |
| Two-actor positive direction (`first` / `second`, `/96`) | 45 / 51 | 60 / 37 |
| Two-actor constant choice across all 4 prompts (`/96`) | 84 | 75 |

Per-language and per-seed breakdown (`seeds 0 / 1 / 2`, each `/16` sets):

| Arm & language | `single` (/16) | `single_pos` (/16) | `first` (/16) | `second` (/16) | `four` (/16) | `constant` (/16) |
|---|---:|---:|---:|---:|---:|---:|
| Standard EN | 1 / 4 / 2 | 9 / 11 / 8 | 0 / 1 / 1 | 0 / 1 / 0 | 0 / 0 / 0 | 13 / 11 / 14 |
| Standard ID | 0 / 0 / 0 | 9 / 13 / 12 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 14 / 16 / 16 |
| Blocked EN | 3 / 0 / 1 | 11 / 7 / 12 | 0 / 0 / 2 | 0 / 0 / 1 | 0 / 0 / 0 | 11 / 11 / 13 |
| Blocked ID | 1 / 3 / 0 | 12 / 14 / 8 | 1 / 0 / 0 | 0 / 1 / 0 | 0 / 0 / 0 | 15 / 11 / 14 |

Even for a single immediately preceding sentence with no competing actor and no
numbers, the models chose the same noun regardless of the stated object on
`85/96` standard and `83/96` blocked pairs (`51.6%` prompt accuracy). Positive
direction (`62/96` and `64/96` single-actor pairs) shows a weak shift toward
the stated noun that rarely overcomes static object preference.

## Implication

1. **Weak in-context restatement is general, not numerical.** The Stage A
   models already acquired reliable bilingual word-order regularities (where
   thousands of varied training sentences reinforce SVO and EN/ID modifier
   order), yet fail single-sentence object copying and two-actor binding just
   as they failed single-amount restatement and two-vessel retrieval.
2. **Do not blame arithmetic or jump to an architecture change.** The 1,024
   immersion narratives rarely ask the model to restate a just-mentioned entity
   or bind competing actor–attribute pairs across sentences.
3. **Next discriminating test:** compare matched restatement/binding exposure
   (generalizing across names, objects/amounts, and novel wording) against a
   control with equal word exposure, or test representation capacity
   ([Roadmap B](../2026-12-31-learning-foundation-roadmap.md)) before altering
   the model.

## Reproduction

With the local Stage A files, run `.venv/bin/python scripts/immersion_order_recall.py`.
L1/L2 synthetic tests (`tests/spec_immersion_order_recall.py` and
`tests/spec_immersion_bigram.py`): 14 passed. An independent log-softmax forward
pass on `standard_0` (EN and ID) reproduced `verb`, `color`, `single`, `first`,
and `second` counts exactly.
