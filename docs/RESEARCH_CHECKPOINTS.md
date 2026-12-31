# Gerau research checkpoints

Keep a checkpoint when an experiment changes a decision, rules out an
explanation, exposes a measurement problem or establishes a reusable
baseline. A null result qualifies. Record the question, evidence, limit,
decision and next discriminating test. Do not require a surprising result.

## 2026-12-31 — can Gerau use familiar information in a new sentence?

**Status:** useful diagnostic progress, weak generalization. All outcomes
below are L0, dev-only. They do not settle the [original question](superpowers/specs/2026-12-20-cooking-slm-design.md)
of recall quality, footprint and latency on the target CPU.

| Evidence | What changed |
|---|---|
| [Six-variant synthetic comparison](experiments/2026-12-30-step7-synthetic-dev-results.md) and [retrieval controls](experiments/2026-12-30-rag-ladder-diagnostic.md) | No clear learned-routing advantage. Even providing the answer in context did not reliably yield the right generation. Separate access to information from using it. |
| [Immersion controls](experiments/2026-12-31-immersion-controls.md) · `a5d6b3f` | Recombining clues helped one seed and hurt two. Word familiarity did not guarantee token coverage. Check token IDs and boundaries before attributing errors to curriculum. |
| [Matched story boundaries](experiments/2026-12-31-stage-a-packed-attention.md) · `c67f7be` | Blocking raised familiar recall but changed fresh pair wins by +7, +10, 0. Keep standard attention: the predeclared screen required three gains. |
| [Response and vessel swaps](experiments/2026-12-31-stage-a-response-diagnostics.md) · `3d10f0c` | More correct reversals came with more backwards reversals. Neither arm solved all four variants in any quantity set. Separate copying, binding and ordering. |
| [Quantity components](experiments/2026-12-31-quantity-components.md) | Both arms scored 66/66 on exact training prefixes but near 50% on single-amount restatement. Only one English training pair and no Indonesian pair explicitly compared two stated counts. The evidence does not isolate an architectural defect. |
| [Local word order vs actor–object recall](experiments/2026-12-31-order-and-recall.md) | Both arms learned bilingual SVO (190/192 std, 177/192 blk) and reversed EN Adj-N vs ID N-Adj order (88/96 std, 82/96 blk in ID vs 4/32 word bigram), yet failed non-numerical single-actor restatement (7/96, 8/96) and two-actor binding (0/96 four-way). Weak restatement is general, not numerical. |
| [Matched restatement & binding control](experiments/2026-12-31-restatement-binding.md) · `af3c126` | Screen failed (`+3, −4, −1` on `/208` held-out two-entity pairs; `0/312` four-way in both arms). Post-hoc training check exposed the root cause: at 512 steps (~22% share, 12k vocab), `bind` only reached `52.1%`/`52.9%` even on its own reversible two-entity training slots (while starting to separate on single-entity slots at `69.3%`/`67.9%`). |
| [Reversible-binding acquisition threshold](experiments/2026-12-31-acquisition-threshold.md) · `28b5d8a` | Extending to 2,048 steps drove **all four** seed-0 arms (`control`, `bind`, `bind_active_vocab`, `bind_dense`) to `144/144` (`72/72` pairs, `nll=0.002–0.016`) on two-entity training slots, ruling out unused-vocab drag (`0.00000` drift) as the copying blocker — yet held-out four-way transfer stayed `0/104`. Swapping `S1 ↔ S2` collapsed all four arms from `144/144` to `13–24/144` (`83–91%` backwards), proving gradient descent exploited a **fixed mention-order shortcut** (`entity → slot 1/2`) instead of content-addressed identity matching. |
| [Shortcut-free balanced-order binding](experiments/2026-12-31-balanced-binding.md) · `61f0f3b` | Closing the mention-order shortcut kept `control_bal_2048` flat at chance (`293/576`, `3/144` four-way) while both `bind` arms reached `256/256` (`64/64` four-way = `100%`) on order-balanced `two_object` training sets (`468/576` & `442/576` overall). Yet recombining the **exact same 8 training actors and 8 training objects** into unseen pairs collapsed both `bind` arms back to chance (`2/32` and `0/32` four-way, `0/104` held-out four-way), proving **finite-exemplar string memorization** (~80× repeats of 576 passages) beat general algorithm discovery. |
| [Zero-repeat combinatorial binding stream](experiments/2026-12-31-nonrepeating-binding-stream.md) | Training on `75,269` unique, zero-repeat balanced scenes (50/50 with Stage 1A) produced **100.0% Phase-1 set-copying** on unseen stream sets (`128/128` exact top-2 = `{v1, v2}`, `93.0%–98.3%` softmax mass out of 12,000 tokens, NLL `9.45 → 0.82`), yet **Phase-2 key–value symmetry breaking** below `ln(2)=0.693` did not fire by step 2,048 (`132/256`, `0/64` four-way). Mass on held-out objects in identical frames (`familiar_object`) was only `0.05%–0.79%`, proving a 24-noun target pool builds a **rank-24 subspace copier** rather than token-agnostic identity copying. |

**Next decision:** test directly what breaks the `ln(2)` symmetry barrier
into **Phase-2 key–value binding** and **token-agnostic copying** in
`Dense-Small` — isolating (a) post-plateau horizon/LR and single-token vs
2-token entity keys (testing whether multi-token key composition or step
count past the `ln(2)` plateau blocks Phase 2), and (b) open-vocabulary
target diversity (hundreds of copy targets vs 24 fixed nouns) before touching
architecture.

## Local evidence to retain

Keep the [Stage A input lock](../configs/immersion_stage_a_lock.json),
authorized local inputs, tokenizer, `probes.json`, `decision.json`, and
each run's `training.json`, `scores.json` and weights under
`artifacts/immersion_stage_a/`. The six endpoint SHA-256 values below
matched both metadata files (L3 over these files). Hashes identify files;
they are not backups. Keep restricted text and weights out of public Git.

| Run | `step_512.pt` SHA-256 |
|---|---|
| standard_0 | `31fb9a22413530eda0c7f2da2317ac691d2e7a82d4b1647e486e4ad3b5a96b46` |
| blocked_0 | `5fecd2d52ea67077c3b6f85f295532eb8ffae4d533f53c9ff40c222ca513728f` |
| standard_1 | `d7e379aa2ec648118e10bf058c7f3882ea08a09d1cccc08ff88df7126ac9c8af` |
| blocked_1 | `f0186047443488e0a7c7039942c3c9675d2e0ab1523347e524fb1de38de29c93` |
| standard_2 | `16fe32ea50657c485cd06f7ad7cd5e57496e731662c059607d21e99b3a390ecd` |
| blocked_2 | `6b52abd634a882e10862e4ad22f4e2dcca27d94df20bd5fc5c120ee01ecfc77d` |
