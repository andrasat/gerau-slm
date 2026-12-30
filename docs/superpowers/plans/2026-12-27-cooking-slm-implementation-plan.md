# Cooking SLM — step-by-step implementation plan

Date: 2026-12-27
Status: approved 2026-12-27 with review amendments (decision record in §6); not committed yet
Companion design: `docs/superpowers/specs/2026-12-20-cooking-slm-design.md` (approved 2026-12-26)
Working rules: `AGENTS.md`; swarm setup: `docs/OPENCODE_SWARM.md`

This plan turns the approved design into concrete defaults, build steps, and acceptance checks. Defaults below were user-approved 2026-12-27; the **[confirm]** markers are resolved except for the explicitly deferred decisions listed in §6.

## 0. How work will run

- The strong-reasoning `orchestrator` plans, splits work, delegates, verifies, reviews, and integrates.
- Cheap `implementer` workers do scoped tasks; `verifier` runs checks read-only; `reviewer` reviews non-trivial changes; `explore` does reconnaissance.
- Every step ends with a short report: what changed, evidence/commands, unresolved issues. User approves moving on and approves commits, pushes, dataset downloads, and dependency installation.
- **Dev machine:** M4 Pro, macOS arm64, Python 3.13.9. Use for implementation/correctness/smoke runs. **Target machine:** Ryzen 5 3600, 32 GB, RX 5600 XT, Python 3.12, CPU-first. All code stays Python 3.12-compatible; authoritative speed/latency/quantization numbers come from the target machine.
- Start with synthetic tasks; do not download datasets until Step 4 and license review. Do not change the canonical design silently; record decisions in `docs/`.

---

## 1. Proposed technical defaults

### 1.1 Repository layout (incremental; create only as needed)

```text
configs/                     # JSON model/train/task configs, data registry
src/slm/
  config.py                  # dataclasses + validation + param count helpers
  tokenizer.py               # byte fallback + byte-level BPE
  model.py                   # causal transformer, KV cache, routed FFN
  routing.py                 # learned/hash/random gates, aux loss
  data.py                    # synthetic generator, splits, packing, SFT sets
  train.py                   # pretraining + SFT loops
  eval.py                    # cloze/log-prob and short-answer QA
  rag.py                     # BM25 index/retrieval + RAG prompts
  bench.py                   # throughput/latency benchmark
scripts/                     # param_count, overfit test, train/eval/bench entrypoints
tests/                       # example-based tests (test_*.py) + property suites (spec_*.py, see 1.7)
native/                      # C inference core (see 1.8): freestanding core, platform builds, C tests
blood/                       # optional Blood-language taste module (non-critical, see 1.8)
docs/experiments/            # results, run manifests, decisions
docs/datasets.md             # license registry + split hashes (no raw data committed)
data/                        # gitignored raw/processed data and indexes
artifacts/                   # gitignored checkpoints, logs, benchmark outputs
```

### 1.2 Model architecture defaults **[confirm]**

- Decoder-only causal Transformer, pre-norm **RMSNorm**, no biases, **RoPE** positions (no positional embedding table), **GELU** FFN, tied token embedding/LM head, dropout 0.0.
- Width `d_model=256`, `heads=8`, `head_dim=32`, context `256` tokens, vocab default `12,000` (final vocab set after tokenizer Step 4; check parameter range 8k–16k).
- Dense-Small: `L=6`, dense FFN hidden `1024` (`4×d`).
- Dense-Large: `L=10`, dense FFN hidden `1024`.
- Routed: `L=6`; layers `0–1` dense FFN, layers `2–5` (0-based, middle-to-late) routed FFN; `K=5` experts per routed layer, each expert hidden `512` (`2×d`); learned top-k with `top_k=2`, renormalized softmax over selected experts, load-balancing aux loss.
  - `top_k=2` chosen to avoid the zero-gradient top-1 gate trap. Each expert is half a dense FFN, so top-2 active FFN parameters equal one dense FFN.
- Provisional parameter counts (tied embedding `12,000×256 = 3,072,000`):

| Variant | Non-embedding params | Embedding/tied head | Total params | Notes |
| --- | ---: | ---: | ---: | --- |
| Dense-Small | 4,721,920 | 3,072,000 | 7,793,920 | equal-active reference |
| Dense-Large | 7,869,696 | 3,072,000 | 10,941,696 | equal-total reference |
| Routed (stored) | 7,872,768 | 3,072,000 | 10,944,768 | +0.04% non-emb vs Dense-Large |
| Routed (active/token) | 4,727,040 | — | — | +0.11% non-emb vs Dense-Small (router params) |

- Router params: `4 routed layers × (256×5) = 5,120`, counted in routed active/stored counts.
- Parameter-match check: report exact counts and require ≤0.2% mismatch on matched budgets; note that learned router introduces the small +0.11% active difference (accepted). For hash/random controls, do not carry dead frozen router parameters: report the resulting −5,120 non-embedding stored/active difference (0.07%) explicitly in the results table.
- If final vocab/tokenizer choice changes embedding params, regenerate this table with `scripts/param_count.py` before training.

### 1.3 Routing defaults **[confirm]**

- Learned router: `h_t → logits = h_t W_r` (no bias), softmax over `K`, select top-2, renormalize selected gates; expert outputs weighted by gates and added to residual. No token dropping/capacity factor. Load-balance auxiliary loss (Switch-style) with coefficient `0.01`, added to LM loss.
- Hash router: deterministic token-ID hash (fixed per-run salt) choosing 2 of K experts; uniform `0.5` gate weights; no aux loss; no parameter updates.
- Random router: uniform random 2 distinct experts per token per forward, reproducible with a run-seeded generator; uniform `0.5` gate weights; no aux loss.
- All routed controls share the same trunk/expert sizes and per-seed expert initialization; compare routing rule only.
- Instrument per layer/token: routing histogram, usage entropy, effective expert count, per-language/topic distributions, and expert-ablation effect.

### 1.4 Training defaults **[confirm]**

- Pretraining objective: next-token cross-entropy on packed fixed-length sequences (`256` tokens; concatenate with EOS markers; no padding loss).
- Optimizer: AdamW, betas `(0.9, 0.95)`, eps `1e-8`, weight decay `0.1` on matrices (`0` on norms/embedding if easy to separate), gradient clip `1.0`, fp32 on CPU, deterministic seeds.
- LR schedule: linear warmup 5% of steps (capped at 200), cosine decay to 10% of peak. Pretraining LR grid **decided at Step 3** from observed smoke-run loss-curve stability, candidate points `{3e-4, 6e-4, 1e-3, 3e-3}`; same number of tuning trials per variant, tuned on seed 0, chosen once per variant, then final seeds `{0, 1, 2}`. SFT LR grid `{1e-4, 3e-4, 1e-3}` with matched trial budget and the same tuning-seed rule.
- Effective batch: `2,048` tokens (8 sequences × 256); micro-batch may be reduced only if memory forces, with gradient accumulation keeping the effective batch fixed.
- Synthetic pretraining: fixed **4M tokens** per run (fact-bearing stream at controlled exposure plus fact-neutral bilingual recipe filler so all variants see equal tokens).
- Natural pretraining: fixed **10M tokens** per run (increase only if a quality pilot — held-out language loss still improving at budget end — justifies it, and the same increased budget is then used everywhere); recipe/general mix initial target 80/20, EN/ID 50/50 by tokens, adjusted from measured token proportions; report actual counts.
- SFT: fixed Q&A set; 2 epochs; identical examples/updates across dense/routed neural variants; prefix/LM loss on answers only (mask prompt tokens) or fixed full-sequence loss chosen once and used everywhere; record exact token/update counts.
- Logging per run: config, git commit, seed, tokenizer/split hashes, hardware, LR/step/token counts, wall time, losses, checkpoint hashes, eval JSONL. Reproducible rerun on same seed must agree within tolerance.

### 1.5 Speed and latency targets **[confirm]**

Provisional target on the **Ryzen 5 3600** machine, batch 1, greedy decode, static pre-allocated KV cache, fp32/int8 path recorded:
- Decode throughput: **≥100 tokens/s** median at the selected thread count (pilot sweeps `{4, 6, 12}` threads; report all; main target at 6 threads, with 12-thread result reported).
- TTFT: **≤0.5 s** for a ≤256-token prompt.
- End-to-end QA latency (retrieval + prefill + 32 generated tokens): **≤1.0 s p50, ≤1.5 s p95** on target.
- Benchmark protocol constants: prompt lengths `{64, 128, 256}`; decode length `100` tokens for throughput; warm-up 5 runs, 20 measured runs; report median/p95, RSS, serialized weight bytes, KV-cache bytes; RAG adds document + index + embedder bytes.
- Primary engine for the 100 tok/s target is the **C inference core** (`native/`, §1.8); PyTorch remains the reference implementation and differential baseline, with its numbers reported alongside. Android/embedded/WASM builds are required to *work* (build + run + pass parity vectors), but per-device tok/s targets are set later once concrete devices are named — they are not part of the 100 tok/s gate.
- Quantization quality gate: int8 path must stay within **1.0 percentage point** absolute on the dev primary factual metric and within 2% relative on language loss vs fp32 of the same checkpoint. The quantization decision is **global across internal variants**: if any variant fails the gate, report matched fp32 for all internal variants (optionally also matched int8 for passing variants, clearly labeled). Never compare a quantized variant against an fp32 variant.
- These are targets, not claims. Step 2 pilot measures reality; architecture/quantization may be adjusted before Step 8 final benchmark. Dev-Mac timings are always labeled dev-only.

### 1.6 Evaluation and statistics defaults **[confirm]**

- Primary metric: exact/unit-normalized short-answer accuracy; also report chance and oracle ceiling where defined. Bits/fact above chance = `log2(1/chance) × max(0, (acc − chance)/(1 − chance))` is reported **only on the synthetic task**, with chance defined per fact type as `1/|answer pool|` (committed generator config) and averaged over fact types; bytes-per-stored-fact likewise synthetic-only, defined as serialized non-embedding weight bytes ÷ stored-fact count. Neither is reported for natural data (design rule).
- Cloze/log-prob probes use identical prompts pre- and post-SFT; generative QA is post-SFT. Report EN and ID separately and cross-lingual pairs.
- Split discipline: Train+SFT / Seen-only (dev_seen, test_seen) / Unseen (dev_unseen, test_unseen). Never train on eval items/templates; keep final test sealed until decisions are done.
- Bootstrap: 2,000 item-level resamples within each seed for paired differences/CIs; report per-seed results, mean across seeds, and between-seed SD separately; never pool seeds as iid items.
- Eval-size pilot: synthetic provisional sizes below target 95% CI half-width ≤2.5 pp overall and ≤3.5 pp per language. Note the margin is essentially zero at worst-case p=0.5 (1,600 items → 2.45 pp / 3.46 pp): define item exclusions up front (none post-hoc except documented generation errors), check sensitivity to within-dish fact clustering, and increase test size after the pilot variance check if needed. Record final sizes before touching the final test.
- Secondary open-ended natural slice (whether to use it at all is decided at Step 7): if used — handwritten bilingual items, user review incl. Indonesian check, rubric, blind judge with model identity and item order hidden/randomized, validated against human labels on a sample of ≥100 items with a stated agreement threshold (e.g., Cohen's κ ≥ 0.6) plus user spot review; never used for primary architecture decisions.

### 1.7 Verification strategy — spec-first, property-based (adopted 2026-12-27)

Replaces the write-code-then-test cycle. Every module gets a spec before implementation, and every claim carries a mandatory verification level:

- **L3 — decidable/exhaustive:** complete check over a finite domain (set identities, exact integer accounting, exhaustive small-case enumeration). Label: "exhaustively checked over ⟨domain⟩".
- **L2 — adversarially verified:** Hypothesis property-based tests (generated inputs, shrunk counterexamples); CrossHair (Z3 symbolic execution; PyPI package `crosshair-tool`) as Hypothesis's backend where it adds value. Label: "no counterexample found" — never "proven".
- **L1 — example-based:** pinned example tests (smoke, geometry anchors, exact approved parameter counts).
- **L0 — empirical measurement:** training/eval/benchmark outcomes under the measurement protocol. **Never labeled "verified" or "proven."**
- **L4 — machine-checked proofs:** rejected for phase 1 (cost/benefit); revisit only if a pure-logic module demands it.

Workflow per module:

1. **SPEC** (orchestrator, before implementation): signatures, ∀-quantified invariants, target level per property. Specs live as numbered SPEC blocks atop `tests/spec_<module>.py` (Python side) or `native/tests/` (C side).
2. **IMPLEMENT** (worker): code against the spec.
3. **FALSIFY** (verifier agent): actively tries to break the invariants — adversarial inputs, boundary values, randomized re-runs; a found counterexample is a *reported success*.
4. **REVIEW** (reviewer agent): every spec property has an artifact + level label; unlabeled claims rejected.
5. **EXPERIMENT** (L0 track): empirical outcomes never mix into verification claims.

Rules:

- Property suites must run < 60 s CPU; committed runs use derandomized Hypothesis profiles; exploratory falsification may use randomized seeds.
- Ecosystem note: the PyPI package named `crosshair` is an unrelated 2016 placeholder — **never install it**; the real tool is `crosshair-tool`. If the Hypothesis `backend="crosshair"` registration cannot be enabled cleanly, CrossHair runs standalone on pure functions and the level stays L2 either way.
- Step reports include a per-module verification table: property → level → how checked → counterexamples found → residual risk.

Key differential (cross-implementation) properties:

- Python trainer logits ↔ C core logits: identical within stated tolerance on shared checkpoints (L2; random weights + real checkpoints).
- Python tokenizer ↔ Blood tokenizer: identical encode/decode on committed test-vector files (L2 vector differential).
- C core memory safety: ASan/UBSan-clean builds + CBMC bounded model checking on kernels where tractable.

Initial module → property map (extended as steps land):

| Module | Properties (target level) |
| --- | --- |
| config/param counting | exact approved counts (L3); loop vs independent closed-form identity ∀ valid configs (L2); validation rejects every invalid config (L2); layer-addition delta (L2) |
| tokenizer | `decode(encode(x)) == x` ∀ byte strings (L2); determinism (L2); merge-order invariants (L2) |
| splits/synthetic data | 3-way split disjointness + coverage (L3); per-dish occurrence counts == exposure buckets (L3); exact 4M-token accounting (L3); template-family holdout disjointness (L3) |
| model | causal mask correctness, exhaustive small sizes (L3); tied-weight identity (L3); shape invariants (L1) |
| routing | renormalized top-k gates sum to 1 (L2); distinct experts (L2); hash router pure/deterministic, exhaustive over a small vocab (L3); random router reproducible (L2); aux-loss range (L2) |
| KV cache | incremental decode == full recompute within tolerance (L2); cache index arithmetic (L2) |
| training | every trainable parameter receives nonzero gradient (L2); answer-only masking ⇒ zero prompt-token gradients (L2); same-seed reproducibility (L2) |
| eval/grading | answer-normalization forms (L2); chance/bits formulas vs hand-computed oracle (L3 small cases); bootstrap preserves item pairing (L2) |
| rag | index excludes all Unseen docs (L3); chunking loses no tokens (L2); BM25 scores vs hand oracle (L3 small) |
| bench harness | token counting + percentile math vs oracle (L2); timings themselves are L0 |

### 1.8 Language architecture — hybrid with C inference core (adopted 2026-12-27)

- **Training + all experiments: Python/PyTorch** (unchanged; research velocity lives here — LR sweeps × variants × seeds, MoE routing, BM25, SFT).
- **Inference engine: freestanding C core** (`native/`) — the primary path for the 100 tok/s target and all on-device deployment. Static pre-allocated KV cache, int8 quantization, no framework, no OS dependencies in `native/core/`. Platform builds in `native/platforms/`: Linux/macOS CLI, Android (NDK), freestanding WASM, embedded cross-builds. Weights export from Python training via a simple documented binary format (fp32; int8 at export/build time).
- **Why not a full rewrite now:** hand-written backprop for the transformer + MoE routing + aux-loss gradients is weeks-to-months of extra work at high numerical-bug risk, and it would slow the controlled comparisons that are the point of phase 1. An llm.c-style trainer port is recorded as a phase 2 option (Step 9).
- **No canonical design change:** the approved design leaves the inference stack ("PyTorch CPU, custom kernels, quantization approach") to the planner; the C core is the custom-kernel path. Training stays Python/PyTorch exactly as the design states.
- **On-device scope (user decision 2026-12-27):** Android phone, embedded/SBC, and browser (WASM). Phase-1 gate: the core must *build and run* on all three (correctness + parity vectors); per-device throughput targets are set when concrete devices are named. Authoritative benchmark numbers remain Ryzen-target-only.
- **Blood taste module (optional, non-critical):** the byte-BPE tokenizer is additionally ported to Blood (new Anomaly systems language, pre-alpha, MIT) after Step 4, for learning purposes. Verified by committed test vectors generated from the Python tokenizer; nothing depends on it; skippable without affecting any step. Revisit as the language matures.
- **C core verification:** differential parity vs PyTorch (see 1.7), ASan/UBSan-clean builds, CBMC on kernels where tractable.

---

## 2. Synthetic controlled bilingual task **[confirm]**

Goal: primary capacity/exposure test with known facts and independent attributes, before natural recipes.

- Universe: **1,600 synthetic dishes × 4 independent facts = 6,400 facts**.
  - Each dish has: (1) ingredient A name + amount/unit, (2) ingredient B name + amount/unit, (3) cook time in minutes, (4) oven temperature in °C. Values/names drawn independently from pools with a fixed seed; check near-zero attribute correlations.
  - Novel dish/ingredient names built from syllable tables (not real recipe names), bilingual spelling/orthography where appropriate.
  - Answer pools committed with the generator config (ingredient A/B name pools, whole-minute cook-time range, °C temperature range); chance floor = `1/|pool|` per fact type.
- Splits by dish before any Q&A/template generation:
  - Train+SFT: 800 dishes / 3,200 facts.
  - Seen-only: 400 dishes / 1,600 facts → dev_seen 200 dishes (800 facts), test_seen 200 dishes (800 facts).
  - Unseen: 400 dishes / 1,600 facts → dev_unseen 200, test_unseen 200 (800 facts each).
- Exposure sweep: the exposure bucket `{1, 2, 4, 8, 16, 32}` and the language condition (`EN-only`, `ID-only`, `both`) are properties of the **dish/recipe**, not of individual facts — all four facts of a dish share its bucket and language condition; 200 pretraining dishes per bucket, with split/language balance and rounding rules recorded in the generator config. The bucket is a property of the raw recipe occurrence count, not extra epochs; `both` means each occurrence is realized twice (once per language). Report the realized fact-bearing vs fact-neutral filler split of the 4M-token budget (design estimate ~0.7–1.7M fact-bearing / 58–83% filler depending on recipe length) and tune recipe template length/filler so every variant sees exactly 4M tokens.
- Language condition (per dish, as fixed in the exposure sweep): balanced `EN-only`, `ID-only`, `both` raw pretraining realizations. Evaluate each fact in both EN and ID to measure same-language vs cross-language recall.
- Recipe text: bilingual templates with generated ingredients, quantities, units, and generic procedural sentences; hold out some recipe-template paraphrases from pretraining/eval overlap so test question templates are never seen in SFT/pretraining. Native Indonesian review of templates.
- SFT: Q&A pairs generated only from Train+SFT; one question per fact per language initially; held-out question template families for dev/test. Seen-only and Unseen get zero SFT Q&A.
- Eval/test items: test_seen = 800 facts × 2 languages = 1,600 probe items; dev_seen and unseen mirrored. Include exposure-bucket labels for curves.
- Raw synthetic data and manifests saved under gitignored `data/`; generated deterministically from code/config; split/template hashes committed.

---

## 3. Natural corpus, license registry, tokenizer **[confirm]**

- Before any download: write `docs/datasets.md` + `configs/data_registry.json` fields per source: name/URL, retrieval date, license/terms, redistribution note, sha256, local path, permitted uses. Raw data never committed.
- First-choice clean sources (verify license terms live and get user approval before download):
  1. English/Indonesian Wikibooks and Wikipedia food/cooking articles (CC BY-SA), Wikidata labels (CC0).
  2. Permissive recipe seed sets such as `m3hrdadfi/recipe_nlg_lite` (MIT) and `LorthGyu/indonesian-recipes` (MIT), after live license/card check.
  3. Research-restricted/NC sources (e.g. `junwatu/indonesian-recipes`, full RecipeNLG CC BY-NC-SA) only if needed, kept local/restricted per registry and not redistributed.
- Minimal corpus target: enough clean recipe + general text for natural 10M-token pretraining mix; log language/source/token proportions; oversample Indonesian by measured token proportions if needed (likely needed).
- Order matters: deduplicate by recipe family/source/translation/near-duplicate, then build and freeze the family-based 3-way splits **first**; only then train the tokenizer. Shared tokenizer: byte-level BPE trained only on raw pretraining text of `Train+SFT` + `Seen-only` splits (no `Unseen` text, no SFT/eval questions or templates of any kind), EN/ID balanced to ~50/50 token budget; record the tokenizer training-corpus hash; train up to 16k merges and evaluate cuts at `{8k, 10k, 12k, 16k}` by tokens/word per language, effective context length, token proportions, and embedding cost; pick final vocab (default 12k) before training full models.
- Language-tagged number/unit normalization for evaluation: normalize Indonesian comma-decimal/dot-thousands (e.g. `1,5 sdt` → 1.5, `1.000 ml` → 1000) vs English conventions, preserving units and fractions; documented and tested.
- Natural fact subset: after clean recipes, select uniquely-titled recipes repeated ≥5–10×; extract candidate facts with rule-based ingredient/quantity parsing; cluster by `(dish, ingredient/unit)` and keep only consensus values (e.g., ≥80% agreement, no conflicting named variants); discard ambiguous/conflicting questions; cap unique training facts to `min(1,000, estimate from synthetic exposure curve)` after capacity pilot. Natural is secondary; report ambiguity/oracle ceiling.
- Leakage acceptance (mirrors §2): SFT Q&A generated only from `Train+SFT` recipes; `Seen-only` gets zero SFT Q&A; natural eval question templates/paraphrases held out of SFT and pretraining template pools; final test questions generated before decontamination/tokenizer/pretraining and sealed; `test_seen` raw recipes are permitted pretraining text by design — the exclusion rule applies to test questions/templates, not to seen-only raw text.
- Derived artifacts: SFT datasets, BM25 indexes, and checkpoints/weights derived from NC/SA or restricted sources stay local, are never committed or redistributed, and are not covered by the repo MIT license (extends the raw-data rule to derived artifacts, gitignored or not).

---

## 4. RAG baseline defaults **[confirm]**

- **BM25 primary fair baseline** (zero neural parameters): lowercase/normalized lexical tokens; `k1=1.5`, `b=0.75`; chunk documents from pretraining corpus (Train+SFT + Seen-only only) into `48`-token chunks with `8`-token overlap; index/storage bytes counted; top-k = 3; report recall@k, MRR, evidence faithfulness.
- RAG generator: Dense-Small generator pretrained on the same raw corpus, then SFT on mixed contexts using only Train+SFT Q&A: e.g. 50% gold context + 2 hard distractors, 25% distractors-only, 25% no-context; fix exact mix before comparisons. Prompt includes retrieved contexts and question, fits 256 tokens.
- Controls: no-retrieval (Step 5 model), BM25 RAG, oracle-context, distractors-only; vector RAG only if later useful as an external Pareto point using a pretrained embedder, reported separately with embedder/index footprint. Never mix vector embedder params into tiny-model matched budgets.
- End-to-end RAG cost: retrieval wall time + prefill + decode, plus documents + index + embedder bytes, reported separately.
- Synthetic-task RAG is part of the primary grid, not natural-only: BM25 index over the synthetic pretraining corpus (Train+SFT + Seen-only realizations); generator = Dense-Small pretrained on that corpus; mixed-context SFT with example/token/update budget matched to the internal variants' SFT budget and the same tuning-trial rule; controls (no-retrieval, BM25, oracle, distractors-only) verified on dev before the Step 7 grid.
- Prompt token budget, enforced when templates are built and re-checked at Step 6: retrieved chunks ≤144 tokens (3×48), generated answer ≤32 tokens, question + template ≤80 tokens, total ≤256.
- Vector RAG (external Pareto point) is **deferred by default**: include only if BM25 retrieval quality/speed is a measured bottleneck and the user approves; the Flat exact-vector control applies only if vector RAG is included, and HNSW only if exact search is itself a measured bottleneck.

---

## 5. Step-by-step build order

Each step: small scoped worker tasks, tests, short report, user review before proceeding. Commit only with user approval.

### Step 0 — Project scaffold and environment (after plan approval)
- Create `.gitignore`, Python project/deps manifest, package skeleton, config dataclasses, `scripts/param_count.py`, smoke test setup.
- Install CPU PyTorch + pytest + numpy in a project-local **Python 3.12** venv via uv from day one (user-approved 2026-12-27), so the dev environment matches the target; nothing global; versions pinned.
- Acceptance: imports and pytest pass; `param_count.py` reports the table above (or corrected counts); CPU forward/backward smoke test passes; no data downloaded.

### Step 1 — Synthetic overfit/copy test (build order 1)
- Implement minimal byte tokenizer (test-only), dense transformer, training loop, deterministic seeding, checkpoint/log format; implement a tiny synthetic invented-fact dataset.
- Overfit/copy test: train tiny model to memorize invented bilingual facts and copy sequences; test held-out question paraphrases.
- Acceptance: loss converges; >99% exact recall on trained invented facts (held-out template); copy test passes; tests for shapes, causal mask, tied weights, deterministic seed; report shows training loop reliably learns facts. No architecture conclusions yet.

### Step 2 — CPU throughput pilot (build order 2)
- Implement static pre-allocated KV cache + incremental decode; implement gathered top-k expert matmul and dense path; benchmark script for batch 1, threads `{4,6,12}`, prompt lengths `{64,128,256}`, decode 100 tokens; add dynamic int8 dense path and custom int8 expert path.
- C-core de-risk microbenchmarks (§1.8): early C kernels — dense `256×1024` FFN matmul, gathered top-2-of-5 expert matmul, int8 variants, and a single-token decode step with a static KV cache — built for Linux/macOS, benchmarked on dev-Mac (dev-only) with the committed protocol reserved for the Ryzen target. PyTorch paths remain the reference; these kernels decide C-core feasibility before Step 5b.
- Run the dev-Mac pilot first (dev-only; validates harness correctness only) and commit the script/protocol. The **Ryzen target-PC run of the committed protocol (dense path, gathered top-k expert matmul, fp32 and int8, threads {4,6,12}) is a required gate**: it runs when the user is at the target machine (work continues on the dev Mac meanwhile; the repo is pulled to the target PC), and its measured numbers — not dev-Mac numbers — set the run-count caps for the Step 7 grid and any throughput-dependent conclusions. Record target-PC results in `docs/experiments/`.
- Acceptance: KV-cache logits match full-forward within tolerance; benchmark reports median/p95 TTFT, decode tok/s, memory, weight/cache bytes; quantization parity checked on a smoke eval; report includes run-count/token-budget cap guidance for later grid. Dev-Mac numbers are labeled dev-only; the target-PC gate is tracked as an explicit open item that blocks the Step 7 grid and run-count caps (not Step 3 harness validation, which may proceed on dev).

### Step 3 — Synthetic controlled task + fast routing comparison (build order 3)
- Implement synthetic generator/splits/templates/exposure buckets from Section 2; use byte/short-form provisional task for fast runs if final tokenizer is not built yet; verify independence and split/template leakage tests.
- Run fast, small-budget comparison: Dense-Small vs Routed-Learned vs Routed-Hash vs Routed-Random (and Dense-Large if cheap) on dev; 1 seed, fixed provisional LR, no full-grid claims.
- Acceptance: generator deterministic/stats verified; no split/template leakage; routing runs complete; learned router non-collapsed (usage entropy/effective expert count inspected); metrics by exposure/language; report runtime and issues before scaling.
- Designed to validate routing code and synthetic harness, not final results. Full grid waits for final tokenizer/eval in Step 7.

### Step 4 — Minimal licensed corpus, tokenizer, splits (build order 4)
- Write/view license registry and get user approval for each source; download raw data locally, hash, clean/normalize/dedupe; build minimal bilingual corpus and document source/token mix.
- Build and freeze family-based 3-way splits **first**, then train byte-level BPE only on `Train+SFT` + `Seen-only` raw text (per §3 ordering rule); evaluate vocab cuts; lock vocab; implement language-tagged number/unit normalization; freeze split hashes and eval template families.
- Acceptance: license registry complete; no raw data in git; tokenizer round-trip/fertility report; chosen vocab justified; split overlap zero; no `Unseen` text and no test questions/templates in the tokenizer training corpus (`test_seen` raw recipes are permitted pretraining text); decontamination checks; tests pass.
- Optional Blood taste module (§1.8) once the tokenizer lands: port byte-BPE tokenizer to Blood; verify against the Python tokenizer via committed test vectors; non-critical and skippable without affecting any step.

### Step 5 — Dense pretrain → SFT → frozen eval harness (build order 5)
- Implement full natural data pipeline, pretraining/SFT loops, checkpoint selection/tuning protocol, pre/post-SFT cloze and post-SFT short-answer eval harness; freeze eval manifest/hash before comparisons.
- Gate order: establish the dense **synthetic** baseline above chance and below ceiling with interpretable behavior first (design rule); natural-data QA/evaluation work proceeds only after that gate passes. Then run Dense-Small and Dense-Large on synthetic and natural dev as planned, tune LR with matched trials, run seeded repeats; verify eval-size/bootstrap protocol.
- Acceptance: frozen eval hash; dev results, chance/ceiling, per-language and cross-lingual slices; pre/post SFT comparisons; rerun reproducibility check; dense baseline gate satisfied before Step 7 grid.

### Step 5b — C inference core v1 (dense) + differential verification (§1.8)
- Implement the freestanding C core for the dense variants: documented weight-export format from Python checkpoints, tokenizer-compatible byte handling, static pre-allocated KV cache, greedy + temperature sampling, CLI build (Linux/macOS).
- Differential verification per §1.7: C logits == PyTorch logits within stated tolerance, on random weights and on the trained Dense-Small checkpoint (property suite + committed test vectors); ASan/UBSan-clean builds; CBMC on the matmul/KV kernels where tractable.
- Acceptance: parity properties pass at L2 with no counterexample; the core decodes real checkpoints; build reproduces from a clean checkout; report includes per-kernel timings (dev-only) vs the PyTorch reference.

### Step 6 — BM25 RAG baseline (build order 6)
- Implement BM25 index/chunking/retrieval and metrics; build mixed-context SFT sets and RAG generator from the Dense-Small pretrained checkpoint; evaluate no-retrieval, BM25, oracle, distractors-only controls.
- Acceptance: retrieval metrics and index bytes; prompt fits context; no unseen docs indexed; no leakage of test questions into SFT; end-to-end latency/storage reported separately; sanity ordering checked on dev. Vector RAG optional/external later.

### Step 7 — Natural reduced comparison + full synthetic grid (build order 7)
- Freeze final test; run full synthetic grid (variants × 3 seeds with matched tuning budget) and natural reduced comparison (one coupled scale × 3 seeds) per approved run cap; include routing controls and BM25 as approved.
- Report primary metrics with bootstrap within seed + seed SD, per-language slices, exposure curves, routing entropy/effective experts/specialization/ablation, footprint and latency.
- Secondary open-ended slice (if used): build rubric/items with user review; blind validated judge only for that slice.
- Acceptance: predeclared grid/runs followed; final test untouched until decisions; results table complete; negative/ambiguous outcomes reported honestly; decisions logged.

### Step 8 — C core completion (routed + int8 + platforms) + final speed benchmark (build order 8)
- Extend the C core to routed experts (gathered top-2-of-5; routing decisions must match PyTorch for parity) and the int8 path under the global quantization quality gate (§1.5). Add platform builds: Android NDK, freestanding WASM, embedded cross-build — each must run the parity vectors.
- Freeze final protocol and artifacts; benchmark all variants equivalently on the Ryzen target with `{4,6,12}` threads, batch 1, static KV cache; report serialized weights, peak RSS, KV-cache bytes, RAG storage, TTFT/decode/end-to-end p50/p95. PyTorch reference numbers reported alongside C-core numbers, both labeled.
- Acceptance: target machine results reproducible; quality after quantization recorded; all platform builds pass parity vectors; success criteria evaluated; all dev-only numbers removed from final claims. Optional afterwards: on-device measurements (Android/embedded/WASM) once concrete devices are named — labeled per-device, never mixed into the Ryzen gate.

### Step 9 — Phase 2 separate designs (later)
- Explicit key-value/product-key memory, learned K/pruning, multimodal frozen encoders + toy local encoder, video/streaming; each gets its own design review before implementation. Optional: llm.c-style C trainer port — the full-rewrite path is re-evaluated once the C core and phase-1 experiments are done.

---

## 6. Decision record — resolved 2026-12-27 (user review)

1. Plan approved with the review amendments folded into this revision: required target-PC Step 2 gate, no dead router anchor for hash/random controls, exposure bucket/language as dish-level properties with token accounting, global quantization decision across variants, splits-before-tokenizer ordering, derived-artifact license rule, synthetic-task RAG instantiation, dense-synthetic-gate ordering, chance-pool and bits/fact scoping, eval-size margin handling.
2. Architecture/vocab defaults §1.2 confirmed: `d=256, L=6/10, K=5, top_k=2, expert hidden=512, context=256, vocab=12k`. Parameter table verified independently twice; ≤0.2% mismatch tolerance accepted (learned-router +0.11% active difference documented).
3. Training budgets §1.4 confirmed: synthetic 4M tokens, natural 10M tokens, final seeds `{0,1,2}`, matched tuning trials tuned on seed 0. **Pretraining LR grid deferred to Step 3** — choose from `{3e-4, 6e-4, 1e-3, 3e-3}` based on smoke-run loss-curve stability.
4. Speed/latency targets §1.5 confirmed as targets (not claims). Logistics: work continues on the dev Mac; the repo is pulled to the Ryzen target PC when the user is at it, and the committed Step 2 protocol run there is the authoritative pilot and a gate for Step 7 run caps. All dev-Mac numbers stay labeled dev-only.
5. Eval sizing/bootstrap §1.6 and natural fact cap approach §3 confirmed.
6. Dependencies approved: CPU-only PyTorch, numpy, pytest installed at Step 0 in a project-local Python 3.12 venv (uv; use Python 3.12 from day one rather than 3.13-then-fallback), nothing global, versions pinned.
7. Dataset downloads/licenses: **not yet approved**; per-source user approval still required at Step 4.
8. Deferred decisions (decide at the named step): natural-data coupled scale for the reduced comparison (Step 7); vector RAG inclusion (default deferred unless BM25 is a measured bottleneck); secondary open-ended slice and judge validation specifics (Step 7); natural fact-cap thresholds within ≥5–10× repetition and consensus cutoff (after Step 5 capacity pilot).
9. Verification workflow adopted 2026-12-27 (replaces the normal test-first cycle): spec-first per §1.7 with the L0–L4 ladder (L4 machine-checked proofs rejected for phase 1); Hypothesis property-based verification is the L2 workhorse; CrossHair (`crosshair-tool` on PyPI — the `crosshair` name is an unrelated 2016 squatter package and must never be installed) as backend where feasible; decidable L3 checks for finite domains; empirical outcomes firewalled at L0 and never labeled "verified". Verifier agents take the falsifier role; every claim carries a level label. Plan §1.7 added; AGENTS.md notes added.
10. Language architecture adopted 2026-12-27: hybrid per §1.8 — Python/PyTorch training/experiments (unchanged) + freestanding **C inference core** as the primary 100 tok/s / on-device path (targets: Android phone, embedded/SBC, browser WASM; per-device speed targets deferred until concrete devices are named) + optional non-critical Blood tokenizer taste module after Step 4. Full rewrite rejected for phase 1 (research-velocity cost; canonical design keeps Python/PyTorch for training); llm.c-style trainer port recorded as a phase 2 option. No canonical design change required — the inference stack was planner territory.
11. Step 7 dev-run Ryzen gate waiver (resolved 2026-12-29): Step 7 dev-phase training/evaluation runs execute on the dev Mac (Apple M4 Pro) with all timings labeled `dev-only`, while the Ryzen 5 3600 target-PC Step 2 + Step 8 benchmark runs remain mandatory before any authoritative 100 tok/s, latency, quantization, or target run-cap claims. Step 7 §6.8 choices resolved: `2A` full 6-variant grid on synthetic 4M and natural 10M × 3 seeds, `3A` `bytes_per_stored_fact` denominator standardized on 4,800 pretraining-seen synthetic facts, `4A` include both `oracle_1gold_2dist` and `oracle_all_gold` on synthetic RAG, `5A` Vector RAG deferred, `6A` open-ended judge slice skipped.
12. Full-repository review decisions (resolved 2026-12-29, `docs/reviews/2026-12-29-full-repo-review.md` §5):
    - **D1 (Natural track):** defer natural until the synthetic grid is reported and concluded, then fix the natural corpus/extraction/split/decontamination pipeline (T4) and re-run natural baselines (supersedes earlier `1A`).
    - **D2 (Synthetic packing straddle, D5):** fix document-granular packing in `slm.data` and re-run Steps 5–7 synthetic so all synthetic variants share clean, non-straddling windows.
    - **D3 (`router_salt`/`router_seed` across seeds, D7):** use per-seed `router_salt`/`router_seed` for `routed_hash`/`routed_random` and re-run.
    - **D4 (Grading normalization, B8):** fold unit synonyms, spacing (`200gr` vs `200 gr`), and `°C` formatting in shared answer normalization before sealing `--phase test`.
    - **D5 (Repository visibility, E1):** keep `andrasat/gerau-slm` public and align `docs/HANDOFF.md`.
    - **D6 (CI, E2/T10):** add Linux `gcc` + Python 3.12 GitHub Actions CI (`.github/workflows/ci.yml`).
