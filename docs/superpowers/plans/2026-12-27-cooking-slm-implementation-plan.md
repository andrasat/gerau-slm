# Cooking SLM — step-by-step implementation plan

Date: 2026-12-27
Status: draft for user review (not committed yet)
Companion design: `docs/superpowers/specs/2026-12-20-cooking-slm-design.md` (approved 2026-12-26)
Working rules: `AGENTS.md`; swarm setup: `docs/OPENCODE_SWARM.md`

This plan turns the approved design into concrete defaults, build steps, and acceptance checks. Numbers below are proposed defaults; anything marked **[confirm]** should be approved or changed before the relevant step starts.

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
tests/                       # unit, leakage, cache, param-match, smoke tests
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
- Parameter-match check: report exact counts and require ≤0.2% mismatch on matched budgets; note that learned router introduces the small +0.11% active difference. For hash/random controls, keep a same-shaped frozen/unused router anchor so stored parameter count matches; report the tiny omitted router-matvec compute.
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
- LR schedule: linear warmup 5% of steps (capped at 200), cosine decay to 10% of peak. Pretraining LR grid `{3e-4, 1e-3, 3e-3}`; same number of tuning trials per variant (3) on dev, chosen once per variant, then final 3 seeds. SFT LR grid `{1e-4, 3e-4, 1e-3}` with matched trial budget.
- Effective batch: `2,048` tokens (8 sequences × 256); micro-batch may be reduced only if memory forces, with gradient accumulation keeping the effective batch fixed.
- Synthetic pretraining: fixed **4M tokens** per run (fact-bearing stream at controlled exposure plus fact-neutral bilingual recipe filler so all variants see equal tokens).
- Natural pretraining: fixed **10M tokens** per run (increase only if speed pilot shows underfitting and the same budget is used everywhere); recipe/general mix initial target 80/20, EN/ID 50/50 by tokens, adjusted from measured token proportions; report actual counts.
- SFT: fixed Q&A set; 2 epochs; identical examples/updates across dense/routed neural variants; prefix/LM loss on answers only (mask prompt tokens) or fixed full-sequence loss chosen once and used everywhere; record exact token/update counts.
- Logging per run: config, git commit, seed, tokenizer/split hashes, hardware, LR/step/token counts, wall time, losses, checkpoint hashes, eval JSONL. Reproducible rerun on same seed must agree within tolerance.

### 1.5 Speed and latency targets **[confirm]**

Provisional target on the **Ryzen 5 3600** machine, batch 1, greedy decode, static pre-allocated KV cache, fp32/int8 path recorded:
- Decode throughput: **≥100 tokens/s** median at the selected thread count (pilot sweeps `{4, 6, 12}` threads; report all; main target at 6 threads, with 12-thread result reported).
- TTFT: **≤0.5 s** for a ≤256-token prompt.
- End-to-end QA latency (retrieval + prefill + 32 generated tokens): **≤1.0 s p50, ≤1.5 s p95** on target.
- Benchmark protocol constants: prompt lengths `{64, 128, 256}`; decode length `100` tokens for throughput; warm-up 5 runs, 20 measured runs; report median/p95, RSS, serialized weight bytes, KV-cache bytes; RAG adds document + index + embedder bytes.
- Quantization quality gate: int8 path must stay within **1.0 percentage point** absolute on the dev primary factual metric and within 2% relative on language loss vs fp32 of the same checkpoint; otherwise keep fp32 for that path and report.
- These are targets, not claims. Step 2 pilot measures reality; architecture/quantization may be adjusted before Step 8 final benchmark. Dev-Mac timings are always labeled dev-only.

### 1.6 Evaluation and statistics defaults **[confirm]**

- Primary metric: exact/unit-normalized short-answer accuracy; also report chance, oracle ceiling where defined, and bits/fact above chance = `log2(1/chance) × max(0, (acc − chance)/(1 − chance))`.
- Cloze/log-prob probes use identical prompts pre- and post-SFT; generative QA is post-SFT. Report EN and ID separately and cross-lingual pairs.
- Split discipline: Train+SFT / Seen-only (dev_seen, test_seen) / Unseen (dev_unseen, test_unseen). Never train on eval items/templates; keep final test sealed until decisions are done.
- Bootstrap: 2,000 item-level resamples within each seed for paired differences/CIs; report per-seed results, mean across seeds, and between-seed SD separately; never pool seeds as iid items.
- Eval-size pilot: synthetic provisional sizes below target 95% CI half-width ≤2.5 pp overall and ≤3.5 pp per language; adjust after pilot variance, record size before final test.
- Secondary open-ended natural slice (if used): handwritten bilingual items, user review incl. Indonesian check, rubric, blind judge with identity/order hidden, validated against human labels on a sample; never used for primary architecture decisions.

---

## 2. Synthetic controlled bilingual task **[confirm]**

Goal: primary capacity/exposure test with known facts and independent attributes, before natural recipes.

- Universe: **1,600 synthetic dishes × 4 independent facts = 6,400 facts**.
  - Each dish has: (1) ingredient A name + amount/unit, (2) ingredient B name + amount/unit, (3) cook time in minutes, (4) oven temperature in °C. Values/names drawn independently from pools with a fixed seed; check near-zero attribute correlations.
  - Novel dish/ingredient names built from syllable tables (not real recipe names), bilingual spelling/orthography where appropriate.
- Splits by dish before any Q&A/template generation:
  - Train+SFT: 800 dishes / 3,200 facts.
  - Seen-only: 400 dishes / 1,600 facts → dev_seen 200 dishes (800 facts), test_seen 200 dishes (800 facts).
  - Unseen: 400 dishes / 1,600 facts → dev_unseen 200, test_unseen 200 (800 facts each).
- Exposure sweep: assign each pretraining fact/dish a balanced exposure bucket `{1, 2, 4, 8, 16, 32}` times in the pretraining stream; balance across splits, facts, and language condition. The bucket is a property of the raw recipe occurrence count, not extra epochs.
- Language condition per fact/dish: balanced `EN-only`, `ID-only`, `both` raw pretraining realizations. Evaluate each fact in both EN and ID to measure same-language vs cross-language recall.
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
- Deduplicate by recipe family/source/translation/near-duplicate before splitting; split by family before generating SFT/eval templates; decontaminate general text against final test items.
- Shared tokenizer: byte-level BPE trained only on permitted pretraining text (no eval/SFT questions), EN/ID balanced to ~50/50 token budget; train up to 16k merges and evaluate cuts at `{8k, 10k, 12k, 16k}` by tokens/word per language, effective context length, token proportions, and embedding cost; pick final vocab (default 12k) before training full models.
- Language-tagged number/unit normalization for evaluation: normalize Indonesian comma-decimal/dot-thousands (e.g. `1,5 sdt` → 1.5, `1.000 ml` → 1000) vs English conventions, preserving units and fractions; documented and tested.
- Natural fact subset: after clean recipes, select uniquely-titled recipes repeated ≥5–10×; extract candidate facts with rule-based ingredient/quantity parsing; cluster by `(dish, ingredient/unit)` and keep only consensus values (e.g., ≥80% agreement, no conflicting named variants); discard ambiguous/conflicting questions; cap unique training facts to `min(1,000, estimate from synthetic exposure curve)` after capacity pilot. Natural is secondary; report ambiguity/oracle ceiling.

---

## 4. RAG baseline defaults **[confirm]**

- **BM25 primary fair baseline** (zero neural parameters): lowercase/normalized lexical tokens; `k1=1.5`, `b=0.75`; chunk documents from pretraining corpus (Train+SFT + Seen-only only) into `48`-token chunks with `8`-token overlap; index/storage bytes counted; top-k = 3; report recall@k, MRR, evidence faithfulness.
- RAG generator: Dense-Small generator pretrained on the same raw corpus, then SFT on mixed contexts using only Train+SFT Q&A: e.g. 50% gold context + 2 hard distractors, 25% distractors-only, 25% no-context; fix exact mix before comparisons. Prompt includes retrieved contexts and question, fits 256 tokens.
- Controls: no-retrieval (Step 5 model), BM25 RAG, oracle-context, distractors-only; vector RAG only if later useful as an external Pareto point using a pretrained embedder, reported separately with embedder/index footprint. Never mix vector embedder params into tiny-model matched budgets.
- End-to-end RAG cost: retrieval wall time + prefill + decode, plus documents + index + embedder bytes, reported separately.

---

## 5. Step-by-step build order

Each step: small scoped worker tasks, tests, short report, user review before proceeding. Commit only with user approval.

### Step 0 — Project scaffold and environment (after plan approval)
- Create `.gitignore`, Python project/deps manifest, package skeleton, config dataclasses, `scripts/param_count.py`, smoke test setup.
- Install CPU PyTorch + pytest + numpy in a project venv only after user approval; keep Python 3.12 compatibility; if dev Python 3.13 cannot install a torch wheel, use Python 3.12 via uv/venv.
- Acceptance: imports and pytest pass; `param_count.py` reports the table above (or corrected counts); CPU forward/backward smoke test passes; no data downloaded.

### Step 1 — Synthetic overfit/copy test (build order 1)
- Implement minimal byte tokenizer (test-only), dense transformer, training loop, deterministic seeding, checkpoint/log format; implement a tiny synthetic invented-fact dataset.
- Overfit/copy test: train tiny model to memorize invented bilingual facts and copy sequences; test held-out question paraphrases.
- Acceptance: loss converges; >99% exact recall on trained invented facts (held-out template); copy test passes; tests for shapes, causal mask, tied weights, deterministic seed; report shows training loop reliably learns facts. No architecture conclusions yet.

### Step 2 — CPU throughput pilot (build order 2)
- Implement static pre-allocated KV cache + incremental decode; implement gathered top-k expert matmul and dense path; benchmark script for batch 1, threads `{4,6,12}`, prompt lengths `{64,128,256}`, decode 100 tokens; add dynamic int8 dense path and custom int8 expert path.
- Run dev-Mac pilot (dev-only) and commit the script/protocol so it can be run on the Ryzen target; record any target-PC run in `docs/experiments/`.
- Acceptance: KV-cache logits match full-forward within tolerance; benchmark reports median/p95 TTFT, decode tok/s, memory, weight/cache bytes; quantization parity checked on a smoke eval; report includes run-count/token-budget cap guidance for later grid.

### Step 3 — Synthetic controlled task + fast routing comparison (build order 3)
- Implement synthetic generator/splits/templates/exposure buckets from Section 2; use byte/short-form provisional task for fast runs if final tokenizer is not built yet; verify independence and split/template leakage tests.
- Run fast, small-budget comparison: Dense-Small vs Routed-Learned vs Routed-Hash vs Routed-Random (and Dense-Large if cheap) on dev; 1 seed, fixed provisional LR, no full-grid claims.
- Acceptance: generator deterministic/stats verified; no split/template leakage; routing runs complete; learned router non-collapsed (usage entropy/effective expert count inspected); metrics by exposure/language; report runtime and issues before scaling.
- Designed to validate routing code and synthetic harness, not final results. Full grid waits for final tokenizer/eval in Step 7.

### Step 4 — Minimal licensed corpus, tokenizer, splits (build order 4)
- Write/view license registry and get user approval for each source; download raw data locally, hash, clean/normalize/dedupe; build minimal bilingual corpus and document source/token mix.
- Train byte-level BPE on permitted pretraining text; evaluate vocab cuts; lock vocab; implement language-tagged number/unit normalization; build family-based 3-way splits and leakage checks; freeze split hashes and eval template families.
- Acceptance: license registry complete; no raw data in git; tokenizer round-trip/fertility report; chosen vocab justified; split overlap zero; unseen/test not in tokenizer; decontamination checks; tests pass.

### Step 5 — Dense pretrain → SFT → frozen eval harness (build order 5)
- Implement full natural data pipeline, pretraining/SFT loops, checkpoint selection/tuning protocol, pre/post-SFT cloze and post-SFT short-answer eval harness; freeze eval manifest/hash before comparisons.
- Run Dense-Small and Dense-Large on synthetic/natural dev as planned, tune LR with matched trials, run seeded repeats; establish dense baselines above chance and below ceiling; verify eval-size/bootstrap protocol.
- Acceptance: frozen eval hash; dev results, chance/ceiling, per-language and cross-lingual slices; pre/post SFT comparisons; rerun reproducibility check; dense baseline gate satisfied before Step 7 grid.

### Step 6 — BM25 RAG baseline (build order 6)
- Implement BM25 index/chunking/retrieval and metrics; build mixed-context SFT sets and RAG generator from the Dense-Small pretrained checkpoint; evaluate no-retrieval, BM25, oracle, distractors-only controls.
- Acceptance: retrieval metrics and index bytes; prompt fits context; no unseen docs indexed; no leakage of test questions into SFT; end-to-end latency/storage reported separately; sanity ordering checked on dev. Vector RAG optional/external later.

### Step 7 — Natural reduced comparison + full synthetic grid (build order 7)
- Freeze final test; run full synthetic grid (variants × 3 seeds with matched tuning budget) and natural reduced comparison (one coupled scale × 3 seeds) per approved run cap; include routing controls and BM25 as approved.
- Report primary metrics with bootstrap within seed + seed SD, per-language slices, exposure curves, routing entropy/effective experts/specialization/ablation, footprint and latency.
- Secondary open-ended slice (if used): build rubric/items with user review; blind validated judge only for that slice.
- Acceptance: predeclared grid/runs followed; final test untouched until decisions; results table complete; negative/ambiguous outcomes reported honestly; decisions logged.

### Step 8 — Final inference optimization/quantization + speed benchmark (build order 8)
- Freeze final protocol and artifacts; benchmark all variants equivalently on the Ryzen target with `{4,6,12}` threads, batch 1, static KV cache, quantization quality gate; report serialized weights, peak RSS, KV-cache bytes, RAG storage, TTFT/decode/end-to-end p50/p95.
- Acceptance: target machine results reproducible; quality after quantization recorded; success criteria evaluated; all dev-only numbers removed from final claims.

### Step 9 — Phase 2 separate designs (later)
- Explicit key-value/product-key memory, learned K/pruning, multimodal frozen encoders + toy local encoder, video/streaming; each gets its own design review before implementation.

---

## 6. Decisions to confirm before starting

1. Architecture/vocab defaults in §1.2: `d=256, L=6/10, K=5, top_k=2, expert hidden=512, context=256, vocab=12k` (or changes).
2. Training budgets and LR/tuning grid in §1.4: synthetic 4M tokens, natural 10M tokens, 3 seeds, matched LR trials.
3. Synthetic task scale/splits/exposure §2: 1,600 dishes, 6,400 facts, exposure buckets `{1,2,4,8,16,32}`, language conditions.
4. Speed/latency targets and int8 quality gate in §1.5.
5. Eval sizing/bootstrap defaults in §1.6 and natural fact cap approach in §3.
6. Permission to install Python dependencies (PyTorch CPU, pytest, numpy) at Step 0, and dataset sources/license approvals at Step 4.
