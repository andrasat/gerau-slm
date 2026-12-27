# Cooking SLM from scratch with routed internal memory — design

Date: 2026-12-20
Status: approved 2026-12-26; working style amended for agent-swarm execution

## Intent and why

The user wants to learn how a small language model works by building one end to end, not by fine-tuning someone else's model. A second aim is a research question about retrieval: can a model answer questions faster, with a smaller footprint, and with more relevant knowledge per byte/compute if internal knowledge memory uses a better data structure or region layout?

The concrete scenario is a cooking-focused, bilingual (English and Indonesian) small language model. It starts with no cooking knowledge, learns from a text corpus, and stores what it learns inside the model rather than in an external vector database. Standard external retrieval (RAG) serves as a control baseline.

## Success criteria

- The user understands every part of the system: tokenizer, data pipeline, transformer, memory/routing, training loop, evaluation, inference.
- The model can run on budget CPU or GPU hardware at about 100 tokens/second decode under a defined benchmark, plus a defined per-question latency/TTFT target set in planning.
- The first milestone is a text-only English/Indonesian cooking model with routed memory, measured against a dense-weight baseline and an external RAG baseline on factual recall quality, latency, and measured resource footprint.
- No deadline. This is a learning project.

## Working style

- Build step by step. Each step includes discussion so the user learns concepts before or alongside code; the user may ask for explanations at any point.
- Architecture can change as understanding grows; design changes are expected.
- Execution uses the OpenCode swarm configured in this repo: the strong-reasoning orchestrator plans, decomposes, reviews, and integrates; cheaper worker subagents implement scoped tasks; verifier/reviewer subagents check evidence read-only. The user approves plans, decisions, and any canonical design changes.
- Prefer small, readable code the user can explain.
- Record decisions and experiments in repository docs.

## Goals

1. Build a tiny transformer language model from scratch in Python/PyTorch: tokenizer, data pipeline, attention, FFN, training loop, SFT loop, static KV-cache inference, sampling.
2. Add an internal memory module that can be swapped between candidate structures behind one interface.
3. Use learned routing over fixed-count memory slots; measure whether specialization and effective region usage emerge.
4. Run a narrow, controlled comparison of dense vs routed memory with a fair RAG baseline, matched budgets, and controlled synthetic tests before natural recipes.
5. Support English and Indonesian cooking text plus clean general text to retain language skill.
6. Later (separate design): frozen pretrained vision/audio frontends, video via sampled frames, one tiny locally trained toy encoder, and explicit/new internal memory structures.
7. Benchmark and optimize inference for budget hardware; target about 100 tokens/second.

## Non-goals

- Training a frontier-scale LLM or matching large-model quality.
- Training vision/audio encoders from scratch as production perception frontends.
- Training a video-language model from scratch.
- Scraping websites against their terms of service.
- Fine-tuning an existing pretrained LLM as the core deliverable.
- Building a polished product or UI in early phases.
- Proving a universal claim that one data structure wins for all knowledge or all models.
- Full web-crawl text pipelines in phase 1.

## Anti-goals

- Hiding machinery behind large libraries so the user cannot explain it.
- Optimizing benchmark numbers by leaking eval data or testing on training questions.
- Claiming a routed or new data structure wins without fair baselines, matched budgets, and controlled comparisons.
- Letting the project sprawl into many parallel features before the text core and decisive experiment work.
- Reporting significance from pooled, correlated seeds as if independent.

## Constraints

- Hardware: AMD Ryzen 5 3600 (6 cores/12 threads, Zen 2, AVX2, no native BF16/FP16 FMA), 32 GB RAM, AMD RX 5600 XT 6 GB VRAM (no CUDA), Python 3.12.
- CPU-first training and inference. AMD GPU acceleration (ROCm/DirectML/ONNX) is optional and unverified on this setup; phase 1 must work comfortably on CPU alone.
- Tiny model only: low millions of parameters. Match non-embedding parameters across variants; tie input/output embeddings; vocab in the 8k–16k range (exact size set in planning).
- Languages: Indonesian and English, Latin script, one shared tokenizer.
- Data licenses: many recipe corpora are research/non-commercial or copyright-unclear. Log source URL, license, and hash per dataset; do not redistribute raw data without checking terms. The repository's MIT license covers only project code/docs, not NC/SA data, SFT datasets, indexes, or weights derived from restricted data.
- Learning goal outranks delivery speed.

## Research hypothesis and scope

### Narrow falsifiable claim

Primary claim: **replacing a specified set of FFN layers with a routed multi-region memory structure changes seen-fact recall accuracy under fixed training data, trunk, training budget, stored-parameter budget, and compute budget.**

Conclusions apply only to tested layers, model sizes, languages, and tasks. The trunk also stores knowledge. Routing is computation over dense parameters, not automatically a new storage type. The routed variant competes against the dense baseline; routing itself is not called a better storage structure.

### Data splits and leakage controls

Split by recipe family/source, grouping near-duplicates, translations, and same-source variants *before* generating any SFT/eval templates:

1. **Train+SFT:** raw text in pretraining, SFT Q&A generated, present in RAG index.
2. **Seen-only (`dev_seen`, `test_seen`):** raw text included in pretraining and present in RAG index, but **zero SFT Q&A for these facts**. This is the primary seen-fact test set: facts were seen in pretraining but not rehearsed by SFT.
3. **Unseen (`dev_unseen`, `test_unseen`):** absent from pretraining, SFT, and RAG index. Used only for generalization/reasoning, not memory capacity.

Additional rules:
- Generate SFT and evaluation question templates only after splitting.
- Hold out template forms and paraphrases so final test questions are not copies of training templates.
- Decontaminate general text against final test items.
- Keep dev sets for iteration; final test untouched until decisions are done.
- Train tokenizer only on permitted training text.
- Measure pre-SFT and post-SFT recall with identical cloze / answer-log-probability probes, plus post-SFT short-answer QA. Generative QA before SFT is not used as the recall measure because instruction-format failure would confound knowledge recall.

### Seen facts vs unseen facts

Two separate test families:
1. **Seen-fact recall (primary):** new questions about facts in `test_seen` (seen in pretraining, no SFT Q&A, in RAG index).
2. **Unseen-fact generalization (secondary):** questions whose facts never appeared in training/RAG. Measures language generalization and reasoning.

Fresh-knowledge ingestion after training (runtime writes) is out of phase 1; it needs its own update-budget experiment later.

### Natural recipe constraints

Natural recipes have many same-name variants with conflicting quantities, so questions like "how much salt in Rendang?" can be ill-posed. Also, a low-millions-parameter model memorizes very few unique facts from one-pass huge data.
- Restrict natural seen-fact QA to consensus culinary facts deduplicated by fact/entity and uniquely-titled recipes repeated at least 5–10x in pretraining.
- Cap unique memorized training facts to fit model capacity; report how the cap is estimated.
- Estimate an ambiguity/oracle-agreement ceiling for natural questions; discard questions with conflicting sources.
- Synthetic controlled data is the primary capacity/exposure test; natural recipes are secondary.

### Fixed K and emergent specialization

- Slot count K is a fixed hyperparameter chosen in planning. K itself does not emerge.
- What may emerge: usage patterns, specialization, effective number of active regions, and collapse.
- Router may split by language, syntax, position, or topic rather than knowledge type. Treat that as an empirical question.
- Routing placement: middle-to-late FFN blocks, not layer 1. Layer-1 routing acts before attention binds multi-token dish+ingredient queries.
- Routing comparisons with identical experts and load balancing:
  - learned top-k router (with load-balancing aux loss),
  - deterministic token-hash router (no aux loss),
  - uniform random router.
  - Drop constant "fixed" routing (it leaves dead experts).
- Avoid top-1 zero-gradient trap: use `top_k >= 2` with renormalized softmax, or top-1 with pre-topk gate value / straight-through gating. Do not use a renormalized top-1 softmax that kills router task gradients.
- Sweep learning rate per variant under matched tuning trials; experts see fewer tokens per batch so they may need different LR than dense.
- Measure usage entropy, effective expert count, per-language/topic/layer distributions, and expert-ablation effects. Learned-K growth/pruning is deferred.

## Architecture and training

### Shape

- Shared tiny transformer trunk for text with a pluggable internal memory interface.
- Knowledge starts empty and is learned during training via gradients.
- Core inference includes a static pre-allocated KV cache from the start.
- Phase 1 variants:
  - Dense baseline: standard transformer with dense FFN layers.
  - Routed variant: chosen middle-to-late FFN layers replaced with K dense expert/memory banks + learned top-k router and load-balancing loss.
- Explicit key-value/product-key memory, other structures, neural memory modules, graphs, tensor decompositions, and learned-K are phase 2 designs. Phase 1 establishes the training/eval foundation and tests routing; phase 2 tests alternative internal storage structures.
- Coupled scale accounting (one routed model covers both parameter-budget tracks):
  - Dense-Small active params per token = Routed active params per token.
  - Dense-Large total stored params = Routed total stored params.
  - Match non-embedding params; tie input/output embeddings; 8k–16k vocab.
  - Exact configs set in planning.

### Training stages

1. **Pretraining:** next-token prediction on raw recipe/general text (`Train+SFT` and `Seen-only` splits).
2. **SFT:** supervised fine-tuning on bilingual cooking Q&A/instruction pairs generated only from `Train+SFT` recipes.
3. Instrumentation: evaluate language loss, fact recall, and router usage after pretraining and after SFT to detect forgetting, template fitting, or router collapse. SFT questions and optimization budget identical across variants.
4. RAG generator receives retrieval-conditioned SFT trained on a mix: gold context + hard distractors, distractors-only, and no-context examples. Training only on oracle context causes distractor copying and prompt-OOD failure at inference.
5. Pretraining sequence length must fit `top_k` retrieved chunks + RAG prompt overhead.

## Language, corpus, tokenizer

- Languages: English + Indonesian. Shared byte-level BPE tokenizer trained only on permitted training text on roughly 50/50 EN/ID token budget plus cooking mix. Measure fertility; EN-heavy tokenizer fragments Indonesian affixes and reduplication (`rempah-rempah`, `memanaskan`).
- Language-tagged number/unit normalization. Decimal conventions conflict: Indonesian uses comma decimal and dot thousands (`1,5 sdt` = 1.5; `1.000 ml` = 1000), English reverses them. Normalize with language tag, preserving quantities, fractions, decimals, and units (`sdt`, `sdm`, `ml`).
- Choose vocabulary size in 8k–16k by trade-off between tied-embedding parameter cost and measured tokens/word per language. Weight tying avoids paying twice for embedding/output matrices.
- Report tokens/word, effective context length, and token proportions per language.
- Data mixture chosen by measured token proportions and target performance. Indonesian likely oversampled after measurement; don't assume scarcity alone decides it.
- Phase 1 general text: clean sources only — English/Indonesian Wikipedia and Wikibooks dumps, Wikidata labels. Drop web-crawl pipelines (FineWeb/FineWeb2/CulturaX) from phase 1 to cut cleaning/scope.
- Recipe sources (verify license before use):
  - Indonesian: HF `junwatu/indonesian-recipes` (custom research-use terms; underlying content belongs to original authors), Kaggle `albertnathaniel12/food-recipes-dataset` (~15k rows, Open Database license), HF `LorthGyu/indonesian-recipes` (tiny, MIT), Indonesian Wikibooks/Wikipedia food articles (CC BY-SA).
  - English: RecipeNLG (CC BY-NC-SA 4.0, non-commercial research/education only; HF `mbien/recipe_nlg`, Kaggle mirrors), `m3hrdadfi/recipe_nlg_lite` (~7K, MIT), Recipe1M+ (research only, access request; later), Food.com/Allrecipes/Epicurious Kaggle mirrors (verify each license; many scraped/copyright-unclear).
  - Ontology/terms: Wikidata en/id labels (CC0), USDA FoodData Central (public domain), Open Food Facts (ODbL).
- Hand-written bilingual eval set drafted by assistant, reviewed/corrected by user including native Indonesian check. (My call.)

## Baselines, evaluation, and metrics

### Baselines

- Dense-Small and Dense-Large tiny transformers.
- Routed internal memory variant (plus hash and random routing controls).
- RAG with the same tiny generator model:
  - **BM25 RAG = primary fair from-scratch RAG baseline** (zero neural params; lexical index; token stats only). Index/storage/compute still counted.
  - Vector RAG using a pretrained embedding model = **external Pareto point**, not part of equal-storage track. It imports external pretrained knowledge and its 118M+ params can dwarf the tiny model. Report total footprint separately.
  - Controls: no-retrieval, BM25, Flat exact-vector, oracle-context; add HNSW only if exact search is a measured bottleneck.
  - RAG generator fine-tuned with mixed contexts (gold+hard distractors, distractors-only, no-context).

### Task order

1. Controlled synthetic/counterfactual bilingual recipes with novel dish names, quantities, steps, and known training exposure; independent entity-attribute tables so attributes don't correlate and inflate chance recall. Exposure sweeps `1x..32x` to measure memorization threshold. Cross-lingual ID↔EN probes to test shared vs language-specific memory. Exact short answers; report bits/fact above chance.
2. Simple overfit/copy test first: prove training loop can memorize and recall tiny invented facts.
3. Only after dense baseline is above chance and below ceiling with interpretable behavior, move to natural cooking QA.
4. Full controlled grid (coupled scales, routing controls, 3 seeds) runs on synthetic task. Natural data uses one coupled scale × 3 seeds, run count capped from measured CPU speed.

### Grading

- Factual recall: exact or unit-normalized short-answer accuracy with multiple acceptable forms.
- Retrieval: recall@k, MRR, evidence faithfulness.
- Primary metrics are objective. A small secondary open-ended natural-QA slice may use rubric + user spot review + LLM judge; judge is blind to model identity/order and validated against human labels on a sample. Judge never drives primary architecture decisions.
- Report per-language slices separately (English vs Indonesian).
- Statistics: item-level paired bootstrap conditional on seed; report seed SD separately. Do not pool seeds as iid items in bootstrap. Report chance/floor/ceiling references. Size eval sets from pilot variance.
- Separate dev and final test sets.

### Resource metrics

- Report serialized weight bytes, peak RAM/RSS, KV-cache bytes, and for RAG: documents + index + embedder bytes. Count router/key parameters and attention overhead.
- "Bytes per stored fact" reported only on structured synthetic benchmark where facts are countable with explicit definition. Use bits/fact above chance there. Not for natural recipes/distributed weights.

### Budget matching and comparison tracks

Match across internal variants: training tokens, SFT examples, optimizer/tuning budget (equal tuning trials), memory-layer placement, quantization, runtime environment, non-embedding params.

Two internal-variant tracks, both reported:
1. **Equal total stored parameters:** Dense-Large vs Routed total params (report active params separately). Tests memory layout and footprint.
2. **Equal active parameters/compute per token:** Dense-Small vs Routed active params. Routed has larger total storage. Tests speed at equal compute.

RAG is reported separately as its own measured system (BM25 primary; vector external Pareto point), not forced into equal-parameter claims: report query + retrieval + prefill + decode wall-clock, docs + index + embedder storage, compute. Rank speed by end-to-end wall-clock plus breakdowns. Report measured FLOPs/tokens where useful, not as primary.

### Speed target (100 tokens/second)

Underspecified numbers fixed in benchmarking protocol:
- CPU-primary, batch size 1, static pre-allocated KV cache, fixed context/prompt length and output length, fixed thread count, specified quantization, warm-up runs.
- Report median and p95 over multiple runs.
- Separate metrics: time to first token (TTFT), retrieval time, prompt prefill time, decode tokens/sec, total per-question latency.
- Step-2 pilot benchmarks both dense and single-token gathered top-k expert matmul, quantization path, and `{4, 6, 12}` threads. Note PyTorch dynamic int8 quantizes `nn.Linear` modules but not dynamically gathered 3D expert tensors; expert quantization needs a custom path.
- Pair 100 decode tokens/sec with a per-question wall-clock/TTFT target set in planning.
- Benchmark dense model early on real hardware. Apply equivalent optimization to every variant and recheck quality after quantization.

## Multimodal phase (separate later design)

- Deferred out of phase 1 to keep scope decisive.
- Frozen pretrained frontends: small CLIP/SigLIP-class vision encoder, speech-to-text (faster-whisper/Vosk), small audio-event classifier (YAMNet/PANNs/CLAP).
- Video = sampled frames + audio, temporal pooling, sliding window for live stream.
- One tiny locally trained toy encoder later to learn wiring into the trunk.
- User decision already made: frozen frontends + one toy local encoder later.
- Phase 2 also holds explicit key-value/product-key memory and alternative storage structures/K growth.

## Phase 1 scope cap

Short-form bilingual cooking/fact QA only:
- dense tiny transformer baseline (Small and Large for coupled tracks),
- one routed variant (fixed K, learned top-k router; hash/random controls),
- BM25 RAG baseline with controls; vector RAG as external Pareto point,
- synthetic controlled task primary; reduced natural cooking comparison secondary,
- small secondary open-ended slice allowed with rubric + user review + blind validated judge; not a primary metric.
Vision/audio/video, explicit/new memory structures, learned-K, open-ended chat, and web-crawl pipelines stay out of phase 1.

## Step-by-step build order (provisional)

0. Repo docs and working agreements.
1. Synthetic overfit/copy test: prove training loop memorizes and recalls tiny invented facts.
2. CPU/hardware throughput pilot: dense model, gathered top-k expert matmul, static KV cache, quantization paths, `{4,6,12}` threads, batch 1. Use results to cap later run counts.
3. Synthetic bilingual controlled task + dense vs learned/hash/random routing (fast runs; full grid later including scales/seed sweeps).
4. Minimal licensed corpus from clean sources, license registry, leakage-safe 3-way splits, tokenizer with measured fertility.
5. Dense pretrain → SFT → frozen evaluation harness. Freeze eval before comparisons.
6. BM25 RAG baseline with mixed-context SFT and controls; vector RAG as external Pareto point if useful.
7. Natural-data reduced comparison (one coupled scale × 3 seeds) + full synthetic grid.
8. Final inference optimization/quantization and full speed benchmark (pilot was early; final pass here).
9. Later separate designs: phase 2 memory structures (explicit KV/product-key, others); multimodal with frozen encoders + projector, video/streaming, tiny toy encoder.

Each step ends with discussion; architecture changes allowed before moving on.

## What is left to planner

- Exact model hyperparameters for Dense-Small, Dense-Large, Routed; K, top-k, context length, vocab size, data volumes, training token budget.
- Exact placement and routing implementation (top-k, gating/STE, load-balancing details, LR tuning trial budget).
- Synthetic task design tables, exposure sweep schedule, cross-lingual probes, and natural-data fact filtering/cap.
- Implementation of static KV cache and custom quantized expert matmul path.
- Code structure, tests/self-checks (synthetic recall tests, split-leak checks, speed smoke test), experiment logging format.
- Dataset download steps and license verification per chosen source; license registry format.
- Inference stack for 100 tok/s target (PyTorch CPU, custom kernels, quantization approach).
- Benchmark protocol constants (prompt/answer lengths, thread count, runs) and per-question latency/TTFT target.
- Eval-set sizing pilot and bootstrap protocol; validation sample for judge if secondary slice used.

## Default calls folded in from reviews (user can override)

- 3-way split: Train+SFT / Seen-only (no SFT Q&A) / Unseen. Cloze/log-prob probes pre/post SFT.
- Primary test = seen-fact recall; unseen-fact generalization separate.
- Synthetic controlled task before natural QA; natural seen-fact QA restricted to consensus/uniquely-titled repeated recipes with fact cap.
- K fixed; specialization/usage measured; routing middle-to-late; learned vs hash vs random; no constant fixed router; avoid renormalized top-1 gate trap.
- BM25 = primary fair RAG; vector RAG = external Pareto point. Mixed-context RAG SFT; controls no-retrieval, BM25, Flat vector, oracle.
- Explicit key-value/product-key memory moved to phase 2; phase 1 tests routing and builds foundation.
- Open-ended grading kept only as small secondary slice per user's earlier choice; objective metrics drive decisions.
- Web-crawl general text pipelines dropped from phase 1; clean Wikipedia/Wikibooks/Wikidata + licensed recipes.
- Full grid on synthetic; one coupled scale × 3 seeds on natural.
- Language-tagged number normalization; ~50/50 EN/ID tokenizer training; independent synthetic attributes; exposure sweeps; ID↔EN probes.
- Seed variance separated from item-level paired bootstrap.
- Repo MIT license does not cover NC/SA data, SFT sets, indexes, or derived restricted weights.
- Eval set drafted by assistant, reviewed/corrected by user.
- Runtime memory writes deferred; training-time gradient learning only in phase 1.
- Static KV cache added to core inference goals; speed pilot includes expert gather + quantization + threads.
