# Cooking SLM from scratch with routed internal memory — design

Date: 2026-12-20
Status: draft for approval (revised after high-reasoning review)

## Intent and why

The user wants to learn how a small language model works by building one end to end, not by fine-tuning someone else's model. A second aim is a research question about retrieval: can a model answer questions faster, with a smaller footprint, and with more relevant knowledge per byte/compute if internal knowledge memory uses a better data structure or region layout?

The concrete scenario is a cooking-focused, bilingual (English and Indonesian) small language model. It starts with no cooking knowledge, learns from a text corpus, and stores what it learns inside the model rather than in an external vector database. Standard external retrieval (RAG) serves as a control baseline.

## Success criteria

- The user understands every part of the system: tokenizer, data pipeline, transformer, memory/routing, training loop, evaluation, inference.
- The model can run on budget CPU or GPU hardware at about 100 tokens/second for generation under a defined benchmark (see "Speed target").
- The first milestone is a text-only English/Indonesian cooking model with routed memory, measured against a dense-weight baseline and an external RAG baseline on factual recall quality, latency, and measured resource footprint.
- No deadline. This is a learning project.

## Working style

- Build step by step. Each step includes discussion so the user learns concepts before or alongside code.
- Architecture can change as understanding grows; design changes are expected.
- User writes the implementation at each step. Assistant explains concepts first, gives hints, reviews, and coaches.
- Prefer small, readable code the user can explain.
- Record decisions and experiments in repository docs.

## Goals

1. Build a tiny transformer language model from scratch in Python/PyTorch: tokenizer, data pipeline, attention, FFN, training loop, SFT loop, sampling/inference.
2. Add an internal memory module that can be swapped between candidate structures behind one interface.
3. Use learned routing over fixed-count memory slots; measure whether specialization and effective region usage emerge.
4. Run a narrow, controlled comparison of memory structures and a strong RAG baseline with shared data, questions, and matched budgets.
5. Support English and Indonesian cooking text plus enough general text to retain language skill.
6. Later (separate design): frozen pretrained vision/audio frontends, video via sampled frames, and one tiny locally trained toy encoder.
7. Benchmark and optimize inference for budget hardware; target about 100 tokens/second.

## Non-goals

- Training a frontier-scale LLM or matching large-model quality.
- Training vision/audio encoders from scratch as production perception frontends.
- Training a video-language model from scratch.
- Scraping websites against their terms of service.
- Fine-tuning an existing pretrained LLM as the core deliverable.
- Building a polished product or UI in early phases.
- Proving a universal claim that one data structure wins for all knowledge or all models.

## Anti-goals

- Hiding machinery behind large libraries so the user cannot explain it.
- Optimizing benchmark numbers by leaking eval data or testing on training questions.
- Claiming a new data structure wins without fair baselines, matched budgets, and controlled comparisons.
- Letting the project sprawl into many parallel features before the text core and decisive experiment work.

## Constraints

- Hardware: AMD Ryzen 5 3600 (6 cores/12 threads), 32 GB RAM, AMD RX 5600 XT 6 GB VRAM (no CUDA), Python 3.12.
- CPU-first training and inference. DirectML/ONNX on the AMD GPU optional, not assumed.
- Tiny model only: low millions of parameters (rough starting range 5–15M; exact sizes set in planning).
- Languages: Indonesian and English, Latin script, one shared tokenizer.
- Data licenses: many recipe corpora are research/non-commercial or copyright-unclear. Log source URL, license, and hash per dataset; do not redistribute raw data without checking terms.
- Learning goal outranks delivery speed.

## Research hypothesis and scope

### Narrow falsifiable claim

Primary claim to test: **replacing a specified set of FFN layers with a routed multi-region memory structure changes seen-fact recall accuracy under fixed training data, trunk, training budget, stored-parameter budget, and compute budget.**

Conclusions apply only to the tested layers, model sizes, languages, and task. The trunk also stores knowledge; routing is computation over dense parameters, not automatically a new storage type. A routed variant is compared against the dense FFN baseline, not declared superior because it is more complex.

### Seen facts vs unseen facts

Two separate test families:

1. **Seen-fact recall (primary):** new questions about facts that appeared during pretraining and are present in the RAG index. Measures how well knowledge was stored and retrieved internally vs externally.
2. **Unseen-fact generalization (secondary):** recipes/facts absent from training and not implied by train data. Measures language generalization and reasoning, not memory capacity.

Fresh-knowledge ingestion into internal memory after training (runtime writes) is out of phase 1; it needs its own update-budget experiment if added later.

### Emergent specialization with fixed K

- Slot count K is a fixed hyperparameter chosen in planning. K itself does not emerge.
- What may emerge: usage patterns, specialization, effective number of active regions, and collapse.
- Router may split by language, syntax, position, or topic rather than by knowledge type. Treat that as an empirical question.
- Compare learned routing against random, fixed, and hash routing with identical experts and load balancing.
- Measure usage entropy, effective expert count, per-language/topic/layer distributions, and expert-ablation effects.
- Learned-K growth/pruning is deferred.

## Architecture and training

### Shape

- Shared tiny transformer trunk for text with a pluggable internal memory interface.
- Knowledge starts empty and is learned during training via gradients.
- Phase 1 variants:
  - Dense baseline: standard transformer with dense FFN layers.
  - Routed variant: chosen FFN layers replaced with K dense expert/memory banks + learned top-k router and load-balancing loss.
  - Optional explicit structure: at most one key-value/product-key memory variant if justified by planning.
- Same trunk, data, training schedule, layer placement, and as many controls as practical across variants.
- Phase 1 stops there. Other memory families (neural memory modules, graphs, tensor decompositions) and learned-K are later designs.

### Training stages

1. **Pretraining:** next-token prediction on raw recipe/general text.
2. **SFT:** supervised fine-tuning on bilingual cooking Q&A/instruction pairs.
3. Instrumentation: evaluate language loss, fact recall, and router usage after pretraining and after SFT to detect forgetting, template fitting, or router collapse. SFT questions and optimization budget are identical across variants.
4. RAG generator receives retrieval-conditioned SFT so it knows how to use retrieved context at inference.

## Language, corpus, tokenizer

- Languages: English + Indonesian. Shared byte-level BPE tokenizer trained only on permitted training text.
- Normalization preserves quantities, fractions, decimals, and units (`sdt`, `sdm`, `ml`, etc.) instead of silently breaking them.
- Choose vocabulary size by trade-off between parameter cost and measured tokens/word per language (fertility). Too-large vocab eats a tiny model's parameter budget.
- Report tokens/word, effective context length, and token proportions per language.
- Data mixture chosen by measured token proportions and target performance, not only by data scarcity. Indonesian likely oversampled after measurement.
- Corpus sources (verify license before use):
  - Indonesian recipes: HF `junwatu/indonesian-recipes` (custom research-use terms; underlying content belongs to original authors), Kaggle `albertnathaniel12/food-recipes-dataset` (~15k rows, Open Database license), HF `LorthGyu/indonesian-recipes` (tiny, MIT), Indonesian Wikibooks/Wikipedia food articles (CC BY-SA).
  - English recipes: RecipeNLG (CC BY-NC-SA 4.0, non-commercial research/education only; HF `mbien/recipe_nlg`, Kaggle mirrors), `m3hrdadfi/recipe_nlg_lite` (~7K, MIT), Recipe1M+ (research only, access request; later), Food.com/Allrecipes/Epicurious Kaggle mirrors (verify each license; many scraped/copyright-unclear).
  - General language: FineWeb (English), FineWeb2/CulturaX (Indonesian), Wikipedia dumps. CC-100/OSCAR optional.
  - Ontology/terms: Wikidata en/id labels (CC0), USDA FoodData Central (public domain), Open Food Facts (ODbL).
- Split and leakage controls:
  - Group near-duplicate recipes, translations, and same-source variants by recipe family/source before train/validation/test split.
  - Generate synthetic SFT and evaluation templates only after splitting.
  - Hold out template forms and paraphrases so test questions are not copies of training templates.
  - Decontaminate general text against final test items.
  - Keep a dev set for iteration and a final test set untouched until decisions are done.
  - Hand-written bilingual eval set drafted by assistant, reviewed/corrected by user including native Indonesian check. (My call.)

## Baselines, evaluation, and metrics

### Baselines

- Dense tiny transformer.
- Routed internal memory variants.
- RAG over the same corpus with the same tiny generator model:
  - Generator fine-tuned with retrieved contexts.
  - Controls: no-retrieval, BM25, exact Flat vector retrieval, oracle-context.
  - Use a pretrained embedding model for the initial vector baseline; count its parameters, storage, and compute in RAG costs.
  - Add HNSW only after exact search is a measured bottleneck.

### Task order

1. Controlled synthetic/counterfactual recipes with novel dish names, quantities, steps, and known training exposures; exact short answers. Start with simple overfit/copy tests.
2. Only after dense baseline is above chance and below ceiling with interpretable behavior, move to natural cooking QA.
3. Decisive comparisons repeated at two or more model sizes and three or more random seeds.

### Grading

- Factual recall: exact or unit-normalized short-answer accuracy where possible; multiple acceptable forms for units/paraphrases.
- Retrieval: recall@k, MRR, evidence faithfulness.
- Open-ended answers: rubric + user spot review + LLM judge. Judge is blind to model identity and answer order, and its scores are validated against human labels on a sample.
- Report per-language slices separately (English vs Indonesian).
- Report paired bootstrap confidence intervals and seed variance. Size eval sets from pilot variance.
- Separate dev and final test sets.

### Busy-box / resource metrics

- Report serialized weight bytes, peak RAM/RSS, KV-cache bytes, and for RAG: documents + index + embedder bytes.
- "Bytes per stored fact" is only reported on the structured synthetic benchmark where facts are countable with an explicit definition. Not for natural recipes or distributed weights.

### Budget matching and comparison tracks

Match across variants: training tokens, SFT examples, optimizer/tuning budget, memory-layer placement, quantization, runtime environment. Count router/key parameters, attention, and RAG overhead.

Two tracks, both reported:
1. **Equal total stored parameters** across dense/routed variants (report active parameters separately). Tests memory layout and footprint. RAG reported at equal total storage.
2. **Equal active parameters/compute per token**. Routed variant then has larger total storage. RAG cannot be matched on "active parameters"; report its query + retrieval + prefill + decode cost separately. Tests speed at equal compute.

Speed ranked by end-to-end wall-clock, plus breakdowns. Report measured FLOPs/tokens where useful, not as primary.

### Speed target (100 tokens/second)

Underspecified numbers fixed in benchmarking protocol:
- CPU-primary, batch size 1, fixed context/prompt length and output length, fixed thread count, specified quantization, warm-up runs.
- Report median and p95 over multiple runs.
- Separate metrics: time to first token (TTFT), retrieval time, prompt prefill time, decode tokens/sec, total per-question latency.
- Benchmark dense model early on real hardware. Apply equivalent optimization to every variant and recheck quality after quantization.

## Multimodal phase (separate later design)

- Deferred out of phase 1 to keep scope decisive.
- Frozen pretrained frontends: small CLIP/SigLIP-class vision encoder, speech-to-text (faster-whisper/Vosk), small audio-event classifier (YAMNet/PANNs/CLAP).
- Video = sampled frames + audio, temporal pooling, sliding window for live stream.
- One tiny locally trained toy encoder later to learn wiring into the trunk.
- User decision already made: frozen frontends + one toy local encoder later.

## Phase 1 scope cap

Short-form bilingual cooking/fact QA only:
- dense tiny transformer baseline,
- one routed variant (fixed K, learned top-k router),
- one strong RAG baseline (with controls),
- at most one explicit key-value/product-key variant if justified.
Vision/audio/video, more memory families, and general open-ended chat stay out of phase 1.

## Step-by-step build order (provisional)

0. Repo docs and working agreements.
1. Synthetic overfit/copy test: prove the training loop can memorize and recall tiny invented facts.
2. Tiny dense model + hardware throughput pilot on this PC.
3. Minimal licensed corpus collection, cleaning, license registry, leakage-safe splits, tokenizer with measured fertility.
4. Dense pretrain → SFT → frozen evaluation harness. Freeze eval before comparisons.
5. BM25/Flat RAG baseline with retrieval-conditioned SFT and controls.
6. Learned vs random/fixed/hash routing comparison at matched budgets.
7. One explicit key-value/product-key variant only if justified by step 6.
8. Inference optimization/quantization and full speed benchmark (pilot was early; final pass here).
9. Later separate design: frozen pretrained encoders + projector, video/streaming, tiny toy encoder.

Each step ends with discussion; architecture changes allowed before moving on.

## What is left to planner

- Exact model hyperparameters for two sizes, K, top-k, context length, vocab size, data volumes, training token budget.
- Concrete routing placement and routing mechanism (top-k, straight-through, load-balancing details).
- Implementation details for optional explicit key-value/product-key memory.
- Code structure, tests/self-checks (synthetic recall tests, split-leak checks, speed smoke test), experiment logging format.
- Dataset download steps and license verification per chosen source.
- Inference stack for 100 tok/s target (PyTorch CPU, ONNX, quantization approach).
- Benchmark protocol constants (prompt/answer lengths, thread count, number of runs).
- Size of pilot variance study for eval-set sizing.

## Default calls folded in from review (user can override)

- Primary test is seen-fact recall; unseen-fact generalization is separate.
- Synthetic fact benchmark precedes natural cooking QA.
- K fixed; specialization/usage measured; learned-K deferred.
- RAG generator retrieval-conditioned SFT + BM25/Flat/oracle/no-retrieval controls.
- Exact/unit-normalized grading for factual recall; judge only for open-ended, blind and human-validated.
- Phase 1 scope capped; multimodal moved to separate later design.
- Eval set drafted by assistant, reviewed/corrected by user.
- Runtime memory writes deferred; training-time gradient learning only in phase 1.
