# Cooking SLM from scratch with routed internal memory — design

Date: 2026-12-20
Status: draft for approval

## Intent and why

The user wants to learn how a small language model works by building one end to end, not by fine-tuning someone else's model. A second aim is a research question about retrieval: can a model answer questions faster, with a smaller footprint, and with more relevant knowledge per byte/compute if internal knowledge memory uses a better data structure or region layout?

The concrete scenario is a cooking-focused, bilingual (English and Indonesian) small language model. It starts with no cooking knowledge, learns from a text corpus, and stores what it learns inside the model rather than in an external vector database. A standard external retrieval pipeline (embeddings + vector index) serves as the baseline to compare against.

## Success criteria

- The user understands every part of the system: tokenizer, data pipeline, transformer, memory/routing, training loop, evaluation, inference.
- The model can run on budget CPU or GPU hardware at about 100 tokens/second for generation.
- The first milestone is a text-only English/Indonesian cooking model with routed memory, measured against a dense-weight baseline and an external RAG baseline on retrieval quality, latency, and memory footprint.
- No deadline. This is a learning project.

## Working style

- Build step by step. Each step includes discussion so the user learns the concepts before or alongside the code.
- Architecture can change as understanding grows; design changes are allowed and expected.
- Prefer small, readable code the user can explain.
- Record decisions and experiments in repository docs.
- **Who writes code:** the user writes the implementation at each step; the assistant explains concepts first, gives hints, reviews, and coaches. The user learns by implementing, not just reading.

## Goals

1. Build a tiny transformer language model from scratch in Python/PyTorch: tokenizer, dataset pipeline, attention, FFN, training loop, sampling/inference.
2. Add an internal memory module that can be swapped between candidate data structures.
3. Make per-region routing learned; the number and specialization of regions emerge during training rather than being hard-coded to human labels.
4. Compare memory structures and an external retrieval baseline with shared corpus, questions, and metrics.
5. Support English and Indonesian cooking text plus enough general text to preserve language skill.
6. Later phases: frozen pretrained vision/audio frontends projecting into the model; video as sampled frames; one tiny locally trained toy encoder to learn the wiring.
7. Optimize inference for budget hardware; target about 100 tokens/second with a tiny quantized model.

## Non-goals

- Training a frontier-scale LLM or matching large-model quality.
- Training vision/audio encoders from scratch as production perception frontends.
- Training a video-language model from scratch.
- Scraping websites against their terms of service.
- Fine-tuning an existing pretrained LLM as the core deliverable.
- Building a polished product or UI in early phases.

## Anti-goals

- Hiding the machinery behind large libraries so the user cannot explain it.
- Optimizing benchmark numbers by leaking eval data or measuring on training questions.
- Claiming a "new data structure" without a fair baseline and controlled comparison.
- Letting the project sprawl into many parallel features before the text core works.

## Constraints

- Hardware: AMD Ryzen 5 3600 (6 cores/12 threads), 32 GB RAM, AMD RX 5600 XT 6 GB VRAM (no CUDA), Python 3.12.
- CPU-first training and inference; DirectML/ONNX/quantized runtime optional, to be benchmarked.
- Tiny model only: low millions of parameters (rough guess 5–15M; final size set in planning).
- Two languages: Indonesian and English. Both Latin script; one shared tokenizer.
- Data licenses: many recipe corpora are research/non-commercial or have unclear copyright. Record source URL, license, and hash per dataset; do not redistribute raw data without checking terms.
- Learning goal outranks speed of delivery.

## Decided approach

### Knowledge location and learning rule

- Knowledge lives inside the model as parametric/internal memory. The model starts empty and learns from the corpus.
- Phase 1 learning happens during training via gradients. Runtime insertion of facts (updating memory without retraining) is a later experiment, not phase 1. (My call; can be revisited.)
- Training is two-stage: **1a pretraining** by next-token prediction on raw recipe/general text, then **1b supervised fine-tuning (SFT)** on bilingual cooking Q&A / instruction pairs. This keeps pretraining clean and makes direct QA behavior an explicit second stage.

### Architecture shape

- Shared tiny transformer trunk for text, with a pluggable internal memory module.
- The memory module has learned routing: a router assigns knowledge/query processing to memory regions. Region count is a tunable slot count, not named human categories. Specialization and effective region count are measured, not assumed.
- Initial memory baseline: standard dense FFN layers (today's default). Then a routed multi-region version (MoE-like expert banks, top-k learned routing). Then alternative data structures, with explicit key-value / product-key slots as the next candidate; neural memory modules only if time and evidence justify.
- Candidate structures differ in how knowledge is stored and retrieved, and can be compared behind one interface.

### Language and corpus

- English + Indonesian cooking recipes (ingredients, equipment, methods, steps), plus general text in both languages to retain grammar.
- Oversample Indonesian general text because open Indonesian data is scarcer.
- Candidate sources (verify license before use): HF junwatu/indonesian-recipes (research terms), Kaggle albertnathaniel12/food-recipes-dataset, Indonesian Wikibooks/Wikipedia, RecipeNLG (non-commercial research only) or RecipeNLG lite (MIT), FineWeb/FineWeb2/CulturaX, Wikipedia dumps, Wikidata labels (en/id), USDA FoodData Central, Open Food Facts.
- Train/validation/test splits with held-out recipes and a hand-written bilingual cooking Q&A/step set. Synthetic question templates can scale training/eval data but must not leak held-out recipes.
- The initial hand-written eval set is drafted by the assistant, then reviewed and corrected by the user (including native Indonesian checking). (My call; user can change.)

### Baselines and evaluation

- Dense-weight tiny transformer (no extra explicit memory).
- Routed internal memory variants.
- External RAG pipeline over the same corpus: embedding model + vector index + generator. HNSW for fast in-memory and/or Flat for small exact; compare fairly. RAG uses the same tiny generator model as the dense/routed variants.
- Comparison budgets: run **two tracks**. (1) Equal total stored parameters across dense and routed variants, reporting active params separately — tests memory layout and footprint. (2) Equal active parameters/compute per token — routed variant then has larger total storage; tests speed at equal compute. Report both tracks for RAG too.
- Answer grading combines three layers: a small checkable rubric per question, user spot review, and an LLM judge scoring against the rubric. Exact match is not the primary method.
- Metrics: retrieval/answer quality, held-out language quality (perplexity/loss by language), latency (tokens/sec, retrieval ms), memory footprint (weights bytes, memory bytes per stored fact, KV cache), and forgetting/retention after updates where applicable.
- Report costs honestly; equalize data and question sets across comparisons.

### Multimodal phase (later)

- Frozen pretrained frontends only: small CLIP/SigLIP-class image encoder, speech-to-text (faster-whisper/Vosk), small audio-event classifier (YAMNet/PANNs/CLAP). Video = sampled frames + audio, temporal pooling, sliding window for live stream.
- One tiny locally trained toy encoder later to learn how encoders wire into the trunk.
- Phase 1 stays text-only.

### Step-by-step build order (provisional)

0. Repo docs and working agreements.
1. Data collection, cleaning, license registry, train/val/test splits.
2. Bilingual tokenizer.
3. Dense tiny transformer baseline: pretraining loop on raw text, SFT loop on Q&A pairs, sampling, eval.
4. Refactor memory into a swappable module (dense baseline behind interface).
5. Routed multi-region memory with learned router; inspect emergent specialization.
6. Add alternative data structure(s), e.g. explicit key-value/product-key memory; run comparisons vs dense and RAG.
7. Inference optimization/quantization; benchmark tokens/sec on budget CPU (and optional GPU).
8. Frozen pretrained encoders + projector experiments; video/sample-stream handling.
9. Tiny toy encoder; packaging/hosting docs.

Each step ends with discussion; architecture changes are allowed before moving on.

## What is left to the builder / planner

- Concrete model hyperparameters, tokenizer vocabulary size, context length, training token budget, and data volume for a CPU-feasible first run.
- Specific routing mechanism (top-k, Gumbel, VQ) and how specialization/emergent region count is measured.
- Exact implementation of explicit key-value/product-key memory inside the tiny transformer and how it is trained.
- Detailed code structure, tests/self-checks, experiment logging format.
- Dataset sizes and exact download steps, plus license verification per chosen source.
- Inference stack for the 100 tokens/sec target (PyTorch CPU, ONNX, custom kernel, quantization approach).
- How much phase-1 effort goes into RAG baseline as a fair control.

## Open choices the user can override

- Model scale (rough 5–15M params) and context length.
- Phase 1 training-time-only memory updates vs runtime writes.
- Which alternative memory structure gets implemented first after routed dense regions.
