# Brainstorm notes — 2026-12-19

Initial planning conversation for the `research-slm` repository. No code written yet. Design is not approved; this is a working record.

## Goal

Build a small language model (SLM) from scratch to learn the whole stack end to end: tokenizer, data pipeline, architecture, training loop, evaluation, inference.

Not fine-tuning an existing model. Code should stay small, readable, and explainable by the author.

## Research direction: retrieval and memory

Question: how can a language model get the answer to a question from stored knowledge faster, with a smaller footprint, and with better "logical efficiency" (more relevant knowledge per byte/compute)?

Working hypothesis: the data structure that stores and queries knowledge is the main lever. Try a new structure or improve an existing one.

### Memory location

Knowledge lives inside the model's own weights/memory, not in an external vector database. The model starts empty and learns from an external corpus. This is parametric memory.

### Memory layout decision (for now)

- Memory design includes **learned per-region routing**.
- Separate memory regions with their own data structures, plus a learned router that sends knowledge/query to regions.
- **Region count and specialization emerge during training** (not fixed named regions defined up front).

### Baseline

A known retrieval pipeline over the same corpus and questions, compared on:

- answer / retrieval quality
- latency
- memory footprint

Candidate baselines: weights-only tiny transformer, standard embedding + vector index (e.g. HNSW / IVF-PQ).

## Background discussed

### What SLMs can do

Classification, information extraction, summarization, Q&A / RAG, narrow chat assistant, code tasks, translation/rewriting, structured generation, short-context reasoning, moderation, private/on-device inference.

### Hardware constraints

- CPU: AMD Ryzen 5 3600, 6 cores / 12 threads
- RAM: 32 GB
- GPU: AMD Radeon RX 5600 XT, 6 GB VRAM, no CUDA
- Python 3.12
- From-scratch training will target a tiny model (millions of parameters). Larger training would need rented hardware. Runtime options: CPU or PyTorch DirectML.

### Weights vs memory

- A weight is a learned numeric coefficient — the strength of a connection. "Weight" does not mean importance score.
- Knowledge is stored distributed across many weights, not one slot per concept. Updating one thing touches shared weights, which causes interference and forgetting.
- "Weights" are one memory type (parametric). Other types: working memory (context window, KV cache), external non-parametric stores (documents, embeddings, indexes), symbolic/knowledge graphs, and runtime-updated neural memory modules (research).
- Frontier systems in 2026 are hybrids: large transformer weights (often mixture-of-experts), long context + KV cache, retrieval and tools, product memory stored externally and injected into prompts, test-time reasoning. No shipped frontier model updates its own weights online in production.
- Analogy to a child learning a word is useful intuition only; the brain does not train by backprop.

### How a transformer FFN stores knowledge as key -> value

Residual stream vector `x` at each token position. FFN:

```
h = relu(W1 @ x)   # W1 rows = keys, dimension d -> m
y = W2 @ h         # W2 columns = values, dimension m -> d
```

- `score_i = k_i · x`: how well each key matches the input.
- `h_i = relu(score_i)`: neuron fires when match passes threshold.
- `y = sum_i h_i * v_i`: fired neurons write their values into the residual stream.
- FFN behaves as associative memory; attention (`softmax(QK^T)V`) is also associative, and the KV cache is an explicit per-token key-value store.
- Knowledge is spread over layers and neurons with superposition and no clean editable address.

### Modularity and brain-like regions

- No shipped LLM has hard-wired brain-like regions. Functional specialization emerges softly: early layers handle syntax/local patterns, middle layers factual recall, attention heads specialize; overlapping and distributed.
- Mixture-of-Experts is the closest production analogue: many FFN experts, learned top-k router per token. Experts specialize statistically, not into clean task regions. Sparse compute, dense storage.
- Modularity also exists outside the model: multimodal encoders, tool use, separate embedder/reranker/classifier models.
- Brain modularity is itself overlapping and plastic; avoid phrenology-style claims.

### Data structures for weights and memory (standard practice today)

- Model weights: dense tensors (contiguous multidimensional arrays), usually bf16/fp16, increasingly fp8/fp4/int4 with scaling factors. Serialized with `.safetensors`, `.gguf`, PyTorch checkpoints.
- Token embeddings: lookup table — one row per vocabulary token, direct index access.
- FFN: dense matrices used as associative memory; MoE stores many FFN expert blocks in one big tensor and indexes active blocks with a router.
- At inference, weights are loaded from disk into GPU memory (VRAM/HBM) or CPU RAM. Fine-tuned adapters (LoRA) are small low-rank matrices layered on frozen base weights.
- Generation is matrix multiplication (blocked GEMM, then GEMV for single-token decode), not a lookup. Each token streams active weights through compute units. Decode is memory-bandwidth bound: speed depends on how many bytes are read per token.
- MoE reduces bytes read per token (only active experts), though all experts must stay stored. Quantization reduces bytes per weight.
- KV cache grows with context and is stored as dense per-layer tensors; PagedAttention manages it in blocks.
- Unexpected note: "all parameters loaded" is approximately right for dense models. For MoE all experts usually stay in memory but only a subset runs per token. Quantized weights change bytes per weight, not the tensor layout.
- External retrieval indexes use tree/quantized structures such as HNSW, IVF-PQ, DiskANN, ScaNN. These are relevant as the baseline, not as internal weight layout.

## Alternatives to dense tensors (storage structures for learned memory)

Dense tensors remain the default because GPU kernels and GEMM are built for them. Alternatives mostly replace or augment part of the memory, not all weights.

- **Sparse / structured sparse matrices** (CSR/CSC, block sparse, 2:4): fewer stored/computed entries. Cons: irregular access hurts hardware efficiency, accuracy loss, mostly research.
- **Mixture-of-Experts / routed expert blocks**: sparse compute, specialization. Cons: all experts stored, router load-balancing and overhead; tensor is still dense inside each expert.
- **Low-rank / factorized matrices** (LoRA, SVD, tensor train, Tucker, Monarch, butterfly): fewer parameters. Cons: rank limits capacity, extra compute, best as adapters or compression.
- **Quantization / codebooks** (PQ, GPTQ, AQLM, 1-bit, ternary): store weights as small integers or codebook indices. Pros massive compression, cheap lookup-table matmul. Cons accuracy loss, decode overhead, kernel support.
- **Explicit key-value / product-key memory slots**: learnable keys and values; lookup by key or product keys. Pros editable facts, sublinear sparse retrieval, clear addressing. Cons discrete routing needs tricks (top-k, straight-through, VQ), collisions, research-stage integration.
- **Neural memory modules** (fast weights, modern Hopfield, delta-rule memory, linear attention / Mamba / RWKV state, Titans-style runtime updates): fixed-size state, runtime learning. Cons bounded capacity, interference and forgetting, weak on precise recall.
- **Tensor decompositions** (CP, Tucker, Tensor Train): compression with structured contraction. Cons expensive contractions, rank selection.
- **Symbolic / graph / hypergraph knowledge**: explicit, editable, interpretable, supports discrete reasoning. Cons entity linking, brittle on language, hard to train jointly with continuous nets.
- **Base weights + sparse deltas** (adapters, knowledge-editing methods, sparse masks): cheap updates. Cons deltas accumulate and interfere; merging and scaling hard.

Practical frontier pattern: dense tensors + quantization for footprint + MoE for sparse compute. Structured alternatives are active research at memory layers.

Update to data-structure answer given to user: 3 corrections on inference — weights load into GPU memory; retrieval is matmul not lookup; speed is bound by memory bandwidth; MoE reads only active experts per token though all are stored; offload to RAM is much slower.

## Best practices by data structure (state of practice as of 2026)

No single structure fits all data. Choose by access pattern, update frequency, exact vs fuzzy match, sparsity, hardware.

- **Dense tensors:** default for universally-used learned patterns (language skill, embeddings, attention/FFN). Keep hot path dense/contiguous; compress via quantization, not ad-hoc sparsity. Use when every input needs the weights.
- **Sparse matrices:** use block sparsity or hardware-supported 2:4, not unstructured CSR on GPU. Real fits: graphs/adjacency, recommenders, pruned models with kernel support. CPU-side SciPy sparse fine.
- **MoE / routed expert blocks:** scale total capacity at fixed per-token compute for heterogeneous domains. Best practices: many experts, top-2/top-k, load-balancing loss, shared expert plus routed experts, expert parallelism. Memory capacity unchanged; all experts stored.
- **Low-rank / factorized:** adaptation and compression. LoRA on attention/MLP projections, rank 8-64, frozen base; QLoRA for low VRAM. Avoid tiny ranks on knowledge-heavy layers. Tensor decompositions need post-decomposition fine-tuning.
- **Quantization / codebooks:** inference deployment default. 4-bit weights (GGUF/AWQ/GPTQ), group scales; FP8 on supported GPUs; quantize KV cache; QAT or ternary/1.58-bit training for extreme compression. Keep activations higher precision; measure task drop. Embedding PQ/OPQ is the vector-index analogue.
- **Explicit key-value / product-key memory slots:** when facts need addresses, updates, or huge sparse capacity. Product keys split the key to get ~sqrt(N) lookup; top-k sparse reads; Gumbel/straight-through or separate routing loss. Inside an LLM still research; production analogue is external vector DB/RAG or large embedding tables.
- **Neural memory modules / SSM states:** long sequences, streaming, fixed-size state, online adaptation. Best practice: hybrid with attention (attention for exact recall, SSM/linear attention for throughput/long context); DeltaNet-style for in-context recall. Pure attention replacement still risky for precise retrieval.
- **Graph / hypergraph / symbolic knowledge:** entities with many relations, multi-hop reasoning, auditable stable rules, fixed schemas. Best practice: LLM extracts entities/triples into a graph, graph retrieval grounds LLM (GraphRAG-style); govern schema. Poor fit for raw language skill.
- **Base weights + sparse deltas:** adapters per tenant/task, personalization, cheap specialization. Freeze base, merge for serving, avoid stacking interfering deltas. Knowledge editing via deltas mostly research; changing facts belongs in external/explicit memory today.
- **Vector indexes (external baseline):** HNSW for low-latency in-memory; IVF-PQ / DiskANN for memory-constrained or disk-scale; Flat for small exact; hybrid BM25 + dense with reranker. Tune chunking and eval recall@k.
- **Embedding lookup tables:** dense row lookup, direct index. Use hashing or sharding for huge vocab; quantize for storage.

Practical LLM stack today is a hybrid: dense weights for skills, MoE for scale, quantization for deployment, KV cache/context for working memory, external vector/KG for fresh or exact knowledge, LoRA for adaptation.

## Example scenario discussed (proposed, illustrative)

Cooking-focused SLM. User picture: multilingual questions, cooking knowledge (equipment, recipes, methods, steps), plus vision, audio, reasoning/planning. Proposed hand-named regions:

1. language processing
2. cooking understanding
3. visual recognition
4. audio recognition
5. reasoning/planning

Assessment given:

- Good as system sketch; regions should be seeded as banks/slots and allowed to specialize, not hard-coded to 5 labels, consistent with emergent specialization.
- Modality boundary (text/image/audio) is real because data types and encoders differ. Language skill vs cooking understanding share text data; they overlap as syntax vs domain facts. Better split is by modality + memory type (facts, ontology/relations, procedures) than by topic names.
- Vision/audio regions are encoders (pixels -> vectors, spectrogram -> vectors), not key-value fact stores. Audio has two jobs: ASR for spoken questions, and sound-event recognition for cooking sounds.
- Reasoning/planning is computation/working memory, not a static memory region. It can be an iterative loop/scratchpad over shared trunk plus procedural memory slots.
- Recommended architecture shape: shared transformer trunk + modality encoders projecting into shared space + routed memory banks (MoE/explicit KV/graph) that specialize; hierarchical router may first separate modality then knowledge type.
- Feasibility on CPU 6 GB: full multimodal multilingual from scratch is too heavy. Need to decide whether vision/audio encoders are tiny/toy and trained locally, or frozen pretrained small models with only the router/SLM built from scratch.

## Language scope decision

Start with 2 languages: Indonesian and English. Shared byte-level BPE tokenizer over both corpora (Latin script for both); oversample Indonesian since open general text is scarcer than English.

## Video and live-streaming notes

Video understanding is possible with the same stack: sampled frames (commonly 1 fps default, higher for fast action) -> frozen image encoder -> temporal pooling/attention over a window -> trunk. Audio track processed separately by ASR/sound-event encoder.

Live stream adds constraints: bounded latency, rolling/sliding window over recent frames, adaptive frame rate driven by motion/frame change, event triggers, ring buffer, summarize old events into episodic memory instead of storing every frame. Real-time on this hardware only with low fps + small frozen encoders. Training a video VLM from scratch is out of scope.

## Cooking data sources (verify each license before use)

- Indonesian recipes: HF `junwatu/indonesian-recipes` (custom research-use terms; underlying recipe content belongs to original authors), Kaggle `albertnathaniel12/food-recipes-dataset` (~15k rows, Open Database license), HF `LorthGyu/indonesian-recipes` (tiny 320 rows, MIT). Indonesian Wikibooks cookbook / Wikipedia food articles (CC BY-SA) as cleaner text.
- English recipes: RecipeNLG (2.2M, CC BY-NC-SA 4.0, non-commercial research/education only; HF `mbien/recipe_nlg`, Kaggle `saldenisov/recipenlg`), RecipeNLG lite (~7K, MIT), Recipe1M+ (1M+ recipes + 13M images, research only, access request), Food.com recipe datasets on Kaggle (copyright murky/scraped; check terms), Epicurious/Allrecipes Kaggle mirrors (licenses vary).
- General language: FineWeb (English), FineWeb2 (Indonesian), Wikipedia dumps (CC BY-SA), OSCAR/CulturaX/CC-100. Oversample Indonesian.
- Food ontology/parallel terms: Wikidata labels in en/id (CC0), USDA FoodData Central (public domain), Open Food Facts (ODbL).
- Eval: hand-written bilingual cooking Q&A + recipe-step set; synthetic templates generated from recipes. Need train/held-out split.
- Later multimodal: Food-101, UEC Food-256, Indonesian food image datasets on Kaggle, Epic-Kitchens / YouCook2 / HowTo100M (research/ToS caveats).

Caution: many recipe corpora are non-commercial or research-only, and recipe prose may be copyrighted. Track source URL, license, and hash per dataset. Do not redistribute raw data without checking terms.

## Vision/audio recommendation (proposed)

Do not train perception encoders from scratch on CPU. Use small frozen pretrained frontends; build tokenizer, trunk, memory modules, router, training loop from scratch.

- Vision: frozen small CLIP/SigLIP-class image encoder (e.g. OpenCLIP ViT-B/32, MobileCLIP, SigLIP-base), run CPU/ONNX; train a light projector into trunk. For video: frame sampler + same encoder + temporal pooling.
- Speech: faster-whisper tiny/base or Vosk for streaming ASR -> text into trunk.
- Sound events: YAMNet or PANNs/AST/CLAP small classifier for cooking sounds (check target classes exist before committing).
- CPU is the safe default; DirectML/ONNX on the RX 5600 XT optional.
- Phasing: phase 1 text-only core with routed memory, then add frozen encoders + projector experiments.
- **Decision (2026-12-20):** use frozen pretrained frontends, plus one tiny toy locally trained encoder later to learn the wiring.

## Working style and success criteria

- Build step by step, with substantial discussion at each step; user wants to learn every part and allows architectural changes along the way.
- No fixed timeframe; this is a learning project.
- Success = the user understands the whole system, and the model can be hosted on budget CPU/GPU hardware with decent performance (target about 100 tokens/second generation).
- Phase 1 text-only EN/ID cooking model with routed memory compared against dense baseline and RAG is the first milestone; deeper success is understanding + hosting performance, not a deadline.

## Open questions

1. Exact memory data structure candidates to compare (dense FFN baseline plus sparse routed regions, product-key / explicit KV memory, neural memory modules).
2. Model scale, corpus, and evaluation tasks for the tiny from-scratch model.
3. Build order details: standalone retriever test first, then tiny transformer with swappable memory module.
4. Training runtime: CPU vs DirectML on the 6 GB AMD GPU.
5. Region emergence mechanism: how learned per-region routing is implemented (top-k router, VQ codes, Gumbel-softmax), and how to measure whether specialization actually emerged.
