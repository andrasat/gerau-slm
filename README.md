# Gerau (`gerau-slm`) — a tiny bilingual Indonesian-first cooking SLM with routed internal memory

*Gerau* is a classical Malay word for a royal/palace cook (*juru masak istana*).

**Gerau** is a learning-by-building project: train a tiny Indonesian-recipe-first, bilingual (Indonesian + English) small language model **from scratch** in Python/PyTorch — designed so both Indonesian speakers and readers outside Indonesia can explore Indonesian dishes and cooking — with a freestanding C11 inference core (`native/`).

Phase 1 tests one narrow research question:

> Under fixed training data, trunk, and compute budgets, does replacing some FFN layers with a routed multi-region memory change seen-fact recall compared with dense FFN baselines and a fair BM25 RAG baseline?

Phase 1 is text-only, short-form cooking/fact QA: dense baselines (`Dense-Small`, `Dense-Large`), a routed variant (fixed `K` experts, learned top-k router, hash/random routing controls), and BM25 RAG. Vision/audio, explicit key-value memory, and runtime memory writes are later phases.

The canonical design is [`docs/superpowers/specs/2026-12-20-cooking-slm-design.md`](docs/superpowers/specs/2026-12-20-cooking-slm-design.md); the step-by-step plan is [`docs/superpowers/plans/2026-12-27-cooking-slm-implementation-plan.md`](docs/superpowers/plans/2026-12-27-cooking-slm-implementation-plan.md). Current state lives in [`docs/HANDOFF.md`](docs/HANDOFF.md).

## Status (2026-12-29)

| Step | State |
| --- | --- |
| 0 — Scaffold, config, spec-first verification workflow | Done |
| 1 — Overfit/copy test, tokenizer, model, data, training loop | Done (dev-only sanity run passed) |
| 2 — CPU throughput pilot, routing, quant, KV cache, C kernels | Dev-Mac pilot done; **Ryzen target-PC benchmark gate still open** |
| 3 — Synthetic bilingual controlled task + fast routing pilot | Done (dev-only) |
| 4 — License-verified corpus, frozen 3-way splits, 12k byte-BPE tokenizer | Done |
| 5 — Dense synthetic & natural baselines + frozen eval manifest | Done (dev-only) |
| 5b — Freestanding C11 dense inference engine, byte-BPE tokenizer, CLI | Done (L2/L1 PyTorch parity checks passed; dev-only timings) |
| 6 — Fair BM25 RAG baseline & faithfulness evaluation | Done (dev-only) |
| 7 — Full routed vs dense vs BM25 RAG grid (synthetic + natural) | In progress (dev-only synthetic; review fixes queued) |
| 8 — Routed + int8 + Android/WASM/embedded C core + final Ryzen benchmark | Not started |

Source licenses and hashes are recorded in [`configs/data_registry.json`](configs/data_registry.json) and [`docs/datasets.md`](docs/datasets.md) (raw/processed `data/` stays local and gitignored). **All timings recorded so far are dev-machine only** (Apple M4 Pro); authoritative speed, latency, and quantization numbers must come from the Ryzen 5 3600 target machine.

## Repository layout

```text
src/slm/          Python package (CPU-first, Python 3.12 compatible; package name `gerau-slm`)
  config.py       model geometry, validation, parameter counts
  tokenizer.py    lossless byte tokenizer + 12k ByteBPETokenizer
  corpus.py       license-verified EN/ID corpus cleaning, family grouping, splits, decontamination
  data.py         synthetic & natural datasets, packing, and encoding helpers
  model.py        causal Transformer, static KV cache, dense/routed FFN
  routing.py      learned / hash / random routers + gathered top-k experts
  train.py        deterministic pretrain/SFT loop, aux loss, optimizer, checkpoints
  eval.py         cloze & generative QA, bootstrap CIs, routing inspection, manifests
  rag.py          BM25 index, UTF-8 chunking, mixed-context SFT, faithfulness metrics
  quant.py        int8 quantization (dense + routed experts) and parity checks
  export.py       SLM1 dense weights & SLMT tokenizer binary exporters for C core
  bench.py        decode TTFT / tok-s / RSS benchmark harness
scripts/          runnable experiments and utilities
  param_count.py        parameter-budget table for the approved configs
  overfit_test.py       Step 1 synthetic memorization/recall experiment
  bench_cpu.py          Step 2 CPU throughput pilot protocol
  step3_pilot.py        Step 3 synthetic routing pilot
  step4_prepare_corpus.py Step 4 corpus preparation, splits, and 12k BPE tokenizer
  step5_dense_eval.py   Step 5 dense synthetic + natural baselines
  export_dense_c.py     Step 5b PyTorch -> SLM1/SLMT export and C parity check
  step6_bm25_rag.py     Step 6 BM25 RAG baseline evaluation
  step7_grid.py         Step 7 full 6-variant grid (dense vs routed vs BM25 RAG)
native/           freestanding C11 inference core (the primary fast & on-device path)
  core/           OS-free kernels (`slm_kernels`), dense model (`slm_model`), byte-BPE (`slm_bpe`)
  platforms/cli/  pthread microbenchmark CLI (`bench_kernels`) and inference CLI (`slm_cli`)
  tests/          ASan/UBSan C kernel and model tests
configs/          data registry, frozen split/eval manifests, natural eval templates
tests/            example tests (test_*.py) and property suites (spec_*.py)
docs/             design, plan, handoff, dataset/weight-format docs, experiment records
artifacts/        local checkpoints/logs/benchmark outputs (gitignored)
opencode.jsonc    OpenCode agent-swarm configuration (see docs/OPENCODE_SWARM.md)
AGENTS.md         project working agreements
```

## Setup

Requires Python 3.12 (the target machine and `.python-version` both pin 3.12).

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

Runtime dependencies (pinned in `pyproject.toml`): `torch`, `numpy`, `pyarrow`. Dev/verification extras (`[dev]`): `pytest`, `hypothesis`, `crosshair-tool`, and `hypothesis-crosshair`. The C core needs only a C11 compiler and `make`.

## Quickstart

Run from the repository root:

```bash
# Parameter-budget table for the approved model configs
.venv/bin/python scripts/param_count.py

# Full Python suite (example + property-based spec tests)
.venv/bin/python -m pytest -q

# C core: build libraries + ASan/UBSan tests + CLIs
make -C native all

# Standalone C kernel benchmark
./native/build/bench_kernels --threads 1,4,6,12 --warmup 5 --runs 20 --json

# Reproduce local data splits and 12k BPE tokenizer (requires network on first run)
.venv/bin/python scripts/step4_prepare_corpus.py
```

On the Ryzen 5 3600 target PC, the mandatory Step 2 gate run is:

```bash
make -C native clean && make -C native all ARCH_FLAGS="-mavx2 -mfma"
.venv/bin/python scripts/bench_cpu.py --machine-label ryzen-target \
    --output artifacts/step2_bench/ryzen_target_pilot.json
```

`--machine-label ryzen-target` is only accepted for the full protocol on an x86_64 Linux host; everything else is recorded as `dev-only`.

## Verification approach

The project is spec-first: each module gets a written spec before implementation, and claims carry a verification level (L0 empirical, L1 example, L2 property-based "no counterexample found", L3 exhaustive). Property tests use Hypothesis (plus a CrossHair symbolic backend via `hypothesis-crosshair`), and differential tests compare the C core against PyTorch. Empirical experiment outcomes are recorded in `docs/experiments/` and are never called "verified" or "proven". See the plan §1.7 for details.

## Documentation

- [`docs/HANDOFF.md`](docs/HANDOFF.md) — current state, fixed decisions, next steps
- [`docs/superpowers/specs/2026-12-20-cooking-slm-design.md`](docs/superpowers/specs/2026-12-20-cooking-slm-design.md) — approved canonical design
- [`docs/superpowers/plans/2026-12-27-cooking-slm-implementation-plan.md`](docs/superpowers/plans/2026-12-27-cooking-slm-implementation-plan.md) — approved implementation plan and decision record
- [`docs/datasets.md`](docs/datasets.md) & [`docs/weight_format.md`](docs/weight_format.md) — corpus provenance and `SLM1`/`SLMT` binary specs
- [`docs/experiments/`](docs/experiments/) — per-step verification and experiment records
- [`docs/reviews/2026-12-29-full-repo-review.md`](docs/reviews/2026-12-29-full-repo-review.md) — full repository review and ordered fix plan
- [`docs/2026-12-19-brainstorm-notes.md`](docs/2026-12-19-brainstorm-notes.md) — background notes
- [`docs/OPENCODE_SWARM.md`](docs/OPENCODE_SWARM.md) — agent/model setup used to run the project
- [`AGENTS.md`](AGENTS.md) — working agreements

## License

Project code and documentation are MIT-licensed (see [`LICENSE`](LICENSE)). This does **not** cover non-commercial/share-alike datasets, SFT datasets, retrieval indexes, or weights derived from restricted data; verify the source, license, and hash of any dataset before use.
