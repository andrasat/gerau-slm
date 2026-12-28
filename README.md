# research-slm — a tiny bilingual cooking SLM with routed internal memory

Learning-by-building project: train a tiny English + Indonesian cooking-focused small language model **from scratch** in Python/PyTorch, and test one narrow research question:

> Under fixed training data, trunk, and compute budgets, does replacing some FFN layers with a routed multi-region memory change seen-fact recall compared with dense FFN baselines and a fair BM25 RAG baseline?

Phase 1 is text-only, short-form cooking/fact QA: dense baselines (`Dense-Small`, `Dense-Large`), a routed variant (fixed `K` experts, learned top-k router, hash/random routing controls), and BM25 RAG. Vision/audio, explicit key-value memory, and runtime memory writes are later phases.

The canonical design is [`docs/superpowers/specs/2026-12-20-cooking-slm-design.md`](docs/superpowers/specs/2026-12-20-cooking-slm-design.md); the step-by-step plan is [`docs/superpowers/plans/2026-12-27-cooking-slm-implementation-plan.md`](docs/superpowers/plans/2026-12-27-cooking-slm-implementation-plan.md). Current state lives in [`docs/HANDOFF.md`](docs/HANDOFF.md).

## Status (2026-12-28)

| Step | State |
| --- | --- |
| 0 — Scaffold, config, spec-first verification workflow | Done |
| 1 — Overfit/copy test, tokenizer, model, data, training loop | Done (dev-only sanity run passed) |
| 2 — CPU throughput pilot, routing, quant, KV cache, C kernels | Dev-Mac pilot done; **Ryzen target-PC benchmark gate still open** |
| 3 — Synthetic bilingual controlled task + fast routing comparison | Next |
| 4+ — Corpus/tokenizer, pretrain/SFT, C core v1, BM25 RAG, full grids | Not started |

No datasets have been downloaded or license-verified yet. **All timings recorded so far are dev-machine only** (Apple M4 Pro); authoritative speed, latency, and quantization numbers must come from the Ryzen 5 3600 target machine.

## Repository layout

```text
src/slm/          Python package (CPU-first, Python 3.12 compatible)
  config.py       model geometry, validation, parameter counts
  tokenizer.py    lossless byte tokenizer with special tokens
  data.py         synthetic copy/overfit datasets + encoding helpers
  model.py        causal Transformer, static KV cache, dense/routed FFN
  routing.py      learned / hash / random routers + gathered top-k experts
  train.py        deterministic training loop, optimizer, checkpoints
  quant.py        int8 quantization (dense + routed experts) and parity checks
  bench.py        decode TTFT / tok-s / RSS benchmark harness
scripts/          runnable experiments and utilities
  param_count.py  parameter-budget table for the approved configs
  overfit_test.py Step 1 synthetic memorization/recall experiment
  bench_cpu.py    Step 2 CPU throughput pilot protocol
native/           freestanding C11 inference microkernels (the primary fast path)
  core/           OS-free kernels: RMSNorm, RoPE, int8/fp32 matvec, FFN, decode
  platforms/cli/  pthread microbenchmark CLI
  tests/          ASan/UBSan C kernel tests
tests/            example tests (test_*.py) and property suites (spec_*.py)
docs/             design, plan, handoff, swarm setup, experiment records
artifacts/        local checkpoints/logs/benchmark outputs (gitignored)
opencode.jsonc    OpenCode agent-swarm configuration (see docs/OPENCODE_SWARM.md)
AGENTS.md         project working agreements
```

## Setup

Requires Python 3.12 (the target machine and `.python-version` both pin 3.12).

```bash
uv venv --python 3.12
uv pip install -e .
```

Dependencies (pinned in `pyproject.toml`): `torch`, `numpy`, `pytest`, `hypothesis`, `crosshair-tool`, and `hypothesis-crosshair`. The C core needs only a C11 compiler and `make`.

## Quickstart

Run from the repository root:

```bash
# Parameter-budget table for the approved model configs
.venv/bin/python scripts/param_count.py

# Full Python suite (example + property-based spec tests)
.venv/bin/python -m pytest -q

# C kernels: build library + ASan/UBSan tests + benchmark CLI
make -C native all

# Standalone C kernel benchmark
./native/build/bench_kernels --threads 1,4,6,12 --warmup 5 --runs 20 --json

# Step 1 memorization/recall experiment (~4.5 min on the dev Mac)
.venv/bin/python scripts/overfit_test.py

# Step 2 CPU pilot (dev-only label; long-running)
.venv/bin/python scripts/bench_cpu.py --machine-label dev-only \
    --output artifacts/step2_bench/dev_mac_pilot.json
```

On the Ryzen 5 3600 target PC, the mandatory gate run is:

```bash
make -C native clean && make -C native all ARCH_FLAGS="-mavx2 -mfma"
.venv/bin/python scripts/bench_cpu.py --machine-label ryzen-target \
    --output artifacts/step2_bench/ryzen_target_pilot.json
```

`--machine-label ryzen-target` is only accepted for the full protocol on an x86_64 Linux host; everything else is recorded as `dev-only`.

## Verification approach

The project is spec-first: each module gets a written spec before implementation, and claims carry a verification level (L0 empirical, L1 example, L2 property-based "no counterexample found", L3 exhaustive). Property tests use Hypothesis (plus a CrossHair symbolic backend via `hypothesis-crosshair`), and differential tests compare the C kernels against PyTorch. Empirical experiment outcomes are recorded in `docs/experiments/` and are never called "verified" or "proven". See the plan §1.7 for details.

## Documentation

- [`docs/HANDOFF.md`](docs/HANDOFF.md) — current state, fixed decisions, next steps
- [`docs/superpowers/specs/2026-12-20-cooking-slm-design.md`](docs/superpowers/specs/2026-12-20-cooking-slm-design.md) — approved canonical design
- [`docs/superpowers/plans/2026-12-27-cooking-slm-implementation-plan.md`](docs/superpowers/plans/2026-12-27-cooking-slm-implementation-plan.md) — approved implementation plan and decision record
- [`docs/experiments/`](docs/experiments/) — per-step verification and experiment records
- [`docs/2026-12-19-brainstorm-notes.md`](docs/2026-12-19-brainstorm-notes.md) — background notes
- [`docs/OPENCODE_SWARM.md`](docs/OPENCODE_SWARM.md) — agent/model setup used to run the project
- [`AGENTS.md`](AGENTS.md) — working agreements

## License

Project code and documentation are MIT-licensed (see [`LICENSE`](LICENSE)). This does **not** cover non-commercial/share-alike datasets, SFT datasets, retrieval indexes, or weights derived from restricted data; verify the source, license, and hash of any dataset before use.
