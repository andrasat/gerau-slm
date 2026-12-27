# Project working agreements

## What this project is

Build and understand a tiny bilingual (English + Indonesian) cooking-focused small language model from scratch, with a controlled comparison of dense FFN layers, routed expert/memory layers, and a fair BM25 RAG baseline.

Read first when relevant:
- `docs/superpowers/specs/2026-12-20-cooking-slm-design.md` — approved canonical design (check with user before changing)
- `docs/HANDOFF.md` — current project state and handoff notes
- `docs/2026-12-19-brainstorm-notes.md` — background notes

## Machines and benchmarks

- **Target/benchmark machine:** Ryzen 5 3600 (6c/12t, AVX2), 32 GB RAM, AMD RX 5600 XT 6 GB, Python 3.12, CPU-first.
- **Current dev machine:** Apple M4 Pro, macOS arm64, Python 3.13.9.
- Write code compatible with Python 3.12 and CPU-only execution on the target.
- Keep all numbers, timings, and thread sweeps on the dev machine labeled **dev-only**. Authoritative throughput, latency, quantization, and 100 tok/s measurements happen on the target machine using the committed benchmark protocol.
- Do not add a hard dependency on Apple Silicon, MPS, CUDA, or Python 3.13-only features.
- Language split (adopted 2026-12-27, plan §1.8): Python/PyTorch for training and all experiments; a freestanding C inference core (`native/`) is the primary inference/on-device path. Android, embedded/SBC, and WASM builds of the core must work; authoritative speed numbers still come from the Ryzen target only.

## Phase 1 scope guardrails

- Text-only, short-form bilingual cooking/fact QA.
- Synthetic controlled tasks before natural recipes; primary test is seen-fact recall.
- Keep the 3-way split intact: Train+SFT / Seen-only (no SFT Q&A) / Unseen.
- Match non-embedding parameters, training budget, tuning budget, and baseline fairness across variants.
- Fixed K routed memory over middle-to-late FFN layers; compare learned vs hash vs random routing and fair BM25 RAG.
- Do not silently add phase 2 features (multimodal, explicit KV/product-key memory, runtime memory writes, web-crawl pipelines).
- Verify dataset licenses and record source/hash/license before use; do not commit restricted data, indexes, or restricted derived weights.
- Keep code small and readable enough for the user to explain.

## Agent-swarm workflow

- Work step by step; discuss design decisions and explain concepts the user asks about.
- The strong-model `orchestrator` owns planning, decomposition, integration, and final review.
- Cheap `implementer` workers handle scoped implementation tasks; `verifier` runs checks read-only; `reviewer` reviews non-trivial changes read-only; built-in `explore` does cheap reconnaissance.
- Every delegated task needs a self-contained brief: context, allowed files, deliverable, acceptance criteria, commands, and report format.
- Parallelize only independent tasks with disjoint file ownership. Avoid overlapping edits.
- Workers do not spawn subagents, commit, push, or make architecture decisions. The orchestrator verifies evidence before reporting done.
- Ask the user before: changing the canonical design, committing/pushing, downloading datasets, adding dependencies, or making benchmark claims.
- Never invent test, training, or benchmark results.
- Spec-first verification (adopted 2026-12-27, plan §1.7): modules get a written spec before implementation; every claim carries a mandatory verification level (L0 empirical / L1 example / L2 property-based "no counterexample found" / L3 exhaustive). Hypothesis property-based tests and decidable checks are the workhorses; empirical outcomes are never labeled "verified" or "proven". Verifier agents act as falsifiers — finding a counterexample is a reported success. Never install the PyPI package `crosshair` (2016 squatter); the verification tool is `crosshair-tool`.

## Repo conventions

- Record important decisions and experiment results in `docs/`.
- Keep docs and code in English; data/eval examples may be bilingual.
- Do not commit secrets, tokens, private keys, or restricted datasets.
