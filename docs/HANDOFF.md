# Handoff / current state — 2026-12-27

Use this to resume on another machine or in a new session.

## Repository

- GitHub: `https://github.com/andrasat/research-slm` (private)
- Branch: `main`
- Latest committed state at handoff: swarm config; implementation plan approved + amended 2026-12-27 (verification strategy §1.7, C-core/Blood language architecture §1.8); Step 0 complete — scaffold, config module, property suite hardened by a falsification pass; no model/training code yet, no data downloaded
- Clone: `gh repo clone andrasat/research-slm` (needs GitHub auth on the new machine)
- Contents: `LICENSE` (MIT applies to project code/docs only), `.gitattributes`, `AGENTS.md`, `opencode.jsonc`, `.opencode/`, `docs/`, `pyproject.toml`, `.python-version`, `.gitignore`, `src/slm/`, `tests/`, `scripts/`. Dev env: project-local Python 3.12 venv via uv (`.venv/`, gitignored); deps pinned in `pyproject.toml`.

## Canonical documents

- `docs/superpowers/specs/2026-12-20-cooking-slm-design.md` — canonical design, **approved 2026-12-26** as revision 2; working style amended for agent-swarm execution. Read this first.
- `docs/2026-12-19-brainstorm-notes.md` — original discussion notes and background explanations (weights vs memory, FFN key-value memory, modularity, data structures, corpus sources, multimodal notes).
- `docs/superpowers/plans/2026-12-27-cooking-slm-implementation-plan.md` — step-by-step implementation plan, **approved 2026-12-27 with review amendments** (decision record in plan §6; a few items deferred to named steps).
- `docs/OPENCODE_SWARM.md` — project agent/model configuration and usage.
- `AGENTS.md` — working agreements auto-loaded by OpenCode.

## Project in one paragraph

Learn the whole SLM stack by building a cooking-focused bilingual (English + Indonesian) tiny language model from scratch. Research angle: internal memory/routing — learned routing over fixed K regions inside the model, compared with dense FFN baselines and a fair RAG baseline. Phase 1 is text-only, short-form cooking/fact QA. Vision/audio/video and explicit/new memory structures (key-value/product-key, etc.) are later separate designs.

## Fixed decisions

- Swarm model mix (updated 2026-12-27): orchestrator = `google/gemini-4-hydrogen#high` on the user's Google API key (tier 1) — **on trial, evaluate over Step 1**; escalation ladder Hydrogen#high → Hydrogen#xhigh → `google/gemini-4-neon#high`; reviewer = `google/gemini-4-neon#high` (low volume, ~$0.17/call); workers (implementer/verifier/explore) stay `opencode-go/deepseek-v4.1-flash` variants on the flat Go quota; pre-Google fallback orchestrator = `opencode-go/glm-5.3#high` (~2,640 Go req/5h; max headroom fallback `deepseek-v4.1-flash#max`, ~43,300 req/5h). Benchmark rationale is third-party/directional — see `docs/OPENCODE_SWARM.md`. User approves plans, decisions, and design changes; explanations/discussion remain part of each step. Architecture changes allowed; no deadline.
- Success = user understands whole system + model runs on budget CPU/GPU at about 100 tok/s decode plus a TTFT/per-question latency target set in planning.
- Hardware target context: Ryzen 5 3600 (6c/12t, Zen 2 AVX2, 32 GB RAM), AMD RX 5600 XT 6 GB (no CUDA), Python 3.12. CPU-first; GPU acceleration unverified/optional.
- Current dev machine is a higher-spec Apple M4 Pro (macOS arm64, Python 3.13.9). Code must remain Python 3.12-compatible; dev-machine timings are dev-only. All authoritative benchmarks run on the original Ryzen target PC.
- Training: pretraining raw text → SFT on Q&A pairs. Runtime memory writes deferred.
- Primary test: seen-fact recall (`test_seen`: in pretraining, no SFT Q&A, in RAG index). Unseen generalization separate. 3-way split: Train+SFT / Seen-only / Unseen.
- Phase 1 variants: Dense-Small, Dense-Large, Routed (coupled scales: Dense-Small active = Routed active; Dense-Large total = Routed total); routing controls learned/hash/random; BM25 RAG primary fair baseline; vector RAG separated as external Pareto point.
- Both budget tracks: equal total params and equal active compute; extra controls matched. RAG cost reported separately end-to-end.
- Full controlled grid on synthetic counterfactual bilingual tasks; natural recipes secondary, reduced scale. Synthetic before natural QA.
- Grading: objective exact/unit-normalized factual metrics primary; small secondary open-ended slice with rubric + user review + blind validated LLM judge (kept per user's earlier choice).
- Explicit key-value/product-key memory moved to phase 2; web-crawl general text pipelines dropped from phase 1; clean Wikipedia/Wikibooks/Wikidata + licensed recipes in phase 1.
- Models: tiny, 5–15M parameter starting range, tied embeddings, vocab 8k–16k, non-embedding params matched across variants. Exact configs still to be planned.
- Repository MIT license does not cover NC/SA data, SFT datasets, indexes, or restricted derived weights.
- Verification workflow (adopted 2026-12-27, plan §1.7): spec-first per module (orchestrator writes the SPEC before implementation), L0–L4 claim ladder, Hypothesis property tests + CrossHair as Z3-guided backend (via `hypothesis-crosshair`), verifier agents take the falsifier role, empirical outcomes never labeled "verified"/"proven". PyPI package `crosshair` is an unrelated 2016 squatter — never install it; the tools are `crosshair-tool` + `hypothesis-crosshair`.
- Language architecture (adopted 2026-12-27, plan §1.8): Python/PyTorch for training + all experiments; freestanding **C inference core** (`native/`) as the primary 100 tok/s and on-device path (targets: Android phone, embedded/SBC, browser WASM; per-device speed targets deferred until devices are named); optional non-critical **Blood** tokenizer taste module after Step 4. Full rewrite rejected for phase 1; llm.c-style trainer port is a phase 2 option. No canonical design change — the inference stack was planner territory.

## What has not started

- No model/training code yet (Step 1 is next); no C core yet (first C kernels at Step 2); no Blood module yet (after Step 4).
- No datasets downloaded or licenses verified live.
- No hardware throughput benchmarks run yet (Step 2; Ryzen target-PC run is a gate before Step 7 run caps).

## Next workflow step

1. Plan §6 review — done 2026-12-27 (approved with amendments; deferred items in plan §6.8).
2. Step 0 — done 2026-12-27: scaffold + Python 3.12 uv venv, `slm.config` (validation, param counting), example tests + spec-first property suite (`tests/spec_config.py`, P1–P7 incl. CrossHair backend), falsification pass found and fixed real validation defects (record: `docs/experiments/2026-12-27-step0-config-verification.md`).
3. Next: **Step 1 (synthetic overfit/copy test), spec-first** — orchestrator writes the tokenizer/model/training-loop SPEC before any implementation exists, then implement → falsify → review. Step 1 also doubles as the **Gemini 4 Hydrogen#high orchestrator trial** — judge planning/spec quality vs GLM and decide keep-or-revert (see `docs/OPENCODE_SWARM.md`).
4. Continue build order: CPU throughput pilot (incl. C kernel microbenches) → fast synthetic routing comparison → minimal licensed corpus/tokenizer (+ optional Blood taste) → dense pretrain/SFT → C core v1 → BM25 RAG → natural reduced comparison + full synthetic grid → C core completion + final speed benchmark → phase 2 designs.

## Open questions for planning

- Plan §6 confirmed 2026-12-27. Still open (deferred to named steps in plan §6.8): pretraining LR grid (Step 3), natural-data coupled scale (Step 7), vector RAG inclusion (default deferred), secondary open-ended slice + judge validation (Step 7), natural fact-cap thresholds (after Step 5 capacity pilot).
- Dataset downloads/licenses still need per-source user approval at Step 4.
- Ryzen target-PC availability for the mandatory Step 2 benchmark gate (user runs it when at that machine).
- Original design open questions remain in "What is left to planner" in the design doc.
