# Handoff / current state — 2026-12-26

Use this to resume on another machine or in a new session.

## Repository

- GitHub: `https://github.com/andrasat/research-slm` (private)
- Branch: `main`
- Latest committed docs at handoff: `29f57ab` (no implementation code, no data downloaded yet)
- Clone: `gh repo clone andrasat/research-slm` (needs GitHub auth on the new machine)
- Contents: `LICENSE` (MIT applies to project code/docs only), `.gitattributes`, `AGENTS.md`, `opencode.jsonc`, `.opencode/`, `docs/`.

## Canonical documents

- `docs/superpowers/specs/2026-12-20-cooking-slm-design.md` — canonical design, **approved 2026-12-26** as revision 2; working style amended for agent-swarm execution. Read this first.
- `docs/2026-12-19-brainstorm-notes.md` — original discussion notes and background explanations (weights vs memory, FFN key-value memory, modularity, data structures, corpus sources, multimodal notes).
- `docs/OPENCODE_SWARM.md` — project agent/model configuration and usage.
- `AGENTS.md` — working agreements auto-loaded by OpenCode.

## Project in one paragraph

Learn the whole SLM stack by building a cooking-focused bilingual (English + Indonesian) tiny language model from scratch. Research angle: internal memory/routing — learned routing over fixed K regions inside the model, compared with dense FFN baselines and a fair RAG baseline. Phase 1 is text-only, short-form cooking/fact QA. Vision/audio/video and explicit/new memory structures (key-value/product-key, etc.) are later separate designs.

## Fixed decisions

- Execution uses the project OpenCode swarm: strong-reasoning orchestrator (`opencode-go/kimi-k3.1-pro-fast#max`) plans/delegates/reviews/integrates; cheaper workers (`opencode-go/deepseek-v4.1-flash` variants) implement and verify scoped tasks. User approves plans, decisions, and design changes; explanations/discussion remain part of each step. Architecture changes allowed; no deadline.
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

## What has not started

- No implementation code yet.
- No datasets downloaded or licenses verified live.
- No hardware throughput benchmarks run yet.
- Design is approved; next step is drafting the step-by-step implementation plan, then Step 0/1 of build order.

## Next workflow step

1. Draft the implementation plan from the approved design for user review.
2. Follow build order in design: synthetic overfit/copy test → CPU throughput pilot → synthetic routing comparison → minimal corpus/tokenizer → dense pretrain/SFT → BM25 RAG → natural reduced comparison → final speed benchmark → phase 2 designs.

## Open questions for planning

See "What is left to planner" in the design doc. Main ones: exact hyperparameters, K/top-k/gating, synthetic task design details, static KV cache + custom quantized expert path, dataset license verification, benchmark protocol constants and per-question latency target, eval-size/bootstrap protocol.
