# Handoff / current state — 2026-12-29

Use this to resume on another machine or in a new session.

## Repository

- GitHub: `https://github.com/andrasat/research-slm` (private)
- Branch: `main`
- Latest state at handoff: Steps 0–5 complete — `slm.{config,tokenizer,model,data,train,routing,quant,bench,eval,corpus}`, freestanding `native/` C11 microkernels, `scripts/{param_count,overfit_test,bench_cpu,step3_pilot,step4_prepare_corpus,step5_dense_eval}.py`, license registry (`configs/data_registry.json`, `docs/datasets.md`), frozen natural splits & eval templates (`configs/{split_manifest,eval_templates_natural,frozen_eval_manifest}.json`), local 12k byte-BPE tokenizer (`data/processed/tokenizer.json`), spec-first suites (`286 passed`); Step 5 dense synthetic baseline gate (`synthetic_gate_passed=True`) and natural 10M dense runs complete; Ryzen 5 3600 target-PC gate remains open before Step 7 run caps
- Clone: `gh repo clone andrasat/research-slm` (needs GitHub auth on the new machine; run `.venv/bin/python scripts/step4_prepare_corpus.py` to reproduce local `data/` splits/tokenizer)
- Contents: `LICENSE` (MIT applies to project code/docs only), `.gitattributes`, `AGENTS.md`, `opencode.jsonc`, `.opencode/`, `configs/`, `docs/`, `pyproject.toml`, `.python-version`, `.gitignore`, `src/slm/`, `tests/`, `scripts/`, `native/`. Dev env: project-local Python 3.12 venv via uv (`.venv/`, gitignored); deps pinned in `pyproject.toml` (incl. `pyarrow==27.0.0`).

## Canonical documents

- `docs/superpowers/specs/2026-12-20-cooking-slm-design.md` — canonical design, **approved 2026-12-26** as revision 2; working style amended for agent-swarm execution. Read this first.
- `docs/2026-12-19-brainstorm-notes.md` — original discussion notes and background explanations (weights vs memory, FFN key-value memory, modularity, data structures, corpus sources, multimodal notes).
- `docs/superpowers/plans/2026-12-27-cooking-slm-implementation-plan.md` — step-by-step implementation plan, **approved 2026-12-27 with review amendments** (decision record in plan §6; a few items deferred to named steps).
- `docs/OPENCODE_SWARM.md` — project agent/model configuration and usage.
- `AGENTS.md` — working agreements auto-loaded by OpenCode.

## Project in one paragraph

Learn the whole SLM stack by building a cooking-focused bilingual (English + Indonesian) tiny language model from scratch. Research angle: internal memory/routing — learned routing over fixed K regions inside the model, compared with dense FFN baselines and a fair RAG baseline. Phase 1 is text-only, short-form cooking/fact QA. Vision/audio/video and explicit/new memory structures (key-value/product-key, etc.) are later separate designs.

## Fixed decisions

- Swarm model mix (updated 2026-12-27): orchestrator = `google/gemini-4-hydrogen#high` on the user's Google API key (tier 1) — **confirmed after Step 1 trial**; escalation ladder Hydrogen#high → Hydrogen#xhigh → `google/gemini-4-neon#high`; reviewer = `google/gemini-4-neon#high` (low volume, ~$0.17/call); workers (implementer/verifier/explore) stay `opencode-go/deepseek-v4.1-flash` variants on the flat Go quota; pre-Google fallback orchestrator = `opencode-go/glm-5.3#high` (~2,640 Go req/5h; max headroom fallback `deepseek-v4.1-flash#max`, ~43,300 req/5h). Benchmark rationale is third-party/directional — see `docs/OPENCODE_SWARM.md`. User approves plans, decisions, and design changes; explanations/discussion remain part of each step. Architecture changes allowed; no deadline.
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

- No C inference core v1 (`Step 5b`), BM25 RAG (`Step 6`), or full routed vs dense vs RAG grid (`Step 7`) yet (`Step 5b` is next).
- Optional Blood tokenizer taste module (`§1.8`) skipped on dev Mac (`blood` compiler not installed; non-critical).
- **Mandatory Step 2 Ryzen 5 3600 target-PC benchmark gate NOT yet run** (dev-Mac pilot ran `dev-only`; target-PC run blocks Step 7 run-count caps and authoritative 100 tok/s / quantization claims).

## Next workflow step

1. Plan §6 review — done 2026-12-27 (approved with amendments; deferred items in plan §6.8).
2. Step 0 — done 2026-12-27: scaffold + Python 3.12 uv venv, `slm.config` (validation, param counting), example tests + spec-first property suite (`tests/spec_config.py`, P1–P7 incl. CrossHair backend), falsification pass found and fixed real validation defects (record: `docs/experiments/2026-12-27-step0-config-verification.md`).
3. Step 1 — done 2026-12-27: `slm.tokenizer`, `slm.model`, `slm.data`, `slm.train`, `scripts/overfit_test.py`, spec-first suites (`tests/spec_{tokenizer,model,data,train}.py`) hardened by falsifier + reviewer passes (`169 passed`); Step 1 L0 overfit/copy runs hit 120/120 held-out paraphrase recall and 32/32 copy exact match on seeds 0–1 (record: `docs/experiments/2026-12-27-step1-overfit-verification.md`). `google/gemini-4-hydrogen#high` confirmed as orchestrator.
4. Step 2 (dev pilot + C kernels) — done 2026-12-27 on dev Mac: `slm.routing`, `slm.model` (`KVCache` + routed wiring + shared per-seed control init), `slm.quant` (`QuantizedRoutedFFN` + per-token `_DynamicInt8Linear`), `slm.bench`, `scripts/bench_cpu.py`, and freestanding `native/` C11 kernels + ASan/UBSan tests + `bench_kernels` (`make -C native all` clean; `202 passed`; record: `docs/experiments/2026-12-27-step2-cpu-pilot-verification.md`). **Open gate:** pull on Ryzen target PC and run `make -C native clean && make -C native all ARCH_FLAGS="-mavx2 -mfma" && .venv/bin/python scripts/bench_cpu.py --machine-label ryzen-target --output artifacts/step2_bench/ryzen_target_pilot.json` before Step 7 run caps.
5. Step 3 — done 2026-12-28 on dev Mac: Section-2 synthetic corpus (`1,600` dishes × 4 independent facts, 3-way splits, exposure buckets `{1,2,4,8,16,32}`, exact `4M`-token packing) in `slm.data`, aux-loss + `grad_accum_steps` in `slm.train`, `slm.eval` (cached cloze, generative QA, routing inspection), and `scripts/step3_pilot.py` (`219 passed`; record: `docs/experiments/2026-12-28-step3-synthetic-routing-pilot.md`). LR probe dropped unstable `3e-3` and confirmed `{3e-4, 6e-4, 1e-3}` (`6e-4` zero-spike baseline); `Routed-Learned` stayed non-collapsed (`min_eff=4.645` pre-SFT, `4.767` post-SFT) on `dev_seen` (`test_seen`/`test_unseen` untouched).
6. Step 4 — done 2026-12-28: live commercial-safety license check (rejected `recipe_nlg_lite`, `Sultannn/id_recipe`, `junwatu/indonesian-recipes`; user approved Option A sources locally under `data/`), `ByteBPETokenizer` (`src/slm/tokenizer.py`), `slm.corpus` (EN/ID number/unit normalization, cross-lingual recipe family grouping, stratified splits, decontamination), `scripts/step4_prepare_corpus.py`, `configs/{data_registry,eval_templates_natural,split_manifest}.json`, `docs/datasets.md` (`246 passed`; record: `docs/experiments/2026-12-28-step4-corpus-tokenizer.md`). Frozen clean corpus (`6,270` docs / `8.63M` chars: `49.69% EN / 50.31% ID`, `80.16% recipe / 19.84% general`, `0` cross-split/cross-lingual leaks) and locked **12,000** BPE tokenizer (`1.4652` EN / `1.5643` ID tok/word on `dev_seen`, `49.42% / 50.58%` token share, `3,072,000` tied emb params).
7. Step 5 — done 2026-12-29 on dev Mac: extended `slm.{corpus,data,eval,train}` (natural fact extraction/consensus, seen-only 50/50 EN/ID 10M packing, interleaved synthetic fact/filler streams, BPE `align_trailing_space`, `paired_bootstrap_ci` item/dish-cluster, `summarize_across_seeds`, `cross_lingual_matrix`, `build_frozen_eval_manifest`, `train_sft_epochs`, `evaluate_lm_loss`), froze `configs/frozen_eval_manifest.json` (`manifest_sha256=d7df3a92...`, 6,400 synthetic + 6,393 natural probes), built `scripts/step5_dense_eval.py` (`286 passed`; record: `docs/experiments/2026-12-29-step5-dense-baseline.md`). Passed **dense synthetic baseline gate** (`synthetic_gate_passed=True`, `all_matched=True`, `4M` tokens × 3 seeds: `Dense-Small` `0.0508 ± 0.0062` / `bucket_32=0.0797`, `Dense-Large` `0.0458 ± 0.0007` / `bucket_32=0.0564` vs `0.0317` chance; `dev_unseen` at chance) and ran **natural 10M** dense baseline (`Dense-Small` `0.1078 ± 0.0114`, `Dense-Large` `0.1248 ± 0.0135` on `dev_seen`; `test_seen`/`test_unseen` untouched).
8. Next: **C inference core v1 (`Step 5b`)** (`native/`, Python weight export, static KV cache, differential parity vs PyTorch, ASan/UBSan + CBMC) → BM25 RAG (`Step 6`) → natural reduced comparison + full synthetic grid (`Step 7`, gated by Ryzen Step 2 run) → C core completion + final speed benchmark (`Step 8`) → phase 2 designs (`Step 9`).

## Open questions for planning

- Plan §6 confirmed 2026-12-27; Step 3 pretraining LR grid resolved to `{3e-4, 6e-4, 1e-3}` (`6e-4` baseline; `3e-3` dropped); Step 4 Option A sources approved & hashed, vocab locked at `12,000`. Still open (deferred to named steps in plan §6.8): natural-data coupled scale (Step 7), vector RAG inclusion (default deferred), secondary open-ended slice + judge validation (Step 7), natural fact-cap thresholds (after Step 5 capacity pilot).
- Note for future closed commercial deployment: Option A includes `CC BY-SA` sources (`Wikimedia`); any future commercial product requiring zero ShareAlike on weights must retrain from scratch on Tier-A-only (`CC0`/`PD`/`CC BY`/`MIT`) sources.
- Ryzen target-PC availability for the mandatory Step 2 benchmark gate (user runs it when at that machine).
- Original design open questions remain in "What is left to planner" in the design doc.
