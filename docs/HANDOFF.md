# Handoff / current state — 2027-01-01

Use this to resume on another machine or in a new session.
See [research checkpoints](RESEARCH_CHECKPOINTS.md) for findings, decisions
and the local Stage A model inventory.

**[Zero-aux non-colliding medial-opener ablation & joint three-way consistency (`SPEC-IMM-WS-OPEN`)](experiments/2027-01-01-ws-opener-ablation.md):**
Following [`SPEC-IMM-WS-INV`](experiments/2027-01-01-whitespace-invariance.md) (`ac8b794`)
and a passage-level BPE token-ID audit showing `"Now, "` (`[78, 379, 44]`) and
`"Kini, "` (`[75, 1242, 44]`) injected `16,547` `N` and `16,626` `K` tokens
while only `7,810/15,536` aux passages paired both `init` and `mid`,
**[`SPEC-IMM-WS-OPEN`](experiments/2027-01-01-ws-opener-ablation.md)**
retained the original `SPEC-IMM-WHOLE-S2` `0%`-aux Stage-2 binding curriculum
from locked `step_4096.pt` checkpoints with identical base scene streams,
non-colliding openers (`"In time, "` / `"Di dalam, "` training; `"In place, "`
/ `"Di luar, "` held-out eval — L3-verified **`[0, 0]`** `C, H, N, P, K, U`
and `0` novel-suffix token IDs across 100% of Stage-2 binding passages),
preserved all Tier C `novel_zs_*` splits, reconciled single-source-of-truth
decision thresholds, and measured **joint 3-way 8w consistency (`normal ∧
matched ∧ opener_heldout`, `24/24` prompts/set)** on identical examples
(seed 0, L0 dev-only): `s2_with_openers` hit **`20/20` (`100%`) `j3`** on
`tr_same_first` and `tr_disjoint` (vs `12/20` & `13/20` `s2_no_openers`),
**`19/20` normal / `18/20` `opH` (`no=17/20`, `op2f=4/4`) / `13/20` `j3`** on
`tr_same_last`, **`18/20` `opH`** on `seen_init_unseen_suf_sl`, and lifted
`all24_novel_same_last` **`matched` `2.0×` (`31 → 63/480`, `59.5%`, `1.22×`
retention)** and **`opH` `7.7×` (`10 → 77/480`, `63.6%`)** with zero opener
memorization (`Rule 2 = True`; `Rule 1 = False` due to `s2_no_openers`'s
`12–13/20` `trSL` baseline, bare `<BOS>+" X"` capping `trSL j3` at `13/20`,
and a `-7` `Stage A /128` dip `26 → 19`; `Rule 3 = False` with `all24 normal
= 3/480`, proving 10 trained initials do not generalize cross-token to unseen
initials). Ready for `SPEC-IMM-WHOLE-SCALE` with `0%` aux, non-colliding
openers, mandatory passage-level BPE token-ID audits, and joint 3-way eval.

**[Same-token identity matching vs. cross-token whitespace invariance (`SPEC-IMM-WS-INV`)](experiments/2027-01-01-whitespace-invariance.md):**
Following Astra's independent whitespace-swap finding on
[`SPEC-IMM-WHOLE-S2`](experiments/2026-12-31-whole-name-stage2.md) (`a7abebd`),
**[`SPEC-IMM-WS-INV`](experiments/2027-01-01-whitespace-invariance.md)**
reproduced the exact 1-token `seq[0]` `init_id → mid_id` jump on
`curric_whole_s2_8192` across all 24 novel shared-ending pairs × 10 non-opener
frames (`all24`: **`43.2% → 60.7%` top-1, `11/480 → 112/480` 8w**), audited
Stage 1A background initial overlap (`42/278` for `CHNP`: `CH=15, NP=27`; `0`
cross-length suffix leaks), and ran 3 matched Stage-2 arms from locked
`step_4096.pt` checkpoints (`~7.97M` tokens, seed 0, L0 dev-only):
(1) standard Stage-2 binding (`s2_whole_standard`) learned an asymmetric
cross-token map on trained initials (`tr_same_last` `cross_10f=20/20` vs
`same_10f=2/20`, `nll=1.604`), yet transferred cross-token to unseen suffixes
on those trained initials (`seen_init_unseen_suf_sl`: `146/117 f/t1, 12/20 8w`);
(2) 50/50 medial-opener alternation inside binding scenes (`s2_ws_equiv`)
repaired the trained-initial same-token collapse (**`tr_same_last` `same_10f`:
`2/20 → 15/20 8w`, `nll 1.604 → 0.462`; `cross_10f=17/20` still climbing**,
`u_entity=16/16`, `Stage A=26/128`, `SPEC-IMM-S` EN `32,31` / ID `31,30`;
`crit1=False` by 1 set on `cross_10f`); (3) 10% passive non-binding
orthographic coreference on `C, H` **failed (`crit2=False`)** (`ch_aligned`
`0/80` cross/same) and actively degraded `ch_aligned` same-token transfer vs
no-aux `curric_whole_s2_8192` (`29/80 → 2/80` std, `0/80` equiv; untouched
`np_unaligned` stayed `13/80` std, `7/80` equiv). Next (`WHOLE-SCALE`): drop
non-binding aux, keep medial-opener alternation inside binding scenes, retain
both `cross-token` and `same-token` (plus `natural_openers_2f`) evals, reserve
both `seen_init_unseen_suf_*` and held-out-initial sets, and scale Stage-2
initial/suffix breadth. Prior negative (`SPEC-IMM-WHOLE`, `9405b38`) and
positive (`SPEC-IMM-WHOLE-S2`, `a7abebd`) findings preserved untouched; no
architecture or tokenizer change.

**[Stage-2 BPE collision curriculum solves 12-frame trained whole-name binding (`SPEC-IMM-WHOLE-S2`)](experiments/2026-12-31-whole-name-stage2.md):**
Preserving the negative finding of [`SPEC-IMM-WHOLE`](experiments/2026-12-31-whole-name-curriculum.md)
(`9405b38`, where step-0 collisions blocked nucleation at `0/16` 8w),
**[`SPEC-IMM-WHOLE-S2`](experiments/2026-12-31-whole-name-stage2.md)**
preserved exact uniform Stage-1 nucleation (`0→4,096`, shared bitwise
`step_4096` model + AdamW state) and introduced actor-frequency-balanced
(`ratio=1.1476`), low-partner-predictability (`max_p=0.0630`) Stage-2
collision pressure on a regular `10×8 = 80`-actor grid (`356` shared-ending
pairs, `15,991,567` exact matched tokens, cross-length suffix audit over
`278` Stage 1A actors, all 12 EN & 12 ID frames, forced + unrestricted top-1,
complete 8-row counterfactual sets; seed 0, L0 dev-only): `curric_whole_s2_8192`
broke the nucleation barrier completely, hitting **`191/192 (23/24 8w)`
`tr_same_first`, `190/192 (22/24 8w, nll=0.026)` `tr_same_last`, `192/192
(24/24 8w)` `tr_disjoint`, `128/128 (16/16 8w)` `u_entity`, `trIng=16/32
(6/16 4w)`, `Stage A=31/128`, `SPEC-IMM-S` EN `32,32` / ID `30,30`**, and
beating `curric_baseline_8192` on every zero-shot bank across both Tier B
(bg-seen `bg_zs_same_last` `169/131` f/t1 vs `150/88`) and Tier C (genuinely
bg-unseen `novel_zs_disjoint` `160/136, 8/6 8w` vs `114/73, 0/0`). Because
the `10×8` grid's `11.2%` natural `same_last` rate also lifted baseline to
`20/24` on `tr_same_last` and zero-shot collisions remained partial (`135/93`
`novel_zs_same_first`, `124/98` `novel_zs_same_last` — limited by `10`
initials / `8` suffixes), Rules 1 & 2 returned `False`. Next: scale Stage-2
subtoken diversity (`10×8 → 15×40+`). No architecture or tokenizer change.

## Repository

- GitHub: `https://github.com/andrasat/gerau-slm` (public; renamed from `research-slm` on 2026-12-29; internal Python package `src/slm/` and C prefixes `slm_*` kept intact)
- Branch: `main`
- Latest state at handoff: Steps 0–7 (synthetic dev) + review fixes T1/T4/T4b/T5/T6/T7/T10/T11/D2/D3/D4 + `SPEC-RAG-LADDER-1` + `SPEC-CAP-1` Stage 1A/1B + `SPEC-NAT-GOLD-1` metrics/template complete — `slm.{config,tokenizer,model,data,train,routing,quant,bench,eval,corpus,export,rag,rag_ladder,capacity_pilot}`, freestanding `native/` C11 dense inference core (`slm_kernels`, `slm_model`, `slm_bpe`) + `slm_cli` + ASan/UBSan tests, `.github/workflows/ci.yml` (Linux `gcc` + pytest), `scripts/{param_count,overfit_test,bench_cpu,step3_pilot,step4_prepare_corpus,step5_dense_eval,export_dense_c,step6_bm25_rag,step7_grid,audit_natural_labels,rag_ladder_eval,capacity_pilot}.py`, pinned license registry (`configs/data_registry.json`, `docs/datasets.md`), repaired v2 natural splits & frozen manifests (`configs/{split_manifest,eval_templates_natural,frozen_eval_manifest}.json`), two isolated 12k byte-BPE tokenizers (`data/processed/tokenizer.json` for synthetic, `data/processed/tokenizer_v2_natural.json` for v2 natural), spec-first suites (L1/L2). Post-fix synthetic Steps 5–7 dev (`docs/experiments/2026-12-30-step7-synthetic-dev-results.md`), `SPEC-RAG-LADDER-1` (`docs/experiments/2026-12-30-rag-ladder-diagnostic.md`), and `SPEC-CAP-1` Stage 1A/1B (`docs/experiments/2026-12-30-spec-cap-1-stage1ab.md`) complete (L0, dev-only). `T4` + `T4b` natural pipeline fixes & L0 dev-only Step 7 natural smoke run complete (`docs/experiments/2026-12-30-t4-natural-pipeline-audit.md`; `SPEC-NAT-GOLD-1` human labeling of the 200-item dev template remains open); **Ryzen 5 3600 target-PC gate remains open for authoritative Step 2/8 speed, latency, quantization, and target run-cap claims** (dev-only runs execute on M4 Pro per user waiver).
- Clone: `gh repo clone andrasat/gerau-slm` (needs GitHub auth on the new machine; run `.venv/bin/python scripts/step4_prepare_corpus.py` to reproduce local `data/` splits/tokenizer)
- Contents: `LICENSE` (MIT applies to project code/docs only), `.gitattributes`, `AGENTS.md`, `opencode.jsonc`, `.opencode/`, `configs/`, `docs/`, `pyproject.toml`, `.python-version`, `.gitignore`, `src/slm/`, `tests/`, `scripts/`, `native/`. Dev env: project-local Python 3.12 venv via uv (`.venv/`, gitignored); deps pinned in `pyproject.toml` (incl. `pyarrow==27.0.0`).

## Canonical documents

- `docs/superpowers/specs/2026-12-20-cooking-slm-design.md` — canonical design, **approved 2026-12-26** as revision 2; working style amended for agent-swarm execution. Read this first.
- `docs/2026-12-19-brainstorm-notes.md` — original discussion notes and background explanations (weights vs memory, FFN key-value memory, modularity, data structures, corpus sources, multimodal notes).
- `docs/superpowers/plans/2026-12-27-cooking-slm-implementation-plan.md` — step-by-step implementation plan, **approved 2026-12-27 with review amendments** (decision record in plan §6; a few items deferred to named steps).
- `docs/reviews/2026-12-29-full-repo-review.md` — full repository review (2026-12-29), findings, and ordered fix plan.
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
- Models: tiny, 5–15M parameter starting range, tied embeddings, vocab 8k–16k, non-embedding params matched across variants. Locked phase-1 configs (plan §1.2 & Step 4): `d=256, L=6/10, K=5, top_k=2, expert_hidden=512, context=256, vocab=12,000`.
- Repository MIT license does not cover NC/SA data, SFT datasets, indexes, or restricted derived weights.
- Verification workflow (adopted 2026-12-27, plan §1.7): spec-first per module (orchestrator writes the SPEC before implementation), L0–L4 claim ladder, Hypothesis property tests + CrossHair as Z3-guided backend (via `hypothesis-crosshair`), verifier agents take the falsifier role, empirical outcomes never labeled "verified"/"proven". PyPI package `crosshair` is an unrelated 2016 squatter — never install it; the tools are `crosshair-tool` + `hypothesis-crosshair`.
- Language architecture (adopted 2026-12-27, plan §1.8): Python/PyTorch for training + all experiments; freestanding **C inference core** (`native/`) as the primary 100 tok/s and on-device path (targets: Android phone, embedded/SBC, browser WASM; per-device speed targets deferred until devices are named); optional non-critical **Blood** tokenizer taste module after Step 4. Full rewrite rejected for phase 1; llm.c-style trainer port is a phase 2 option. No canonical design change — the inference stack was planner territory.

## What has not started

- Clean natural re-run (`Step 5 natural` → `Step 6 natural` → `Step 7 natural dev`) on the T4-repaired `9,574`-probe natural corpus, optional `SPEC-CAP-1` synthetic capacity diagnostic, Step 7 `--phase test --allow-sealed-test` final evaluation (only after dev analysis concludes), and Step 8 routed/int8/platform C-core completion.
- Optional Blood tokenizer taste module (`§1.8`) skipped on dev Mac (`blood` compiler not installed; non-critical).
- **Mandatory Step 2 Ryzen 5 3600 target-PC benchmark gate NOT yet run** (dev-Mac pilot ran `dev-only`; user waived the Ryzen gate for M4 Pro dev-only Step 7 runs while keeping the target-PC run mandatory for authoritative 100 tok/s, latency, quantization, and target run-cap claims).

## Next workflow step

**Stage 1A immersion:** [Seed 0 complete](experiments/2026-12-31-immersion-seed-0.md), +6/64 primary pairs per language. [Diagnostics](experiments/2026-12-31-immersion-diagnostics.md) found wording sensitivity. [Follow-up controls](experiments/2026-12-31-immersion-controls.md): varying cue assignments did not consistently help; isolated training improved seed-0 new wording, pending replication. Keep BOS sensitivity and BPE coverage separate from learning. Separate from `SPEC-CAP-1` Stage 1A.

**Language-first exploration (2026-12-30):** Read the [behavioral curriculum](2026-12-30-language-first-curriculum.md), [baseline results and review caveats](experiments/2026-12-30-language-and-cue-baselines.md) and [extraction diagnostics](experiments/2026-12-30-extraction-gap-localization.md). These dev-only screens test whether answers follow changed evidence and whether word preferences follow changed sentences. Training arms are proposals, not a replacement for the approved grid.

Before choosing the next experiment, read the [2026-12-30 research assessment](reviews/2026-12-30-research-assessment.md). It explains the gap between direct completion and QA, the limits of the routing evidence, and suggested controls. These are advisory recommendations, not changes to the approved plan.

1. Plan §6 review — done 2026-12-27 (approved with amendments; deferred items in plan §6.8).
2. Step 0 — done 2026-12-27: scaffold + Python 3.12 uv venv, `slm.config` (validation, param counting), example tests + spec-first property suite (`tests/spec_config.py`, P1–P7 incl. CrossHair backend), falsification pass found and fixed real validation defects (record: `docs/experiments/2026-12-27-step0-config-verification.md`).
3. Step 1 — done 2026-12-27: `slm.tokenizer`, `slm.model`, `slm.data`, `slm.train`, `scripts/overfit_test.py`, spec-first suites (`tests/spec_{tokenizer,model,data,train}.py`) hardened by falsifier + reviewer passes (`169 passed`); Step 1 L0 overfit/copy runs hit 120/120 held-out paraphrase recall and 32/32 copy exact match on seeds 0–1 (record: `docs/experiments/2026-12-27-step1-overfit-verification.md`). `google/gemini-4-hydrogen#high` confirmed as orchestrator.
4. Step 2 (dev pilot + C kernels) — done 2026-12-27 on dev Mac: `slm.routing`, `slm.model` (`KVCache` + routed wiring + shared per-seed control init), `slm.quant` (`QuantizedRoutedFFN` + per-token `_DynamicInt8Linear`), `slm.bench`, `scripts/bench_cpu.py`, and freestanding `native/` C11 kernels + ASan/UBSan tests + `bench_kernels` (`make -C native all` clean; `202 passed`; record: `docs/experiments/2026-12-27-step2-cpu-pilot-verification.md`). **Open gate:** pull on Ryzen target PC and run `make -C native clean && make -C native all ARCH_FLAGS="-mavx2 -mfma" && .venv/bin/python scripts/bench_cpu.py --machine-label ryzen-target --output artifacts/step2_bench/ryzen_target_pilot.json` before Step 7 run caps.
5. Step 3 — done 2026-12-28 on dev Mac: Section-2 synthetic corpus (`1,600` dishes × 4 independent facts, 3-way splits, exposure buckets `{1,2,4,8,16,32}`, exact `4M`-token packing) in `slm.data`, aux-loss + `grad_accum_steps` in `slm.train`, `slm.eval` (cached cloze, generative QA, routing inspection), and `scripts/step3_pilot.py` (`219 passed`; record: `docs/experiments/2026-12-28-step3-synthetic-routing-pilot.md`). LR probe dropped unstable `3e-3` and confirmed `{3e-4, 6e-4, 1e-3}` (`6e-4` zero-spike baseline); `Routed-Learned` stayed non-collapsed (`min_eff=4.645` pre-SFT, `4.767` post-SFT) on `dev_seen` (`test_seen`/`test_unseen` untouched).
6. Step 4 — done 2026-12-28: live commercial-safety license check (rejected `recipe_nlg_lite`, `Sultannn/id_recipe`, `junwatu/indonesian-recipes`; user approved Option A sources locally under `data/`), `ByteBPETokenizer` (`src/slm/tokenizer.py`), `slm.corpus` (EN/ID number/unit normalization, cross-lingual recipe family grouping, stratified splits, decontamination), `scripts/step4_prepare_corpus.py`, `configs/{data_registry,eval_templates_natural,split_manifest}.json`, `docs/datasets.md` (`246 passed`; record: `docs/experiments/2026-12-28-step4-corpus-tokenizer.md`). Frozen clean corpus (`6,270` docs / `8.63M` chars: `49.69% EN / 50.31% ID`, `80.16% recipe / 19.84% general`, `0` cross-split/cross-lingual leaks) and locked **12,000** BPE tokenizer (`1.4652` EN / `1.5643` ID tok/word on `dev_seen`, `49.42% / 50.58%` token share, `3,072,000` tied emb params).
7. Step 5 — done 2026-12-29 on dev Mac: extended `slm.{corpus,data,eval,train}` (natural fact extraction/consensus, seen-only 50/50 EN/ID 10M packing, interleaved synthetic fact/filler streams, BPE `align_trailing_space`, `paired_bootstrap_ci` item/dish-cluster, `summarize_across_seeds`, `cross_lingual_matrix`, `build_frozen_eval_manifest`, `train_sft_epochs`, `evaluate_lm_loss`), froze `configs/frozen_eval_manifest.json` (`manifest_sha256=d7df3a92...`, 6,400 synthetic + 6,393 natural probes), built `scripts/step5_dense_eval.py` (`286 passed`; record: `docs/experiments/2026-12-29-step5-dense-baseline.md`). Passed **dense synthetic baseline gate** (`synthetic_gate_passed=True`, `all_matched=True`, `4M` tokens × 3 seeds: `Dense-Small` `0.0508 ± 0.0062` / `bucket_32=0.0797`, `Dense-Large` `0.0458 ± 0.0007` / `bucket_32=0.0564` vs `0.0317` chance; `dev_unseen` at chance) and ran **natural 10M** dense baseline (`Dense-Small` `0.1078 ± 0.0114`, `Dense-Large` `0.1248 ± 0.0135` on `dev_seen`; `test_seen`/`test_unseen` untouched).
8. Step 5b — done 2026-12-29 on dev Mac: `src/slm/export.py` (`SLM1` 64B dense weights + `SLMT` 32B tokenizer binary formats, `docs/weight_format.md`), `scripts/export_dense_c.py`, freestanding C11 dense Transformer engine (`native/core/slm_model.{h,c}`) + freestanding byte/BPE tokenizer (`native/core/slm_bpe.{h,c}`), CLI runner (`native/platforms/cli/slm_cli.c`), ASan/UBSan tests (`native/tests/test_model.c`), `tests/spec_export.py` + `tests/spec_native.py` P6–P9 (`299 passed`; record: `docs/experiments/2026-12-29-step5b-c-inference-core.md`). L2 parity checks passed (no counterexample found) vs PyTorch on random multi-layer configs, plus L1 parity on an exported Step 5 `Dense-Small` checkpoint (`416.84 tok/s` 1-thread scalar C11 decode vs `790.11 tok/s` Accelerate PyTorch, dev-only; `cbmc` unavailable on dev Mac).
9. Step 6 — done 2026-12-29 on dev Mac: `src/slm/rag.py` (`BM25Index` `k1=1.5, b=0.75`, `48/8` UTF-8-clean chunking over `train_sft + dev_seen + test_seen` only, `<= 224`-token prompt budget, `(50%/25%/25%)` mixed-context SFT, retrieval & word-boundary `evidence_faithfulness`), `tests/spec_rag.py` (`10 passed`, `309` total), `scripts/step6_bm25_rag.py` (record: `docs/experiments/2026-12-29-step6-bm25-rag.md`). Over 3 seeds from Step 5 `Dense-Small` `ckpt_pretrain.pt` (`dev_seen`, `test_seen`/`test_unseen` untouched): synthetic `bm25_rag` `0.1092 ± 0.0474` vs Step 5 `no_retrieval` `0.0365 ± 0.0109` (`+7.27 pp`, `doc_recall@3=1.0`, `dev_unseen` retrieval `0.0`, `13.62 ms` median total dev-only); natural `bm25_rag` `0.1214 ± 0.0175` vs `no_retrieval` `0.1078 ± 0.0114` vs `distractors_only` `0.0952 ± 0.0200` vs `oracle_context` `0.1407 ± 0.0182` (`doc_recall@3=0.9108`, `29.21 ms` median total dev-only).
10. Step 7 synthetic dev + review fixes + diagnostics — done 2026-12-30 on dev Mac (L0, dev-only): implemented T1, T5, T6, T7/D4, T10, T11, D2 (`doc_granular_bpe_v4`), D3 (per-seed hash/random routing), re-ran clean post-fix synthetic Steps 5–7 dev (`docs/experiments/2026-12-30-step7-synthetic-dev-results.md`), ran `SPEC-RAG-LADDER-1` eval-only diagnostic (`docs/experiments/2026-12-30-rag-ladder-diagnostic.md`), completed **`SPEC-CAP-1` Stage 1A & 1B seed-0 screen** (`docs/experiments/2026-12-30-spec-cap-1-stage1ab.md`, showing `Dense-Small` memorizes `90.6–91.7%` of `600–1,200` facts at `64–128` occ/dish while held-out QA stays at `11.5–16.2%` cloze / `4.7–8.9%` gen), and completed **`T4` + `T4b` natural pipeline fixes** (`docs/experiments/2026-12-30-t4-natural-pipeline-audit.md`; pinned registry URLs, separate leak-free `tokenizer_v2_natural.json`, fail-closed `permitted_uses`, `--phase test` prior-baseline firewall, B2 decimal prediction preservation, source-/family-stratified `100 EN + 100 ID` dev gold template, L0 dev-only Step 7 natural smoke check).
11. Next: Decide between (a) confirming `SPEC-CAP-1` contrasts on seeds `{1, 2}` + running **Stage 1C** (`Dense-Large` vs `Routed-Learned/Hash/Random` at the `L=300@64` / `L=600@32` operating regime where memorization is actually non-trivial), and/or (b) running the **clean natural baselines & Step 7 natural dev** (with explicit `--allow-failed-synthetic-gate` waiver) → sealed `--phase test` → **Step 8** (routed + int8 + Android/WASM/embedded C core + final Ryzen benchmark) → phase 2 designs (`Step 9`).

## Open questions for planning

- Plan §6 confirmed 2026-12-27; Step 3 pretraining LR grid resolved to `{3e-4, 6e-4, 1e-3}`; Step 4 Option A sources approved & hashed, vocab locked at `12,000`; Step 7 §6.8 protocol decisions (`1A–6A`) confirmed 2026-12-29.
- Note for future closed commercial deployment: Option A includes `CC BY-SA` sources (`Wikimedia`); any future commercial product requiring zero ShareAlike on weights must retrain from scratch on Tier-A-only (`CC0`/`PD`/`CC BY`/`MIT`) sources.
- Ryzen target-PC availability for the mandatory Step 2 benchmark gate and Step 8 target benchmark (user runs on Ryzen PC when back home; local on-device inference target confirmed over cloud/VPS hosting).
- Original design open questions remain in "What is left to planner" in the design doc.
