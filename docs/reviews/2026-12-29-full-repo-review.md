# Full repository review — findings and fix plan

Date: 2026-12-29
Status: review complete; **no fixes applied yet**. This document is a handoff brief for the next executing agent.
Reviewed tree: `main` at `81ad780` plus the uncommitted Step 7 work (`scripts/step7_grid.py` untracked; `src/slm/eval.py`, `tests/spec_eval.py`, `docs/HANDOFF.md` modified).
Method: orchestrator review of the model/routing/training/config core and repo hygiene, plus five scoped read-only `reviewer` subagents (C core + export; corpus/splits/licenses; RAG/eval/statistics; experiment protocol/Step 7; tokenizer/quant/bench/data). The review was **read-only**: no test suite or C build was run because the Step 7 synthetic grid was executing on the dev Mac (see §1).

## 0. How to use this document

- Read `AGENTS.md` first. Working agreements apply: ask the user before committing/pushing, adding dependencies, downloading datasets, or changing the canonical design; never invent test, training, or benchmark results; keep dev-machine timings labeled dev-only; empirical outcomes are L0 and are never called "verified"/"proven".
- Line numbers refer to the working tree at review time (2026-12-29, ~21:35 local). Re-locate with `grep -n` if lines have shifted.
- **Verification status legend** used throughout:
  - ✓ **Orchestrator-verified** — checked directly against the code/data, or by executing a tiny one-off snippet.
  - (R) **Reviewer-reported** — quoted with evidence by a reviewer but not independently re-checked by the orchestrator. **Confirm by reading the cited lines before fixing.**
- Findings are grouped by when they matter (§2). Fix tasks with allowed files, deliverables, and acceptance criteria are in §4. Decisions that belong to the user are in §5.

## 1. State of Step 7 at review time (re-check before acting)

- Process: `.venv/bin/python -u scripts/step7_grid.py --stage synthetic --phase dev --seeds 0,1,2 --resume` (PID 17745 at review time), started 21:24:40 from `/Users/andrasat/selfdev/gerau-slm`, logging to `artifacts/step7/synthetic_dev.log` (appended with `tee -a`). Progress at review time: `routed_learned` pretraining, seed 1 of 3.
- The grid **crashed once and was restarted**. The traceback in the log shows the old path `selfdev/research-slm/…` inside `torch.save` (`ModuleNotFoundError: No module named 'torch.utils.serialization'`), i.e. the repository directory was renamed while the first process was running and lazy imports from the venv's absolute path failed. The restarted process imported the current working-tree code (all source files predate its start) and correctly reused the finished LR tuning via `--resume`.
- Constraints for the executing agent while any `step7_grid.py` process is running (`pgrep -fl step7_grid.py`):
  - Do **not** run `pytest`, `make`, or any training/eval script (CPU contention would perturb the run's dev-only timings).
  - Do **not** rename/move the repository directory or modify `.venv`.
  - Do **not** edit `scripts/step7_grid.py`, `scripts/step5_dense_eval.py`, `scripts/step6_bm25_rag.py`, or `src/slm/*.py` until the current stage has finished (the running process already imported its modules, so edits do not affect it, but a later `--resume` would mix old and new code because the resume signature does not capture code identity — see A5). Editing docs is always safe.
  - Expect the full suite to report **311 tests** after the uncommitted P7 tests are counted (309 at Step 6 + 2 new); confirm by running it once the grid finishes.

## 2. Findings

Severity: Critical / High / Medium / Low / Nit. "Matters" = when the issue affects results or claims.

### A. Before the Step 7 *natural* and *test* phases (synthetic dev stage is unaffected except A2)

| ID | Sev | Location | Issue | Evidence / notes | Status |
| --- | --- | --- | --- | --- | --- |
| A1 | High | `scripts/step7_grid.py:936-939` | Natural-stage expert ablation runs on English-only examples: `examples = tuple(data.dev_seen_qa_examples)[:200]`. | Natural `dev_seen` probes are sorted by `fact_id`; the first 200 of 1,670 are `eval_lang={'en': 200}`, `fact_type={'ingredient_quantity': 199, 'cook_time': 1}` (`artifacts/step5/natural/dense_small/seed_0/run_summary.json`). Indonesian-specialized experts would appear inert. Synthetic `[:200]` happens to be 100 EN / 100 ID. | ✓ |
| A2 | High | `src/slm/eval.py` `measure_expert_ablation` (uncommitted, ~L534-618); `tests/spec_eval.py` P7 (~L1008-1094) | `RandomRouter._gen` is not reset between the baseline pass and each ablated pass, so for `routed_random` the `delta_lm_loss` values mix expert ablation with routing-RNG noise; repeated calls are non-deterministic. The P7 test covers only `dense/learned/hash`. | Smoke report shows negative deltas for `routed_random` (layer 3 `min_delta_lm_loss=-0.0093`). | (R) two reviewers; consistent with the uncommitted diff |
| A3 | High | `scripts/step7_grid.py:389-436` (`_require_dev_reports_for_test`), `:3508-3780` (`run_test_stage`) | `--phase test` guards are too loose: `--smoke --phase test --allow-sealed-test` is accepted and would evaluate the sealed test splits on smoke checkpoints; `configs/frozen_eval_manifest.json` is never verified (zero references to `step5._verify_or_write_frozen_manifest`); test predictions are not persisted; `cross_lingual_matrix` and the `rag_no_context` control are omitted on test. | Fix before any `--phase test` run. | (R) |
| A4 | High | `scripts/step7_grid.py:2188-2208` (`_load_step5_dense_dev`), `:2350-2385` (`_load_step6_bm25_dev`), `:3491-3505` | Reused Step 5/6 runs are trusted by path: only `(stage, variant, seed)` and prediction alignment are checked. Tokenizer SHA-256, model config, token budget, SFT settings, `smoke` flag, checkpoint SHA-256, and the parent stage's `reproducibility.all_matched` are ignored, so a stale/diagnostic directory (e.g. `artifacts/step5_v2_diag`) would be accepted silently. | Step 5/6 summaries already record these fields. | ✓ (Step 5 path read); (R) for Step 6/test paths |
| A5 | Medium | `scripts/step7_grid.py:3114-3133` (`static_signature`), `:1181-1184` (`_is_completed_run`), `:1641-1648`, `:4102-4148` (`_build_meta`); `src/slm/train.py:415`; `scripts/step5_dense_eval.py:366` | Reproducibility gaps: the resume signature records data/protocol identity but no git commit or source hash (`"data_pipeline_version": "interleaved_bpe_v3"` is hand-bumped); completed-run detection does not verify checkpoint SHA-256; JSON/checkpoint writes are non-atomic (a crash mid-write leaves corrupt files); `--seeds 1,2` writes `reproducibility.all_matched=True` without any re-evaluation; run metadata omits git commit, dirty-tree state, script hash, frozen-manifest hash, and thread counts required by plan §1.4. | The tree was dirty and `step7_grid.py` untracked while the grid ran. | ✓ (signature); (R) remainder |
| A6 | Low | `scripts/step7_grid.py:3550-3555` | `rag_no_context` is omitted from `controls_by_split` for `test_seen`/`test_unseen` although it is evaluated on dev. | Prevents separating mixed-context SFT degradation from retrieval effects on test. | (R) |

### B. Natural-data label quality — affects every natural number (Steps 5, 6, 7 natural); the synthetic track is unaffected

| ID | Sev | Location | Issue | Evidence / notes | Status |
| --- | --- | --- | --- | --- | --- |
| B1 | High | `scripts/step4_prepare_corpus.py:240-243` (`_clean_plain_text`); `src/slm/corpus.py:780-802` (`_clean_ingredient_subject`), `:855-864` | All newlines are collapsed (`_WS_RE.sub(" ", text)`), so the `\n` check in `_clean_ingredient_subject` is dead code. Ingredient-first Indonesian recipes become one line and each extracted quantity binds to the **next** ingredient, producing factually wrong eval labels. | `dev_seen.jsonl`: `"Resep:Sambal Matah Bahan Bawang merah 50 gram Cabai rawit merah 10 gram … Serai 3 batang Daun Jeruk 6 lembar …"` → `50 gram` binds to `cabai rawit merah`, `3 batang` to `daun jeruk`. | ✓ |
| B2 | High | `src/slm/corpus.py:855-862` (`_extract_doc_candidates`), `:78-80` (`_ID_DOT_THOUSANDS_RE`); `src/slm/eval.py:354-356` (`_normalize_qa_answer`) | `normalize_quantity_text` is applied twice to already-normalized text. Pass 1 turns `1 1/8` into `1.125`; pass 2 reads the dot as an Indonesian thousands separator. | Executed: `"1 1/8 sdt"` → `"1.125 sdt"` → `"1125 sdt"`; `"1,125 liter"` → `"1125 liter"`; `"2 3/8 kg"` → `"2375 kg"`. `tests/spec_corpus.py:221` restricts fractions to ≤2 digits and never exercises this. | ✓ |
| B3 | High | `src/slm/corpus.py:91-97` (`_FAMILY_*_RE`), `:331-352`; frozen `data/processed/splits/*.jsonl` | Family keys do not strip Wikibooks Roman-numeral variant suffixes, so same-dish variants are split across Train+SFT and Seen/Unseen splits; EN↔ID translations (`Fried Rice`/`Nasi Goreng`) and recipe/general pairs are never grouped. | 108 Roman-numeral recipe titles across the five splits, e.g. `Coq au Vin I` (`dev_unseen`) vs `Coq au Vin II` (`train_sft`); `Egg Noodles I/II/IV` across `dev_seen`/`dev_unseen`/`train_sft`; `Guacamole I/II` across four splits. HANDOFF's "0 cross-split/cross-lingual leaks" holds only under this key. | ✓ (data); (R) regex detail |
| B4 | High | `src/slm/corpus.py:916-957` (`extract_natural_facts`); `configs/split_manifest.json:266-268` | Consensus is vacuous for almost all facts: `total_count == 1` passes with agreement 1.0, 5,861 of 6,037 families (97.1%) are single-doc, and the design's "repeated ≥5–10×" rule is not enforced. The reported `oracle_agreement_ceiling ≈ 0.99999` is an artifact. Votes are per regex match, so one document can out-vote another. | Manifest: `multi_doc_families: 176`, `docs_in_multi_doc_families: 409`. | ✓ (manifest); (R) code detail |
| B5 | High | `scripts/step4_prepare_corpus.py:1216`; `src/slm/corpus.py:636-656` (`check_split_decontamination`) | Decontamination of general text against eval items never runs in production (`eval_texts` is never passed outside tests), and the check only compares whole-document strings, so a short eval item inside a long article can never be detected. Violates design ("Decontaminate general text against final test items") and plan §3. | `decontam = check_split_decontamination(splits, family_map)` — no eval texts. | ✓ (call site); (R) no-other-callers and equality detail |
| B6 | Medium | `src/slm/corpus.py:715-745`, `:859-862`; `scripts/step4_prepare_corpus.py:446-453` (`parse_foodista`) | Extraction gaps: no unit-synonym canonicalization (`sdt`≠`sendok teh`, `gr`≠`gram`, `tsp`≠`teaspoon`), so agreeing recipes look conflicting and correct answers are graded wrong; ranges are truncated to the upper bound (`25-50 gr tapioka` → `50 gr`); parenthesized conversions (`2 cups (480 mL)`) yield empty subjects; non-recipe Foodista posts are tagged `kind="recipe"` (e.g. a celebrity-diet article yielding `47 pounds` → `on vegetarian diet`); `Prep time:` can be labeled `cook_time`. | `dev_seen.jsonl` contains `"25-50 gr tapioka"`. | (R) |
| B7 | Medium | `src/slm/rag.py:792`, `:902`; `scripts/step6_bm25_rag.py:605`; `src/slm/rag.py:988-996` | Answer-in-chunk matching uses plain substring `in` (`"1 g"` matches `"21 g"`, `"1"` matches `"1.5"`), inflating `answer_recall@k` and risking wrong gold-chunk selection; `evidence_faithfulness` uses `(?<![a-z0-9])…(?![a-z0-9])`, so `"1"` is "grounded" in `"1.5 sdt"`. Chunk text is normalized with the query `lang` instead of `chunk.lang`. | | ✓ (sites/regex); (R) lang detail |
| B8 | Medium | `src/slm/eval.py:92-97` (`normalize_answer`), `:354-356` | Grading is quantity-normalized exact match only: `"180°C"`≠`"180 C"`, `"200gr"`≠`"200 gr"` (extraction emits the spaced form, so a RAG model copying `"200gr"` verbatim is graded wrong), unit synonyms are not folded; `normalize_answer` accepts `lang` but ignores it. Design calls for "exact or unit-normalized short-answer accuracy with multiple acceptable forms". | Decide before sealing test; applying it changes all scores uniformly. | (R) |
| B9 | Medium | `configs/data_registry.json` (`permitted_uses`); `scripts/step4_prepare_corpus.py:338-360` (`download_source`) | Registry `permitted_uses` is never read by code (SFT pairs and RAG indexes are built from sources whose registry entries do not list those uses); upstream URLs are mutable (`…/latest/…` dumps, HF `/resolve/main/`) while `expected_sha256` is pinned, so a fresh reproduction on the Ryzen PC will fail after the dumps rotate; the downloaded file is moved into place **before** the SHA-256 check and left there on mismatch. | | ✓ |
| B10 | Low | `scripts/step4_prepare_corpus.py:1008-1029`; `scripts/step5_dense_eval.py:454-467` | `family_id` is not persisted in the split JSONL; Steps 5–7 recompute `family_map` with the current grouping code and never re-run `check_split_decontamination`, so a future grouping fix can silently merge docs across splits. | | (R) |

Decision required from the user — see §5 (D1).

### C. Before Step 8 (C core, quantization, benchmark)

| ID | Sev | Location | Issue | Status |
| --- | --- | --- | --- | --- |
| C1 | Medium | `native/core/slm_bpe.c:207-209` | Invalid UTF-8 bytes are returned as Latin-1 codepoints and then classified by `slm_bpe_is_space`/`slm_bpe_is_word` (e.g. raw `0xC3` treated as a letter), so malformed input groups differently from the intended single-byte fallback. Suggested: return `0xFFFD` on invalid sequences (the original byte is still emitted via the slice). | (R) |
| C2 | Medium | `native/core/slm_model.c:478-485` (`slm_sample_next_token`), `:394-404` | Sampling fallback returns `vocab_size - 1` when the float64 CDF sums just below 1.0, which can select a zero-probability (masked) token; greedy argmax handles a `NaN` at index 0 inconsistently with later indices. Sampling only — evaluation is greedy. | (R) |
| C3 | Medium | `native/platforms/cli/slm_cli.c:188-189`, `:779-787`, `:646-651` | Unchecked `size_t` multiplication in `malloc`/`calloc` on 32-bit targets (WASM32/ARM32); `--temperature` validated as `double` then narrowed to `float` (`1e100` passes validation and fails late; `1e-50` silently becomes greedy). | (R) |
| C4 | Medium | `src/slm/export.py:250-271`, `:432-440`; `docs/weight_format.md:26-33`; `native/core/slm_model.h:11-18` | Python exporter and docs treat geometry fields as `uint32` while the C reader uses `int32`; values `> 0x7FFFFFFF` are accepted by export but rejected (negative) by the core. Values `> 0xFFFFFFFF` raise `struct.error` instead of `ValueError`. | (R) |
| C5 | Medium | `tests/spec_native.py:549-564, 619, 718-722, 392-415, 952-1042`; `native/tests/test_model.c:96, 520, 762, 1216-1341` | Coverage gaps behind the Step 5b claims: the context boundary (`pos == context_length-1`, `prompt_len + max_new_tokens == context_length`) is never reached; the 2/3/4-byte and invalid-UTF-8 decoder paths never run under ASan/UBSan; int8 C kernels are compared only with fp32 at 10–15% relative error rather than with `QuantizedRoutedFFN`/`_DynamicInt8Linear`; real-size parity only runs if the Step 5 checkpoint exists locally; `slm_cli` has one happy-path test and no corrupt-file/flag tests; `NaN`/`Inf` `rms_eps`/`rope_theta` untested. | (R) |
| C6 | Medium | `src/slm/quant.py:53-59`, `:277-303`; `tests/spec_quant.py:192-206, 227-231`; `scripts/bench_cpu.py:98-125` | Quantization verification cannot fail: P3 asserts `rel_loss_delta >= 0.0` and `0 <= argmax_agreement <= 1` (tautologies); `bench_cpu.py` checks parity on random weights where an all-zero quantized model passes. `_int8_linear` calls private `torch._int_mm` in a per-call `try/except RuntimeError` and falls back to int32 matmul, so PyTorch int8 timings measure the fallback, not int8 kernels. Int8 replaces `lm_head` with `_DynamicInt8Linear` but leaves `tok_emb` fp32, breaking weight tying and inflating int8 bytes. The plan §1.5 gate (≤1 pp, ≤2% relative loss on a trained checkpoint) is not enforced anywhere. | (R) |
| C7 | Medium | `src/slm/bench.py:126-140`, `:175-220`; `scripts/bench_cpu.py:166-200, 455-472, 535-576`; `tests/spec_bench.py:100-121, 182-213` | `get_rss_bytes()` reports peak RSS on macOS but instantaneous RSS on Linux (the Ryzen gate); all variants run in one process so per-variant RSS is polluted; `benchmark_model_decode` performs one extra decode step versus `generate(max_new_tokens=…)` and does not restore `model.training`; `--machine-label ryzen-target` accepts any x86_64 Linux host, does not log the CPU model, accepts unnormalized labels, and auto-builds `bench_kernels` without `ARCH_FLAGS="-mavx2 -mfma"`; the gate has no tests and the documented thread-restore check is not asserted. | (R) |
| C8 | Medium | `native/Makefile:46-68`; no `.github/` | The C core has only ever been compiled with Apple clang (no gcc on the dev Mac) while the target is Linux/gcc with `-Werror`; `ARCH_FLAGS` is not passed to the test targets and flag changes do not trigger rebuilds; `slm_cli` is never built under ASan/UBSan. `<math.h>`/libm is required, so a `-nostdlib` WASM build needs a shim or documentation. | ✓ (clang-only, no CI); (R) Makefile detail |
| C9 | Low | `src/slm/export.py:129-192` | Export does not check that every block's `norm1/norm2.eps` equals `model.norm_f.eps`, checks aggregate `numel()` rather than per-tensor shapes, and can write a file before the post-write inspection rejects a `rms_eps` that underflows to 0 in fp32. | (R) |
| C10 | Low | `native/platforms/cli/bench_kernels.c:1144-1152, 1202-1208`; `native/core/slm_kernels.c:77-98, 285` | `parse_int_arg` ignores `errno == ERANGE` and `--threads 1,` accepts a trailing comma; direct kernel calls with `in_dim < 0` do out-of-bounds pointer arithmetic; `int32` accumulation in `slm_matvec_i8` overflows for `in_dim > 131,071` (far above phase-1 widths); reading the payload through `const float *` assumes little-endian host and 4-byte alignment without `_Static_assert`. | (R) |

### D. Library-level latent issues (no effect on current results)

| ID | Sev | Location | Issue | Status |
| --- | --- | --- | --- | --- |
| D1 | Medium | `src/slm/train.py:419-434` (`load_model_from_checkpoint`); `src/slm/train.py:395-416` (`save_checkpoint`) | Router `salt`/`seed` are not stored in checkpoints and the loader constructs `TransformerLM(ModelConfig(**cfg))` with defaults `0, 0`. Safe for Steps 5/7 (they use 0), but `scripts/step3_pilot.py:473, 577` trained with `router_salt=seed, router_seed=seed`; reloading those checkpoints silently changes hash routing. Store both in checkpoint `extra` and restore/validate on load. | ✓ |
| D2 | Low | `src/slm/model.py:291, 314-342` | `TransformerLM.__init__` resets the global torch RNG to the pre-construction state for router-independent init and leaves it there, so the global RNG after construction depends on the model config. Current scripts re-seed, so harmless; restore the caller's state at the end of `_init_weights`. | ✓ |
| D3 | Medium | `src/slm/config.py:191-193, 223-228`; `tests/spec_config.py:340-342`; `scripts/param_count.py:14-28` | `count_params`/`router_params` count `d_model × n_experts` router weights for `hash`/`random` routers, which have none (+5,120). Scripts compensate (`step7_grid.py:564-577 _adjusted_param_counts`, `step3_pilot.py:531-532`), but `tests/spec_config.py` pins the overcount and `scripts/param_count.py` omits the plan §1.2 hash/random row. | ✓ (library); (R) tests/script |
| D4 | Medium | `src/slm/config.py:67-76, 89-99` | `ModelConfig` accepts odd `head_dim` (RoPE requires even; crashes later in `TransformerLM`), `routed_layers=""` (→ `()`), `routed_layers=b"\x02\x03"` (→ `(2, 3)`), and negative `n_experts`/`top_k`/`expert_hidden` on dense configs. | (R) |
| D5 | Medium (interpretation) | `src/slm/data.py:1066-1086` (`pack_sequences`) | The flat token stream is sliced rigidly every `context_length` (256) tokens, so a document can straddle two independently shuffled training windows; with the 12k BPE tokenizer (~50 tokens/recipe) roughly 19% of synthetic recipe occurrences separate `{dish}` from late-template facts (`cook_time`, `temp_c`). Identical for every variant, so dense-vs-routed comparisons stay fair, but low-exposure buckets are biased downward by fact position. Under smaller `token_budget` values, remaining fact docs are silently dropped/truncated instead of raising. | ✓ (code); (R) fraction |
| D6 | Low | `scripts/step5_dense_eval.py:726-727` (`_pretrain_steps_for_tokens`); `src/slm/train.py:237-245` | "Exact 4M tokens" is 3,999,744 consumed (15,625 sequences is not divisible by batch 8; one sequence is left unconsumed per run); natural 10M is 9,998,336. Equal across variants; document or trim the pack to a multiple of 2,048. | ✓ |
| D7 | Low | `scripts/step7_grid.py:1219, 651-653`; `scripts/step5_dense_eval.py:937-939` | `router_seed`/`router_salt` are fixed at 0 for all seeds in Steps 5/7 (plan §1.3 says "run-seeded generator"; Step 3 used `seed`). Data order still differs per seed, so this is a documentation choice, not a bug — state it in the results. | ✓ |
| D8 | Low | `src/slm/rag.py:461-465, 482-488, 561-589`; `:59`; `:386-400`; `:806-807` | `build_rag_prompt`/`_select_contexts`/`_fit_text_to_tokens` trim token lists without the UTF-8 completeness check used by `chunk_documents`; a cut inside a multibyte character decodes to `U+FFFD` (3 bytes) and the `while` loop at `:561` can fail to shrink. Latent: no `U+FFFD` found in Step 6 artifacts and the overflow path did not fire. Also `_MAX_CONTEXT_ITEM_TOKENS = 48` is hardcoded, tail-only truncation can drop a shuffled gold chunk, faithfulness is computed on untruncated contexts, and `BM25Index.search` sorts every chunk per query (O(N log N); `_top_non_gold_positions` already shows the heap pattern). | ✓ (loop, no U+FFFD); (R) remainder |
| D9 | Low | `tests/spec_data.py:242-263, 563-605`; `tests/spec_tokenizer.py:271-335`; `tests/spec_bench.py` | Narrow or skipping property suites: `pack_sequences` never receives `eos_id`-terminated streams and never checks packed contents; the exact-4M test uses only `ByteTokenizer`; BPE alignment tests skip when `data/processed/tokenizer.json` is absent; BPE training tests never vary the corpus, order, or repeated characters. | (R) |

### E. Documentation, process, and hygiene

| ID | Sev | Location | Issue | Status |
| --- | --- | --- | --- | --- |
| E1 | Medium | GitHub repo settings vs `docs/HANDOFF.md:7` | The repository is **PUBLIC** (`gh repo view` → `visibility: PUBLIC`) while HANDOFF says "(private)". `docs/OPENCODE_SWARM.md` and `opencode.jsonc` (model/pricing notes; no secrets found) are therefore public. Confirm intent. | ✓ |
| E2 | Medium | none (no `.github/`), branch `main` | No CI, no branch protection, all work committed directly to `main`. A small GitHub Actions job on Ubuntu with gcc (`make -C native all` + pytest) would cover C8 before the Ryzen session. | ✓ |
| E3 | Medium | `docs/HANDOFF.md:9, 45, 47, 54` vs `:60, 64`; `:38` | HANDOFF contradicts itself: lines 9/45/47/54 say Step 7 is gated on the Ryzen Step 2 run and "Step 7 is next", while line 60 says Step 7 dev runs execute on the M4 Pro (and the grid is running). Line 60 calls the empirical Step 5/6 runs "verified" (forbidden for L0 outcomes); line 38 "Exact configs still to be planned" is stale; line 9 omits `step7_grid.py`. Record the user-approved waiver of the Ryzen gate for dev runs in the plan's decision record. | ✓ (contradiction); (R) wording |
| E4 | Low | `README.md:25, 27, 48-56` | Status table lists Step 7 as "Next", scripts list omits `step7_grid.py`, and Step 5b parity is described without its L2 level label. | (R) |
| E5 | Low | `pyproject.toml:10-17` | `pytest`, `hypothesis`, `crosshair-tool`, `hypothesis-crosshair` are runtime dependencies; move them to an optional `dev` extra so benchmark-only installs do not pull in Z3. | ✓ |
| E6 | Low | `scripts/step4_prepare_corpus.py:370-372, 879, 1240, 1344-1348`; `docs/datasets.md:14-21` | Registry file rewritten on every run (dirties the tree); EN Wikipedia parser leaves a raw `\n` between title and body unlike the other parsers; the tokenizer-corpus exclusion assert checks a hardcoded constant rather than set disjointness; `docs/datasets.md` omits retrieval date, redistribution note, and permitted uses; no tests cover the Step 4 parsers or registry schema. | (R) |
| E7 | Nit | `docs/experiments/2026-12-27-step0-config-verification.md:33` | Parenthetical test-count breakdown sums to 78, not 77. | (R) |

## 3. What was verified solid (do not re-litigate)

- Parameter accounting matches plan §1.2 exactly (orchestrator recomputed by hand): Dense-Small 4,721,920; Dense-Large 7,869,696; Routed stored 7,872,768 / active 4,727,040; router 5,120; tied embedding 3,072,000. ✓
- `src/slm/model.py`: causal masking (full and cached paths), rotate-half RoPE convention, KV-cache position arithmetic and validation, tied `lm_head.weight is tok_emb.weight`, router-independent init ordering, input validation. ✓
- `src/slm/routing.py`: int64-overflow-safe 31-bit hash mixing, distinct top-k experts, gates summing to 1, Switch aux loss whose gradient flows only through the mean-probability term. ✓
- `src/slm/train.py`: 2,048-token effective batch with `grad_accum_steps=1` (the documented aux-loss batch-coupling caveat does not apply), independent `random.Random` data order, no-decay groups for embeddings/norms, checkpoint SHA-256. ✓
- Step 7 protocol (`scripts/step7_grid.py`): bit-for-bit shared-init assertion across learned/hash/random, ≤0.2% parameter-match check with the −5,120 no-dead-router adjustment, seed-0 LR tuning reusing Step 5's grids and dev-only metrics, signature-checked resume, seed-0 checkpoint re-evaluation, `bytes_per_stored_fact` restricted to synthetic with the 4,800 denominator (decision 3A). ✓ / (R)
- Dev/test firewall in dev phases: no script tunes or evaluates on `test_seen`/`test_unseen`/`dev_unseen` in `--phase dev`; synthetic-only metrics are asserted absent from natural reports. (R)
- RAG core: Unseen docs excluded from the index by construction (`ALLOWED_INDEX_SPLITS`), Lucene-style non-negative IDF, lossless UTF-8 chunking, deterministic tie-breaking; `paired_bootstrap_ci` preserves pairing and resamples dish clusters; `summarize_across_seeds` uses `ddof=1` and never pools seeds. (R)
- Headline numbers in `docs/experiments/*.md` and HANDOFF match the JSON artifacts under `artifacts/step3_pilot`, `step5`, `step6` with zero discrepancies; dev timings are labeled dev-only. (R)
- C core: overflow-checked header parsing, exact `erff` GELU, RMSNorm/RoPE/int8 rounding aligned with PyTorch, Unicode whitespace/word classification parity, no allocations/OS calls/mutable globals in `native/core/`, clean `cleanup:` error handling in `slm_cli.c`. (R)
- Tokenizer/splits firewall: `dev_unseen`/`test_unseen` text and eval templates are excluded from the BPE training corpus and the natural pretraining stream; vocab locks at 12,000 with consistent special IDs. (R)
- Repo hygiene: no secrets in tracked files; no data, indexes, or checkpoints ever committed (430 KiB pack). ✓

## 4. Recommended next steps (ordered)

Work top-down. Each task lists allowed files, deliverable, and acceptance criteria. Run nothing from §4.1 while the Step 7 process is alive (§1). Report format for each task: outcome, files changed, verification evidence (exact commands and results), unresolved issues or decisions needed.

### 4.1 After the synthetic dev stage finishes (no retraining required)

**T1 — Step 7 script hardening (A1, A2, A3, A4, A5, A6, D7).**
Allowed files: `scripts/step7_grid.py`, `src/slm/eval.py`, `tests/spec_eval.py`.
Deliverable:
- A1: replace `[:200]` with a deterministic stratified slice balanced over `(eval_lang, fact_type)` on natural and `(exposure_bucket, lang_condition, eval_lang)` on synthetic; record the slice composition in the ablation bundle.
- A2: in `measure_expert_ablation`, snapshot every `RandomRouter._gen` state before the baseline, restore it before the baseline and before every ablated pass (common random numbers), and restore in the outer `finally`; add `"random"` to the P7 test and an exception-path restoration test.
- A3: refuse `--phase test` when `eff.smoke` is true or the dev report has `smoke != False`; verify `configs/frozen_eval_manifest.json` via `step5._verify_or_write_frozen_manifest` in read-only mode at startup in non-smoke runs and record `manifest_sha256` in `meta` and `static_signature`; require dev reports for all six variants with matching seeds and tokenizer hash; persist per-probe test predictions per seed; add `cross_lingual_matrix` (synthetic, dev and test) and `rag_no_context` on test.
- A4: validate reused Step 5/6 summaries against the current run (tokenizer SHA-256, `model_config`, `pretrain_steps`, `sft_epochs`, `sft_example_count`, `data_pipeline_version`, `smoke is False`, on-disk checkpoint SHA-256 == recorded `ckpt_sha256`, Step 6 `base_pretrain.sha256` == Step 5 `pretrain.ckpt_sha256`, parent report `reproducibility.all_matched is True`).
- A5: add `git_commit`, `git_dirty`, a SHA-256 over `src/slm/*.py` and the three step scripts, and `torch.get_num_threads()`/`os.cpu_count()` to `static_signature` and run metadata; verify `ckpt_sha256` in `_is_completed_run`; write JSON/checkpoints atomically (temp file + `os.replace`); return `matched=False` when the re-evaluation is skipped (or re-evaluate `seeds[0]`).
- A6: add `rag_no_context` to test-phase controls; D7: record `router_salt`/`router_seed` semantics in the report note.
Acceptance: `.venv/bin/python -m pytest -q` passes (≥311 + new tests); `.venv/bin/python scripts/step7_grid.py --smoke --stage all --phase dev` completes with `all_matched=True`; `--smoke --phase test --allow-sealed-test` is refused with a clear error; a synthetic routed checkpoint re-evaluated with the new ablation code yields identical deltas on two consecutive calls for `routed_random`.
Note: synthetic `routed_*` run summaries already written by the in-flight grid keep the old ablation bundle; after T1, recompute post-SFT bundles from `ckpt_post_sft.pt` (re-evaluation only, no retraining) or document the `routed_random` confound.

### 4.2 Immediately after T1 (read-only analysis; informs D1)

**T2 — Natural label audit (B1–B4).**
Allowed files: new `scripts/audit_natural_labels.py`, output `artifacts/audit_natural_labels.json` and a short record in `docs/experiments/`.
Deliverable: counts over the frozen natural splits and `configs/frozen_eval_manifest.json` of probes affected by (a) ingredient-first mis-binding, (b) double-normalization (any answer matching `^\d{4,} ` after normalization or containing `1125`/`2375`-style values), (c) Roman-numeral/alias cross-split family pairs, (d) single-document support; plus per-split counts of affected `dev_seen`/`test_seen` probes.
Acceptance: script is read-only, deterministic, finishes in under a minute, and writes the JSON; numbers are reported as L0 observations.

### 4.3 Baseline verification after the grid

**T3 — Record the post-Step-7 state.**
Run `.venv/bin/python -m pytest -q` and `make -C native clean && make -C native all`; record the test count and build result; update `docs/HANDOFF.md` (E3) and `README.md` (E4), including the pointer to this review. Ask the user before committing.

### 4.4 Depends on decision D1 (natural track)

**T4 — Natural pipeline fixes (B1–B7, B9, B10).**
Allowed files: `src/slm/corpus.py`, `scripts/step4_prepare_corpus.py`, `tests/spec_corpus.py`, `configs/data_registry.json`, `configs/eval_templates_natural.json`, `docs/datasets.md`, and regenerated `data/processed/*`/`configs/{split_manifest,frozen_eval_manifest}.json`.
Deliverable: preserve line structure in recipe documents and restrict extraction to ingredient blocks (or detect ingredient-first lines); stop double-normalizing (construct `normalized_answer` from already-normalized parts; compare `probe.normalized_answer` directly in `eval.py`); strip Roman-numeral suffixes and add a curated EN↔ID dish-alias map; group across `kind` on equal family keys; add a `min_docs`/`min_support` parameter and report singleton vs multi-doc agreement separately; canonicalize unit synonyms in a helper shared by `corpus.py` and `eval.py`; reject range-prefixed quantities and skip parenthesized conversions; filter Foodista to actual recipes; run decontamination with real eval items using n-gram overlap; persist `family_id` and assert `check_split_decontamination(...)[ "clean" ]` when loading frozen splits; verify SHA-256 before moving downloads into place and pin URLs to dated dumps/commit hashes; enforce or correct `permitted_uses`.
Acceptance: `tests/spec_corpus.py` gains regression tests using real Wikibooks `I/II` titles, ingredient-first Indonesian recipes, `1 1/8 sdt`, and `25-50 gr`; split manifest reports `0` cross-split family pairs under the strengthened key; Steps 4 → 5 (natural) → 6 (natural) are re-run and the new hashes replace the old ones everywhere (`HANDOFF.md`, experiment records marked as superseded). Synthetic artifacts are untouched.

### 4.5 Independent of D1 (schedule after T1; no change to training numerics expected)

**T5 — Library fixes (D1–D4, D6).**
Allowed files: `src/slm/config.py`, `src/slm/train.py`, `src/slm/model.py`, `tests/spec_config.py`, `tests/spec_model.py`, `tests/spec_train.py`, `scripts/param_count.py`, and the `_adjusted_param_counts` call sites in `scripts/step3_pilot.py`/`step7_grid.py`.
Deliverable: router-type-aware `count_params`/`router_params` (update the pinned numbers in `tests/spec_config.py` and the compensating code in scripts); reject odd `head_dim`, `str`/`bytes` `routed_layers`, and negative routing fields; store `router_salt`/`router_seed` in checkpoint `extra` and restore them in `load_model_from_checkpoint`; restore the caller's RNG state after `_init_weights`; document or align the one-sequence shortfall.
Acceptance: full suite passes; `scripts/param_count.py` prints the plan table plus the hash/random row; a 5-step seed-0 pretrain reproduces the stored `metrics.jsonl` losses exactly (proves no numeric change).

**T6 — RAG robustness and matching (B7, D8).**
Allowed files: `src/slm/rag.py`, `scripts/step6_bm25_rag.py`, `tests/spec_rag.py`.
Deliverable: a shared UTF-8-safe token-prefix decoder with a shrink guard used by `_fit_text_to_tokens`, `_select_contexts`, and `build_rag_prompt`; a boundary- and decimal-safe containment helper used by `evidence_faithfulness`, `evaluate_retrieval`, `build_mixed_context_sft`, and `_choose_gold_position`; normalize chunk text with `chunk.lang`; expose `max_context_item_tokens`; keep the gold chunk when truncating; pass rendered contexts to `evidence_faithfulness`; heap-based `search`.
Acceptance: new tests with `°C`, `½`, emoji, and `"1"` vs `"1.5 sdt"` cases pass; Step 6 synthetic is re-scored and any metric change is recorded (grading changes affect all variants equally).

**T7 — Grading normalization decision implementation (B8).**
Decide with the user (D4) whether to fold unit synonyms/spacing/`°C` before sealing test. If yes: implement in `src/slm/eval.py` + `src/slm/corpus.py`, re-score all saved predictions uniformly, and document; if no: document the current scope as quantity-normalized canonical-unit exact match.

### 4.6 Before Step 8

**T8 — Quantization and benchmark honesty (C6, C7).**
Allowed files: `tests/spec_quant.py`, `src/slm/quant.py`, `src/slm/bench.py`, `scripts/bench_cpu.py`, `tests/spec_bench.py`.
Deliverable: real parity bounds (`rel_loss_delta < 0.02`, `argmax_agreement > 0.8`, bounded logit error vs fp32) and a trained-checkpoint gate per plan §1.5; probe `_int_mm` support once instead of per call and label the fallback; keep tying (shared int8 embedding/head) or document the fp32 embedding footprint; report both peak and current RSS with the metric named; run each `(variant, precision)` in a subprocess for authoritative RSS; restrict `--machine-label` to `dev-only`/`ryzen-target`, log the CPU model, pass and record `ARCH_FLAGS`; add gate tests and the thread-restore assertion.

**T9 — C core hardening and tests (C1–C5, C9, C10).**
Allowed files: `native/core/*`, `native/platforms/cli/*`, `native/tests/*`, `native/Makefile`, `src/slm/export.py`, `docs/weight_format.md`, `tests/spec_native.py`, `tests/spec_export.py`.
Deliverable: the fixes listed in C1–C5/C9/C10; context-boundary, multibyte, and invalid-UTF-8 cases under ASan/UBSan; int8 kernels compared against the PyTorch quantized modules at tight tolerance; corrupt-file and flag tests for `slm_cli`; `ARCH_FLAGS` in test targets and a build stamp.

**T10 — CI and packaging (C8, E2, E5).**
Allowed files: new `.github/workflows/ci.yml`, `pyproject.toml`.
Deliverable: Ubuntu job with gcc (`make -C native clean && make -C native all` and `pytest -q`), optional macOS job; `dev` extra for test dependencies. Ask the user before adding the workflow (it changes the public repository's settings).

### 4.7 Documentation

**T11 — Docs refresh (E1, E3, E4).**
Update `docs/HANDOFF.md` (gate wording, "verified" → L0 wording with `all_matched=True`, stale "configs to be planned", scripts list, link to this review), `README.md` (status table, scripts list, level label), and record the Ryzen-gate waiver for dev runs in the plan's decision record. Confirm with the user whether the repository should stay public (E1) and align HANDOFF accordingly.

### Deferred / document-only

- D5 (packing straddle): recommended to document as a known limitation for phase 1 and to fix (document-granular packing) only before any synthetic re-run, because changing packing changes the synthetic data and invalidates Steps 5–7 synthetic comparisons. Decision D2.
- E6, E7: minor; fold into T4 or leave.

## 5. Decisions needed from the user

- **D1 — Natural track.** (a) run the Step 7 natural stage as-is and document the label caveats (keeps comparability with Step 5/6 natural numbers); (b) fix the pipeline (T4), regenerate frozen splits/manifest, and re-run the Step 5/6 natural baselines; (c) defer natural until the synthetic grid is reported. Recommendation: (c) first, then (b) for the final report, since natural is secondary by design.
- **D2 — Synthetic packing straddle (D5).** Document for phase 1 (recommended) or fix and re-run all synthetic stages.
- **D3 — `router_seed` across seeds (D7).** Keep `0` for all seeds and document (recommended; no re-run), or re-run `routed_hash`/`routed_random` with per-seed salt/seed.
- **D4 — Grading normalization (B8).** Decide before `--phase test`; changing it re-scores every variant uniformly.
- **D5 — Repository visibility (E1).** Public or private; update HANDOFF to match.
- **D6 — Adding CI (E2/T10).** Approve adding `.github/workflows/ci.yml`.

## 6. Limits of this review

- No tests or builds were executed (Step 7 in flight); all "passes"/"clean" statements about the C core and test suites are carried over from the experiment records, not re-observed.
- Items marked (R) were produced by read-only reviewers with quoted evidence; confirm each against the cited lines before changing code.
- The exact fraction of natural probes affected by B1–B4 is unknown until T2 runs.
- gcc/Linux compilation, 32-bit targets, and CBMC remain unverified on the dev Mac.
