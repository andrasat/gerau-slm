# Step 0 + config module — verification record (2026-12-27)

First artifact of the spec-first verification workflow (plan §1.7). Module: `slm.config` (geometry, validation, parameter counting). Levels: L3 exhaustive / L2 property-based ("no counterexample found", never "proven") / L1 example-based. Environment: dev Mac (M4 Pro), Python 3.12.16 venv, torch 2.16.0, hypothesis 6.179.0, crosshair-tool 0.0.118, hypothesis-crosshair 0.0.34. All runs dev-machine; no training/benchmark claims here.

## Verification table

| Property | Level | How checked | Result | Residual risk |
| --- | --- | --- | --- | --- |
| P1 approved parameter counts (Dense-Small 4,721,920/7,793,920; Dense-Large 7,869,696/10,941,696; Routed 7,872,768/10,944,768 stored + 4,727,040 active; embedding 3,072,000; router 5,120) | L3 | Parametrized over the finite approved set (3 router types) | Pass, exact | None — finite domain, exhaustive |
| P2 `count_params` == independent closed form, ∀ valid configs | L2 | Hypothesis, derandomized 100 examples + falsifier's 184 extreme/edge configs (d_model 1–4096, n_layers 1–1000, non-contiguous/all-eligible routing, top_k=K, vocab 1–10⁶) + 5,000 randomized examples (5 seeds) | No counterexample found | Generator ranges; beyond-range cases covered only by the falsifier's fixed extremes |
| P3 dense active == stored | L2 | Same as P2 | No counterexample found | — |
| P4 +1 layer delta == 4d²+2d+2·d·ffn | L2 | Same as P2 | No counterexample found | — |
| P5 every invalid config raises ValueError | L2 (amended) | Parametrized over all 36 corruption classes × 25 derandomized examples each (900/run) + 5,000 randomized + 14 pinned falsifier regressions | Pass after amendment (see below) | "No invalid config silently accepted" is quantified over the enumerated clause list, not all conceivable misuses |
| P6 router_params/embedding identities | L2 | Same as P2 | No counterexample found | — |
| P7 same identities under Z3-guided symbolic inputs | L2 | CrossHair backend via hypothesis-crosshair, 25 examples; non-vacuity confirmed (deliberately wrong identity fails in 0.78 s) | No counterexample found | Symbolic run count small; complements, not replaces, P6 |

## Falsification pass (verifier agent, 2026-12-27) — counterexamples found and resolved

The falsifier attacked beyond the suite's generator ranges, hunted validation escapes, re-ran properties with 5 randomized seeds (25,000 examples), and checked P7 non-vacuity. Findings and resolution:

1. **`routed_layers=(2.5,)` silently accepted** — `router_params` counted a routed layer while `count_params` treated all layers dense (inconsistent by 515,584 params). Root cause: no int-type check on layer indices; the integer layer loop never matches a float. → SPEC P5 amended (int-typed indices); validation hardened; pinned regression.
2. **Malformed inputs raised `TypeError`, not `ValueError`** (`None`, `"23"`, `((2,),)` for routed_layers; `None` fields). → Explicit boundary validation; uniform `ValueError`.
3. **Type-invalid numerics accepted** (`n_layers=3.0` then `count_params` TypeError; `ffn_hidden=nan` → nan counts; bools as ints). → `_require_int` (bool rejected, true ints only) for all int fields; dropout validated as real in [0, 1).
4. **`n_layers=10**18` accepted → `count_params` non-terminating.** → Documented upper bounds (n_layers ≤ 128, d_model ≤ 4096, ffn/expert_hidden ≤ 65536, n_experts ≤ 256, vocab ≤ 10⁶, context ≤ 65536); they never bind for real project configs and exist to keep counting terminating.
5. **Non-positive dims accepted** (`d_model=0` → zero counts; negative vocab). → Positivity clauses added to SPEC P5.

Escapes checked and confirmed NOT escapes per SPEC text: dense config with dormant invalid `top_k`/`n_experts` (invariants scoped "when routing"); `router_type` validated unconditionally; list-vs-tuple duplicates rejected; `top_k == n_experts` boundary valid.

Clean attacks (no counterexample): P2/P3/P4/P6 under all extremes and randomized re-runs; P7 non-vacuous.

## Commands and observed output (dev machine)

- `.venv/bin/python -m pytest -q` → **77 passed in 3.23 s** (28 example/property tests + 36 parametrized P5 classes + 14 falsifier regressions; spec files auto-collected via `python_files = ["test_*.py", "spec_*.py"]`)
- All 10 orchestrator re-checked falsifier inputs raise `ValueError` with targeted messages; approved factory counts unchanged.

## Decisions recorded

- Spec files live as `tests/spec_<module>.py` with the orchestrator-authored SPEC as module docstring.
- P5 is parametrized per corruption class (36 × 25 derandomized examples) so sampling bias can never skip a class.
- Committed property runs are derandomized; falsifiers re-run with randomized seeds.
- `hypothesis-crosshair` (official Hypothesis extra) is the backend glue; the PyPI package `crosshair` (2016 placeholder by an unrelated author) must never be installed.
