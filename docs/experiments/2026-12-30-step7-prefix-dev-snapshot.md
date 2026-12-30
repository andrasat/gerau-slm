# Step 7 Pre-Fix Dev Snapshot (L0, dev-only)

Date: 2026-12-30
Status: **Superseded snapshot** — preserved before applying the 2026-12-29 full-repo review fixes (`D2` document-granular synthetic packing, `D3` per-seed `router_salt`/`router_seed`, `D4` unit-synonym/spacing/`°C` grading normalization, `T1` Step 7 hardening, `T5` library fixes, `T6` RAG fixes, and later `T4` natural pipeline fixes per `D1`).

Artifacts (dev Mac, Apple M4 Pro, `dev-only` timings):
- `artifacts/step7/synthetic_dev_report.json` (`all_matched=True`, `test_splits_evaluated=False`, elapsed `7329.15s` dev-only)
- `artifacts/step7/natural_dev_report.json` (`all_matched=True`, `test_splits_evaluated=False`)
- Pre-fix baseline checks: `.venv/bin/python -m pytest -q` → `311 passed in 16.14s`; `make -C native clean && make -C native all` → clean (`test_kernels` & `test_model` passed under ASan/UBSan).

## Synthetic dev (`4M` tokens, 3 seeds, L0 empirical — pre-fix straddled packing & `router_seed=0`)

| Variant | `dev_seen` gen | `dev_seen` cloze | `pre_sft` cloze | `dev_unseen` gen |
| --- | ---: | ---: | ---: | ---: |
| `bm25_rag` | `0.1092 ± 0.0474` | n/a | n/a | `0.0290 ± 0.0063` |
| `routed_random` | `0.0402 ± 0.0034` | `0.0517 ± 0.0056` | `0.0431 ± 0.0022` | `0.0290 ± 0.0044` |
| `dense_small` | `0.0365 ± 0.0109` | `0.0508 ± 0.0062` | `0.0448 ± 0.0079` | `0.0275 ± 0.0044` |
| `dense_large` | `0.0360 ± 0.0016` | `0.0458 ± 0.0007` | `0.0369 ± 0.0047` | `0.0254 ± 0.0010` |
| `routed_learned` | `0.0344 ± 0.0027` | `0.0446 ± 0.0079` | `0.0381 ± 0.0065` | `0.0223 ± 0.0036` |
| `routed_hash` | `0.0327 ± 0.0014` | `0.0469 ± 0.0127` | `0.0385 ± 0.0037` | `0.0204 ± 0.0010` |

Known pre-fix confounds observed in this run:
- `routed_random` seed 0 produced `ablation_mean_delta = -0.0053` due to un-reset `RandomRouter._gen` state across ablation passes (review **A2**).
- ~19% of synthetic recipe documents straddled `context_length=256` windows (review **D5**, decision **D2**).
- `routed_hash` and `routed_random` used fixed `router_salt=0, router_seed=0` across all 3 seeds (review **D7**, decision **D3**).

## Natural dev (`10M` tokens, 3 seeds, L0 empirical — pre-fix frozen natural splits/labels)

| Variant | `dev_seen` gen | `dev_seen` ≥2-doc | `dev_unseen` gen | `dev_seen` LM loss |
| --- | ---: | ---: | ---: | ---: |
| `dense_large` | `0.1248 ± 0.0135` | `0.1221 ± 0.0275` | `0.1489 ± 0.0100` | `1.2562 ± 0.0329` |
| `bm25_rag` | `0.1214 ± 0.0175` | `0.0992 ± 0.0333` | `0.1170 ± 0.0027` | n/a |
| `routed_learned` | `0.1118 ± 0.0045` | `0.1018 ± 0.0159` | `0.1333 ± 0.0070` | `1.3027 ± 0.0487` |
| `dense_small` | `0.1078 ± 0.0114` | `0.1221 ± 0.0333` | `0.1298 ± 0.0197` | `1.2744 ± 0.0723` |
| `routed_random` | `0.1052 ± 0.0138` | `0.0916 ± 0.0382` | `0.1200 ± 0.0064` | `1.3282 ± 0.0415` |
| `routed_hash` | `0.0954 ± 0.0193` | `0.0967 ± 0.0377` | `0.1078 ± 0.0095` | `1.3685 ± 0.0537` |

Known pre-fix confounds observed in this run:
- `dev_unseen` generative accuracy exceeded `dev_seen` for `dense_small`, `dense_large`, and `routed_learned`, consistent with the natural label/split defects **B1–B5** (deferred to **T2 → T4** per decision **D1**).
- Natural expert ablation ran on English-only `[:200]` probes (review **A1**).
