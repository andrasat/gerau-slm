# Step 4 — Minimal licensed corpus, 3-way splits, byte-BPE tokenizer: verification & report (2026-12-28)

Fifth artifact of the spec-first verification workflow (plan §1.7 & §3). Modules/artifacts added: `ByteBPETokenizer` & `measure_fertility` in `src/slm/tokenizer.py`, `src/slm/corpus.py`, `scripts/step4_prepare_corpus.py`, `configs/data_registry.json`, `configs/eval_templates_natural.json`, `configs/split_manifest.json`, and `docs/datasets.md`. Environment: dev Mac (M4 Pro, macOS arm64), Python 3.12.16 venv, `pyarrow==27.0.0`.

**Licensing & git hygiene:** All raw downloads (`data/raw/`) and processed splits/tokenizers (`data/processed/`) stay local and gitignored. Under Option A (user-approved 2026-12-28), sources span `CC-BY-3.0`, `MIT`, and `CC-BY-SA-3.0/4.0`; commercial traps (`recipe_nlg_lite`, `Sultannn/id_recipe`, `junwatu/indonesian-recipes`) were rejected before any download. Repository MIT license covers code/docs only, not downloaded data or derived weights/indexes. Optional **Blood** taste module (`§1.8`) skipped (`blood` compiler not installed on dev Mac; non-critical per plan).

---

## 1. Per-module verification tables (L1–L3)

### `ByteBPETokenizer` & `measure_fertility` (`tests/spec_tokenizer.py` P7–P10)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P7 lossless `decode_bytes(encode_bytes(b)) == b` and `decode(encode(s)) == s` across cuts | L2 | Derandomized Hypothesis (100 examples) + falsifier binary edge probes + 1,262 real `dev_seen`+`dev_unseen` docs (`1.73M` chars) | None | `encode_bytes` is unchunked (`O(N^2)`) while `encode` pretokenizes via `_PRETOKENIZE_RE` |
| P8 merge-order DAG invariants, no special-ID merges, determinism, compression (`len <= bytes`) | L2 | Derandomized Hypothesis (100 examples) + falsifier 2,000-string regex completeness & overlapping-pair checks | None | Trained merges checked on fixed sample corpus in `spec_tokenizer.py` plus full `16k` production run |
| P9 `truncate(v)` prefix identity & empty-merge `ByteTokenizer` equivalence | L2 | Derandomized Hypothesis (100 examples) | None | — |
| P10 JSON `save`/`load` round-trip & validation (`vocab_size`, bool/float `base_vocab_size`, `special_tokens`, duplicate merges) | L2 + L1 | Hypothesis over cuts `259..300` × Unicode + L1 tampered JSON checks | **F4:** `load` accepted float `259.0`, ignored `special_tokens`, allowed duplicate merges → strict `type is int`, `special_tokens` equality, and duplicate-pair guards added | — |

### `slm.corpus` (`tests/spec_corpus.py` P1–P4)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1 EN/ID `normalize_quantity_text` accuracy & idempotence | L2 + L1 | Hypothesis over `(whole, frac)` + 18 pinned EN/ID anchors (fractions, mixed numbers, comma-decimals, dot-thousands, sentence-final `.`, newlines) | **F1 / Rev #3:** `10,000` -> `10.000` -> `10000`, `1 2/3` -> `1.667`, `\n` merging, sentence-final `1,5.` skipped → 4-decimal rounding, trailing zero strip, `[ \t]+` mixed-fraction guard, sentence-final lookahead | Raw 3-decimal ID outputs (`1,125` / `1 1/8` → `1.125`) share syntax with ID dot-thousands on a second pass |
| P2 `normalize_family_key` idempotence & `deduplicate_and_group_families` (cross-lingual recipes) | L2 | Hypothesis over arbitrary Unicode strings (`title`) and `(seed, n_pairs)` cross-lingual doc sets + duplicate `doc_id` rejection | **Rev #1:** grouping recipes by `(lang, kind, family_key)` leaked 15 dishes across Seen↔Unseen → recipes now group across languages by `("recipe", family_key)`; **Rev #4:** `"(A) Resep: Soto"` non-idempotent → prefix strip moved inside loop; **F5:** duplicate `doc_id` rejected | Transitive Jaccard chaining via Union-Find |
| P3 family-based 5-way split disjointness & determinism | L2 + L3/run | Hypothesis over `(seed, n_pairs)` + exhaustive audit over all 6,270 frozen docs | None (`family_overlap=0`, `recipe_family_key_overlap=0`, `hash_overlap=0`) | — |
| P4 `tokenizer_training_corpus` seen-only exclusion & `check_split_decontamination` | L2 + L3/run | Hypothesis + injected split/eval leak tests + exhaustive audit of `tokenizer_training_corpus` vs `dev_unseen`/`test_unseen` | **F2:** `break` skipped fitting docs and silent empty return → `continue` + `ValueError`; **F3/Rev #7:** `eval_texts` container and missing `family_map` checks added | — |

---

## 2. Corpus & license summary (`configs/data_registry.json`, `configs/split_manifest.json`)

Downloaded and verified all 6 approved artifacts (`~408 MB` total raw under `data/raw/`, gitignored):

| Source ID | License | Lang | Docs kept | Chars kept | Notes |
| --- | --- | --- | ---: | ---: | --- |
| `common_pile_foodista_filtered` | `CC-BY-3.0` | EN | 1,440 (`recipe`) | 1,737,304 | Reservoir-sampled from 63,211 eligible (`sha256=c39b3e7e...`) |
| `gossminn_wikibooks_cookbook` | `CC-BY-SA-4.0` | EN | 1,400 (`recipe`) | 1,725,291 | Reservoir-sampled from 3,894 clean recipes (`sha256=e41fdc71...`) |
| `wikimedia_wikipedia_en_shard19` | `CC-BY-SA-3.0+GFDL` | EN | 442 (`general`) | 826,651 | Clean general EN articles (`sha256=99c23125...`) |
| `wikimedia_idwikibooks` | `CC-BY-SA-4.0` | ID | 1,551 (`recipe`) + 150 (`general`) | 2,151,523 | Includes ns 100 `Resep:` (`1,471` kept) + strict ns 0 recipes (`sha256=4f1f44ad...`) |
| `lorthgyu_indonesian_recipes` | `MIT` | ID | 160 (`recipe`) | 159,354 | Structured seed recipes (`sha256=e4b8df04...`) |
| `wikimedia_wikipedia_id_shard1` | `CC-BY-SA-3.0+GFDL` | ID | 787 (`recipe`) + 340 (`general`) | 2,032,596 | Strict culinary filter (no `"buah"` false positives; `sha256=2c0912b6...`) |

**Frozen splits (`6,270` docs / `6,037` families / `8,632,719` chars; overall `49.69% EN / 50.31% ID`, `80.16% recipe / 19.84% general`):**

| Split | Docs | Chars | EN % | ID % | Recipe % | General % | File SHA-256 (prefix) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train_sft` | 3,750 | 5,088,419 | 50.38 | 49.62 | 80.90 | 19.10 | `283f578b...` |
| `dev_seen` | 631 | 862,570 | 46.87 | 53.13 | 79.43 | 20.57 | `b7a18741...` |
| `test_seen` | 635 | 905,177 | 48.78 | 51.22 | 77.42 | 22.58 | `01fc1da8...` |
| `dev_unseen` | 631 | 869,952 | 49.32 | 50.68 | 80.66 | 19.34 | `9381c76a...` |
| `test_unseen` | 623 | 906,601 | 49.74 | 50.26 | 78.97 | 21.03 | `b9166a28...` |

- **Decontamination:** `clean=True` (`family_overlap_count=0`, `recipe_family_key_overlap_count=0`, `hash_overlap_count=0`, `eval_overlap_count=0`).
- **Frozen natural eval template families:** `configs/eval_templates_natural.json` (`sha256=411824be...`, strictly disjoint `sft`/`dev`/`test` EN & ID question templates).

---

## 3. Tokenizer training & vocab-cut evaluation (`12,000` locked)

Trained `ByteBPETokenizer` up to `16,000` (`15,741` merges) ONLY on raw texts from `train_sft + dev_seen + test_seen` (`en_chars=2,999,782`, `id_chars=2,999,895`, `corpus_sha256=7b8f5719a71e74da3dee06009dee392292b439c12ea022ecd8e85fbc5ab19cf0`; `dev_unseen` and `test_unseen` excluded).

Evaluated cuts on held-out `dev_seen` (`333` EN / `298` ID docs):

| Vocab | EN tok/word | ID tok/word | EN ctx (words) | ID ctx (words) | `dev_seen` EN/ID tok share | Embedding params | `Dense-Small` total | `Dense-Large` total | `Routed` total |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 8,000 | 1.5538 | 1.6677 | 164.76 | 153.51 | 49.28% / 50.72% | 2,048,000 | 6,769,920 | 9,917,696 | 9,920,768 |
| 10,000 | 1.5042 | 1.6084 | 170.19 | 159.17 | 49.38% / 50.62% | 2,560,000 | 7,281,920 | 10,429,696 | 10,432,768 |
| **12,000** | **1.4652** | **1.5643** | **174.71** | **163.65** | **49.42% / 50.58%** | **3,072,000** | **7,793,920** | **10,941,696** | **10,944,768** |
| 16,000 | 1.4130 | 1.5035 | 181.17 | 170.27 | 49.50% / 50.50% | 4,096,000 | 8,817,920 | 11,965,696 | 11,968,768 |

**Vocab selection justification (`12,000`):**
- Keeps EN and ID token proportions virtually identical (`49.42% / 50.58%`) and cuts Indonesian fertility down to `1.5643` tok/word (`163.65` words inside the 256-token context window) — within `0.10` tok/word of English (`1.4652`).
- Going from `12k → 16k` saves only `0.06` tok/word while adding `+1,024,000` tied embedding parameters.
- Matches the Step 0 approved `slm.config` parameter budget table (`vocab_size=12000`, `3,072,000` embedding params, `7,793,920` Dense-Small / `10,941,696` Dense-Large / `10,944,768` Routed total).
- Locked artifact: `data/processed/tokenizer.json` (`sha256=91b6098424594d8d33c74b2919047159b3f92a2928c34774655124984a06c7c9`), lossless round-trip verified across all `1,262` `dev_seen` + `dev_unseen` docs (`1,732,522` chars).

---

## 4. Verification commands & observed outputs

- `.venv/bin/python -m pytest -q` → **246 passed in 10.45s**
- `.venv/bin/python scripts/step4_prepare_corpus.py` → exit 0 (`clean: true`, `recipe_family_key_overlap_count: 0`, `roundtrip.all_ok: true`)
- `git ls-files data/ artifacts/` → empty (no raw or processed data tracked)
