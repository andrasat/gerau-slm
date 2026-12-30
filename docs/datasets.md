# Dataset License Registry & Split Provenance

Created: 2026-12-28 (before any raw dataset download, per plan §3).
Updated: 2026-12-30 (`T4b`: immutable HF commit SHAs + dated Wikimedia `20261201` dump URL + separate v2 natural tokenizer provenance).
Machine-readable registry: `configs/data_registry.json`.

## Licensing Policy (Option A — Research & Evaluation)

- The repository's **MIT license** covers **only project code and documentation**, **not** downloaded datasets, SFT datasets, BM25 indexes, or model weights/checkpoints derived from `CC BY-SA` or `CC BY` sources (plan §3, `AGENTS.md`).
- All raw datasets, processed splits, and derived weights/indexes stay local under gitignored `data/` and `artifacts/` and are **never committed or redistributed**.
- **Commercial app policy note (user decision 2026-12-28):** Option A includes `CC BY-SA` sources (`wikimedia/wikipedia`, `Wikibooks`) alongside `CC BY 3.0` (`common-pile/foodista_filtered`) and `MIT` (`LorthGyu/indonesian-recipes`). If a future closed commercial app requires **strictly zero ShareAlike** exposure on model weights, the model must be retrained from scratch on Tier-A-only (`CC0` / `Public Domain` / `CC BY` / `MIT`) sources.

## Approved Sources (Per-Source Approved 2026-12-28)

All six sources were retrieved on **2026-12-28**, are pinned to immutable revisions (HF commit SHAs and dated Wikimedia dump `20261201`), and verify `expected_sha256` in a staging temp file before atomic placement into `data/raw/` (failing closed on mismatch). None of these sources or their derived splits/indexes/weights are redistributed in git.

| Source ID | Pinned URL | License | Lang | Domain | Retrieval Date | Permitted Uses | Local Path | Expected / Verified SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `common_pile_foodista_filtered` | `https://huggingface.co/datasets/common-pile/foodista_filtered/resolve/bf2c7aaa2d32be1e7d4d4779a6017407236831de/foodista-dolma-0000.json.gz` | `CC-BY-3.0` | EN | Cooking / Food | 2026-12-28 | `pretrain`, `sft_train_only`, `tokenizer_train_seen_splits`, `eval_seen_unseen`, `rag_seen_only` | `data/raw/foodista_filtered/foodista-dolma-0000.json.gz` | `c39b3e7efc54ec03a38fbf2aa0e471d9bcb898879b2df1ff1e6646fdbcc4476f` |
| `gossminn_wikibooks_cookbook` | `https://huggingface.co/datasets/gossminn/wikibooks-cookbook/resolve/49fb73ea07d2a1380c15197db5589934937457ed/recipes_parsed.json` | `CC-BY-SA-4.0` | EN | Cooking | 2026-12-28 | `pretrain`, `sft_train_only`, `tokenizer_train_seen_splits`, `eval_seen_unseen`, `rag_seen_only` | `data/raw/wikibooks_en/recipes_parsed.json` | `e41fdc713ea3b1ae74437fcaa783274161664926ba5f8f4769905b22879bc073` |
| `wikimedia_idwikibooks` | `https://dumps.wikimedia.org/idwikibooks/20261201/idwikibooks-20261201-pages-articles.xml.bz2` | `CC-BY-SA-4.0` | ID | Cooking / General | 2026-12-28 | `pretrain`, `sft_train_only`, `tokenizer_train_seen_splits`, `eval_seen_unseen`, `rag_seen_only` | `data/raw/idwikibooks/idwikibooks-latest-pages-articles.xml.bz2` | `4f1f44adcd54fee65618797b93c2db45e82db0bb930b8f51937aa8464768266f` (`15,353,327` bytes; SHA-1 `fdf9df904e545078bdb5d433e810e145a5209884`) |
| `lorthgyu_indonesian_recipes` | `https://huggingface.co/datasets/LorthGyu/indonesian-recipes/resolve/f173142517ea6dbe5dd13f2b64116047c6aa5ba9/data/train.jsonl` | `MIT` | ID | Cooking | 2026-12-28 | `pretrain`, `sft_train_only`, `tokenizer_train_seen_splits`, `eval_seen_unseen`, `rag_seen_only` | `data/raw/lorthgyu_id/train.jsonl` | `e4b8df04194ae16bc66fe29f6ac5775ffcc15f2811f25b1bcb28b8413f0dc460` (`168,233` bytes; 160 rows) |
| `wikimedia_wikipedia_id_shard1` | `https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.id/train-00001-of-00003.parquet` | `CC-BY-SA-3.0+GFDL` | ID | Cooking / General | 2026-12-28 | `pretrain`, `sft_train_only`, `tokenizer_train_seen_splits`, `eval_seen_unseen`, `rag_seen_only` | `data/raw/wikipedia_id/train-00001-of-00003.parquet` | `2c0912b6e653251cbdf93df70ea24e20485744e188887158242d0c493c66c64b` |
| `wikimedia_wikipedia_en_shard19` | `https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en/train-00019-of-00041.parquet` | `CC-BY-SA-3.0+GFDL` | EN | General | 2026-12-28 | `pretrain`, `tokenizer_train_seen_splits` | `data/raw/wikipedia_en/train-00019-of-00041.parquet` | `99c23125b0dd115d68f4a921376880e307bdfcbf3bfd66ae4ed90e853e1dadac` |

## Explicitly Rejected Sources (Commercial-Safety Screen 2026-12-28)

- `m3hrdadfi/recipe_nlg_lite`: Subset of RecipeNLG (`CC BY-NC-SA 4.0`, non-commercial) containing scraped `yummly.com` text.
- `Sultannn/id_recipe`: Tagged `MIT` on Hugging Face, but actually sourced from Kaggle `canggih/indonesian-food-recipes` containing scraped Cookpad user recipes (`#KitaBerbagi`).
- `junwatu/indonesian-recipes`: Custom research-only license terms.

## Split & Tokenizer Ordering Invariant (Plan §3 & Review C1)

1. Clean, normalize (preserving newlines), and deduplicate documents (exact SHA-256 + family key + near-duplicate n-gram Jaccard).
2. Build and freeze family-based 3-way splits (`train_sft` / `dev_seen` + `test_seen` / `dev_unseen` + `test_unseen`) **first**, and run production n-gram decontamination against unseen eval items.
3. Train `ByteBPETokenizer` **only** on raw pretraining text from `train_sft` + `dev_seen` + `test_seen` balanced ~50/50 EN/ID (zero `Unseen` text, zero SFT/eval questions or templates; hash-disjointness asserted).
4. **Two locked 12k tokenizers (Review C1 isolation):**
   - **Synthetic runs (`Step 5/6/7 synthetic` + `SPEC-CAP-1`):** keep v1 `data/processed/tokenizer.json` (`sha256=91b6098424594d8d33c74b2919047159b3f92a2928c34774655124984a06c7c9`, v1 training corpus `7b8f5719...`) strictly untouched so all completed synthetic checkpoints remain valid.
   - **v2 Natural runs (`Step 5/6/7 natural`):** use freshly trained `data/processed/tokenizer_v2_natural.json` (`sha256=83acd916812c22c02f581da16a8b52a52ab8624cd4402c15a70de7cb5bf9a6d6`), trained strictly on v2 seen splits (`corpus_sha256=4539aabddf9a2e3148b657aabef36bcdfd2c8aeb60bd3929e9ec4af3cef97d3b`, `1.5127` EN / `1.6470` ID tok/word on `dev_seen`), preventing v1→v2 unseen tokenizer leakage.
5. Record frozen split hashes (`configs/split_manifest.json`, v2.1) and frozen eval templates (`configs/eval_templates_natural.json`, SHA-256 `411824be47f0e99486ff642760d72356c5e3b5befea09c9a9c0266124c0356e5`).
