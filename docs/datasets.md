# Dataset License Registry & Split Provenance

Created: 2026-12-28 (before any raw dataset download, per plan §3).
Machine-readable registry: `configs/data_registry.json`.

## Licensing Policy (Option A — Research & Evaluation)

- The repository's **MIT license** covers **only project code and documentation**, **not** downloaded datasets, SFT datasets, BM25 indexes, or model weights/checkpoints derived from `CC BY-SA` or `CC BY` sources (plan §3, `AGENTS.md`).
- All raw datasets, processed splits, and derived weights/indexes stay local under gitignored `data/` and `artifacts/` and are **never committed or redistributed**.
- **Commercial app policy note (user decision 2026-12-28):** Option A includes `CC BY-SA` sources (`wikimedia/wikipedia`, `Wikibooks`) alongside `CC BY 3.0` (`common-pile/foodista_filtered`) and `MIT` (`LorthGyu/indonesian-recipes`). If a future closed commercial app requires **strictly zero ShareAlike** exposure on model weights, the model must be retrained from scratch on Tier-A-only (`CC0` / `Public Domain` / `CC BY` / `MIT`) sources.

## Approved Sources (Per-Source Approved 2026-12-28)

All six sources were retrieved on **2026-12-28** and are pinned by `expected_sha256` (downloads verify SHA-256 in a temporary file before moving into `data/raw/` and fail closed if an upstream mutable URL rotates). None of these sources or their derived splits/indexes/weights are redistributed in git.

| Source ID | URL | License | Lang | Domain | Retrieval Date | Permitted Uses | Local Path | Expected / Verified SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `common_pile_foodista_filtered` | `https://huggingface.co/datasets/common-pile/foodista_filtered/resolve/main/foodista-dolma-0000.json.gz` | `CC-BY-3.0` | EN | Cooking / Food | 2026-12-28 | `pretrain`, `sft_train_only`, `tokenizer_train_seen_splits`, `eval_seen_unseen`, `rag_seen_only` | `data/raw/foodista_filtered/foodista-dolma-0000.json.gz` | `c39b3e7efc54ec03a38fbf2aa0e471d9bcb898879b2df1ff1e6646fdbcc4476f` |
| `gossminn_wikibooks_cookbook` | `https://huggingface.co/datasets/gossminn/wikibooks-cookbook/resolve/main/recipes_parsed.json` | `CC-BY-SA-4.0` | EN | Cooking | 2026-12-28 | `pretrain`, `sft_train_only`, `tokenizer_train_seen_splits`, `eval_seen_unseen`, `rag_seen_only` | `data/raw/wikibooks_en/recipes_parsed.json` | `e41fdc713ea3b1ae74437fcaa783274161664926ba5f8f4769905b22879bc073` |
| `wikimedia_idwikibooks` | `https://dumps.wikimedia.org/idwikibooks/latest/idwikibooks-latest-pages-articles.xml.bz2` | `CC-BY-SA-4.0` | ID | Cooking / General | 2026-12-28 | `pretrain`, `sft_train_only`, `tokenizer_train_seen_splits`, `eval_seen_unseen`, `rag_seen_only` | `data/raw/idwikibooks/idwikibooks-latest-pages-articles.xml.bz2` | `4f1f44adcd54fee65618797b93c2db45e82db0bb930b8f51937aa8464768266f` (`15,353,327` bytes) |
| `lorthgyu_indonesian_recipes` | `https://huggingface.co/datasets/LorthGyu/indonesian-recipes/resolve/main/data/train.jsonl` | `MIT` | ID | Cooking | 2026-12-28 | `pretrain`, `sft_train_only`, `tokenizer_train_seen_splits`, `eval_seen_unseen`, `rag_seen_only` | `data/raw/lorthgyu_id/train.jsonl` | `e4b8df04194ae16bc66fe29f6ac5775ffcc15f2811f25b1bcb28b8413f0dc460` (`168,233` bytes; 160 rows) |
| `wikimedia_wikipedia_id_shard1` | `https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.id/train-00001-of-00003.parquet` | `CC-BY-SA-3.0+GFDL` | ID | Cooking / General | 2026-12-28 | `pretrain`, `sft_train_only`, `tokenizer_train_seen_splits`, `eval_seen_unseen`, `rag_seen_only` | `data/raw/wikipedia_id/train-00001-of-00003.parquet` | `2c0912b6e653251cbdf93df70ea24e20485744e188887158242d0c493c66c64b` |
| `wikimedia_wikipedia_en_shard19` | `https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-00019-of-00041.parquet` | `CC-BY-SA-3.0+GFDL` | EN | General | 2026-12-28 | `pretrain`, `tokenizer_train_seen_splits` | `data/raw/wikipedia_en/train-00019-of-00041.parquet` | `99c23125b0dd115d68f4a921376880e307bdfcbf3bfd66ae4ed90e853e1dadac` |

## Explicitly Rejected Sources (Commercial-Safety Screen 2026-12-28)

- `m3hrdadfi/recipe_nlg_lite`: Subset of RecipeNLG (`CC BY-NC-SA 4.0`, non-commercial) containing scraped `yummly.com` text.
- `Sultannn/id_recipe`: Tagged `MIT` on Hugging Face, but actually sourced from Kaggle `canggih/indonesian-food-recipes` containing scraped Cookpad user recipes (`#KitaBerbagi`).
- `junwatu/indonesian-recipes`: Custom research-only license terms.

## Split & Tokenizer Ordering Invariant (Plan §3)

1. Clean, normalize, and deduplicate documents (exact SHA-256 + family key + near-duplicate n-gram Jaccard).
2. Build and freeze family-based 3-way splits (`train_sft` / `dev_seen` + `test_seen` / `dev_unseen` + `test_unseen`) **first**.
3. Train `ByteBPETokenizer` **only** on raw pretraining text from `train_sft` + `dev_seen` + `test_seen` balanced ~50/50 EN/ID (zero `Unseen` text, zero SFT/eval questions or templates).
4. Record frozen split hashes (`configs/split_manifest.json`), frozen eval template families (`configs/eval_templates_natural.json`, SHA-256 `411824be47f0e99486ff642760d72356c5e3b5befea09c9a9c0266124c0356e5`), tokenizer training-corpus hash (`7b8f5719a71e74da3dee06009dee392292b439c12ea022ecd8e85fbc5ab19cf0`), and chosen vocab cut (`12,000`) in `docs/experiments/2026-12-28-step4-corpus-tokenizer.md`.
