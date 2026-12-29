"""Export a dense Step 5 checkpoint to SLM1 weights and an SLMT tokenizer.

Writes the binary formats documented in ``docs/weight_format.md`` and prints
a JSON summary.  Run from the repo root, e.g.:

    .venv/bin/python scripts/export_dense_c.py \
        --checkpoint artifacts/step5/synthetic/dense_small/seed_0/ckpt_post_sft.pt \
        --out-weights artifacts/step5/synthetic/dense_small/seed_0/model.slm1 \
        --out-tokenizer artifacts/step5/synthetic/dense_small/seed_0/tokenizer.slmt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from slm.export import export_dense_weights, export_tokenizer_bin
from slm.tokenizer import ByteBPETokenizer
from slm.train import load_model_from_checkpoint

DEFAULT_TOKENIZER_PATH = Path("data/processed/tokenizer.json")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export a dense TransformerLM checkpoint and byte-BPE tokenizer "
            "into the Step 5b C-core binary formats (SLM1 / SLMT)."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a Step 5 dense checkpoint (.pt).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=DEFAULT_TOKENIZER_PATH,
        help=(
            "Path to the locked tokenizer JSON "
            f"(default {DEFAULT_TOKENIZER_PATH})."
        ),
    )
    parser.add_argument(
        "--out-weights",
        type=Path,
        required=True,
        help="Destination path for the SLM1 weights file.",
    )
    parser.add_argument(
        "--out-tokenizer",
        type=Path,
        required=True,
        help="Destination path for the SLMT tokenizer file.",
    )
    parser.add_argument(
        "--eos-id",
        type=int,
        default=None,
        help=(
            "Optional EOS token ID override for the SLM1 header "
            "(default: tokenizer.eos_id)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = _build_parser()
    args = parser.parse_args(argv)

    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    model, checkpoint_meta = load_model_from_checkpoint(args.checkpoint)
    model.eval()

    if model.config.vocab_size != tokenizer.vocab_size:
        parser.error(
            f"checkpoint vocab_size ({model.config.vocab_size}) does not match "
            f"tokenizer vocab_size ({tokenizer.vocab_size})"
        )

    eos_id = tokenizer.eos_id if args.eos_id is None else args.eos_id
    weights_meta = export_dense_weights(
        model, args.out_weights, eos_id=eos_id
    )
    tokenizer_meta = export_tokenizer_bin(tokenizer, args.out_tokenizer)

    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint_meta.get("step"),
        "tokenizer_json": str(args.tokenizer),
        "weights": weights_meta,
        "tokenizer": tokenizer_meta,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
