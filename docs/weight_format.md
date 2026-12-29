# Weight and Tokenizer Binary Format (Step 5b)

This document defines the two little-endian binary files consumed by the
freestanding C inference core (`native/`):

- **`SLM1`** — dense `TransformerLM` weights, exported by
  `slm.export.export_dense_weights`.
- **`SLMT`** — byte / byte-BPE tokenizer definition, exported by
  `slm.export.export_tokenizer_bin`.

Both formats are plain binary with fixed headers, no padding/alignment, and
no metadata section. All multi-byte integers and floats are **little-endian**.
The inspect helpers (`inspect_exported_weights`, `inspect_exported_tokenizer`)
validate magic, version, flags/reserved fields, geometry, bounds, and exact
file size, raising `ValueError` on any mismatch.

## `SLM1` weights (64-byte header)

Header layout, packed as little-endian `<4s10I2f3I`:

| Offset | Bytes | Type | Field | Notes |
| ---: | ---: | --- | --- | --- |
| 0 | 4 | `char[4]` | `magic` | ASCII `SLM1` |
| 4 | 4 | `uint32` | `version` | Must be `1` |
| 8 | 4 | `uint32` | `flags` | Must be `0` |
| 12 | 4 | `uint32` | `n_layers` | Transformer blocks, >= 1 |
| 16 | 4 | `uint32` | `d_model` | Embedding / residual width, >= 1 |
| 20 | 4 | `uint32` | `n_heads` | Attention heads, >= 1 |
| 24 | 4 | `uint32` | `head_dim` | Per-head width, even, `n_heads * head_dim == d_model` |
| 28 | 4 | `uint32` | `ffn_hidden` | Dense FFN hidden width, >= 1 |
| 32 | 4 | `uint32` | `vocab_size` | Token vocabulary size, >= 1 |
| 36 | 4 | `uint32` | `context_length` | Maximum sequence length, >= 1 |
| 40 | 4 | `uint32` | `eos_id` | End-of-sequence token ID, `0 <= eos_id < vocab_size` |
| 44 | 4 | `float32` | `rms_eps` | RMSNorm epsilon (from `model.norm_f.eps`) |
| 48 | 4 | `float32` | `rope_theta` | RoPE base frequency, `10000.0` |
| 52 | 4 | `uint32` | `reserved0` | Must be `0` |
| 56 | 4 | `uint32` | `reserved1` | Must be `0` |
| 60 | 4 | `uint32` | `reserved2` | Must be `0` |

Only dense models are supported in Step 5b: any model with non-empty
`ModelConfig.routed_layers` is rejected at export.

### Payload order

Immediately after the 64-byte header comes a contiguous stream of float32
values (`<f4`), stored in C (row-major) order. Each tensor is stored by its
PyTorch parameter shape (`nn.Linear` weights are `(out_features, in_features)`),
with no separators or shapes:

1. `tok_emb.weight` — `(vocab_size, d_model)`. The tied `lm_head.weight` is
   **not** stored separately; `lm_head` reuses this matrix.
2. For each block `i = 0 .. n_layers - 1`, in order:
   1. `blocks[i].norm1.weight` — `(d_model,)`
   2. `blocks[i].attn.wq.weight` — `(d_model, d_model)`
   3. `blocks[i].attn.wk.weight` — `(d_model, d_model)`
   4. `blocks[i].attn.wv.weight` — `(d_model, d_model)`
   5. `blocks[i].attn.wo.weight` — `(d_model, d_model)`
   6. `blocks[i].norm2.weight` — `(d_model,)`
   7. `blocks[i].ffn.w_up.weight` — `(ffn_hidden, d_model)`
   8. `blocks[i].ffn.w_down.weight` — `(d_model, ffn_hidden)`
3. `norm_f.weight` — `(d_model,)`

There are no biases anywhere. Parameter values are bit-preserving float32
copies of the PyTorch parameters.

### Exact size

```
n_floats = vocab_size * d_model
         + n_layers * (4 * d_model^2 + 2 * d_model + 2 * d_model * ffn_hidden)
         + d_model
file_bytes = 64 + 4 * n_floats
```

## `SLMT` tokenizer (32-byte header)

Header layout, packed as little-endian `<4s7I`:

| Offset | Bytes | Type | Field | Notes |
| ---: | ---: | --- | --- | --- |
| 0 | 4 | `char[4]` | `magic` | ASCII `SLMT` |
| 4 | 4 | `uint32` | `version` | Must be `1` |
| 8 | 4 | `uint32` | `vocab_size` | `259 + n_merges`, >= 259 |
| 12 | 4 | `uint32` | `pad_id` | `<pad>`, normally `256` |
| 16 | 4 | `uint32` | `bos_id` | `<bos>`, normally `257` |
| 20 | 4 | `uint32` | `eos_id` | `<eos>`, normally `258` |
| 24 | 4 | `uint32` | `n_merges` | Must equal `vocab_size - 259` |
| 28 | 4 | `uint32` | `reserved` | Must be `0` |

The 32-byte header is followed by `n_merges` pairs of little-endian `<2i`
signed int32 values `(left, right)`, so the exact size is:

```
file_bytes = 32 + 8 * n_merges
```

Vocabulary layout matches `slm.tokenizer`:

- Token IDs `0..255` map 1:1 to raw byte values `0..255`.
- IDs `256`, `257`, `258` are `<pad>`, `<bos>`, `<eos>`.
- Merge index `i` creates token ID `259 + i` from the pair `(left, right)`.
- Merge bounds: each ID must satisfy `0 <= id < 259 + i`; merges must not
  reference special IDs `256..258` and pair values must be unique.

A plain `ByteTokenizer` exports with `vocab_size = 259` and `n_merges = 0` (a
32-byte file). A `ByteBPETokenizer` exports all of its merges in rank order.
No token byte strings are stored: the decoder reconstructs token
`259 + i` by concatenating the byte expansions of `left` and `right`.

## CLI export

`scripts/export_dense_c.py` loads a dense checkpoint and tokenizer JSON,
exports both files, and prints a JSON summary:

```sh
.venv/bin/python scripts/export_dense_c.py \
    --checkpoint artifacts/step5/synthetic/dense_small/seed_0/ckpt_post_sft.pt \
    --tokenizer data/processed/tokenizer.json \
    --out-weights artifacts/step5/synthetic/dense_small/seed_0/model.slm1 \
    --out-tokenizer artifacts/step5/synthetic/dense_small/seed_0/tokenizer.slmt \
    [--eos-id N]
```

`--tokenizer` defaults to `data/processed/tokenizer.json`. `--eos-id`
overrides `tokenizer.eos_id` in the `SLM1` header; the checkpoint and
tokenizer `vocab_size` must match.
