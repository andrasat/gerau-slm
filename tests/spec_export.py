"""SPEC — slm.export (Step 5b dense binary weight & tokenizer export)
Verification levels per plan §1.7 & §1.8.

Required public interface (`src/slm/export.py`):
  SLM_WEIGHT_MAGIC: bytes = b"SLM1"
  SLM_WEIGHT_VERSION: int = 1
  SLM_WEIGHT_HEADER_BYTES: int = 64
  SLM_TOK_MAGIC: bytes = b"SLMT"
  SLM_TOK_VERSION: int = 1
  SLM_TOK_HEADER_BYTES: int = 32

  def export_dense_weights(
      model: TransformerLM,
      path: Path,
      *,
      eos_id: int = 258,
  ) -> dict[str, Any]: ...

  def inspect_exported_weights(path: Path) -> dict[str, Any]: ...

  def export_tokenizer_bin(
      tokenizer: ByteTokenizer | ByteBPETokenizer,
      path: Path,
  ) -> dict[str, Any]: ...

  def inspect_exported_tokenizer(path: Path) -> dict[str, Any]: ...

Properties:
P1 (L2, Hypothesis): Dense weight export round-trip & exact byte layout:
    - For arbitrary valid dense ModelConfig (`n_layers in {1, 2, 3}`, `d_model`, `n_heads`,
      `ffn_hidden`, `vocab_size`, `context_length`), `export_dense_weights` writes exact
      `64 + 4 * n_floats` bytes matching `inspect_exported_weights`.
    - Reading back the float32 payload reproduces every parameter (`tok_emb`, per-layer
      `norm1, wq, wk, wv, wo, norm2, w_up, w_down`, `norm_f`) bit-for-bit, storing the
      tied `tok_emb`/`lm_head` tensor once.
P2 (L2, Hypothesis): Tokenizer binary export round-trip (`ByteTokenizer` and `ByteBPETokenizer`):
    - `export_tokenizer_bin` writes `32 + 8 * n_merges` bytes, and `inspect_exported_tokenizer`
      recovers exact `vocab_size`, `pad_id`, `bos_id`, `eos_id`, and `merges` list.
P3 (L2 + L1): Strict rejection of invalid models & corrupt binaries:
    - Routed models (`routed("learned")` / `"hash"` / `"random"`), bool/negative `eos_id`,
      out-of-range `eos_id`, corrupt magic/version/truncated files raise `ValueError`.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st

from slm.config import ModelConfig, count_params, routed
from slm.export import (
    SLM_TOK_HEADER_BYTES,
    SLM_TOK_MAGIC,
    SLM_WEIGHT_HEADER_BYTES,
    SLM_WEIGHT_MAGIC,
    export_dense_weights,
    export_tokenizer_bin,
    inspect_exported_tokenizer,
    inspect_exported_weights,
)
from slm.model import TransformerLM
from slm.tokenizer import ByteBPETokenizer, ByteTokenizer

TEST_SETTINGS = settings(derandomize=True, max_examples=15, deadline=None)


@TEST_SETTINGS
@given(
    n_layers=st.integers(1, 3),
    n_heads=st.sampled_from([1, 2, 4]),
    head_dim=st.sampled_from([4, 8]),
    ffn_hidden=st.sampled_from([16, 32]),
    vocab_size=st.sampled_from([16, 64, 259]),
    seed=st.integers(0, 500),
)
def test_p1_dense_weight_export_roundtrip(
    tmp_path_factory,
    n_layers: int,
    n_heads: int,
    head_dim: int,
    ffn_hidden: int,
    vocab_size: int,
    seed: int,
):
    d_model = n_heads * head_dim
    cfg = ModelConfig(
        n_layers=n_layers,
        ffn_hidden=ffn_hidden,
        vocab_size=vocab_size,
        context_length=16,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
    )
    torch.manual_seed(seed)
    model = TransformerLM(cfg)
    out_path = tmp_path_factory.mktemp("exp") / "weights.slm1"
    meta = export_dense_weights(model, out_path, eos_id=min(2, vocab_size - 1))
    inspected = inspect_exported_weights(out_path)

    expected_floats = count_params(cfg).total
    expected_bytes = SLM_WEIGHT_HEADER_BYTES + 4 * expected_floats
    assert meta["file_bytes"] == expected_bytes
    assert inspected["magic"] == SLM_WEIGHT_MAGIC.decode("ascii")
    assert inspected["version"] == 1
    assert inspected["file_bytes"] == expected_bytes
    assert inspected["n_layers"] == n_layers
    assert inspected["d_model"] == d_model
    assert inspected["n_heads"] == n_heads
    assert inspected["head_dim"] == head_dim
    assert inspected["ffn_hidden"] == ffn_hidden
    assert inspected["vocab_size"] == vocab_size

    raw = out_path.read_bytes()
    payload = np.frombuffer(raw[SLM_WEIGHT_HEADER_BYTES:], dtype="<f4")
    assert payload.size == expected_floats

    offset = 0

    def take(tensor: torch.Tensor) -> None:
        nonlocal offset
        arr = tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False).ravel()
        assert np.array_equal(payload[offset : offset + arr.size], arr)
        offset += arr.size

    take(model.tok_emb.weight)
    for block in model.blocks:
        take(block.norm1.weight)
        take(block.attn.wq.weight)
        take(block.attn.wk.weight)
        take(block.attn.wv.weight)
        take(block.attn.wo.weight)
        take(block.norm2.weight)
        take(block.ffn.w_up.weight)
        take(block.ffn.w_down.weight)
    take(model.norm_f.weight)
    assert offset == expected_floats


@TEST_SETTINGS
@given(seed=st.integers(0, 100))
def test_p2_tokenizer_binary_export_roundtrip(tmp_path_factory, seed: int):
    d = tmp_path_factory.mktemp("tok")
    bt = ByteTokenizer()
    bt_path = d / "byte.slmt"
    bt_meta = export_tokenizer_bin(bt, bt_path)
    assert bt_meta["file_bytes"] == SLM_TOK_HEADER_BYTES
    bt_info = inspect_exported_tokenizer(bt_path)
    assert bt_info["vocab_size"] == 259
    assert bt_info["n_merges"] == 0
    assert bt_info["merges"] == []

    texts = [
        f"Resep {seed} soto ayam {i} gram garam {i * 10} ml"
        for i in range(1, 20)
    ]
    bpe = ByteBPETokenizer.train(texts, vocab_size=280)
    bpe_path = d / "bpe.slmt"
    bpe_meta = export_tokenizer_bin(bpe, bpe_path)
    bpe_info = inspect_exported_tokenizer(bpe_path)
    assert bpe_meta["file_bytes"] == SLM_TOK_HEADER_BYTES + 8 * len(bpe.merges)
    assert bpe_info["magic"] == SLM_TOK_MAGIC.decode("ascii")
    assert bpe_info["vocab_size"] == bpe.vocab_size
    assert bpe_info["merges"] == list(bpe.merges)


def test_p3_export_validation_and_corrupt_files(tmp_path: Path):
    for rtype in ("learned", "hash", "random"):
        rmodel = TransformerLM(routed(rtype))
        with pytest.raises(ValueError, match="dense"):
            export_dense_weights(rmodel, tmp_path / f"{rtype}.slm1")

    tiny_cfg = ModelConfig(
        n_layers=1, ffn_hidden=16, vocab_size=16, context_length=8, d_model=8, n_heads=2, head_dim=4
    )
    m = TransformerLM(tiny_cfg)
    with pytest.raises(ValueError):
        export_dense_weights(m, tmp_path / "bad_eos.slm1", eos_id=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        export_dense_weights(m, tmp_path / "bad_eos2.slm1", eos_id=16)

    good = tmp_path / "good.slm1"
    export_dense_weights(m, good, eos_id=2)
    raw = bytearray(good.read_bytes())

    bad_magic = tmp_path / "bad_magic.slm1"
    bad_magic.write_bytes(b"NOPE" + bytes(raw[4:]))
    with pytest.raises(ValueError):
        inspect_exported_weights(bad_magic)

    truncated = tmp_path / "trunc.slm1"
    truncated.write_bytes(bytes(raw[:-4]))
    with pytest.raises(ValueError):
        inspect_exported_weights(truncated)

    bad_ver = tmp_path / "bad_ver.slm1"
    hdr = bytearray(raw)
    struct.pack_into("<I", hdr, 4, 99)
    bad_ver.write_bytes(bytes(hdr))
    with pytest.raises(ValueError):
        inspect_exported_weights(bad_ver)

    bad_tok = tmp_path / "bad.slmt"
    bad_tok.write_bytes(b"BAD!" + b"\x00" * 28)
    with pytest.raises(ValueError):
        inspect_exported_tokenizer(bad_tok)

    # Falsifier regressions: untied-but-equal lm_head, non-canonical SLMT special IDs,
    # and invalid rms_eps / rope_theta in SLM1 must all be rejected in Python.
    m_untied = TransformerLM(tiny_cfg)
    m_untied.lm_head.weight = torch.nn.Parameter(m_untied.tok_emb.weight.detach().clone())
    with pytest.raises(ValueError, match="tied"):
        export_dense_weights(m_untied, tmp_path / "untied_equal.slm1", eos_id=2)

    bad_eps = bytearray(raw)
    struct.pack_into("<f", bad_eps, 44, -1.0)
    bad_eps_path = tmp_path / "bad_eps.slm1"
    bad_eps_path.write_bytes(bytes(bad_eps))
    with pytest.raises(ValueError):
        inspect_exported_weights(bad_eps_path)

    bad_pad = tmp_path / "bad_pad.slmt"
    bt_good = tmp_path / "bt_good.slmt"
    export_tokenizer_bin(ByteTokenizer(), bt_good)
    bt_raw = bytearray(bt_good.read_bytes())
    struct.pack_into("<I", bt_raw, 12, 5)
    bad_pad.write_bytes(bytes(bt_raw))
    with pytest.raises(ValueError):
        inspect_exported_tokenizer(bad_pad)


@TEST_SETTINGS
@given(
    invalid_eos=st.one_of(
        st.integers(min_value=-1000, max_value=-1),
        st.integers(min_value=16, max_value=1000),
    ),
    bad_magic=st.binary(min_size=4, max_size=4).filter(
        lambda b: b not in (SLM_WEIGHT_MAGIC, SLM_TOK_MAGIC)
    ),
    bad_version=st.integers(min_value=0, max_value=0xFFFFFFFF).filter(
        lambda v: v != 1
    ),
    nonzero_word=st.integers(min_value=1, max_value=0xFFFFFFFF),
    reserved_off=st.sampled_from([52, 56, 60]),
    bad_rms_eps=st.floats(
        min_value=-1e6, max_value=0.0, allow_nan=False, allow_infinity=False, width=32
    ),
    bad_pad_id=st.integers(min_value=0, max_value=258).filter(lambda v: v != 256),
    trunc_bytes=st.integers(min_value=1, max_value=8),
    short_header=st.integers(min_value=0, max_value=63),
)
def test_p3_export_rejects_arbitrary_corruptions(
    tmp_path_factory,
    invalid_eos: int,
    bad_magic: bytes,
    bad_version: int,
    nonzero_word: int,
    reserved_off: int,
    bad_rms_eps: float,
    bad_pad_id: int,
    trunc_bytes: int,
    short_header: int,
):
    """P3 L2 Hypothesis property: arbitrary invalid header words/bytes are rejected."""
    tmp_path = tmp_path_factory.mktemp("corrupt")
    tiny_cfg = ModelConfig(
        n_layers=1, ffn_hidden=16, vocab_size=16, context_length=8, d_model=8, n_heads=2, head_dim=4
    )
    model = TransformerLM(tiny_cfg)

    with pytest.raises(ValueError):
        export_dense_weights(
            model, tmp_path / f"invalid_eos_{invalid_eos}.slm1", eos_id=invalid_eos
        )

    good = tmp_path / "good.slm1"
    export_dense_weights(model, good, eos_id=2)
    raw = good.read_bytes()

    def reject_slm1(name: str, data: bytes) -> None:
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(ValueError):
            inspect_exported_weights(path)

    bad = bytearray(raw)
    bad[0:4] = bad_magic
    reject_slm1("bad_magic.slm1", bytes(bad))

    bad = bytearray(raw)
    struct.pack_into("<I", bad, 4, bad_version)
    reject_slm1("bad_version.slm1", bytes(bad))

    bad = bytearray(raw)
    struct.pack_into("<I", bad, 8, nonzero_word)
    reject_slm1("nonzero_flags.slm1", bytes(bad))

    bad = bytearray(raw)
    struct.pack_into("<I", bad, reserved_off, nonzero_word)
    reject_slm1("nonzero_reserved.slm1", bytes(bad))

    bad = bytearray(raw)
    struct.pack_into("<f", bad, 44, bad_rms_eps)
    reject_slm1("bad_rms_eps.slm1", bytes(bad))

    reject_slm1("truncated.slm1", raw[:-trunc_bytes])
    reject_slm1("short_header.slm1", raw[:short_header])

    tok_good = tmp_path / "good.slmt"
    export_tokenizer_bin(ByteTokenizer(), tok_good)
    tok_raw = tok_good.read_bytes()

    def reject_slmt(name: str, data: bytes) -> None:
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(ValueError):
            inspect_exported_tokenizer(path)

    bad_tok = bytearray(tok_raw)
    bad_tok[0:4] = bad_magic
    reject_slmt("bad_magic.slmt", bytes(bad_tok))

    bad_tok = bytearray(tok_raw)
    struct.pack_into("<I", bad_tok, 12, bad_pad_id)
    reject_slmt("bad_pad_id.slmt", bytes(bad_tok))

    reject_slmt("truncated.slmt", tok_raw[:-trunc_bytes])

    bpe = ByteBPETokenizer.train(
        ["abab cdcd efef ghgh ijij" * 5, "a b 1"], vocab_size=265
    )
    bpe_tok = tmp_path / "bpe.slmt"
    export_tokenizer_bin(bpe, bpe_tok)
    bpe_raw = bpe_tok.read_bytes()
    reject_slmt("truncated_merges.slmt", bpe_raw[:-trunc_bytes])

    # Explicit untied-and-different lm_head.weight rejection.
    m_untied = TransformerLM(tiny_cfg)
    m_untied.lm_head.weight = torch.nn.Parameter(
        m_untied.tok_emb.weight.detach().clone() + 1.0
    )
    with pytest.raises(ValueError, match="tied"):
        export_dense_weights(m_untied, tmp_path / "untied_diff.slm1", eos_id=2)
