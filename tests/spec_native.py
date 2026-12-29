"""SPEC — native C inference kernels (`native/core/slm_kernels.{h,c}`)
Verification levels per plan §1.7 & §1.8.

Checks differential parity (L2) between the freestanding C11 kernels and the
PyTorch reference implementations via ctypes against `native/build/libslm_kernels`.

C ABI required (`native/core/slm_kernels.h`):
  void slm_rms_norm_f32(float *out, const float *x, const float *weight, int dim, float eps);
  void slm_rope_apply_f32(float *vec, int n_heads, int head_dim, int pos, float theta);
  void slm_quantize_row_i8(int8_t *x_q, float *x_scale, const float *x, int dim);
  void slm_matvec_f32(float *out, const float *W, const float *x, int out_dim, int in_dim);
  void slm_matvec_i8(float *out, const int8_t *W_q, const float *w_scale, const int8_t *x_q, float x_scale, int out_dim, int in_dim);
  void slm_dense_ffn_f32(float *out, const float *x, const float *w_up, const float *w_down, float *scratch, int d_model, int ffn_hidden);
  void slm_dense_ffn_i8(float *out, const float *x, const int8_t *w_up_q, const float *w_up_scale, const int8_t *w_down_q, const float *w_down_scale, float *scratch_f32, int8_t *scratch_i8, int d_model, int ffn_hidden);
  void slm_routed_ffn_f32(float *out, const float *x, const float *w_router, const float *w_up, const float *w_down, float *scratch, int d_model, int expert_hidden, int n_experts, int top_k, int32_t *out_indices, float *out_gates);
  void slm_routed_ffn_i8(float *out, const float *x, const float *w_router, const int8_t *w_up_q, const float *w_up_scale, const int8_t *w_down_q, const float *w_down_scale, float *scratch_f32, int8_t *scratch_i8, int d_model, int expert_hidden, int n_experts, int top_k, int32_t *out_indices, float *out_gates);
  void slm_decode_step_dense_f32(float *x_inout, float *kv_k, float *kv_v, const float *norm1_w, const float *wq, const float *wk, const float *wv, const float *wo, const float *norm2_w, const float *w_up, const float *w_down, float *scratch, int d_model, int n_heads, int head_dim, int ffn_hidden, int max_seq_len, int pos, float rms_eps, float rope_theta);

Properties:
P1 (L2, Hypothesis): C `slm_rms_norm_f32` == PyTorch `RMSNorm` within atol=1e-5.
P2 (L2, Hypothesis): C `slm_rope_apply_f32` == PyTorch `_apply_rope` at position `pos` within atol=1e-5.
P3 (L2, Hypothesis): C `slm_dense_ffn_f32` == PyTorch `DenseFFN` within atol=1e-4;
    `slm_dense_ffn_i8` agrees with fp32 within bounded quantization error (rel_err < 0.10).
P4 (L2, Hypothesis): C `slm_routed_ffn_f32` == PyTorch `RoutedFFN(router_type="learned")`
    for distinct router logits (matching selected expert indices, gates, and output within atol=1e-4);
    `slm_routed_ffn_i8` matches indices/gates identically and output within rel_err < 0.15.
P5 (L2, Hypothesis): C `slm_decode_step_dense_f32` over sequential positions `0..T-1`
    matches PyTorch 1-block `TransformerBlock` forward output within atol=1e-4.
P6 (L2, Hypothesis): C `slm_dense_forward_token_f32` & `slm_dense_prefill_f32`
    produce logits matching PyTorch `TransformerLM.forward` and `forward_with_cache`
    within atol=1e-4 across random multi-layer dense configs (Step 5b).
P7 (L2 + L1): C `slm_dense_generate_f32` greedy decode (`temperature=0.0`) matches PyTorch
    `TransformerLM.generate(..., use_cache=True)` token-for-token (incl. `eos_id` stopping)
    on random configs AND on a trained Step 5 `Dense-Small` checkpoint over real dev prompts.
P8 (L2, Hypothesis): C `slm_bpe_encode` / `slm_bpe_decode` match Python `ByteTokenizer`
    and `ByteBPETokenizer` token-for-token and byte-for-byte on arbitrary ASCII strings
    plus real Step 5 synthetic/natural dev prompts.
P9 (L2, Hypothesis): C `slm_sample_next_token` returns valid `[0, vocab_size)` IDs, matches
    argmax at `temperature=0.0` (lowest index on ties), keeps `work_probs` summing to 1.0 at
    `T>0`, handles non-finite logits, and concentrates empirical frequencies around
    `float64` softmax at `T>0`.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st

from slm.config import ModelConfig
from slm.export import export_dense_weights, export_tokenizer_bin
from slm.model import RMSNorm, TransformerBlock, TransformerLM
from slm.quant import QuantizedRoutedFFN
from slm.routing import RoutedFFN
from slm.tokenizer import ByteBPETokenizer, ByteTokenizer
from slm.train import TrainConfig, save_checkpoint

TEST_SETTINGS = settings(derandomize=True, max_examples=15, deadline=None)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_NATIVE_DIR = _REPO_ROOT / "native"
_LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"
_LIB_PATH = _NATIVE_DIR / "build" / f"libslm_kernels{_LIB_EXT}"


def _load_lib():
    # Always invoke make so stale binaries cannot mask edits to C sources/headers.
    subprocess.run(["make", "-C", str(_NATIVE_DIR), "lib"], check=True)
    lib = ctypes.CDLL(str(_LIB_PATH))

    f32_p = ctypes.POINTER(ctypes.c_float)
    i8_p = ctypes.POINTER(ctypes.c_int8)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.slm_rms_norm_f32.argtypes = [f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_float]
    lib.slm_rope_apply_f32.argtypes = [f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.slm_quantize_row_i8.argtypes = [i8_p, f32_p, f32_p, ctypes.c_int]
    lib.slm_matvec_f32.argtypes = [f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int]
    lib.slm_matvec_i8.argtypes = [f32_p, i8_p, f32_p, i8_p, ctypes.c_float, ctypes.c_int, ctypes.c_int]
    lib.slm_dense_ffn_f32.argtypes = [f32_p, f32_p, f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int]
    lib.slm_dense_ffn_i8.argtypes = [
        f32_p, f32_p, i8_p, f32_p, i8_p, f32_p, f32_p, i8_p, ctypes.c_int, ctypes.c_int
    ]
    lib.slm_routed_ffn_f32.argtypes = [
        f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32_p, f32_p,
    ]
    lib.slm_routed_ffn_i8.argtypes = [
        f32_p, f32_p, f32_p, i8_p, f32_p, i8_p, f32_p, f32_p, i8_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32_p, f32_p,
    ]
    lib.slm_decode_step_dense_f32.argtypes = [
        f32_p, f32_p, f32_p,
        f32_p, f32_p, f32_p, f32_p, f32_p,
        f32_p, f32_p, f32_p, f32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
    ]

    # Step 5b dense model + BPE core ABIs
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    f64_p = ctypes.POINTER(ctypes.c_double)

    class SlmDenseConfig(ctypes.Structure):
        _fields_ = [
            ("n_layers", ctypes.c_int32),
            ("d_model", ctypes.c_int32),
            ("n_heads", ctypes.c_int32),
            ("head_dim", ctypes.c_int32),
            ("ffn_hidden", ctypes.c_int32),
            ("vocab_size", ctypes.c_int32),
            ("context_length", ctypes.c_int32),
            ("eos_id", ctypes.c_int32),
            ("rms_eps", ctypes.c_float),
            ("rope_theta", ctypes.c_float),
        ]

    class SlmBpeTable(ctypes.Structure):
        _fields_ = [
            ("vocab_size", ctypes.c_int32),
            ("pad_id", ctypes.c_int32),
            ("bos_id", ctypes.c_int32),
            ("eos_id", ctypes.c_int32),
            ("n_merges", ctypes.c_int32),
            ("hash_cap", ctypes.c_int32),
            ("merges", i32_p),
            ("hash_keys", u64_p),
            ("hash_vals", i32_p),
        ]

    lib.SlmDenseConfig = SlmDenseConfig  # type: ignore[attr-defined]
    lib.SlmBpeTable = SlmBpeTable  # type: ignore[attr-defined]

    lib.slm_dense_parse_header.argtypes = [
        u8_p, ctypes.c_size_t, ctypes.POINTER(SlmDenseConfig), ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.slm_dense_parse_header.restype = ctypes.c_int

    lib.slm_dense_kv_floats.argtypes = [ctypes.POINTER(SlmDenseConfig)]
    lib.slm_dense_kv_floats.restype = ctypes.c_size_t

    lib.slm_dense_scratch_floats.argtypes = [ctypes.POINTER(SlmDenseConfig)]
    lib.slm_dense_scratch_floats.restype = ctypes.c_size_t

    lib.slm_dense_forward_token_f32.argtypes = [
        u8_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int,
        f32_p, f32_p, f32_p, f32_p,
    ]
    lib.slm_dense_forward_token_f32.restype = ctypes.c_int

    lib.slm_dense_prefill_f32.argtypes = [
        u8_p, ctypes.c_size_t, i32_p, ctypes.c_int,
        f32_p, f32_p, f32_p, f32_p,
    ]
    lib.slm_dense_prefill_f32.restype = ctypes.c_int

    lib.slm_sample_next_token.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_float, u64_p, f64_p,
    ]
    lib.slm_sample_next_token.restype = ctypes.c_int32

    lib.slm_dense_generate_f32.argtypes = [
        u8_p, ctypes.c_size_t, i32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int32, u64_p,
        f32_p, f32_p, f32_p, f32_p, f64_p, i32_p, ctypes.POINTER(ctypes.c_int),
    ]
    lib.slm_dense_generate_f32.restype = ctypes.c_int

    lib.slm_bpe_init.argtypes = [
        ctypes.POINTER(SlmBpeTable), u8_p, ctypes.c_size_t,
        u64_p, i32_p, ctypes.c_int32,
    ]
    lib.slm_bpe_init.restype = ctypes.c_int

    lib.slm_bpe_encode.argtypes = [
        ctypes.POINTER(SlmBpeTable), u8_p, ctypes.c_size_t,
        ctypes.c_bool, ctypes.c_bool, i32_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), i32_p, ctypes.c_int,
    ]
    lib.slm_bpe_encode.restype = ctypes.c_int

    lib.slm_bpe_decode.argtypes = [
        ctypes.POINTER(SlmBpeTable), i32_p, ctypes.c_int,
        ctypes.c_bool, u8_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t), i32_p, ctypes.c_int,
    ]
    lib.slm_bpe_decode.restype = ctypes.c_int
    return lib


def _f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _i8_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


def _i32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _sym_quantize(w: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    scale = w.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    q = torch.round(w / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return np.ascontiguousarray(q.numpy()), np.ascontiguousarray(scale.float().numpy())


@pytest.fixture(scope="module")
def clib():
    return _load_lib()


@TEST_SETTINGS
@given(dim=st.sampled_from([8, 32, 64, 256]), seed=st.integers(0, 1000))
def test_p1_rms_norm_parity(clib, dim: int, seed: int):
    torch.manual_seed(seed)
    norm = RMSNorm(dim, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(dim))
        x = torch.randn(dim)
        ref = norm(x).numpy()

    out = np.zeros(dim, dtype=np.float32)
    x_np = np.ascontiguousarray(x.numpy())
    w_np = np.ascontiguousarray(norm.weight.detach().numpy())
    clib.slm_rms_norm_f32(_f32_ptr(out), _f32_ptr(x_np), _f32_ptr(w_np), dim, ctypes.c_float(1e-6))
    assert np.allclose(out, ref, atol=1e-5)


@TEST_SETTINGS
@given(
    n_heads=st.sampled_from([1, 2, 8]),
    head_dim=st.sampled_from([4, 8, 32]),
    pos=st.integers(0, 31),
    seed=st.integers(0, 1000),
)
def test_p2_rope_parity(clib, n_heads: int, head_dim: int, pos: int, seed: int):
    cfg = ModelConfig(
        n_layers=1,
        ffn_hidden=32,
        vocab_size=32,
        context_length=32,
        d_model=n_heads * head_dim,
        n_heads=n_heads,
        head_dim=head_dim,
    )
    torch.manual_seed(seed)
    block = TransformerBlock(cfg)
    x_seq = torch.randn(1, n_heads, pos + 1, head_dim)
    with torch.no_grad():
        ref = block.attn._apply_rope(x_seq, pos + 1)[0, :, pos, :].numpy()

    vec = np.ascontiguousarray(x_seq[0, :, pos, :].numpy().copy())
    clib.slm_rope_apply_f32(_f32_ptr(vec), n_heads, head_dim, pos, ctypes.c_float(10000.0))
    assert np.allclose(vec, ref, atol=1e-5)


@TEST_SETTINGS
@given(
    d_model=st.sampled_from([16, 64, 256]),
    ffn_hidden=st.sampled_from([32, 128]),
    seed=st.integers(0, 1000),
)
def test_p3_dense_ffn_f32_and_i8_parity(clib, d_model: int, ffn_hidden: int, seed: int):
    cfg = ModelConfig(
        n_layers=1, ffn_hidden=ffn_hidden, vocab_size=32, context_length=8, d_model=d_model, n_heads=2, head_dim=d_model // 2
    )
    torch.manual_seed(seed)
    block = TransformerBlock(cfg)
    x = torch.randn(d_model)
    with torch.no_grad():
        ref = block.ffn(x.unsqueeze(0)).squeeze(0).numpy()

    w_up = np.ascontiguousarray(block.ffn.w_up.weight.detach().numpy())
    w_down = np.ascontiguousarray(block.ffn.w_down.weight.detach().numpy())
    x_np = np.ascontiguousarray(x.numpy())
    out = np.zeros(d_model, dtype=np.float32)
    scratch = np.zeros(ffn_hidden, dtype=np.float32)
    clib.slm_dense_ffn_f32(
        _f32_ptr(out), _f32_ptr(x_np), _f32_ptr(w_up), _f32_ptr(w_down), _f32_ptr(scratch), d_model, ffn_hidden
    )
    assert np.allclose(out, ref, atol=1e-4)

    w_up_q, w_up_s = _sym_quantize(block.ffn.w_up.weight.detach())
    w_down_q, w_down_s = _sym_quantize(block.ffn.w_down.weight.detach())
    out_i8 = np.zeros(d_model, dtype=np.float32)
    scratch_f32 = np.zeros(ffn_hidden, dtype=np.float32)
    scratch_i8 = np.zeros(max(d_model, ffn_hidden), dtype=np.int8)
    clib.slm_dense_ffn_i8(
        _f32_ptr(out_i8), _f32_ptr(x_np),
        _i8_ptr(w_up_q), _f32_ptr(w_up_s),
        _i8_ptr(w_down_q), _f32_ptr(w_down_s),
        _f32_ptr(scratch_f32), _i8_ptr(scratch_i8),
        d_model, ffn_hidden,
    )
    rel_err = np.linalg.norm(out_i8 - ref) / max(1e-6, float(np.linalg.norm(ref)))
    assert rel_err < 0.10


def test_p3_quantize_row_half_to_even_matches_pytorch(clib):
    """Regression for falsifier F3: C nearbyintf matches torch.round (half-to-even)."""
    x = torch.tensor([127.0, 62.5, -62.5, 0.0, 1.5], dtype=torch.float32)
    scale_ref = x.abs().amax().clamp(min=1e-8) / 127.0
    q_ref = torch.round(x / scale_ref).clamp(-127, 127).to(torch.int8).numpy()

    x_np = np.ascontiguousarray(x.numpy())
    q_c = np.zeros(len(x), dtype=np.int8)
    scale_c = ctypes.c_float(0.0)
    clib.slm_quantize_row_i8(_i8_ptr(q_c), ctypes.byref(scale_c), _f32_ptr(x_np), len(x))
    assert scale_c.value == pytest.approx(float(scale_ref.item()), rel=1e-6)
    assert np.array_equal(q_c, q_ref)


@TEST_SETTINGS
@given(
    out_dim=st.sampled_from([8, 32]),
    in_dim=st.sampled_from([8, 32]),
    seed=st.integers(0, 1000),
)
def test_p3_matvec_f32_and_i8_parity(clib, out_dim: int, in_dim: int, seed: int):
    torch.manual_seed(seed)
    w = torch.randn(out_dim, in_dim)
    x = torch.randn(in_dim)
    ref = (w @ x).numpy()

    w_np = np.ascontiguousarray(w.numpy())
    x_np = np.ascontiguousarray(x.numpy())
    out = np.zeros(out_dim, dtype=np.float32)
    clib.slm_matvec_f32(_f32_ptr(out), _f32_ptr(w_np), _f32_ptr(x_np), out_dim, in_dim)
    assert np.allclose(out, ref, atol=1e-5)

    w_q, w_s = _sym_quantize(w)
    x_q = np.zeros(in_dim, dtype=np.int8)
    x_s = ctypes.c_float(0.0)
    clib.slm_quantize_row_i8(_i8_ptr(x_q), ctypes.byref(x_s), _f32_ptr(x_np), in_dim)
    out_i8 = np.zeros(out_dim, dtype=np.float32)
    clib.slm_matvec_i8(_f32_ptr(out_i8), _i8_ptr(w_q), _f32_ptr(w_s), _i8_ptr(x_q), x_s, out_dim, in_dim)
    rel_err = np.linalg.norm(out_i8 - ref) / max(1e-6, float(np.linalg.norm(ref)))
    assert rel_err < 0.10


@TEST_SETTINGS
@given(
    d_model=st.sampled_from([16, 64]),
    expert_hidden=st.sampled_from([16, 32]),
    n_experts=st.integers(3, 5),
    top_k=st.sampled_from([2, 3]),
    seed=st.integers(0, 1000),
)
def test_p4_routed_ffn_f32_and_i8_parity(
    clib, d_model: int, expert_hidden: int, n_experts: int, top_k: int, seed: int
):
    top_k = min(top_k, n_experts)
    torch.manual_seed(seed)
    ffn = RoutedFFN(d_model, expert_hidden, n_experts, top_k, router_type="learned")
    x = torch.randn(d_model)
    with torch.no_grad():
        ref_t, _, meta = ffn(x.view(1, 1, d_model))
        ref = ref_t.view(-1).numpy()
        ref_idx = meta["indices"][0].numpy().astype(np.int32)
        ref_gates = meta["gates"][0].numpy()

    w_r = np.ascontiguousarray(ffn.router.gate.weight.detach().numpy())
    w_up = np.ascontiguousarray(ffn.w_up.detach().numpy())
    w_down = np.ascontiguousarray(ffn.w_down.detach().numpy())
    x_np = np.ascontiguousarray(x.numpy())
    out = np.zeros(d_model, dtype=np.float32)
    scratch = np.zeros(n_experts + expert_hidden + d_model, dtype=np.float32)
    c_idx = np.zeros(top_k, dtype=np.int32)
    c_gates = np.zeros(top_k, dtype=np.float32)

    clib.slm_routed_ffn_f32(
        _f32_ptr(out), _f32_ptr(x_np), _f32_ptr(w_r), _f32_ptr(w_up), _f32_ptr(w_down),
        _f32_ptr(scratch), d_model, expert_hidden, n_experts, top_k,
        _i32_ptr(c_idx), _f32_ptr(c_gates),
    )
    assert np.array_equal(c_idx, ref_idx)
    assert np.allclose(c_gates, ref_gates, atol=1e-5)
    assert np.allclose(out, ref, atol=1e-4)

    q_ffn = QuantizedRoutedFFN.from_routed_ffn(ffn)
    w_up_q = np.ascontiguousarray(q_ffn.w_up_q.numpy())
    w_up_s = np.ascontiguousarray(q_ffn.w_up_scale.numpy())
    w_down_q = np.ascontiguousarray(q_ffn.w_down_q.numpy())
    w_down_s = np.ascontiguousarray(q_ffn.w_down_scale.numpy())
    out_i8 = np.zeros(d_model, dtype=np.float32)
    scratch_f32 = np.zeros(n_experts + expert_hidden + d_model, dtype=np.float32)
    scratch_i8 = np.zeros(max(d_model, expert_hidden), dtype=np.int8)
    c_idx2 = np.zeros(top_k, dtype=np.int32)
    c_gates2 = np.zeros(top_k, dtype=np.float32)

    clib.slm_routed_ffn_i8(
        _f32_ptr(out_i8), _f32_ptr(x_np), _f32_ptr(w_r),
        _i8_ptr(w_up_q), _f32_ptr(w_up_s),
        _i8_ptr(w_down_q), _f32_ptr(w_down_s),
        _f32_ptr(scratch_f32), _i8_ptr(scratch_i8),
        d_model, expert_hidden, n_experts, top_k,
        _i32_ptr(c_idx2), _f32_ptr(c_gates2),
    )
    assert np.array_equal(c_idx2, ref_idx)
    assert np.allclose(c_gates2, ref_gates, atol=1e-5)
    rel_err = np.linalg.norm(out_i8 - ref) / max(1e-6, float(np.linalg.norm(ref)))
    assert rel_err < 0.15


def test_p4_routed_extreme_logits_c_matches_pytorch(clib):
    """Regression for reviewer M2: extreme logit ordering and positive gates."""
    d_model, expert_hidden, n_experts, top_k = 2, 2, 3, 2
    torch.manual_seed(0)
    ffn = RoutedFFN(d_model, expert_hidden, n_experts, top_k, router_type="learned")
    with torch.no_grad():
        ffn.router.gate.weight.copy_(torch.tensor([[200.0, 0.0], [0.0, 0.0], [50.0, 0.0]]))
    x = torch.tensor([1.0, 0.0], dtype=torch.float32)
    with torch.no_grad():
        ref_t, _, meta = ffn(x.view(1, 1, d_model))
        ref_idx = meta["indices"][0].numpy().astype(np.int32)
        ref_gates = meta["gates"][0].numpy()

    w_r = np.ascontiguousarray(ffn.router.gate.weight.detach().numpy())
    w_up = np.ascontiguousarray(ffn.w_up.detach().numpy())
    w_down = np.ascontiguousarray(ffn.w_down.detach().numpy())
    x_np = np.ascontiguousarray(x.numpy())
    out = np.zeros(d_model, dtype=np.float32)
    scratch = np.zeros(n_experts + expert_hidden + d_model, dtype=np.float32)
    c_idx = np.zeros(top_k, dtype=np.int32)
    c_gates = np.zeros(top_k, dtype=np.float32)

    clib.slm_routed_ffn_f32(
        _f32_ptr(out), _f32_ptr(x_np), _f32_ptr(w_r), _f32_ptr(w_up), _f32_ptr(w_down),
        _f32_ptr(scratch), d_model, expert_hidden, n_experts, top_k,
        _i32_ptr(c_idx), _f32_ptr(c_gates),
    )
    assert c_idx.tolist() == [0, 2]
    assert np.array_equal(c_idx, ref_idx)
    assert (c_gates > 0.0).all()
    assert np.allclose(c_gates, ref_gates, atol=1e-5)
    assert np.allclose(out, ref_t.view(-1).numpy(), atol=1e-4)


@TEST_SETTINGS
@given(
    n_heads=st.sampled_from([1, 2, 4]),
    head_dim=st.sampled_from([4, 8]),
    seq_len=st.integers(1, 8),
    seed=st.integers(0, 1000),
)
def test_p5_decode_step_dense_f32_parity(clib, n_heads: int, head_dim: int, seq_len: int, seed: int):
    d_model = n_heads * head_dim
    ffn_hidden = 2 * d_model
    max_seq = 16
    cfg = ModelConfig(
        n_layers=1,
        ffn_hidden=ffn_hidden,
        vocab_size=32,
        context_length=max_seq,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
    )
    torch.manual_seed(seed)
    block = TransformerBlock(cfg).eval()
    x_seq = torch.randn(1, seq_len, d_model)
    with torch.no_grad():
        ref_seq = block(x_seq)[0].numpy()

    kv_k = np.zeros(n_heads * max_seq * head_dim, dtype=np.float32)
    kv_v = np.zeros(n_heads * max_seq * head_dim, dtype=np.float32)
    scratch = np.zeros(4 * d_model + max_seq + ffn_hidden, dtype=np.float32)

    n1 = np.ascontiguousarray(block.norm1.weight.detach().numpy())
    wq = np.ascontiguousarray(block.attn.wq.weight.detach().numpy())
    wk = np.ascontiguousarray(block.attn.wk.weight.detach().numpy())
    wv = np.ascontiguousarray(block.attn.wv.weight.detach().numpy())
    wo = np.ascontiguousarray(block.attn.wo.weight.detach().numpy())
    n2 = np.ascontiguousarray(block.norm2.weight.detach().numpy())
    w_up = np.ascontiguousarray(block.ffn.w_up.weight.detach().numpy())
    w_down = np.ascontiguousarray(block.ffn.w_down.weight.detach().numpy())

    for pos in range(seq_len):
        x_tok = np.ascontiguousarray(x_seq[0, pos].numpy().copy())
        clib.slm_decode_step_dense_f32(
            _f32_ptr(x_tok), _f32_ptr(kv_k), _f32_ptr(kv_v),
            _f32_ptr(n1), _f32_ptr(wq), _f32_ptr(wk), _f32_ptr(wv), _f32_ptr(wo),
            _f32_ptr(n2), _f32_ptr(w_up), _f32_ptr(w_down), _f32_ptr(scratch),
            d_model, n_heads, head_dim, ffn_hidden, max_seq, pos,
            ctypes.c_float(1e-6), ctypes.c_float(10000.0),
        )
        assert np.allclose(x_tok, ref_seq[pos], atol=1e-4)


# ---------------------------------------------------------------------------
# P6–P9 (Step 5b): Full dense Transformer, greedy/sampled decode, & byte-BPE
# ---------------------------------------------------------------------------


def _u8_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _u64_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def _f64_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _init_c_bpe(clib, tok, tmp_dir: Path):
    tok_path = tmp_dir / "tok.slmt"
    export_tokenizer_bin(tok, tok_path)
    raw = np.frombuffer(tok_path.read_bytes(), dtype=np.uint8).copy()
    n_merges = max(0, tok.vocab_size - 259)
    hash_cap = 16
    while hash_cap < 2 * n_merges + 8:
        hash_cap *= 2
    hash_keys = np.zeros(hash_cap, dtype=np.uint64)
    hash_vals = np.full(hash_cap, -1, dtype=np.int32)
    tbl = clib.SlmBpeTable()
    rc = clib.slm_bpe_init(
        ctypes.byref(tbl),
        _u8_ptr(raw),
        raw.size,
        _u64_ptr(hash_keys),
        _i32_ptr(hash_vals),
        hash_cap,
    )
    assert rc == 0
    return tbl, raw, hash_keys, hash_vals


@TEST_SETTINGS
@given(
    n_layers=st.integers(1, 4),
    n_heads=st.sampled_from([1, 2, 4]),
    head_dim=st.sampled_from([4, 8]),
    ffn_hidden=st.sampled_from([16, 32]),
    vocab_size=st.sampled_from([16, 48]),
    prompt_len=st.integers(1, 8),
    seed=st.integers(0, 500),
)
def test_p6_p7_full_dense_logits_and_greedy_decode_parity(
    clib,
    tmp_path_factory,
    n_layers: int,
    n_heads: int,
    head_dim: int,
    ffn_hidden: int,
    vocab_size: int,
    prompt_len: int,
    seed: int,
):
    d_model = n_heads * head_dim
    max_seq = 16
    cfg = ModelConfig(
        n_layers=n_layers,
        ffn_hidden=ffn_hidden,
        vocab_size=vocab_size,
        context_length=max_seq,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
    )
    torch.manual_seed(seed)
    model = TransformerLM(cfg).eval()
    eos_id = 2

    exp_dir = tmp_path_factory.mktemp("cmodel")
    w_path = exp_dir / "model.slm1"
    export_dense_weights(model, w_path, eos_id=eos_id)
    blob = np.frombuffer(w_path.read_bytes(), dtype=np.uint8).copy()

    c_cfg = clib.SlmDenseConfig()
    data_off = ctypes.c_size_t(0)
    assert clib.slm_dense_parse_header(_u8_ptr(blob), blob.size, ctypes.byref(c_cfg), ctypes.byref(data_off)) == 0
    kv_n = clib.slm_dense_kv_floats(ctypes.byref(c_cfg))
    sc_n = clib.slm_dense_scratch_floats(ctypes.byref(c_cfg))

    rng = np.random.default_rng(seed)
    prompt = rng.integers(0, vocab_size, size=prompt_len, dtype=np.int32)
    prompt_t = torch.tensor(prompt[None, :], dtype=torch.long)

    # P6: forward logits parity across full forward and incremental prefill.
    with torch.no_grad():
        ref_logits = model(prompt_t)[0].numpy()

    kv_k = np.zeros(kv_n, dtype=np.float32)
    kv_v = np.zeros(kv_n, dtype=np.float32)
    scratch = np.zeros(sc_n, dtype=np.float32)
    c_logits = np.zeros(vocab_size, dtype=np.float32)
    for pos in range(prompt_len):
        rc = clib.slm_dense_forward_token_f32(
            _u8_ptr(blob), blob.size, int(prompt[pos]), pos,
            _f32_ptr(kv_k), _f32_ptr(kv_v), _f32_ptr(scratch), _f32_ptr(c_logits),
        )
        assert rc == 0
        assert np.allclose(c_logits, ref_logits[pos], atol=1e-4)

    kv_k2 = np.zeros(kv_n, dtype=np.float32)
    kv_v2 = np.zeros(kv_n, dtype=np.float32)
    c_last = np.zeros(vocab_size, dtype=np.float32)
    assert clib.slm_dense_prefill_f32(
        _u8_ptr(blob), blob.size, _i32_ptr(prompt), prompt_len,
        _f32_ptr(kv_k2), _f32_ptr(kv_v2), _f32_ptr(scratch), _f32_ptr(c_last),
    ) == 0
    assert np.allclose(c_last, ref_logits[-1], atol=1e-4)

    # P7: greedy decode parity against TransformerLM.generate(..., use_cache=True).
    max_new = min(5, max_seq - prompt_len)
    with torch.no_grad():
        ref_gen = model.generate(
            prompt_t, max_new_tokens=max_new, temperature=0.0, eos_id=eos_id, use_cache=True
        )[0].numpy().astype(np.int32)

    kv_kg = np.zeros(kv_n, dtype=np.float32)
    kv_vg = np.zeros(kv_n, dtype=np.float32)
    out_toks = np.zeros(max_seq, dtype=np.int32)
    out_len = ctypes.c_int(0)
    rng_state = np.array([1], dtype=np.uint64)
    work_probs = np.zeros(vocab_size, dtype=np.float64)
    rc = clib.slm_dense_generate_f32(
        _u8_ptr(blob), blob.size, _i32_ptr(prompt), prompt_len, max_new,
        ctypes.c_float(0.0), eos_id, _u64_ptr(rng_state),
        _f32_ptr(kv_kg), _f32_ptr(kv_vg), _f32_ptr(scratch), _f32_ptr(c_logits),
        _f64_ptr(work_probs), _i32_ptr(out_toks), ctypes.byref(out_len),
    )
    assert rc == 0
    assert out_toks[: out_len.value].tolist() == ref_gen.tolist()


def test_p7_trained_step5_dense_small_checkpoint_parity(clib, tmp_path: Path):
    ckpt_path = Path("artifacts/step5/synthetic/dense_small/seed_0/ckpt_post_sft.pt")
    tok_path = Path("data/processed/tokenizer.json")
    if not ckpt_path.is_file() or not tok_path.is_file():
        pytest.skip("trained Step 5 Dense-Small checkpoint or locked tokenizer not present")

    from slm.train import load_model_from_checkpoint

    model, _ = load_model_from_checkpoint(ckpt_path)
    model.eval()
    bpe = ByteBPETokenizer.load(tok_path)

    w_path = tmp_path / "dense_small.slm1"
    export_dense_weights(model, w_path, eos_id=bpe.eos_id)
    blob = np.frombuffer(w_path.read_bytes(), dtype=np.uint8).copy()
    tbl, _t_raw, _hk, _hv = _init_c_bpe(clib, bpe, tmp_path)

    c_cfg = clib.SlmDenseConfig()
    data_off = ctypes.c_size_t(0)
    assert clib.slm_dense_parse_header(_u8_ptr(blob), blob.size, ctypes.byref(c_cfg), ctypes.byref(data_off)) == 0
    kv_n = clib.slm_dense_kv_floats(ctypes.byref(c_cfg))
    sc_n = clib.slm_dense_scratch_floats(ctypes.byref(c_cfg))
    kv_k = np.zeros(kv_n, dtype=np.float32)
    kv_v = np.zeros(kv_n, dtype=np.float32)
    scratch = np.zeros(sc_n, dtype=np.float32)
    logits = np.zeros(bpe.vocab_size, dtype=np.float32)
    work_probs = np.zeros(bpe.vocab_size, dtype=np.float64)

    prompts = [
        "Give the ingredient A used for Kale:",
        "Berapa lama Kale perlu dimasak?",
        "Name ingredient B of Kato:",
    ]
    for prompt_text in prompts:
        py_ids = bpe.encode(prompt_text)
        utf8_bytes = np.frombuffer(prompt_text.encode("utf-8"), dtype=np.uint8).copy()
        c_prompt = np.zeros(256, dtype=np.int32)
        c_plen = ctypes.c_int(0)
        chunk_work = np.zeros(512, dtype=np.int32)
        assert clib.slm_bpe_encode(
            ctypes.byref(tbl), _u8_ptr(utf8_bytes), utf8_bytes.size,
            False, False, _i32_ptr(c_prompt), 256, ctypes.byref(c_plen),
            _i32_ptr(chunk_work), 512,
        ) == 0
        assert c_prompt[: c_plen.value].tolist() == py_ids

        p_tensor = torch.tensor([py_ids], dtype=torch.long)
        with torch.no_grad():
            py_logits = model(p_tensor)[0, -1].numpy()
            py_gen = model.generate(
                p_tensor, max_new_tokens=16, temperature=0.0, eos_id=bpe.eos_id, use_cache=True
            )[0].numpy().astype(np.int32)

        kv_k.fill(0.0)
        kv_v.fill(0.0)
        assert clib.slm_dense_prefill_f32(
            _u8_ptr(blob), blob.size, _i32_ptr(c_prompt), c_plen.value,
            _f32_ptr(kv_k), _f32_ptr(kv_v), _f32_ptr(scratch), _f32_ptr(logits),
        ) == 0
        assert np.allclose(logits, py_logits, atol=1e-4)

        kv_k.fill(0.0)
        kv_v.fill(0.0)
        out_toks = np.zeros(256, dtype=np.int32)
        out_len = ctypes.c_int(0)
        rng_state = np.array([1], dtype=np.uint64)
        assert clib.slm_dense_generate_f32(
            _u8_ptr(blob), blob.size, _i32_ptr(c_prompt), c_plen.value, 16,
            ctypes.c_float(0.0), bpe.eos_id, _u64_ptr(rng_state),
            _f32_ptr(kv_k), _f32_ptr(kv_v), _f32_ptr(scratch), _f32_ptr(logits),
            _f64_ptr(work_probs), _i32_ptr(out_toks), ctypes.byref(out_len),
        ) == 0
        assert out_toks[: out_len.value].tolist() == py_gen.tolist()


@TEST_SETTINGS
@given(
    text=st.text(
        alphabet=st.characters(min_codepoint=1, max_codepoint=127),
        min_size=1,
        max_size=80,
    ),
    add_bos=st.booleans(),
    add_eos=st.booleans(),
)
def test_p8_c_byte_and_bpe_encode_decode_parity(clib, tmp_path_factory, text: str, add_bos: bool, add_eos: bool):
    bt = ByteTokenizer()
    d = tmp_path_factory.mktemp("bpe")
    tbl_bt, _raw1, _hk1, _hv1 = _init_c_bpe(clib, bt, d)

    utf8_bytes = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).copy()
    c_ids = np.zeros(256, dtype=np.int32)
    c_len = ctypes.c_int(0)
    chunk_work = np.zeros(256, dtype=np.int32)
    assert clib.slm_bpe_encode(
        ctypes.byref(tbl_bt), _u8_ptr(utf8_bytes), utf8_bytes.size,
        add_bos, add_eos, _i32_ptr(c_ids), 256, ctypes.byref(c_len),
        _i32_ptr(chunk_work), 256,
    ) == 0
    assert c_ids[: c_len.value].tolist() == bt.encode(text, add_bos=add_bos, add_eos=add_eos)

    # Also test a trained tiny BPE tokenizer on the same ASCII string.
    bpe = ByteBPETokenizer.train(
        ["Give the ingredient A used for Kale: velgrain", "Berapa lama 123 menit?"],
        vocab_size=280,
    )
    tbl_bpe, _raw2, _hk2, _hv2 = _init_c_bpe(clib, bpe, d)
    assert clib.slm_bpe_encode(
        ctypes.byref(tbl_bpe), _u8_ptr(utf8_bytes), utf8_bytes.size,
        add_bos, add_eos, _i32_ptr(c_ids), 256, ctypes.byref(c_len),
        _i32_ptr(chunk_work), 256,
    ) == 0
    py_ids = bpe.encode(text, add_bos=add_bos, add_eos=add_eos)
    assert c_ids[: c_len.value].tolist() == py_ids

    dec_buf = np.zeros(512, dtype=np.uint8)
    dec_len = ctypes.c_size_t(0)
    stack_work = np.zeros(512, dtype=np.int32)
    assert clib.slm_bpe_decode(
        ctypes.byref(tbl_bpe), _i32_ptr(c_ids), c_len.value,
        True, _u8_ptr(dec_buf), 512, ctypes.byref(dec_len),
        _i32_ptr(stack_work), 512,
    ) == 0
    assert bytes(dec_buf[: dec_len.value]).decode("utf-8") == text


def test_p8_locked_12k_bpe_dev_prompts_parity(clib, tmp_path: Path):
    tok_path = Path("data/processed/tokenizer.json")
    if not tok_path.is_file():
        pytest.skip("locked 12k tokenizer not present")
    bpe = ByteBPETokenizer.load(tok_path)
    tbl, _raw, _hk, _hv = _init_c_bpe(clib, bpe, tmp_path)

    samples = [
        "Give the ingredient A used for Kale: velgrain",
        "Resep: Soto Ayam 1,5 sdt garam 250 gram tepung.",
        "State the amount of olive oil required for Salad: 2 tablespoons",
        "sauté 25°C ½ 🍛 ¼ ¾ ²",
        "  12345  tab\tnewline\n!",
    ]
    for s in samples:
        u8 = np.frombuffer(s.encode("utf-8"), dtype=np.uint8).copy()
        c_ids = np.zeros(512, dtype=np.int32)
        c_len = ctypes.c_int(0)
        work = np.zeros(512, dtype=np.int32)
        assert clib.slm_bpe_encode(
            ctypes.byref(tbl), _u8_ptr(u8), u8.size,
            True, True, _i32_ptr(c_ids), 512, ctypes.byref(c_len),
            _i32_ptr(work), 512,
        ) == 0
        assert c_ids[: c_len.value].tolist() == bpe.encode(s, add_bos=True, add_eos=True)

        dec_buf = np.zeros(1024, dtype=np.uint8)
        dec_len = ctypes.c_size_t(0)
        stack = np.zeros(512, dtype=np.int32)
        assert clib.slm_bpe_decode(
            ctypes.byref(tbl), _i32_ptr(c_ids), c_len.value,
            True, _u8_ptr(dec_buf), 1024, ctypes.byref(dec_len),
            _i32_ptr(stack), 512,
        ) == 0
        assert bytes(dec_buf[: dec_len.value]).decode("utf-8") == s


def test_p8_ascii_separator_whitespace_parity(clib, tmp_path: Path):
    """Finding 1 regression: Python regex \\s includes 0x1C..0x1F separators."""
    bpe = ByteBPETokenizer.train([" \x1c\x1d\x1e\x1f" * 5, "a b 1"], vocab_size=265)
    tbl, _raw, _hk, _hv = _init_c_bpe(clib, bpe, tmp_path)
    for text in [" \x1c", "\x1d\x1e\x1f", " \x1f1"]:
        utf8_bytes = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).copy()
        c_ids = np.zeros(256, dtype=np.int32)
        c_len = ctypes.c_int(0)
        work = np.zeros(256, dtype=np.int32)
        assert clib.slm_bpe_encode(
            ctypes.byref(tbl), _u8_ptr(utf8_bytes), utf8_bytes.size,
            False, False, _i32_ptr(c_ids), 256, ctypes.byref(c_len),
            _i32_ptr(work), 256,
        ) == 0
        assert c_ids[: c_len.value].tolist() == bpe.encode(text)


def test_p9_sample_next_token_argmax_and_temperature(clib):
    logits = np.array([-2.0, 0.5, 3.5, 1.0], dtype=np.float32)
    work = np.zeros(4, dtype=np.float64)
    rng = np.array([42], dtype=np.uint64)
    assert clib.slm_sample_next_token(_f32_ptr(logits), 4, ctypes.c_float(0.0), _u64_ptr(rng), _f64_ptr(work)) == 2

    # Temperature sampling draws valid indices and concentrates on highest-logit token.
    counts = np.zeros(4, dtype=np.int64)
    for _ in range(2000):
        idx = clib.slm_sample_next_token(_f32_ptr(logits), 4, ctypes.c_float(1.0), _u64_ptr(rng), _f64_ptr(work))
        assert 0 <= idx < 4
        counts[idx] += 1
    probs_ref = np.exp(logits.astype(np.float64) - 3.5)
    probs_ref /= probs_ref.sum()
    assert np.allclose(counts / 2000.0, probs_ref, atol=0.04)

    # Falsifier regression: NaN or all -inf logits at T>0 return valid [0, vocab_size) index (never -1).
    for bad_logits in [
        np.array([np.nan, 1.0, 2.0, 0.0], dtype=np.float32),
        np.array([np.nan, np.nan, np.nan, np.nan], dtype=np.float32),
        np.array([-np.inf, -np.inf, -np.inf, -np.inf], dtype=np.float32),
        np.array([-1.0, np.inf, 0.0, 1.0], dtype=np.float32),
    ]:
        idx = clib.slm_sample_next_token(_f32_ptr(bad_logits), 4, ctypes.c_float(1.0), _u64_ptr(rng), _f64_ptr(work))
        assert 0 <= idx < 4


@TEST_SETTINGS
@given(
    vocab_size=st.integers(2, 32),
    temperature=st.sampled_from([0.0, 0.5, 1.0, 2.0]),
    seed=st.integers(1, 500),
)
def test_p9_sample_next_token_property_invariants(
    clib, vocab_size: int, temperature: float, seed: int
):
    """P9 L2 Hypothesis property over arbitrary float32 logits in [-5, 5]."""
    rng = np.random.default_rng(seed)
    logits = rng.uniform(-5.0, 5.0, size=vocab_size).astype(np.float32)
    logits = np.ascontiguousarray(logits)
    work = np.zeros(vocab_size, dtype=np.float64)
    rng_state = np.array([seed], dtype=np.uint64)
    idx = clib.slm_sample_next_token(
        _f32_ptr(logits), vocab_size, ctypes.c_float(temperature),
        _u64_ptr(rng_state), _f64_ptr(work),
    )

    if temperature == 0.0:
        assert idx == int(np.argmax(logits))
        # Tie-breaking must pick the lowest index.
        tied = np.full(vocab_size, 1.0, dtype=np.float32)
        tied[0] = 3.0
        tied[vocab_size - 1] = 3.0
        assert clib.slm_sample_next_token(
            _f32_ptr(tied), vocab_size, ctypes.c_float(0.0),
            _u64_ptr(rng_state), _f64_ptr(work),
        ) == 0
        return

    assert 0 <= idx < vocab_size
    assert abs(float(work.sum()) - 1.0) <= 1e-6

    # Non-finite logits (NaN, -inf, +inf) must return a valid index at T > 0.
    non_finite_cases = [
        np.array([np.nan] + [1.0] * (vocab_size - 1), dtype=np.float32),
        np.full(vocab_size, -np.inf, dtype=np.float32),
        np.array([0.0, np.inf] + [1.0] * (vocab_size - 2), dtype=np.float32),
    ]
    for bad in non_finite_cases:
        bad = np.ascontiguousarray(bad, dtype=np.float32)
        bad_idx = clib.slm_sample_next_token(
            _f32_ptr(bad), vocab_size, ctypes.c_float(temperature),
            _u64_ptr(rng_state), _f64_ptr(work),
        )
        assert 0 <= bad_idx < vocab_size


# ---------------------------------------------------------------------------
# L3 freestanding core scan + P7 export/slm_cli end-to-end smoke test
# ---------------------------------------------------------------------------


_ALLOWED_CORE_INCLUDES = {"<stdint.h>", "<stddef.h>", "<stdbool.h>", "<math.h>"}


def _strip_c_comments(text: str) -> str:
    token_re = re.compile(
        r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/',
        re.DOTALL,
    )
    return token_re.sub(
        lambda m: m.group(0) if m.group(0)[0] in "\"'" else "",
        text,
    )


def test_l3_native_core_freestanding_headers_and_no_alloc():
    """L3 exhaustive check: native/core/ is freestanding and allocation-free."""
    core_dir = _NATIVE_DIR / "core"
    core_files = sorted([*core_dir.rglob("*.h"), *core_dir.rglob("*.c")])
    assert core_files, f"no .h/.c files found under {core_dir}"

    alloc_re = re.compile(r"\b(malloc|calloc|realloc|free)\b")
    local_include_re = re.compile(r'"slm_[A-Za-z0-9_]+\.h"')
    include_re = re.compile(r'^#\s*include\s*([<"][^>"]+[>"])')

    for path in core_files:
        text = path.read_text(encoding="utf-8")
        no_comments = _strip_c_comments(text)
        for line in no_comments.splitlines():
            stripped = line.strip()
            if not re.match(r"^#\s*include\b", stripped):
                continue
            match = include_re.match(stripped)
            assert match is not None, f"{path}: malformed include line {line!r}"
            header = match.group(1)
            assert (
                header in _ALLOWED_CORE_INCLUDES
                or local_include_re.fullmatch(header) is not None
            ), f"{path}: disallowed core include {header}"

        code_only = re.sub(
            r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
            " ",
            no_comments,
            flags=re.DOTALL,
        )
        found = alloc_re.findall(code_only)
        assert not found, f"{path}: forbidden allocator references {found}"


def test_p7_export_cli_and_slm_cli_end_to_end(tmp_path: Path):
    """P7 smoke test: save .pt -> export_dense_c.py -> slm_cli --json --bench."""
    tok = ByteBPETokenizer.train(
        ["ab 1 ab 1 12", "ab ab 1", "a b 1"], vocab_size=265
    )
    tok_json = tmp_path / "tokenizer.json"
    tok.save(tok_json)

    cfg = ModelConfig(
        n_layers=2,
        ffn_hidden=32,
        vocab_size=tok.vocab_size,
        context_length=16,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    torch.manual_seed(0)
    model = TransformerLM(cfg).eval()

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(
        ckpt_path, model, None, TrainConfig(), step=0, extra={"tag": "p7_cli_smoke"}
    )

    weights_path = tmp_path / "model.slm1"
    tok_bin_path = tmp_path / "tokenizer.slmt"
    env = os.environ.copy()
    src_dir = str(_REPO_ROOT / "src")
    env["PYTHONPATH"] = (
        src_dir + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src_dir
    )
    export_proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "export_dense_c.py"),
            "--checkpoint", str(ckpt_path),
            "--tokenizer", str(tok_json),
            "--out-weights", str(weights_path),
            "--out-tokenizer", str(tok_bin_path),
        ],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert export_proc.returncode == 0, export_proc.stderr
    assert weights_path.is_file()
    assert tok_bin_path.is_file()

    subprocess.run(["make", "-C", str(_NATIVE_DIR), "cli"], check=True)
    cli_path = _NATIVE_DIR / "build" / "slm_cli"

    prompt_text = "ab 1"
    max_new_tokens = 4
    cli_proc = subprocess.run(
        [
            str(cli_path),
            "--weights", str(weights_path),
            "--tokenizer", str(tok_bin_path),
            "--prompt", prompt_text,
            "--max-new-tokens", str(max_new_tokens),
            "--temperature", "0.0",
            "--json",
            "--bench",
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    data = json.loads(cli_proc.stdout)

    prompt_ids = tok.encode(prompt_text)
    assert data["prompt_ids"] == prompt_ids
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        ref = model.generate(
            prompt_t,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_id=tok.eos_id,
            use_cache=True,
        )[0].tolist()
    assert data["generated_ids"] == ref[len(prompt_ids):]

    bench = data["bench"]
    assert bench["dev_only"] is True
    assert bench["decode_tok_s_p95"] <= bench["decode_tok_s_median"]
