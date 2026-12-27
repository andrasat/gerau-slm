"""Step 1 dense causal Transformer LM (plan §1.2).

Decoder-only causal Transformer with pre-norm RMSNorm, RoPE positions, GELU
FFN, no biases anywhere, and tied token-embedding / LM-head weights.  Only
dense configs (``routed_layers == ()``) are supported here; routed FFN blocks
arrive in a later step.

Everything is plain PyTorch, CPU-first and Python 3.12 compatible.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from slm.config import ModelConfig

_ROPE_THETA = 10000.0
_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


class RMSNorm(nn.Module):
    """Root-mean-square layer norm with a learnable scale and no bias."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute the normalization in float32 for numerical stability.
        norm = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        return norm * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and no biases."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = nn.Dropout(config.dropout)

        self.wq = nn.Linear(config.d_model, config.d_model, bias=False)
        self.wk = nn.Linear(config.d_model, config.d_model, bias=False)
        self.wv = nn.Linear(config.d_model, config.d_model, bias=False)
        self.wo = nn.Linear(config.d_model, config.d_model, bias=False)

        # RoPE tables: cos/sin for each position and full head_dim (halves repeated).
        positions = torch.arange(config.context_length, dtype=torch.float32)
        inv_freq = 1.0 / (
            _ROPE_THETA ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim)
        )
        freqs = torch.outer(positions, inv_freq)
        angles = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

    def _apply_rope(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        # x: (B, H, T, head_dim); positions always start at 0.
        cos = self.rope_cos[:seq_len][None, None, :, :].to(dtype=x.dtype, device=x.device)
        sin = self.rope_sin[:seq_len][None, None, :, :].to(dtype=x.dtype, device=x.device)
        return x * cos + _rotate_half(x) * sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d_model = x.shape
        hd = self.head_dim
        nh = self.n_heads

        q = self.wq(x).view(B, T, nh, hd).transpose(1, 2)
        k = self.wk(x).view(B, T, nh, hd).transpose(1, 2)
        v = self.wv(x).view(B, T, nh, hd).transpose(1, 2)

        q = self._apply_rope(q, T)
        k = self._apply_rope(k, T)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        # Explicit causal mask: position i may only attend to positions <= i.
        mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = attn @ v  # (B, H, T, hd)
        out = out.transpose(1, 2).contiguous().view(B, T, d_model)
        return self.wo(out)


class DenseFFN(nn.Module):
    """Bias-free GELU feed-forward network."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.w_up = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.act = nn.GELU()
        self.w_down = nn.Linear(config.ffn_hidden, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.act(self.w_up(x)))


class TransformerBlock(nn.Module):
    """Pre-norm residual block: attention then dense FFN."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.ffn = DenseFFN(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerLM(nn.Module):
    """Decoder-only causal LM with tied embedding / output head."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.routed_layers != ():
            raise ValueError(
                "TransformerLM supports dense configs only; "
                f"routed_layers must be empty, got {config.routed_layers!r}"
            )
        if config.head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires even head_dim, got {config.head_dim}"
            )
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Tie token embedding and LM head: exact same Parameter object.
        self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        residual_std = std / math.sqrt(2 * self.config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith(("wq.weight", "wk.weight", "wv.weight", "w_up.weight")):
                nn.init.normal_(param, mean=0.0, std=std)
            elif name.endswith(("wo.weight", "w_down.weight")):
                nn.init.normal_(param, mean=0.0, std=residual_std)
            elif param.ndim >= 2:
                nn.init.normal_(param, mean=0.0, std=std)
            elif name.endswith("norm1.weight") or name.endswith("norm2.weight") or name == "norm_f.weight":
                nn.init.ones_(param)

    def _validate_input_ids(self, input_ids: torch.Tensor) -> None:
        if not isinstance(input_ids, torch.Tensor):
            raise ValueError(f"input_ids must be a torch.Tensor, got {type(input_ids).__name__}")
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got shape {tuple(input_ids.shape)}")
        if input_ids.shape[0] < 1:
            raise ValueError(f"batch size B must be >= 1, got shape {tuple(input_ids.shape)}")
        if input_ids.dtype not in _INT_DTYPES:
            raise ValueError(f"input_ids must have an integer dtype, got {input_ids.dtype}")
        T = input_ids.shape[1]
        if T < 1 or T > self.config.context_length:
            raise ValueError(
                f"sequence length T={T} must satisfy 1 <= T <= {self.config.context_length}"
            )
        if input_ids.numel() > 0:
            lo = int(input_ids.min())
            hi = int(input_ids.max())
            if lo < 0 or hi >= self.config.vocab_size:
                raise ValueError(
                    f"token IDs must lie in [0, {self.config.vocab_size}), got range [{lo}, {hi}]"
                )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        self._validate_input_ids(input_ids)
        ids = input_ids.long() if input_ids.dtype != torch.long else input_ids
        x = self.tok_emb(ids)
        for block in self.blocks:
            x = block(x)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits.float()

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        eos_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be an int >= 0, got {max_new_tokens!r}")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or not (temperature >= 0.0)
        ):
            raise ValueError(f"temperature must be a finite real number >= 0, got {temperature!r}")

        self._validate_input_ids(input_ids)
        out = input_ids.long().clone()
        if max_new_tokens == 0:
            return out

        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for _ in range(max_new_tokens):
            window = out[:, -self.config.context_length :]
            logits = self.forward(window)[:, -1, :]  # (B, vocab), float32

            if temperature == 0.0:
                next_ids = logits.argmax(dim=-1, keepdim=True)
            else:
                logits64 = logits.double()
                scaled = (logits64 - logits64.max(dim=-1, keepdim=True).values) / float(temperature)
                probs = F.softmax(scaled, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=generator)

            out = torch.cat((out, next_ids), dim=1)

            if eos_id is not None:
                finished |= next_ids.squeeze(-1) == eos_id
                if bool(finished.all()):
                    break

        return out
