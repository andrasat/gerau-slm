"""Causal Transformer LM with static KV cache and dense/routed FFN (plan §1.2).

Decoder-only causal Transformer with pre-norm RMSNorm, RoPE positions, GELU
FFN (dense or routed per config), no biases anywhere, and tied token-embedding
/ LM-head weights.  Supports incremental decoding with a static KV cache.

Everything is plain PyTorch, CPU-first and Python 3.12 compatible.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from slm.config import ModelConfig
from slm.routing import RoutedFFN

_ROPE_THETA = 10000.0
_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _validate_positive_int(name: str, value: object) -> None:
    """Reject bools and non-ints, then require value >= 1."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


def scene_attention_mask(segment_ids: torch.Tensor) -> torch.Tensor:
    """Boolean (B, 1, T, T) attention mask for packed scenes; True is blocked.

    A query position i may attend to key position j only when j <= i (causal)
    and both positions carry the same segment id.  Equal ids are therefore
    allowed to attend only causally; different ids (including padding id -1)
    are fully blocked.  Every query keeps its own diagonal entry allowed.
    """
    if not isinstance(segment_ids, torch.Tensor):
        raise ValueError(
            f"segment_ids must be a torch.Tensor, got {type(segment_ids).__name__}"
        )
    if segment_ids.ndim != 2:
        raise ValueError(
            f"segment_ids must be 2D (B, T), got shape {tuple(segment_ids.shape)}"
        )
    if segment_ids.dtype not in _INT_DTYPES:
        raise ValueError(
            f"segment_ids must have an integer dtype, got {segment_ids.dtype}"
        )
    T = segment_ids.shape[1]
    future = torch.triu(
        torch.ones(T, T, dtype=torch.bool, device=segment_ids.device),
        diagonal=1,
    )
    different = segment_ids.unsqueeze(2) != segment_ids.unsqueeze(1)
    return (different | future).unsqueeze(1)


class KVCache:
    """Fixed-size static key/value cache for incremental decoding."""

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        n_heads: int,
        max_seq_len: int,
        head_dim: int,
    ) -> None:
        for name, value in (
            ("n_layers", n_layers),
            ("batch_size", batch_size),
            ("n_heads", n_heads),
            ("max_seq_len", max_seq_len),
            ("head_dim", head_dim),
        ):
            _validate_positive_int(name, value)

        self.n_layers = n_layers
        self.batch_size = batch_size
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.seq_len = 0

        shape = (n_layers, batch_size, n_heads, max_seq_len, head_dim)
        self.k_cache = torch.zeros(shape, dtype=torch.float32)
        self.v_cache = torch.zeros(shape, dtype=torch.float32)

    @property
    def kv_bytes(self) -> int:
        return (
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
        )

    def reset(self) -> None:
        self.seq_len = 0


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

    def _apply_rope(
        self, x: torch.Tensor, seq_len: int, start_pos: int = 0
    ) -> torch.Tensor:
        # x: (B, H, T, head_dim); positions are start_pos .. start_pos + seq_len - 1.
        cos = (
            self.rope_cos[start_pos : start_pos + seq_len][None, None, :, :]
            .to(dtype=x.dtype, device=x.device)
        )
        sin = (
            self.rope_sin[start_pos : start_pos + seq_len][None, None, :, :]
            .to(dtype=x.dtype, device=x.device)
        )
        # Ensure the position slice matched the sequence length.
        if cos.shape[2] != seq_len:
            raise ValueError(
                f"RoPE positions [{start_pos}, {start_pos + seq_len}) out of range"
            )
        return x * cos + _rotate_half(x) * sin

    def forward(
        self,
        x: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
        blocked_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, d_model = x.shape
        hd = self.head_dim
        nh = self.n_heads
        if blocked_mask is not None and kv_cache is not None:
            raise ValueError("blocked_mask is only supported without kv_cache")

        q = self.wq(x).view(B, T, nh, hd).transpose(1, 2)
        k = self.wk(x).view(B, T, nh, hd).transpose(1, 2)
        v = self.wv(x).view(B, T, nh, hd).transpose(1, 2)

        q = self._apply_rope(q, T, start_pos)
        k = self._apply_rope(k, T, start_pos)

        if kv_cache is None:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
            if blocked_mask is None:
                # Explicit causal mask: position i may only attend to positions <= i.
                mask = torch.triu(
                    torch.ones(T, T, dtype=torch.bool, device=x.device),
                    diagonal=1,
                )
            else:
                if blocked_mask.dtype != torch.bool:
                    raise ValueError(
                        f"blocked_mask must be bool, got {blocked_mask.dtype}"
                    )
                if blocked_mask.shape != (B, 1, T, T):
                    raise ValueError(
                        f"blocked_mask shape {tuple(blocked_mask.shape)} must be "
                        f"({B}, 1, {T}, {T})"
                    )
                if blocked_mask.device != x.device:
                    raise ValueError(
                        f"blocked_mask device {blocked_mask.device} must match "
                        f"input device {x.device}"
                    )
                mask = blocked_mask
            scores = scores.masked_fill(mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            attn = self.dropout(attn)
            out = attn @ v  # (B, H, T, hd)
        else:
            total_len = start_pos + T
            kv_cache.k_cache[layer_idx, :, :, start_pos:total_len, :] = k
            kv_cache.v_cache[layer_idx, :, :, start_pos:total_len, :] = v
            k_all = kv_cache.k_cache[layer_idx, :, :, :total_len, :]
            v_all = kv_cache.v_cache[layer_idx, :, :, :total_len, :]

            scores = (q @ k_all.transpose(-2, -1)) / math.sqrt(hd)
            if T > 1:
                # Query positions start_pos..start_pos+T-1 may only attend to
                # key positions <= their own absolute position.
                q_pos = torch.arange(start_pos, total_len, device=x.device)
                k_pos = torch.arange(total_len, device=x.device)
                mask = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
                scores = scores.masked_fill(mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            attn = self.dropout(attn)
            out = attn @ v_all  # (B, H, T, hd)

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
    """Pre-norm residual block: attention then dense or routed FFN."""

    def __init__(
        self,
        config: ModelConfig,
        layer_idx: int = 0,
        *,
        router_salt: int = 0,
        router_seed: int = 0,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.norm1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        if layer_idx in config.routed_layers:
            self.ffn: nn.Module = RoutedFFN(
                config.d_model,
                config.expert_hidden,
                config.n_experts,
                config.top_k,
                router_type=config.router_type,
                salt=router_salt + layer_idx * 1009,
                seed=router_seed + layer_idx,
            )
        else:
            self.ffn = DenseFFN(config)

    def forward_with_aux(
        self,
        x: torch.Tensor,
        *,
        token_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
        blocked_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(
            self.norm1(x),
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            start_pos=start_pos,
            blocked_mask=blocked_mask,
        )
        h = self.norm2(x)
        if isinstance(self.ffn, RoutedFFN):
            ffn_out, aux_loss, _ = self.ffn(h, token_ids)
        else:
            ffn_out = self.ffn(h)
            aux_loss = torch.zeros((), dtype=torch.float32, device=x.device)
        x = x + ffn_out
        return x, aux_loss

    def forward(
        self,
        x: torch.Tensor,
        *,
        token_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
        blocked_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out, _ = self.forward_with_aux(
            x,
            token_ids=token_ids,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            start_pos=start_pos,
            blocked_mask=blocked_mask,
        )
        return out


class TransformerLM(nn.Module):
    """Decoder-only causal LM with tied embedding / output head."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        router_salt: int = 0,
        router_seed: int = 0,
    ) -> None:
        super().__init__()
        if config.head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires even head_dim, got {config.head_dim}"
            )
        if isinstance(router_salt, bool) or not isinstance(router_salt, int):
            raise ValueError(f"router_salt must be an int, got {router_salt!r}")
        if isinstance(router_seed, bool) or not isinstance(router_seed, int):
            raise ValueError(f"router_seed must be an int, got {router_seed!r}")
        init_rng_state = torch.random.get_rng_state()
        self.config = config
        self.router_salt = router_salt
        self.router_seed = router_seed

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    config,
                    i,
                    router_salt=router_salt,
                    router_seed=router_seed,
                )
                for i in range(config.n_layers)
            ]
        )
        self.norm_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Tie token embedding and LM head: exact same Parameter object.
        self.lm_head.weight = self.tok_emb.weight

        self._init_weights(init_rng_state)

    def _init_weights(self, init_rng_state: torch.Tensor) -> None:
        # Start from the same RNG state for every router type so shared trunk
        # and expert weights match bit-for-bit across routed controls (§1.3).
        torch.random.set_rng_state(init_rng_state)
        std = 0.02
        residual_std = std / math.sqrt(2 * self.config.n_layers)
        for name, param in self.named_parameters():
            # Learned router gates consume RNG in a second pass; skipping them
            # here keeps the shared-parameter draw order router-independent.
            if name.endswith("router.gate.weight"):
                continue
            if name.endswith(("wo.weight", "w_down.weight")) or name.endswith("ffn.w_down"):
                nn.init.normal_(param, mean=0.0, std=residual_std)
            elif (
                name.endswith(("wq.weight", "wk.weight", "wv.weight", "w_up.weight"))
                or name.endswith("ffn.w_up")
            ):
                nn.init.normal_(param, mean=0.0, std=std)
            elif (
                name.endswith("norm1.weight")
                or name.endswith("norm2.weight")
                or name == "norm_f.weight"
            ):
                nn.init.ones_(param)
            elif param.ndim >= 2:
                nn.init.normal_(param, mean=0.0, std=std)
        # Keep post-construction global RNG state independent of router_type
        # (learned router gate init does not perturb the caller's stream vs
        # hash/random controls).
        after_shared_state = torch.random.get_rng_state()
        try:
            for name, param in self.named_parameters():
                if name.endswith("router.gate.weight"):
                    nn.init.normal_(param, mean=0.0, std=std)
        finally:
            torch.random.set_rng_state(after_shared_state)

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

    def _validate_segment_ids(
        self, segment_ids: torch.Tensor, input_ids: torch.Tensor
    ) -> None:
        if not isinstance(segment_ids, torch.Tensor):
            raise ValueError(
                f"segment_ids must be a torch.Tensor, got {type(segment_ids).__name__}"
            )
        if segment_ids.ndim != 2:
            raise ValueError(
                f"segment_ids must be 2D (B, T), got shape {tuple(segment_ids.shape)}"
            )
        if segment_ids.shape != input_ids.shape:
            raise ValueError(
                f"segment_ids shape {tuple(segment_ids.shape)} must match "
                f"input_ids shape {tuple(input_ids.shape)}"
            )
        if segment_ids.dtype not in _INT_DTYPES:
            raise ValueError(
                f"segment_ids must have an integer dtype, got {segment_ids.dtype}"
            )
        if segment_ids.device != input_ids.device:
            raise ValueError(
                f"segment_ids device {segment_ids.device} must match "
                f"input_ids device {input_ids.device}"
            )

    def forward_with_aux(
        self,
        input_ids: torch.Tensor,
        *,
        segment_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (logits, aux_loss).

        Optional ``segment_ids`` is an integer (B, T) tensor on the same device
        as ``input_ids``.  Equal ids may attend only causally; different ids
        (including padding id -1) cannot attend to each other.  When omitted
        the standard causal path is unchanged.  Full uncached sequences only.
        """
        self._validate_input_ids(input_ids)
        blocked_mask = None
        if segment_ids is not None:
            self._validate_segment_ids(segment_ids, input_ids)
            blocked_mask = scene_attention_mask(segment_ids)
        ids = input_ids.long() if input_ids.dtype != torch.long else input_ids
        x = self.tok_emb(ids)
        total_aux = torch.zeros((), dtype=torch.float32, device=x.device)
        for i, block in enumerate(self.blocks):
            x, aux = block.forward_with_aux(
                x,
                token_ids=ids,
                layer_idx=i,
                blocked_mask=blocked_mask,
            )
            total_aux = total_aux + aux
        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits.float(), total_aux

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        segment_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass returning logits; see ``forward_with_aux`` for segment_ids."""
        logits, _ = self.forward_with_aux(input_ids, segment_ids=segment_ids)
        return logits

    def allocate_kv_cache(self, batch_size: int = 1) -> KVCache:
        return KVCache(
            self.config.n_layers,
            batch_size,
            self.config.n_heads,
            self.config.context_length,
            self.config.head_dim,
        )

    def forward_with_cache(
        self, input_ids: torch.Tensor, kv_cache: KVCache
    ) -> torch.Tensor:
        if not isinstance(kv_cache, KVCache):
            raise ValueError(
                f"kv_cache must be a KVCache, got {type(kv_cache).__name__}"
            )
        if (
            kv_cache.n_layers != self.config.n_layers
            or kv_cache.n_heads != self.config.n_heads
            or kv_cache.head_dim != self.config.head_dim
            or kv_cache.max_seq_len != self.config.context_length
        ):
            raise ValueError("kv_cache geometry does not match model config")

        self._validate_input_ids(input_ids)
        if input_ids.shape[0] != kv_cache.batch_size:
            raise ValueError(
                f"batch size {input_ids.shape[0]} does not match "
                f"kv_cache.batch_size {kv_cache.batch_size}"
            )

        start_pos = kv_cache.seq_len
        if (
            isinstance(start_pos, bool)
            or not isinstance(start_pos, int)
            or not 0 <= start_pos <= kv_cache.max_seq_len
        ):
            raise ValueError(f"invalid kv_cache.seq_len {start_pos!r}")
        T = input_ids.shape[1]
        if start_pos + T > self.config.context_length:
            raise ValueError(
                f"sequence length {start_pos} + {T} exceeds "
                f"context_length {self.config.context_length}"
            )

        ids = input_ids.long() if input_ids.dtype != torch.long else input_ids
        x = self.tok_emb(ids)
        for i, block in enumerate(self.blocks):
            x, _ = block.forward_with_aux(
                x,
                token_ids=ids,
                kv_cache=kv_cache,
                layer_idx=i,
                start_pos=start_pos,
            )
        x = self.norm_f(x)
        logits = self.lm_head(x)
        kv_cache.seq_len = start_pos + T
        return logits.float()

    @staticmethod
    def _next_token(
        logits: torch.Tensor,
        temperature: float,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        if temperature == 0.0:
            return logits.argmax(dim=-1, keepdim=True)
        logits64 = logits.double()
        scaled = (logits64 - logits64.max(dim=-1, keepdim=True).values) / float(temperature)
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=generator)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        eos_id: int | None = None,
        generator: torch.Generator | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be an int >= 0, got {max_new_tokens!r}")
        temp_error = f"temperature must be a finite real number >= 0, got {temperature!r}"
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError(temp_error)
        try:
            temp_value = float(temperature)
        except OverflowError:
            raise ValueError(temp_error) from None
        if not math.isfinite(temp_value) or not (temperature >= 0.0):
            raise ValueError(temp_error)

        self._validate_input_ids(input_ids)
        out = input_ids.long().clone()
        if max_new_tokens == 0:
            return out

        if use_cache:
            T = out.shape[1]
            if T + max_new_tokens > self.config.context_length:
                raise ValueError(
                    "use_cache=True requires T + max_new_tokens <= context_length "
                    f"({T} + {max_new_tokens} > {self.config.context_length})"
                )
            kv_cache = self.allocate_kv_cache(batch_size=out.shape[0])
            logits = self.forward_with_cache(out, kv_cache)[:, -1, :]
            finished = torch.zeros(out.shape[0], dtype=torch.bool, device=out.device)
            for step in range(max_new_tokens):
                next_ids = self._next_token(logits, temperature, generator)
                out = torch.cat((out, next_ids), dim=1)
                if eos_id is not None:
                    finished |= next_ids.squeeze(-1) == eos_id
                    if bool(finished.all()):
                        break
                if step + 1 < max_new_tokens:
                    logits = self.forward_with_cache(next_ids, kv_cache)[:, -1, :]
            return out

        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for _ in range(max_new_tokens):
            window = out[:, -self.config.context_length :]
            logits = self.forward(window)[:, -1, :]  # (B, vocab), float32
            next_ids = self._next_token(logits, temperature, generator)
            out = torch.cat((out, next_ids), dim=1)

            if eos_id is not None:
                finished |= next_ids.squeeze(-1) == eos_id
                if bool(finished.all()):
                    break

        return out
