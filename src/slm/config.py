"""Model geometry, validation, and parameter counting for the cooking SLM.

This module is pure Python (no torch import) so configs and parameter counts
can be inspected instantly on any machine.

Architecture assumptions baked into the parameter formulas (see plan 1.2):
  * decoder-only causal Transformer, pre-norm RMSNorm, no biases anywhere
  * RoPE positions (no positional embedding table)
  * GELU FFN; dense FFN layers or routed expert layers
  * tied input embedding / output LM head
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# Routing rules we compare (plan 1.3).
RouterType = Literal["learned", "hash", "random"]
ROUTER_TYPES: tuple[RouterType, ...] = ("learned", "hash", "random")


def _require_int(
    name: str,
    value: object,
    lo: int | None = None,
    hi: int | None = None,
) -> None:
    """Reject bools and non-ints first, then optional inclusive bounds (SPEC P5)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")


@dataclass
class ModelConfig:
    """Geometry of one causal-transformer variant.

    Required knobs pick the variant; the rest default to the shared trunk
    width (d_model=256, 8 heads x 32 head_dim, context 256, vocab 12000).
    """

    n_layers: int                      # number of Transformer blocks
    ffn_hidden: int                    # dense FFN hidden width (d_model -> ffn_hidden -> d_model)

    vocab_size: int = 12000
    context_length: int = 256
    d_model: int = 256                 # residual stream / embedding width
    n_heads: int = 8
    head_dim: int = 32                 # n_heads * head_dim must equal d_model
    dropout: float = 0.0

    # Routed-FFN settings. Empty routed_layers means every layer uses dense FFN.
    routed_layers: tuple[int, ...] = ()  # 0-based indices of FFN layers replaced by routed experts
    n_experts: int = 0                   # K: experts stored per routed layer
    top_k: int = 0                       # experts activated per token per routed layer
    expert_hidden: int = 0               # hidden width of each expert FFN
    router_type: RouterType = "learned"

    def __post_init__(self) -> None:
        # (a) Field types first so structural checks never see non-ints.
        _require_int("n_layers", self.n_layers, 1, 128)
        _require_int("d_model", self.d_model, 1, 4096)
        _require_int("n_heads", self.n_heads, 1)
        _require_int("head_dim", self.head_dim, 1)
        _require_int("ffn_hidden", self.ffn_hidden, 1, 65536)
        _require_int("vocab_size", self.vocab_size, 1, 1_000_000)
        _require_int("context_length", self.context_length, 1, 65536)
        # Routing-shape fields are type-checked and non-negative always;
        # active routing bounds apply when routing is enabled.
        _require_int("n_experts", self.n_experts, 0)
        _require_int("top_k", self.top_k, 0)
        _require_int("expert_hidden", self.expert_hidden, 0)

        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim must be even for RoPE, got {self.head_dim}"
            )

        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)):
            raise ValueError(f"dropout must be a real number, got {self.dropout!r}")
        if not (0 <= self.dropout < 1):
            raise ValueError(f"dropout must satisfy 0 <= dropout < 1, got {self.dropout}")

        if self.router_type not in ROUTER_TYPES:
            raise ValueError(
                f"router_type must be one of {ROUTER_TYPES}, got {self.router_type!r}"
            )

        # Normalise to an immutable tuple so callers can pass a list by mistake.
        if self.routed_layers is None or isinstance(
            self.routed_layers, (str, bytes, bytearray)
        ):
            raise ValueError(
                f"routed_layers must be an iterable of ints, got {self.routed_layers!r}"
            )
        try:
            self.routed_layers = tuple(self.routed_layers)
        except TypeError as exc:
            raise ValueError(
                f"routed_layers must be an iterable of ints, got {self.routed_layers!r}"
            ) from exc
        for layer in self.routed_layers:
            if isinstance(layer, bool) or not isinstance(layer, int):
                raise ValueError(f"routed_layers elements must be ints, got {layer!r}")

        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads * head_dim ({self.n_heads} * {self.head_dim} = "
                f"{self.n_heads * self.head_dim}) must equal d_model ({self.d_model})"
            )

        seen: set[int] = set()
        for layer in self.routed_layers:
            if not 0 <= layer < self.n_layers:
                raise ValueError(
                    f"routed layer {layer} out of range for n_layers={self.n_layers}"
                )
            # Design rule: routing is middle-to-late only; the first two layers
            # stay dense so the trunk can form basic features before routing.
            if layer < 2:
                raise ValueError(
                    f"routed layer {layer} not allowed: layers 0 and 1 must stay dense "
                    "(routing is middle-to-late only)"
                )
            if layer in seen:
                raise ValueError(f"duplicate routed layer index {layer}")
            seen.add(layer)

        if self.routed_layers:
            if not 2 <= self.n_experts <= 256:
                raise ValueError(
                    "n_experts must satisfy 2 <= n_experts <= 256 when routing is "
                    f"enabled, got {self.n_experts}"
                )
            if not 2 <= self.top_k <= self.n_experts:
                raise ValueError(
                    f"top_k must satisfy 2 <= top_k <= n_experts ({self.n_experts}), "
                    f"got {self.top_k}"
                )
            if not 1 <= self.expert_hidden <= 65536:
                raise ValueError(
                    "expert_hidden must satisfy 1 <= expert_hidden <= 65536 when "
                    f"routing is enabled, got {self.expert_hidden}"
                )


# ---------------------------------------------------------------------------
# Named variant constructors (plan 1.2)
# ---------------------------------------------------------------------------


def dense_small() -> ModelConfig:
    """Dense-Small: L=6, ffn_hidden=1024, no routing (active-parameter reference)."""
    return ModelConfig(n_layers=6, ffn_hidden=1024)


def dense_large() -> ModelConfig:
    """Dense-Large: L=10, ffn_hidden=1024, no routing (total-parameter reference)."""
    return ModelConfig(n_layers=10, ffn_hidden=1024)


def routed(router_type: RouterType = "learned") -> ModelConfig:
    """Routed: L=6, layers 0-1 dense FFN, layers 2-5 routed (K=5 experts, top-2, hidden 512)."""
    return ModelConfig(
        n_layers=6,
        ffn_hidden=1024,
        routed_layers=(2, 3, 4, 5),
        n_experts=5,
        top_k=2,
        expert_hidden=512,
        router_type=router_type,
    )


# ---------------------------------------------------------------------------
# Parameter counting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParamCounts:
    """Parameter budget of a config.

    embedding counts the tied token embedding / LM head. non_embedding never
    includes it. active_non_embedding is the non-embedding subset touched per
    token in a forward pass (equals non_embedding for dense models; for routed
    models only top_k experts per routed layer plus the routers are active).
    """

    non_embedding: int
    embedding: int
    total: int
    active_non_embedding: int


def router_params(cfg: ModelConfig) -> int:
    """Gate parameters: one bias-free d_model x n_experts matrix per routed layer.

    Only ``router_type == "learned"`` carries trainable router weights;
    ``hash`` and ``random`` routers have zero parameters (plan §1.2/§1.3).
    """
    if not cfg.routed_layers or cfg.router_type != "learned":
        return 0
    return len(cfg.routed_layers) * cfg.d_model * cfg.n_experts


def count_params(cfg: ModelConfig) -> ParamCounts:
    """Count parameters from geometry (no hardcoded totals, no torch).

    With NO biases anywhere and tied embedding/LM head, the per-layer formulas are:
      * attention (q, k, v, o projections):        4 * d_model^2
      * RMSNorm (pre-attention + pre-FFN):          2 * d_model
      * dense FFN (up + down matrices, GELU):       2 * d_model * ffn_hidden
      * routed FFN (replaces the dense FFN on routed layers):
          router weights (learned only):           d_model * n_experts (0 for hash/random)
          stored expert parameters:                n_experts * 2 * d_model * expert_hidden
          active per token:                        top_k * 2 * d_model * expert_hidden
                                                   + router weights
    Global parameters:
      * final RMSNorm:                             d_model
      * tied embedding / LM head:                  vocab_size * d_model
        (reported as `embedding`; included in `total`, never in `non_embedding`)
    """
    d = cfg.d_model
    routed_set = set(cfg.routed_layers)

    non_embedding = 0      # all stored non-embedding parameters
    active = 0             # non-embedding parameters used per token

    for layer in range(cfg.n_layers):
        attention = 4 * d * d
        norms = 2 * d

        if layer in routed_set:
            router = d * cfg.n_experts if cfg.router_type == "learned" else 0
            stored_experts = cfg.n_experts * 2 * d * cfg.expert_hidden
            active_experts = cfg.top_k * 2 * d * cfg.expert_hidden
            non_embedding += attention + norms + router + stored_experts
            active += attention + norms + router + active_experts
        else:
            dense_ffn = 2 * d * cfg.ffn_hidden
            non_embedding += attention + norms + dense_ffn
            active += attention + norms + dense_ffn

    # Final RMSNorm before the LM head.
    non_embedding += d
    active += d

    # Tied token embedding / LM head.
    embedding = cfg.vocab_size * d
    return ParamCounts(
        non_embedding=non_embedding,
        embedding=embedding,
        total=non_embedding + embedding,
        active_non_embedding=active,
    )
