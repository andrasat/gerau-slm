"""SPEC — slm.eval (Step 3 cloze/log-prob scoring, QA eval, metrics, routing inspection)
Verification levels per plan §1.7.

Required public interface (`src/slm/eval.py`):
  def normalize_answer(text: str, *, lang: str = "en") -> str: ...
  def chance_floor(pool_size: int) -> float: ...
  def bits_above_chance(acc: float, chance: float) -> float: ...
  def bytes_per_stored_fact(non_embedding_bytes: int, n_facts: int) -> float: ...
  def evaluate_cloze(
      model: TransformerLM,
      tokenizer: Any,
      probes: Sequence[SyntheticEvalProbe],
      pools: SyntheticPools,
  ) -> dict[str, Any]: ...
  def evaluate_generative_qa(
      model: TransformerLM,
      tokenizer: Any,
      probes: Sequence[SyntheticEvalProbe],
      *,
      max_new_tokens: int = 32,
  ) -> dict[str, Any]: ...
  def inspect_routing(
      model: TransformerLM,
      tokenizer: Any,
      probes: Sequence[SyntheticEvalProbe],
  ) -> dict[str, Any]: ...

Properties:
P1 (L2, Hypothesis): normalize_answer idempotence & whitespace/case/punctuation stripping:
    - normalize_answer(normalize_answer(s, lang=l), lang=l) == normalize_answer(s, lang=l).
    - Lowercases, collapses runs of whitespace, strips trailing punctuation [. , ; : ! ?].
P2 (L3 + L2): chance_floor, bits_above_chance, bytes_per_stored_fact exact math:
    - Hand-computed oracle cases: acc == chance -> 0.0 bits; acc == 1.0 -> log2(1/chance) bits;
      acc < chance -> 0.0 bits (clamped).
    - Invalid inputs (pool_size < 1, chance outside (0, 1), acc outside [0, 1],
      n_facts < 1, non_embedding_bytes < 0) raise ValueError.
P3 (L2, Hypothesis): Cloze scoring contract & brute-force equivalence:
    - Fast cached prefix scoring in evaluate_cloze selects the exact same candidate as
      brute-force full-forward log P(cand + <eos> | prompt) on small probes.
    - Returns accuracy in [0, 1], bits_above_chance, and breakdowns by eval_lang,
      lang_condition, exposure_bucket, and fact_type.
P4 (L2): Generative QA & routing inspection contract:
    - evaluate_generative_qa returns exact-match accuracy in [0, 1] and matching slices.
    - inspect_routing returns empty dict for dense models, and per-layer counts, entropy,
      effective_experts (overall and by eval_lang) for routed models.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings, strategies as st

from slm.config import ModelConfig
from slm.data import SyntheticEvalProbe, SyntheticPools
from slm.eval import (
    bits_above_chance,
    bytes_per_stored_fact,
    chance_floor,
    evaluate_cloze,
    evaluate_generative_qa,
    inspect_routing,
    normalize_answer,
)
from slm.model import TransformerLM
from slm.tokenizer import ByteTokenizer

TEST_SETTINGS = settings(derandomize=True, max_examples=25, deadline=None)


# ---------------------------------------------------------------------------
# P1 (L2): Answer normalization idempotence
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    text=st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126), max_size=40),
    lang=st.sampled_from(["en", "id"]),
)
def test_p1_normalize_answer_idempotent(text: str, lang: str):
    n1 = normalize_answer(text, lang=lang)
    n2 = normalize_answer(n1, lang=lang)
    assert n1 == n2
    assert n1 == n1.lower()
    assert "  " not in n1


def test_p1_normalize_answer_examples():
    assert normalize_answer("  VelFruit.  ", lang="en") == "velfruit"
    assert normalize_answer("195   C!", lang="id") == "195 c"
    assert normalize_answer("25 menit,", lang="id") == "25 menit"


# ---------------------------------------------------------------------------
# P2 (L3 + L2): Chance, bits above chance, bytes per stored fact
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    pool_size=st.integers(min_value=2, max_value=200),
    acc=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_p2_chance_and_bits_property(pool_size: int, acc: float):
    c = chance_floor(pool_size)
    assert c == pytest.approx(1.0 / pool_size, rel=1e-12)
    b = bits_above_chance(acc, c)
    assert 0.0 <= b <= math.log2(pool_size) + 1e-12
    if acc <= c:
        assert b == 0.0


@pytest.mark.parametrize(
    "pool_size,acc,expected_bits",
    [
        (32, 1.0 / 32.0, 0.0),
        (32, 0.0, 0.0),
        (32, 1.0, 5.0),
        (64, 1.0, 6.0),
        (4, 0.625, 1.0),  # (0.625 - 0.25) / 0.75 * log2(4) = 0.5 * 2 = 1.0
    ],
)
def test_p2_chance_and_bits_oracle(pool_size: int, acc: float, expected_bits: float):
    c = chance_floor(pool_size)
    assert c == pytest.approx(1.0 / pool_size, rel=1e-12)
    assert bits_above_chance(acc, c) == pytest.approx(expected_bits, rel=1e-9, abs=1e-12)


def test_p2_bytes_per_fact_and_validation():
    assert bytes_per_stored_fact(1000, 250) == pytest.approx(4.0)
    for fn, args in [
        (chance_floor, (0,)),
        (chance_floor, (True,)),
        (bits_above_chance, (-0.1, 0.5)),
        (bits_above_chance, (1.1, 0.5)),
        (bits_above_chance, (0.5, 0.0)),
        (bits_above_chance, (0.5, 1.0)),
        (bytes_per_stored_fact, (-1, 10)),
        (bytes_per_stored_fact, (100, 0)),
        (chance_floor, (10**400,)),
        (bits_above_chance, (10**400, 0.5)),
        (bits_above_chance, (0.5, 10**400)),
        (bytes_per_stored_fact, (10**400, 1)),
    ]:
        with pytest.raises(ValueError):
            fn(*args)

    # Tiny subnormal chance stays finite (no 1.0 / chance overflow).
    tiny_bits = bits_above_chance(1.0, 1e-320)
    assert math.isfinite(tiny_bits) and tiny_bits > 1000.0


# ---------------------------------------------------------------------------
# P3 & P4 (L2/L1): Cloze equivalence, generative QA, routing inspection
# ---------------------------------------------------------------------------


def _brute_force_cloze_best(
    model: TransformerLM, tok: ByteTokenizer, prompt: str, cands: tuple[str, ...]
) -> str:
    p_ids = tok.encode(prompt)
    best_cand = cands[0]
    best_lp = float("-inf")
    with torch.no_grad():
        for cand in cands:
            c_ids = tok.encode(cand, add_eos=True)
            seq = torch.tensor([p_ids + c_ids], dtype=torch.long)
            logits = model(seq[:, :-1])
            log_probs = F.log_softmax(logits[0], dim=-1)
            start = len(p_ids) - 1
            lp = sum(float(log_probs[start + j, tok_id].item()) for j, tok_id in enumerate(c_ids))
            if lp > best_lp:
                best_lp = lp
                best_cand = cand
    return best_cand


def test_p3_p4_cloze_matches_brute_force_and_inspect_routing():
    tok = ByteTokenizer()
    pools = SyntheticPools(
        ingredient_a=("velbean", "kormoss", "tarherb"),
        ingredient_b=("sanroot", "dunpod", "rusbark"),
        cook_times=(20, 35, 50),
        temps_c=(160, 180, 200),
    )
    probes = (
        SyntheticEvalProbe(0, "Zora", "dev_seen", 1, "en", "en", "ingredient_a", "Q: A in Zora? ", "velbean"),
        SyntheticEvalProbe(1, "Kelm", "dev_seen", 4, "id", "id", "temp_c", "T: Suhu Kelm? ", "180 C"),
    )

    routed_cfg = ModelConfig(
        n_layers=3,
        ffn_hidden=32,
        vocab_size=tok.vocab_size,
        context_length=64,
        d_model=16,
        n_heads=2,
        head_dim=8,
        routed_layers=(2,),
        n_experts=4,
        top_k=2,
        expert_hidden=16,
        router_type="learned",
    )
    torch.manual_seed(0)
    model = TransformerLM(routed_cfg).eval()

    cloze_res = evaluate_cloze(model, tok, probes, pools)
    assert 0.0 <= cloze_res["overall"]["acc"] <= 1.0
    assert cloze_res["overall"]["total"] == 2
    assert set(cloze_res["by_eval_lang"]) == {"en", "id"}
    assert set(cloze_res["by_exposure"]) == {"1", "4"}

    for p, pred in zip(probes, cloze_res["predictions"]):
        oracle = _brute_force_cloze_best(model, tok, p.prompt, pools.answer_strings(p.fact_type, p.eval_lang))
        assert pred["predicted"] == oracle

    qa_res = evaluate_generative_qa(model, tok, probes, max_new_tokens=16)
    assert qa_res["overall"]["total"] == 2
    assert 0.0 <= qa_res["overall"]["acc"] <= 1.0

    r_stats = inspect_routing(model, tok, probes)
    assert "layer_2" in r_stats["overall"]
    assert 1.0 <= r_stats["overall"]["layer_2"]["effective_experts"] <= 4.0 + 1e-5
    assert set(r_stats["by_eval_lang"]) == {"en", "id"}

    dense_cfg = ModelConfig(
        n_layers=2,
        ffn_hidden=32,
        vocab_size=tok.vocab_size,
        context_length=64,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    dense_m = TransformerLM(dense_cfg).eval()
    assert inspect_routing(dense_m, tok, probes) == {}

    # 1-candidate pool (chance == 1.0) must not crash evaluate_cloze (bits_above_chance == 0.0).
    trivial_pools = SyntheticPools(("only",), ("bb", "cc"), (20, 30), (160, 170))
    trivial_probe = SyntheticEvalProbe(0, "D", "dev_seen", 1, "en", "en", "ingredient_a", "P ", "only")
    res_trivial = evaluate_cloze(dense_m, tok, [trivial_probe], trivial_pools)
    assert res_trivial["overall"]["acc"] == 1.0
    assert res_trivial["overall"]["bits_above_chance"] == 0.0

    # Hook cleanup on error inside inspect_routing.
    too_long = SyntheticEvalProbe(0, "D", "dev_seen", 1, "en", "en", "ingredient_a", "x" * 100, "velbean")
    with pytest.raises(ValueError):
        inspect_routing(model, tok, [too_long])
    assert len(model.blocks[2].ffn._forward_hooks) == 0


@TEST_SETTINGS
@given(
    mode=st.sampled_from(["dense", "learned", "hash"]),
    seed=st.integers(min_value=0, max_value=500),
)
def test_p3_p4_cloze_variable_length_property(mode: str, seed: int):
    tok = ByteTokenizer()
    # Variable-length candidates exercise tail_in padding in cached cloze scoring.
    pools = SyntheticPools(
        ingredient_a=("a", "longer_ing_a", "mid"),
        ingredient_b=("bb", "spice_xyz", "z"),
        cook_times=(9, 15, 100),
        temps_c=(95, 180),
    )
    probes = (
        SyntheticEvalProbe(0, "D0", "dev_seen", 1, "en", "en", "ingredient_a", "Q: A in D0? ", "mid"),
        SyntheticEvalProbe(1, "D1", "dev_seen", 4, "id", "id", "cook_time", "T: Lama D1? ", "15 menit"),
    )
    if mode == "dense":
        cfg = ModelConfig(
            n_layers=2, ffn_hidden=32, vocab_size=tok.vocab_size, context_length=48,
            d_model=16, n_heads=2, head_dim=8,
        )
    else:
        cfg = ModelConfig(
            n_layers=3, ffn_hidden=32, vocab_size=tok.vocab_size, context_length=48,
            d_model=16, n_heads=2, head_dim=8,
            routed_layers=(2,), n_experts=4, top_k=2, expert_hidden=16, router_type=mode,
        )
    torch.manual_seed(seed)
    m = TransformerLM(cfg, router_salt=seed).eval()
    res = evaluate_cloze(m, tok, probes, pools)
    for p, pred in zip(probes, res["predictions"]):
        oracle = _brute_force_cloze_best(m, tok, p.prompt, pools.answer_strings(p.fact_type, p.eval_lang))
        assert pred["predicted"] == oracle
    qa = evaluate_generative_qa(m, tok, probes, max_new_tokens=8)
    assert qa["overall"]["total"] == 2
    if mode != "dense":
        r_stats = inspect_routing(m, tok, probes)
        assert "layer_2" in r_stats["overall"]
