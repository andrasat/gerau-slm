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
      *,
      align_trailing_space: bool | None = None,
  ) -> dict[str, Any]: ...
  def evaluate_generative_qa(
      model: TransformerLM,
      tokenizer: Any,
      probes: Sequence[SyntheticEvalProbe],
      *,
      max_new_tokens: int = 32,
      align_trailing_space: bool | None = None,
  ) -> dict[str, Any]: ...
  def inspect_routing(
      model: TransformerLM,
      tokenizer: Any,
      probes: Sequence[SyntheticEvalProbe],
      *,
      align_trailing_space: bool | None = None,
  ) -> dict[str, Any]: ...
  def measure_expert_ablation(
      model: TransformerLM,
      examples: Sequence[EncodedExample],
      *,
      pad_id: int,
      batch_size: int = 8,
      max_batches: int | None = None,
  ) -> dict[str, Any]: ...
  def paired_bootstrap_ci(
      scores_a: Sequence[float | int | bool],
      scores_b: Sequence[float | int | bool] | None = None,
      *,
      n_resamples: int = 2000,
      ci: float = 0.95,
      seed: int = 0,
      cluster_ids: Sequence[Any] | None = None,
  ) -> dict[str, Any]: ...
  def summarize_across_seeds(per_seed_values: Sequence[float]) -> dict[str, float]: ...
  def cross_lingual_matrix(predictions: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]: ...
  def build_frozen_eval_manifest(
      synthetic_corpus: SyntheticCorpus,
      natural_eval_sets: dict[str, Sequence[Any]] | None = None,
      *,
      synthetic_dev_dishes_per_bucket: int = 0,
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
      lang_condition, exposure_bucket, and fact_type; predictions include lang_condition.
P4 (L2): Generative QA & routing inspection contract:
    - evaluate_generative_qa returns exact-match accuracy in [0, 1] and matching slices
      (supporting both SyntheticEvalProbe and NaturalEvalProbe with EN/ID quantity norm).
    - inspect_routing returns empty dict for dense models, and per-layer counts, entropy,
      effective_experts (overall, by eval_lang, and by fact_type) for routed models.
P5 (L2, Hypothesis): Paired bootstrap CI & cross-seed summary invariants:
    - paired_bootstrap_ci(scores_a, scores_b) preserves item pairing: identical paired
      sequences yield mean == 0.0, ci_low == 0.0, ci_high == 0.0 identically;
      cluster_ids bootstrap resamples clusters cleanly; deterministic in seed; ci_low <= mean <= ci_high.
    - summarize_across_seeds computes exact mean and sample SD (ddof=1 for n>=2, 0.0 for n==1).
P6 (L2 + L3): Cross-lingual matrix & frozen eval manifest determinism:
    - cross_lingual_matrix partitions predictions cleanly into "<lang_condition>-><eval_lang>".
    - build_frozen_eval_manifest produces deterministic SHA-256 hashes per split and overall.
P7 (L2): Expert-ablation diagnostic contract (Step 7, plan §1.3):
    - measure_expert_ablation returns empty dict for dense models; for routed models returns
      baseline_lm_loss and per-(layer, expert) delta_lm_loss, leaving all model parameters
      and model.training state bit-for-bit unchanged after return (restored in finally).
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings, strategies as st

from slm.config import ModelConfig
from slm.corpus import NaturalEvalProbe
from slm.data import SyntheticEvalProbe, SyntheticPools, generate_synthetic_corpus
from slm.eval import (
    bits_above_chance,
    build_frozen_eval_manifest,
    bytes_per_stored_fact,
    chance_floor,
    cross_lingual_matrix,
    evaluate_cloze,
    evaluate_generative_qa,
    inspect_routing,
    measure_expert_ablation,
    normalize_answer,
    paired_bootstrap_ci,
    summarize_across_seeds,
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
    # Decision D4 / review B8: unit synonyms, spacing, and °C folding.
    assert normalize_answer("180°C", lang="en") == "180 c"
    assert normalize_answer("180 °C", lang="id") == "180 c"
    assert normalize_answer("180 degrees C", lang="en") == "180 c"
    assert normalize_answer("200gr", lang="id") == "200 g"
    assert normalize_answer("200 gram", lang="id") == "200 g"
    assert normalize_answer("200 g", lang="en") == "200 g"
    assert normalize_answer("1.5 sendok teh", lang="id") == "1.5 sdt"
    assert normalize_answer("2 sendok makan", lang="id") == "2 sdm"
    assert normalize_answer("2 tablespoons", lang="en") == "2 tbsp"
    assert normalize_answer("25 min", lang="en") == "25 minutes"
    assert normalize_answer("25 mnt", lang="id") == "25 menit"
    # Idempotence on Unicode temperature & unit forms.
    for s, l in [("180°C", "en"), ("200gr", "id"), ("1.5 sendok teh", "id"), ("25 min", "en")]:
        once = normalize_answer(s, lang=l)
        assert normalize_answer(once, lang=l) == once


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


_MISSING = object()


class _RecordingTokenizer:
    """ByteTokenizer wrapper recording encode() calls for boundary checks."""

    def __init__(self, vocab_size: object = _MISSING) -> None:
        self._inner = ByteTokenizer()
        self.eos_id = self._inner.eos_id
        self.pad_id = self._inner.pad_id
        if vocab_size is not _MISSING:
            self.vocab_size = vocab_size
        self.encode_calls: list[tuple[str, bool]] = []

    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        self.encode_calls.append((text, add_eos))
        return self._inner.encode(text, add_bos=add_bos, add_eos=add_eos)

    def encode_raw(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        return self._inner.encode(text, add_bos=add_bos, add_eos=add_eos)

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        return self._inner.decode(ids, skip_special=skip_special)

    def prompts(self) -> list[str]:
        return [text for text, add_eos in self.encode_calls if not add_eos]

    def candidates(self) -> list[str]:
        return [text for text, add_eos in self.encode_calls if add_eos]


class _DummyModelConfig:
    context_length = 64


class _ScriptedModel:
    """Deterministic stand-in for TransformerLM.generate."""

    def __init__(self, tokenizer, outputs) -> None:
        self.config = _DummyModelConfig()
        self.training = True
        self._tokenizer = tokenizer
        self._outputs = list(outputs)
        self.prompts_seen: list[list[int]] = []

    def eval(self):
        self.training = False
        return self

    def train(self, mode: bool = True):
        self.training = bool(mode)
        return self

    def generate(
        self,
        prompt_tensor,
        *,
        max_new_tokens: int,
        temperature: float,
        eos_id: int,
        use_cache: bool,
    ):
        assert temperature == 0.0
        assert use_cache is True
        self.prompts_seen.append(prompt_tensor[0].tolist())
        encoder = getattr(self._tokenizer, "encode_raw", self._tokenizer.encode)
        new_ids = encoder(self._outputs.pop(0))[:max_new_tokens]
        return torch.cat(
            [prompt_tensor, torch.tensor([new_ids], dtype=torch.long)], dim=1
        )


def _tiny_model(vocab_size: int) -> TransformerLM:
    cfg = ModelConfig(
        n_layers=1,
        ffn_hidden=32,
        vocab_size=vocab_size,
        context_length=64,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    torch.manual_seed(0)
    return TransformerLM(cfg).eval()


def _natural_probe(
    dish_id: str,
    *,
    eval_lang: str,
    prompt: str,
    answer: str,
    fact_type: str = "ingredient_quantity",
) -> NaturalEvalProbe:
    return NaturalEvalProbe(
        dish_id=dish_id,
        family_id=f"family-{dish_id}",
        dish=f"Dish {dish_id}",
        split="dev_seen",
        eval_lang=eval_lang,
        fact_type=fact_type,
        subject="",
        prompt=prompt,
        answer=answer,
        normalized_answer=answer,
        lang_condition=eval_lang,
        exposure_bucket=0,
    )


def test_p4_natural_eval_probe_en_id_quantity_normalization():
    tok = _RecordingTokenizer(vocab_size=260)
    scripted = ["1,5 sdt", "1.000 ml", "1.500 tsp", "2 sdt"]
    model = _ScriptedModel(tok, scripted)
    probes = [
        _natural_probe(
            "d0",
            eval_lang="id",
            prompt="Berapa banyak gula? ",
            answer="1.5 sdt",
        ),
        _natural_probe(
            "d1",
            eval_lang="id",
            prompt="Berapa banyak air? ",
            answer="1000 ml",
        ),
        _natural_probe(
            "d2",
            eval_lang="en",
            prompt="How much salt? ",
            answer="1.5 tsp",
        ),
        _natural_probe(
            "d3",
            eval_lang="id",
            prompt="Berapa banyak garam? ",
            answer="1.5 sdt",
        ),
    ]
    res = evaluate_generative_qa(model, tok, probes, max_new_tokens=16)
    predictions = res["predictions"]
    assert [p["predicted"] for p in predictions] == scripted
    assert [p["expected"] for p in predictions] == [
        "1.5 sdt",
        "1000 ml",
        "1.5 tsp",
        "1.5 sdt",
    ]
    assert [p["correct"] for p in predictions] == [True, True, True, False]
    assert res["overall"] == {"correct": 3, "total": 4, "acc": 0.75}
    assert res["by_eval_lang"]["id"]["correct"] == 2
    assert res["by_eval_lang"]["en"]["correct"] == 1
    assert res["by_fact_type"]["ingredient_quantity"]["total"] == 4
    assert tok.prompts() == [probe.prompt[:-1] for probe in probes]


@pytest.mark.parametrize("bad", [1, 0, "true"])
def test_p3_p4_align_trailing_space_rejects_non_bool(bad):
    tok = _RecordingTokenizer(vocab_size=260)
    probe = SyntheticEvalProbe(
        0, "D0", "dev_seen", 1, "en", "en", "ingredient_a", "Q: ", "velbean"
    )
    pools = SyntheticPools(("velbean", "kormoss"), ("sanroot",), (20,), (160,))
    model = _ScriptedModel(tok, ["velbean"])
    with pytest.raises(ValueError):
        evaluate_generative_qa(
            model,
            tok,
            [probe],
            align_trailing_space=bad,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        evaluate_cloze(
            model,
            tok,
            [probe],
            pools,
            align_trailing_space=bad,  # type: ignore[arg-type]
        )


def test_p3_p4_qa_alignment_boundaries_and_vocab_size_default():
    probe_space = SyntheticEvalProbe(
        0, "D0", "dev_seen", 1, "en", "en", "ingredient_a", " ", "velbean"
    )
    probe_two = SyntheticEvalProbe(
        1, "D1", "dev_seen", 1, "en", "en", "ingredient_a", "Q:  ", "velbean"
    )

    tok = _RecordingTokenizer(vocab_size=260)
    model = _ScriptedModel(tok, ["velbean", "velbean"])
    res = evaluate_generative_qa(
        model, tok, [probe_space, probe_two], max_new_tokens=16
    )
    assert tok.prompts() == [" ", "Q: "]
    assert res["overall"]["acc"] == 1.0

    # Missing/non-int/bool/None vocab_size falls back to 259 (no auto-align).
    for vocab_size in (None, 259, True, _MISSING):
        tok_unaligned = _RecordingTokenizer(vocab_size)
        model_unaligned = _ScriptedModel(tok_unaligned, ["velbean"])
        evaluate_generative_qa(
            model_unaligned, tok_unaligned, [probe_two], max_new_tokens=16
        )
        assert tok_unaligned.prompts() == ["Q:  "]

    # Explicit override enables alignment even with a missing vocab_size.
    tok_force = _RecordingTokenizer(vocab_size=None)
    model_force = _ScriptedModel(tok_force, ["velbean"])
    evaluate_generative_qa(
        model_force,
        tok_force,
        [probe_two],
        max_new_tokens=16,
        align_trailing_space=True,
    )
    assert tok_force.prompts() == ["Q: "]


def test_p3_p4_cloze_alignment_boundaries_and_vocab_size_default():
    pools = SyntheticPools(
        ingredient_a=("velbean", "kormoss"),
        ingredient_b=("sanroot",),
        cook_times=(20,),
        temps_c=(160,),
    )
    probe_space = SyntheticEvalProbe(
        0, "D0", "dev_seen", 1, "en", "en", "ingredient_a", " ", "velbean"
    )
    probe_two = SyntheticEvalProbe(
        1, "D1", "dev_seen", 1, "en", "en", "ingredient_a", "Q:  ", "velbean"
    )
    model = _tiny_model(260)
    tok = _RecordingTokenizer(vocab_size=260)
    evaluate_cloze(model, tok, [probe_space, probe_two], pools)
    assert tok.prompts() == [" ", "Q: "]
    assert tok.candidates() == [
        "velbean",
        "kormoss",
        " velbean",
        " kormoss",
    ]

    tok_none = _RecordingTokenizer(vocab_size=None)
    evaluate_cloze(_tiny_model(259), tok_none, [probe_two], pools)
    assert tok_none.prompts() == ["Q:  "]
    assert tok_none.candidates() == ["velbean", "kormoss"]


def test_p3_p4_cloze_alignment_skips_mixed_candidate_prefixes():
    pools = SyntheticPools(
        ingredient_a=(" velbean", "kormoss"),
        ingredient_b=("sanroot",),
        cook_times=(20,),
        temps_c=(160,),
    )
    probe = SyntheticEvalProbe(
        0, "D0", "dev_seen", 1, "en", "en", "ingredient_a", "Q:  ", " velbean"
    )
    tok = _RecordingTokenizer(vocab_size=260)
    evaluate_cloze(_tiny_model(260), tok, [probe], pools)
    assert tok.prompts() == ["Q:  "]
    assert tok.candidates() == [" velbean", "kormoss"]


# ---------------------------------------------------------------------------
# P5 & P6 (Step 5): Paired bootstrap CI, cross-seed SD, cross-lingual & manifest
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    scores_a=st.lists(st.integers(min_value=0, max_value=1), min_size=5, max_size=50),
    seed=st.integers(min_value=0, max_value=500),
)
def test_p5_paired_bootstrap_pairing_and_bounds(scores_a: list[int], seed: int):
    # Paired diff against identical scores MUST have zero mean and zero CI width.
    diff_same = paired_bootstrap_ci(scores_a, scores_a, n_resamples=200, seed=seed)
    assert diff_same["mean"] == 0.0
    assert diff_same["ci_low"] == 0.0
    assert diff_same["ci_high"] == 0.0
    assert diff_same["half_width"] == 0.0

    # Single-model CI bounds.
    ci1 = paired_bootstrap_ci(scores_a, n_resamples=200, seed=seed)
    ci2 = paired_bootstrap_ci(scores_a, n_resamples=200, seed=seed)
    assert ci1 == ci2
    assert 0.0 <= ci1["ci_low"] <= ci1["mean"] <= ci1["ci_high"] <= 1.0

    # Cluster bootstrap over dish IDs (every 2 items share a cluster).
    clusters = [i // 2 for i in range(len(scores_a))]
    c_ci = paired_bootstrap_ci(scores_a, n_resamples=200, seed=seed, cluster_ids=clusters)
    assert 0.0 <= c_ci["ci_low"] <= c_ci["mean"] <= c_ci["ci_high"] <= 1.0
    assert c_ci["n_clusters"] == len(set(clusters))


def test_p5_summarize_across_seeds_and_validation():
    s1 = summarize_across_seeds([0.5])
    assert s1["n_seeds"] == 1 and s1["mean"] == 0.5 and s1["sd"] == 0.0

    s3 = summarize_across_seeds([0.2, 0.4, 0.6])
    assert s3["n_seeds"] == 3
    assert s3["mean"] == pytest.approx(0.4, rel=1e-12)
    assert s3["sd"] == pytest.approx(0.2, rel=1e-12)

    # Large finite floats where unscaled (x - mean)**2 would overflow float64.
    s_big = summarize_across_seeds([1e155, 0.0])
    assert s_big["mean"] == pytest.approx(0.5e155, rel=1e-9)
    assert s_big["sd"] == pytest.approx(math.sqrt(2.0) * 0.5e155, rel=1e-9)

    for fn, args, kw in [
        (paired_bootstrap_ci, ([],), {}),
        (paired_bootstrap_ci, ([0, 1], [0]), {}),
        (paired_bootstrap_ci, ([0, 1], None), {"n_resamples": 10}),
        (paired_bootstrap_ci, ([0, 1], None), {"ci": 1.0}),
        (summarize_across_seeds, ([],), {}),
    ]:
        with pytest.raises(ValueError):
            fn(*args, **kw)


def test_p6_cross_lingual_matrix_and_frozen_manifest():
    preds = [
        {"lang_condition": "en", "eval_lang": "en", "correct": True},
        {"lang_condition": "en", "eval_lang": "id", "correct": False},
        {"lang_condition": "id", "eval_lang": "en", "correct": False},
        {"lang_condition": "both", "eval_lang": "id", "correct": True},
    ]
    mat = cross_lingual_matrix(preds)
    assert mat["en->en"] == {"correct": 1, "total": 1, "acc": 1.0}
    assert mat["en->id"] == {"correct": 0, "total": 1, "acc": 0.0}
    assert mat["id->en"] == {"correct": 0, "total": 1, "acc": 0.0}
    assert mat["both->id"] == {"correct": 1, "total": 1, "acc": 1.0}

    corpus = generate_synthetic_corpus(seed=0)
    m1 = build_frozen_eval_manifest(corpus)
    m2 = build_frozen_eval_manifest(corpus)
    assert m1 == m2
    assert len(m1["manifest_sha256"]) == 64
    assert set(m1["synthetic"]) == {"dev_seen", "test_seen", "dev_unseen", "test_unseen"}
    assert all(m1["synthetic"][s]["count"] == 1600 for s in m1["synthetic"])


class _StubSyntheticCorpus:
    def __init__(self, eval_probes) -> None:
        self.eval_probes = eval_probes


def _synthetic_manifest_probe(
    dish_id: object,
    *,
    eval_lang: str = "en",
    fact_type: str = "ingredient",
    exposure_bucket: int = 1,
    lang_condition: str = "en",
    prompt: str = "Q? ",
    answer: str = "a",
) -> dict[str, object]:
    return {
        "dish_id": dish_id,
        "eval_lang": eval_lang,
        "fact_type": fact_type,
        "exposure_bucket": exposure_bucket,
        "lang_condition": lang_condition,
        "prompt": prompt,
        "answer": answer,
    }


_CROSS_LINGUAL_PRED_STRATEGY = st.fixed_dictionaries(
    {
        "lang_condition": st.sampled_from(["en", "id", "both"]),
        "eval_lang": st.sampled_from(["en", "id"]),
        "correct": st.booleans(),
    }
)


@TEST_SETTINGS
@given(preds=st.lists(_CROSS_LINGUAL_PRED_STRATEGY, min_size=0, max_size=50))
def test_p6_cross_lingual_matrix_property(preds):
    matrix = cross_lingual_matrix(preds)
    assert sum(cell["total"] for cell in matrix.values()) == len(preds)
    assert set(matrix) == {
        f"{pred['lang_condition']}->{pred['eval_lang']}" for pred in preds
    }
    for cell in matrix.values():
        assert set(cell) == {"correct", "total", "acc"}
        assert 0 <= cell["correct"] <= cell["total"]
        assert 0.0 <= cell["acc"] <= 1.0
        assert cell["acc"] == pytest.approx(
            cell["correct"] / cell["total"], rel=1e-12, abs=1e-15
        )


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "en->en",
        b"bytes",
        7,
        [None],
        [{}],
        [{"lang_condition": "en", "eval_lang": "en"}],
        [{"lang_condition": "", "eval_lang": "en", "correct": True}],
        [{"lang_condition": "en", "eval_lang": 1, "correct": True}],
        [{"lang_condition": "en", "eval_lang": "en", "correct": 1}],
        [{"lang_condition": "en", "eval_lang": "en", "correct": "true"}],
    ],
)
def test_p6_cross_lingual_matrix_rejects_invalid_inputs(bad):
    with pytest.raises(ValueError):
        cross_lingual_matrix(bad)


_MANIFEST_PROBE_STRATEGY = st.fixed_dictionaries(
    {
        "dish_id": st.integers(min_value=0, max_value=10_000),
        "eval_lang": st.sampled_from(["en", "id"]),
        "fact_type": st.sampled_from(["ingredient", "cook_time", "temp_c"]),
        "exposure_bucket": st.sampled_from([1, 2, 4, 8, 16, 32]),
        "lang_condition": st.sampled_from(["en", "id", "both"]),
        "prompt": st.text(
            alphabet=st.characters(min_codepoint=32, max_codepoint=126),
            max_size=30,
        ),
        "answer": st.text(
            alphabet=st.characters(min_codepoint=32, max_codepoint=126),
            max_size=20,
        ),
    }
)


@TEST_SETTINGS
@given(probes=st.lists(_MANIFEST_PROBE_STRATEGY, min_size=1, max_size=8))
def test_p6_frozen_manifest_order_invariance_property(probes):
    def manifest(records):
        return build_frozen_eval_manifest(
            _StubSyntheticCorpus({"dev_seen": records})
        )

    baseline = manifest(probes)
    reversed_manifest = manifest(list(reversed(probes)))
    rotated_manifest = manifest(probes[1:] + probes[:1])
    sorted_manifest = manifest(sorted(probes, key=lambda p: p["prompt"]))
    assert baseline == reversed_manifest == rotated_manifest == sorted_manifest
    assert baseline["synthetic"]["dev_seen"]["count"] == len(probes)
    assert len(baseline["synthetic"]["dev_seen"]["sha256"]) == 64
    assert len(baseline["manifest_sha256"]) == 64


def test_p6_frozen_manifest_natural_sets_and_split_order():
    synthetic = {
        "dev_seen": [_synthetic_manifest_probe(0), _synthetic_manifest_probe(1)],
        "test_seen": [_synthetic_manifest_probe(2, eval_lang="id")],
    }
    natural = {
        "dev_seen": [
            _natural_probe(
                "d0",
                eval_lang="en",
                prompt="How long? ",
                answer="20 minutes",
                fact_type="cook_time",
            ),
            _natural_probe(
                "d1",
                eval_lang="id",
                prompt="Berapa lama? ",
                answer="20 menit",
                fact_type="cook_time",
            ),
        ],
        "dev_unseen": [
            _natural_probe(
                "d2",
                eval_lang="en",
                prompt="How long? ",
                answer="30 minutes",
                fact_type="cook_time",
            )
        ],
    }
    m1 = build_frozen_eval_manifest(
        _StubSyntheticCorpus(synthetic), natural_eval_sets=natural
    )
    m2 = build_frozen_eval_manifest(
        _StubSyntheticCorpus(dict(reversed(list(synthetic.items())))),
        natural_eval_sets={
            split: list(reversed(probes))
            for split, probes in reversed(list(natural.items()))
        },
    )
    assert m1 == m2
    assert m1["synthetic_dev_dishes_per_bucket"] == 0
    assert set(m1["natural"]) == {"dev_seen", "dev_unseen"}
    assert m1["natural"]["dev_seen"]["count"] == 2
    assert m1["natural"]["dev_unseen"]["count"] == 1
    for section in (m1["synthetic"], m1["natural"]):
        for entry in section.values():
            assert len(entry["sha256"]) == 64
    without_natural = build_frozen_eval_manifest(_StubSyntheticCorpus(synthetic))
    assert without_natural["natural"] == {}
    assert without_natural["manifest_sha256"] != m1["manifest_sha256"]
    dev_per_bucket = build_frozen_eval_manifest(
        _StubSyntheticCorpus(synthetic), synthetic_dev_dishes_per_bucket=4
    )
    assert dev_per_bucket["synthetic_dev_dishes_per_bucket"] == 4
    assert dev_per_bucket["manifest_sha256"] != without_natural["manifest_sha256"]


def test_p6_frozen_manifest_validation_and_missing_fields():
    good_probe = _synthetic_manifest_probe(0)
    corpus = _StubSyntheticCorpus({"dev_seen": [good_probe]})

    for missing in ("dish_id", "answer", "prompt"):
        bad_probe = dict(good_probe)
        del bad_probe[missing]
        with pytest.raises(ValueError):
            build_frozen_eval_manifest(
                _StubSyntheticCorpus({"dev_seen": [bad_probe]})
            )

    class _PartialProbe:
        dish_id = 0

    with pytest.raises(ValueError):
        build_frozen_eval_manifest(
            _StubSyntheticCorpus({"dev_seen": [_PartialProbe()]})
        )

    bad_natural = {
        "dev_seen": [
            {
                "dish_id": "d0",
                "family_id": "f0",
                "eval_lang": "en",
                "fact_type": "cook_time",
                "subject": "",
                "prompt": "How long? ",
            }
        ]
    }
    with pytest.raises(ValueError):
        build_frozen_eval_manifest(corpus, natural_eval_sets=bad_natural)

    for bad_corpus in (
        object(),
        _StubSyntheticCorpus({}),
        _StubSyntheticCorpus([]),
        _StubSyntheticCorpus({"dev_seen": "not-probes"}),
    ):
        with pytest.raises(ValueError):
            build_frozen_eval_manifest(bad_corpus)
    with pytest.raises(ValueError):
        build_frozen_eval_manifest(corpus, natural_eval_sets=[])
    with pytest.raises(ValueError):
        build_frozen_eval_manifest(corpus, synthetic_dev_dishes_per_bucket=-1)
    with pytest.raises(ValueError):
        build_frozen_eval_manifest(corpus, synthetic_dev_dishes_per_bucket=True)


def test_p6_frozen_manifest_rejects_non_json_fields():
    bad_synth = _synthetic_manifest_probe(0)
    bad_synth["prompt"] = object()
    with pytest.raises(ValueError):
        build_frozen_eval_manifest(
            _StubSyntheticCorpus({"dev_seen": [bad_synth]})
        )

    bad_synth_set = _synthetic_manifest_probe(0)
    bad_synth_set["answer"] = {1, 2}
    with pytest.raises(ValueError):
        build_frozen_eval_manifest(
            _StubSyntheticCorpus({"dev_seen": [bad_synth_set]})
        )

    bad_natural = {
        "dev_seen": [
            {
                "dish_id": "d0",
                "family_id": "f0",
                "eval_lang": "en",
                "fact_type": "cook_time",
                "subject": "",
                "prompt": "How long? ",
                "normalized_answer": object(),
            }
        ]
    }
    with pytest.raises(ValueError):
        build_frozen_eval_manifest(
            _StubSyntheticCorpus({"dev_seen": [_synthetic_manifest_probe(0)]}),
            natural_eval_sets=bad_natural,
        )


def test_p3_p4_bpe_trailing_space_alignment_equivalence():
    from pathlib import Path
    from slm.tokenizer import ByteBPETokenizer

    tok_path = Path("data/processed/tokenizer.json")
    if not tok_path.is_file():
        pytest.skip("locked BPE tokenizer not present")
    bpe = ByteBPETokenizer.load(tok_path)
    pools = SyntheticPools(
        ingredient_a=("velbean", "korgrain", "tarherb"),
        ingredient_b=("sanroot", "dunpod", "rusbark"),
        cook_times=(20, 35, 50),
        temps_c=(160, 180, 200),
    )
    probes = (
        SyntheticEvalProbe(0, "Kale", "dev_seen", 1, "en", "en", "ingredient_a", "Q: A in Kale? ", "velbean"),
        SyntheticEvalProbe(1, "Kelm", "dev_seen", 4, "id", "id", "temp_c", "T: Suhu Kelm: ", "180 C"),
    )
    cfg = ModelConfig(
        n_layers=1,
        ffn_hidden=32,
        vocab_size=bpe.vocab_size,
        context_length=64,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    model = TransformerLM(cfg)
    model.eval()
    res = evaluate_cloze(model, bpe, probes, pools)
    for probe, pred in zip(probes, res["predictions"]):
        p_aligned = probe.prompt.rstrip(" ")
        cands = pools.answer_strings(probe.fact_type, probe.eval_lang)
        best_c = max(
            cands,
            key=lambda c: sum(
                float(
                    F.log_softmax(
                        model(torch.tensor([bpe.encode(p_aligned) + bpe.encode(" " + c, add_eos=True)], dtype=torch.long)[:, :-1])[0],
                        dim=-1,
                    )[len(bpe.encode(p_aligned)) - 1 + j, tid].item()
                )
                for j, tid in enumerate(bpe.encode(" " + c, add_eos=True))
            ),
        )
        assert pred["predicted"] == best_c

    gen_res = evaluate_generative_qa(model, bpe, probes, max_new_tokens=4)
    assert len(gen_res["predictions"]) == 2


# ---------------------------------------------------------------------------
# P7 (Step 7): inspect_routing topic distribution & non-mutating expert ablation
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    router_type=st.sampled_from(["dense", "learned", "hash", "random"]),
    seed=st.integers(0, 100),
)
def test_p7_inspect_routing_fact_type_and_expert_ablation(router_type: str, seed: int):
    from slm.data import encode_qa_pair

    tok = ByteTokenizer()
    if router_type == "dense":
        cfg = ModelConfig(
            n_layers=3, ffn_hidden=32, vocab_size=tok.vocab_size,
            context_length=32, d_model=16, n_heads=2, head_dim=8,
        )
    else:
        cfg = ModelConfig(
            n_layers=3, ffn_hidden=32, vocab_size=tok.vocab_size,
            context_length=32, d_model=16, n_heads=2, head_dim=8,
            routed_layers=(2,), n_experts=4, top_k=2, expert_hidden=16,
            router_type=router_type,
        )
    torch.manual_seed(seed)
    model = TransformerLM(cfg)
    probes = (
        SyntheticEvalProbe(0, "Kale", "dev_seen", 1, "en", "en", "ingredient_a", "Q: A? ", "velbean"),
        SyntheticEvalProbe(1, "Kelm", "dev_seen", 4, "id", "id", "temp_c", "T: S? ", "180 C"),
    )
    examples = [encode_qa_pair(p.prompt, p.answer, tok, max_length=32) for p in probes]

    r_stats = inspect_routing(model, tok, probes)
    before_params = [p.detach().clone() for p in model.parameters()]
    before_gen_states = [
        block.ffn.router._gen.get_state().clone()
        for block in model.blocks
        if hasattr(block.ffn, "router") and hasattr(block.ffn.router, "_gen")
    ]
    model.train()
    ablation = measure_expert_ablation(model, examples, pad_id=tok.pad_id, batch_size=2)
    ablation_repeat = measure_expert_ablation(model, examples, pad_id=tok.pad_id, batch_size=2)
    assert model.training is True
    assert ablation == ablation_repeat
    for before, after in zip(before_params, model.parameters()):
        assert torch.equal(before, after)
    after_gen_states = [
        block.ffn.router._gen.get_state()
        for block in model.blocks
        if hasattr(block.ffn, "router") and hasattr(block.ffn.router, "_gen")
    ]
    for before_g, after_g in zip(before_gen_states, after_gen_states):
        assert torch.equal(before_g, after_g)

    if router_type == "dense":
        assert r_stats == {}
        assert ablation == {}
    else:
        assert "by_fact_type" in r_stats
        assert set(r_stats["by_fact_type"]) == {"ingredient_a", "temp_c"}
        assert "layer_2" in r_stats["by_fact_type"]["ingredient_a"]
        assert "baseline_lm_loss" in ablation
        assert "layers" in ablation
        assert "layer_2" in ablation["layers"]
        experts = ablation["layers"]["layer_2"]
        assert len(experts) == 4
        for e in range(4):
            entry = experts[str(e)]
            assert math.isfinite(entry["ablated_lm_loss"])
            assert entry["delta_lm_loss"] == pytest.approx(
                entry["ablated_lm_loss"] - ablation["baseline_lm_loss"], rel=1e-9, abs=1e-12
            )


def test_p7_validation_even_on_dense_and_generator_examples():
    from slm.data import encode_qa_pair

    tok = ByteTokenizer()
    dense_cfg = ModelConfig(
        n_layers=3, ffn_hidden=32, vocab_size=tok.vocab_size,
        context_length=32, d_model=16, n_heads=2, head_dim=8,
    )
    routed_cfg = ModelConfig(
        n_layers=3, ffn_hidden=32, vocab_size=tok.vocab_size,
        context_length=32, d_model=16, n_heads=2, head_dim=8,
        routed_layers=(2,), n_experts=3, top_k=2, expert_hidden=16, router_type="learned",
    )
    dense = TransformerLM(dense_cfg)
    routed_m = TransformerLM(routed_cfg)
    probes = (SyntheticEvalProbe(0, "Kale", "dev_seen", 1, "en", "en", "ingredient_a", "Q: A? ", "velbean"),)
    ex = encode_qa_pair(probes[0].prompt, probes[0].answer, tok, max_length=32)

    with pytest.raises(ValueError):
        inspect_routing(dense, tok, [])
    with pytest.raises(ValueError):
        inspect_routing(dense, tok, probes, align_trailing_space=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        measure_expert_ablation(dense, [], pad_id=tok.pad_id)
    with pytest.raises(ValueError):
        measure_expert_ablation(dense, [ex], pad_id=tok.pad_id, batch_size=0)

    # Generator input works cleanly without exhausting between baseline and ablated passes.
    ab = measure_expert_ablation(routed_m, (x for x in [ex]), pad_id=tok.pad_id, batch_size=1)
    assert len(ab["layers"]["layer_2"]) == 3


def test_p7_random_router_ablation_restores_state_on_exception(monkeypatch):
    """Review A2: RandomRouter._gen and expert weights restore even if evaluation raises."""
    import slm.eval as eval_mod
    from slm.data import encode_qa_pair

    tok = ByteTokenizer()
    cfg = ModelConfig(
        n_layers=3, ffn_hidden=32, vocab_size=tok.vocab_size,
        context_length=32, d_model=16, n_heads=2, head_dim=8,
        routed_layers=(2,), n_experts=3, top_k=2, expert_hidden=16,
        router_type="random",
    )
    torch.manual_seed(0)
    model = TransformerLM(cfg, router_seed=11)
    ex = encode_qa_pair("Q: A? ", "velbean", tok, max_length=32)
    before_gen = model.blocks[2].ffn.router._gen.get_state().clone()
    before_w = model.blocks[2].ffn.w_down.data.clone()

    calls = {"n": 0}
    orig_eval = eval_mod.evaluate_lm_loss

    def boom(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected failure")
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(eval_mod, "evaluate_lm_loss", boom)
    model.train()
    with pytest.raises(RuntimeError, match="injected failure"):
        measure_expert_ablation(model, [ex], pad_id=tok.pad_id, batch_size=1)

    assert model.training is True
    assert torch.equal(model.blocks[2].ffn.router._gen.get_state(), before_gen)
    assert torch.equal(model.blocks[2].ffn.w_down.data, before_w)


def test_p8_prior_adjusted_metrics_plausibility_and_routing_crosstab():
    """SPEC-NAT-GOLD-1: prior-adjusted/long-tail metrics, plausibility screen, routing cross-tab."""
    from slm.eval import compute_prior_adjusted_metrics, screen_answer_plausibility

    # Simulate a "1 cup" prior-guessing model on EN ingredient_quantity.
    preds = [
        {"dish_id": f"d{i}", "eval_lang": "en", "fact_type": "ingredient_quantity",
         "expected": "1 cup" if i < 12 else f"{i} g", "predicted": "1 cup", "correct": i < 12}
        for i in range(25)
    ] + [
        {"dish_id": f"i{i}", "eval_lang": "id", "fact_type": "cook_time",
         "expected": "30 menit" if i < 10 else f"{20 + i} menit",
         "predicted": "30 menit" if i < 5 else "45 menit",
         "correct": i < 5}
        for i in range(20)
    ]
    prior = compute_prior_adjusted_metrics(preds, top_k_frequent=2, min_macro_slice_n=20)
    en_slice = prior["by_lang_and_fact_type"]["en:ingredient_quantity"]
    assert en_slice["majority_answer"] == "1 cup"
    assert en_slice["top1_predicted"] == "1 cup"
    assert en_slice["top1_predicted_share"] == pytest.approx(1.0)
    assert en_slice["lift_over_majority"] == pytest.approx(0.0)
    assert prior["long_tail"]["acc"] == pytest.approx(0.0)
    assert prior["balanced_macro"]["slices_included"] == 2

    # Plausibility screen flags impossible temp, zero qty, and 1125 sdt artifact.
    plaus = screen_answer_plausibility(
        [
            {"dish_id": "a", "eval_lang": "id", "fact_type": "ingredient_quantity", "predicted": "1125 sdt"},
            {"dish_id": "b", "eval_lang": "en", "fact_type": "temp_c", "predicted": "10 C"},
            {"dish_id": "c", "eval_lang": "en", "fact_type": "temp_c", "predicted": "180 C"},
            {"dish_id": "d", "eval_lang": "id", "fact_type": "cook_time", "predicted": "0 menit"},
        ],
        field="predicted",
    )
    assert plaus["flagged_count"] == 3
    assert "above_max_sdt" in plaus["by_reason"]
    assert "below_min_c" in plaus["by_reason"]
    assert "nonpositive_menit" in plaus["by_reason"]

    # Routing inspect_routing includes (eval_lang, fact_type) cross-tab.
    tok = ByteTokenizer()
    cfg = ModelConfig(
        n_layers=3, ffn_hidden=32, vocab_size=tok.vocab_size,
        context_length=32, d_model=16, n_heads=2, head_dim=8,
        routed_layers=(2,), n_experts=3, top_k=2, expert_hidden=16,
        router_type="learned",
    )
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    probes = (
        SyntheticEvalProbe(0, "Kale", "dev_seen", 1, "en", "en", "ingredient_a", "Q: A? ", "velbean"),
        SyntheticEvalProbe(1, "Kelm", "dev_seen", 4, "id", "id", "temp_c", "T: S? ", "180 C"),
    )
    r = inspect_routing(model, tok, probes)
    assert set(r["by_lang_and_fact_type"]) == {"en:ingredient_a", "id:temp_c"}


def test_t4b_h1_h2_m4_reference_firewall_b2_decimal_and_plausibility():
    """T4b H1 external reference firewall, H2 B2 decimal prediction preservation, M4 plausibility."""
    from slm.eval import compute_prior_adjusted_metrics, screen_answer_plausibility
    from slm.rag import _normalize_for_match, contains_normalized_answer

    # H1: reference_predictions must never fall back to fitting on eval recs.
    ref = [
        {"eval_lang": "en", "fact_type": "ingredient_quantity", "expected": "1 cup"}
        for _ in range(10)
    ]
    eval_recs = [
        {"eval_lang": "en", "fact_type": "ingredient_quantity", "expected": "2 cup", "predicted": "2 cup", "correct": True},
        {"eval_lang": "id", "fact_type": "origin_region", "expected": "Jawa", "predicted": "Jawa", "correct": True},
    ]
    res = compute_prior_adjusted_metrics(
        eval_recs, reference_predictions=ref, min_macro_slice_n=1
    )
    assert res["by_lang_and_fact_type"]["en:ingredient_quantity"]["majority_answer"] == "1 cup"
    assert res["by_lang_and_fact_type"]["en:ingredient_quantity"]["reference_slice_missing"] is False
    id_slice = res["by_lang_and_fact_type"]["id:origin_region"]
    assert id_slice["majority_answer"] is None
    assert id_slice["lift_over_majority"] is None
    assert id_slice["reference_slice_missing"] is True

    # L2: reject str/bytes for reference_predictions and tolerate None values.
    with pytest.raises(ValueError):
        compute_prior_adjusted_metrics(eval_recs, reference_predictions="bad")
    res_none = compute_prior_adjusted_metrics(
        [{"eval_lang": "en", "fact_type": "ingredient_quantity", "expected": None, "predicted": None, "correct": False}],
        min_macro_slice_n=1,
    )
    assert res_none["total"] == 1
    assert "included_slices" in res_none["balanced_macro"]
    assert "lift_over_majority" in res_none["balanced_macro"]

    # H2: B2 decimal preservation in RAG matching (lang="id": "1.125 sdt" must NOT become "1125 sdt").
    assert _normalize_for_match("1.125 sdt", "id", is_answer=True) == "1.125 sdt"
    chunk_norm = _normalize_for_match("Tambahkan 1 1/8 sendok teh garam.", "id")
    assert contains_normalized_answer(chunk_norm, _normalize_for_match("1.125 sdt", "id", is_answer=True))

    # M4: "1 c" (cup) on ingredient_quantity must NOT be flagged as below_min_c,
    # "180 -200 C" must NOT be flagged as negative temp, and Indonesian units are screened.
    plaus = screen_answer_plausibility(
        [
            {"dish_id": "1", "eval_lang": "en", "fact_type": "ingredient_quantity", "predicted": "1 c"},
            {"dish_id": "2", "eval_lang": "en", "fact_type": "temp_c", "predicted": "180 -200 C"},
            {"dish_id": "3", "eval_lang": "id", "fact_type": "ingredient_quantity", "predicted": "250 butir"},
            {"dish_id": "4", "eval_lang": "en", "fact_type": "temp_c", "predicted": "10 degrees celsius"},
        ],
        field="predicted",
    )
    assert plaus["flagged_count"] == 2
    assert "above_max_butir" in plaus["by_reason"]
    assert "below_min_c" in plaus["by_reason"]
    flagged_ids = {s["dish_id"] for s in plaus["samples"]}
    assert flagged_ids == {"3", "4"}


@given(
    n_correct=st.integers(min_value=0, max_value=20),
    n_wrong=st.integers(min_value=0, max_value=20),
)
@settings(max_examples=40, deadline=None)
def test_p9_prior_adjusted_metrics_invariants_l2(n_correct: int, n_wrong: int):
    """L2 Hypothesis property: prior-adjusted counts, bounds, and lift identity."""
    from slm.eval import compute_prior_adjusted_metrics

    total = n_correct + n_wrong
    if total == 0:
        return
    preds = [
        {
            "eval_lang": "en",
            "fact_type": "ingredient_quantity",
            "expected": "1 cup",
            "predicted": "1 cup" if i < n_correct else "2 cup",
            "correct": i < n_correct,
        }
        for i in range(total)
    ]
    res = compute_prior_adjusted_metrics(preds, min_macro_slice_n=1)
    assert res["total"] == total
    assert 0.0 <= res["overall_acc"] <= 1.0
    assert 0.0 <= res["overall_majority_baseline_acc"] <= 1.0
    assert res["overall_lift_over_majority"] == pytest.approx(
        res["overall_acc"] - res["overall_majority_baseline_acc"]
    )

