"""SPEC — slm.data (Step 1 tiny synthetic overfit/copy dataset)
Verification levels per plan §1.7.

Required public interface (`src/slm/data.py`):
  @dataclass(frozen=True)
  class EncodedExample:
    input_ids: tuple[int, ...]
    target_ids: tuple[int, ...]

  @dataclass(frozen=True)
  class EvalProbe:
    dish: str
    lang: str        # "en" or "id"
    fact_type: str   # "ingredient", "cook_time", or "temp_c"
    prompt: str
    answer: str

  @dataclass(frozen=True)
  class CopyDataset:
    train_examples: tuple[EncodedExample, ...]
    eval_pairs: tuple[tuple[str, str], ...]      # (prompt, expected_answer)
    train_targets: frozenset[str]

  @dataclass(frozen=True)
  class OverfitDataset:
    train_examples: tuple[EncodedExample, ...]
    eval_probes: tuple[EvalProbe, ...]
    dishes: tuple[str, ...]
    train_prompts: frozenset[str]

  def encode_lm_text(text: str, tokenizer: ByteTokenizer, max_length: int) -> EncodedExample: ...
  def encode_qa_pair(prompt: str, answer: str, tokenizer: ByteTokenizer, max_length: int) -> EncodedExample: ...
  def make_copy_dataset(
      tokenizer: ByteTokenizer,
      *,
      n_train: int = 256,
      n_eval: int = 32,
      min_len: int = 6,
      max_len: int = 12,
      seed: int = 0,
      max_length: int = 64,
  ) -> CopyDataset: ...
  def make_overfit_fact_dataset(
      tokenizer: ByteTokenizer,
      *,
      n_dishes: int = 16,
      seed: int = 0,
      max_length: int = 128,
  ) -> OverfitDataset: ...
  def collate_batch(
      examples: Sequence[EncodedExample],
      *,
      pad_id: int,
      max_length: int | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]: ...

Properties:
P1 (L2, Hypothesis + L3 per-run check over generated sets): Split & template-paraphrase disjointness:
    - In OverfitDataset: every EvalProbe.prompt is NOT in train_prompts, AND every
      decoded QA prompt from train_examples differs from every eval probe prompt (no
      relying on metadata alone).
    - In CopyDataset: every eval expected_answer is NOT in train_targets, AND differs from
      every decoded answer in train_examples; all eval answers are distinct from each other.
P2 (L2, Hypothesis): Determinism: identical arguments (including seed) yield identical datasets.
P3 (L2, Hypothesis): Masking, alignment, length, and padding invariants:
    - encode_qa_pair produces len(input_ids) == len(target_ids) <= max_length;
      first (len(encode(prompt)) - 1) targets equal -100; remaining targets equal
      encode(answer, add_eos=True) (no -100 in answer slice); at least 1 unmasked target.
    - encode_lm_text produces len(input_ids) == len(target_ids) <= max_length and zero -100s.
    - collate_batch produces int64 tensors (B, L) where L == max(len(ex.input_ids)) <= max_length,
      padded positions have input_ids == pad_id and target_ids == -100.
P4 (L2, Hypothesis + L1 validation checks): Dish/fact coverage and validation:
    - L2 Hypothesis: make_overfit_fact_dataset produces exactly n_dishes distinct dish names and
      6 * n_dishes eval probes (2 langs x 3 fact_types per dish).
    - L1 pinned checks: invalid parameters (n_dishes < 1, n_train < 1, n_eval < 1, min_len < 1,
      max_len < min_len, max_length too small, empty prompt/answer in encode_qa_pair, empty
      examples in collate_batch) raise ValueError.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings, strategies as st

from slm.data import (
    CopyDataset,
    EncodedExample,
    EvalProbe,
    OverfitDataset,
    collate_batch,
    encode_lm_text,
    encode_qa_pair,
    make_copy_dataset,
    make_overfit_fact_dataset,
)
from slm.tokenizer import ByteTokenizer

TEST_SETTINGS = settings(derandomize=True, max_examples=30, deadline=None)
NONEMPTY_ASCII = st.text(
    alphabet=st.characters(min_codepoint=32, max_codepoint=126),
    min_size=1,
    max_size=30,
)


# ---------------------------------------------------------------------------
# P1 & P2 (L2, Hypothesis): Disjointness (verified by decoding tokens) & determinism
# ---------------------------------------------------------------------------


def _decoded_qa_prompts(examples, tok: ByteTokenizer) -> set[str]:
    prompts: set[str] = set()
    for ex in examples:
        if -100 in ex.target_ids:
            first_unmasked = next(i for i, t in enumerate(ex.target_ids) if t != -100)
            prompts.add(tok.decode(ex.input_ids[: first_unmasked + 1]))
    return prompts


def _decoded_qa_answers(examples, tok: ByteTokenizer) -> set[str]:
    answers: set[str] = set()
    for ex in examples:
        first_unmasked = next(i for i, t in enumerate(ex.target_ids) if t != -100)
        answers.add(tok.decode(ex.target_ids[first_unmasked:], skip_special=True))
    return answers


@TEST_SETTINGS
@given(
    n_dishes=st.integers(min_value=1, max_value=20),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_p1_p2_overfit_dataset_disjoint_and_deterministic(n_dishes: int, seed: int):
    tok = ByteTokenizer()
    ds1 = make_overfit_fact_dataset(tok, n_dishes=n_dishes, seed=seed, max_length=128)
    ds2 = make_overfit_fact_dataset(tok, n_dishes=n_dishes, seed=seed, max_length=128)
    assert isinstance(ds1, OverfitDataset)
    assert ds1 == ds2

    assert len(ds1.dishes) == n_dishes
    assert len(set(ds1.dishes)) == n_dishes
    assert len(ds1.eval_probes) == 6 * n_dishes

    # Held-out paraphrase invariant: verified via both metadata and decoded token prefixes.
    decoded_prompts = _decoded_qa_prompts(ds1.train_examples, tok)
    assert decoded_prompts == ds1.train_prompts
    for probe in ds1.eval_probes:
        assert isinstance(probe, EvalProbe)
        assert probe.prompt not in ds1.train_prompts
        assert probe.prompt not in decoded_prompts


@TEST_SETTINGS
@given(
    n_train=st.integers(min_value=1, max_value=40),
    n_eval=st.integers(min_value=1, max_value=20),
    min_len=st.integers(min_value=2, max_value=6),
    span=st.integers(min_value=0, max_value=6),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_p1_p2_copy_dataset_disjoint_and_deterministic(
    n_train: int, n_eval: int, min_len: int, span: int, seed: int
):
    tok = ByteTokenizer()
    max_len = min_len + span
    ds1 = make_copy_dataset(
        tok, n_train=n_train, n_eval=n_eval, min_len=min_len, max_len=max_len, seed=seed, max_length=64
    )
    ds2 = make_copy_dataset(
        tok, n_train=n_train, n_eval=n_eval, min_len=min_len, max_len=max_len, seed=seed, max_length=64
    )
    assert isinstance(ds1, CopyDataset)
    assert ds1 == ds2
    assert len(ds1.train_examples) == n_train
    assert len(ds1.eval_pairs) == n_eval

    decoded_train_answers = _decoded_qa_answers(ds1.train_examples, tok)
    assert decoded_train_answers == ds1.train_targets
    eval_answers = [ans for _, ans in ds1.eval_pairs]
    assert len(set(eval_answers)) == n_eval
    assert set(eval_answers).isdisjoint(ds1.train_targets)
    assert set(eval_answers).isdisjoint(decoded_train_answers)


# ---------------------------------------------------------------------------
# P3 (L2): Masking, alignment, and collate_batch invariants
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(prompt=NONEMPTY_ASCII, answer=NONEMPTY_ASCII)
def test_p3_encode_qa_pair_alignment_and_masking(prompt: str, answer: str):
    tok = ByteTokenizer()
    ex = encode_qa_pair(prompt, answer, tok, max_length=128)
    assert isinstance(ex, EncodedExample)
    p_ids = tok.encode(prompt)
    a_ids = tok.encode(answer, add_eos=True)

    assert len(ex.input_ids) == len(ex.target_ids) == len(p_ids) + len(a_ids) - 1
    assert len(ex.input_ids) <= 128

    prefix_len = len(p_ids) - 1
    assert all(t == -100 for t in ex.target_ids[:prefix_len])
    assert list(ex.target_ids[prefix_len:]) == a_ids
    assert any(t != -100 for t in ex.target_ids)


@TEST_SETTINGS
@given(text=NONEMPTY_ASCII)
def test_p3_encode_lm_text_no_mask(text: str):
    tok = ByteTokenizer()
    ex = encode_lm_text(text, tok, max_length=128)
    ids = tok.encode(text, add_eos=True)
    assert list(ex.input_ids) == ids[:-1]
    assert list(ex.target_ids) == ids[1:]
    assert all(t != -100 for t in ex.target_ids)


@TEST_SETTINGS
@given(
    pairs=st.lists(st.tuples(NONEMPTY_ASCII, NONEMPTY_ASCII), min_size=1, max_size=6)
)
def test_p3_collate_batch_padding_and_shapes(pairs):
    tok = ByteTokenizer()
    examples = [encode_qa_pair(p, a, tok, max_length=128) for p, a in pairs]
    max_len = max(len(ex.input_ids) for ex in examples)
    x, y = collate_batch(examples, pad_id=tok.pad_id, max_length=128)

    assert x.dtype == torch.long and y.dtype == torch.long
    assert x.shape == (len(examples), max_len)
    assert y.shape == (len(examples), max_len)
    for i, ex in enumerate(examples):
        n = len(ex.input_ids)
        assert x[i, :n].tolist() == list(ex.input_ids)
        assert y[i, :n].tolist() == list(ex.target_ids)
        assert (x[i, n:] == tok.pad_id).all()
        assert (y[i, n:] == -100).all()


# ---------------------------------------------------------------------------
# P4 (L2): Validation and coverage
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(n_dishes=st.integers(min_value=1, max_value=24))
def test_p4_overfit_coverage(n_dishes: int):
    tok = ByteTokenizer()
    ds = make_overfit_fact_dataset(tok, n_dishes=n_dishes, seed=0, max_length=128)
    assert len(ds.dishes) == n_dishes
    assert len(ds.eval_probes) == 6 * n_dishes
    triples = {(p.dish, p.lang, p.fact_type) for p in ds.eval_probes}
    assert len(triples) == 6 * n_dishes
    for ex in ds.train_examples:
        assert 1 <= len(ex.input_ids) <= 128
        assert any(t != -100 for t in ex.target_ids)


def test_p4_invalid_arguments_raise_value_error():
    tok = ByteTokenizer()
    with pytest.raises(ValueError):
        encode_qa_pair("", "ans", tok, max_length=32)
    with pytest.raises(ValueError):
        encode_qa_pair("q", "", tok, max_length=32)
    with pytest.raises(ValueError):
        encode_qa_pair("long prompt", "long answer", tok, max_length=4)
    with pytest.raises(ValueError):
        encode_lm_text("", tok, max_length=32)
    with pytest.raises(ValueError):
        make_overfit_fact_dataset(tok, n_dishes=0)
    with pytest.raises(ValueError):
        make_copy_dataset(tok, n_train=0)
    with pytest.raises(ValueError):
        make_copy_dataset(tok, min_len=8, max_len=4)
    with pytest.raises(ValueError):
        collate_batch([], pad_id=tok.pad_id)
    ex = encode_qa_pair("abc", "def", tok, max_length=32)
    with pytest.raises(ValueError):
        collate_batch([ex], pad_id=tok.pad_id, max_length=2)
