"""SPEC — slm.data (Step 1 overfit/copy + Step 3 Section-2 synthetic corpus & packing)
Verification levels per plan §1.7.

Required public interface (`src/slm/data.py`):
  # --- Step 1 (preserved) ---
  EncodedExample, EvalProbe, CopyDataset, OverfitDataset,
  encode_lm_text, encode_qa_pair(..., align_trailing_space: bool | None = None),
  make_copy_dataset, make_overfit_fact_dataset, collate_batch

  # --- Step 3 (Section 2 synthetic controlled bilingual task + packing) ---
  EXPOSURE_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
  LANG_CONDITIONS: tuple[str, ...] = ("en", "id", "both")
  SYNTHETIC_SPLITS: tuple[str, ...] = ("train_sft", "dev_seen", "test_seen", "dev_unseen", "test_unseen")

  @dataclass(frozen=True) class SyntheticPools:
    ingredient_a: tuple[str, ...]
    ingredient_b: tuple[str, ...]
    cook_times: tuple[int, ...]
    temps_c: tuple[int, ...]
    def chance_floor(self) -> dict[str, float]: ...
    def answer_strings(self, fact_type: str, lang: str) -> tuple[str, ...]: ...

  @dataclass(frozen=True) class SyntheticDish:
    dish_id: int
    name: str
    split: str
    exposure_bucket: int
    lang_condition: str
    ingredient_a: str
    amount_a: str
    ingredient_b: str
    amount_b: str
    cook_time: int
    temp_c: int

  @dataclass(frozen=True) class SyntheticEvalProbe:
    dish_id: int
    dish: str
    split: str
    exposure_bucket: int
    lang_condition: str
    eval_lang: str
    fact_type: str
    prompt: str
    answer: str

  @dataclass(frozen=True) class SyntheticCorpus:
    dishes: tuple[SyntheticDish, ...]
    pools: SyntheticPools
    pretrain_docs: tuple[tuple[int, str, str], ...]     # (dish_id, lang, text)
    filler_docs: tuple[tuple[str, str], ...]            # (lang, text)
    sft_pairs: tuple[tuple[int, str, str, str], ...]    # (dish_id, lang, prompt, answer)
    eval_probes: dict[str, tuple[SyntheticEvalProbe, ...]]
    template_families: dict[str, tuple[str, ...]]
    config_hash: str

  def generate_synthetic_corpus(*, seed: int = 0) -> SyntheticCorpus: ...
  def pack_sequences(
      token_streams: Sequence[Sequence[int]],
      *,
      context_length: int,
      eos_id: int,
  ) -> tuple[EncodedExample, ...]: ...
  def build_pretrain_dataset(
      corpus: SyntheticCorpus,
      tokenizer: Any,
      *,
      context_length: int = 256,
      token_budget: int = 4_000_000,
      seed: int = 0,
  ) -> tuple[tuple[EncodedExample, ...], dict[str, Any]]: ...

Properties:
P1–P4: (Step 1 properties, preserved intact.)
P5 (L3, exhaustive over all 1,600 dishes): 3-way split disjointness & coverage:
    - 1,600 distinct dishes/names: train_sft=800, dev_seen=200, test_seen=200,
      dev_unseen=200, test_unseen=200.
    - pretrain_docs contains ONLY dish_ids from {train_sft, dev_seen, test_seen} (zero unseen).
    - sft_pairs contains ONLY dish_ids from train_sft (zero seen-only, zero unseen).
    - eval_probes[split] has 200 * 4 * 2 = 1,600 probes for every eval split.
P6 (L3, exhaustive over all 1,200 pretraining dishes): Exposure & language condition accounting:
    - Every bucket in {1, 2, 4, 8, 16, 32} has exactly 200 pretraining dishes.
    - Realized occurrence count per dish in pretrain_docs == exposure_bucket (if "en"/"id")
      or 2 * exposure_bucket (if "both"), with matching realized languages.
P7 (L3, exhaustive): Template-family holdout disjointness & filler decontamination:
    - Template families (pretrain, sft, dev, test) are pairwise disjoint.
    - No eval probe prompt (or its template) appears in sft_pairs or pretrain_docs.
    - filler_docs contains zero synthetic dish names and zero pool ingredient names.
P8 (L3 + L2): Independence & determinism:
    - Pairwise attribute association across the 1,600 dishes is near zero (Pearson |r| < 0.10
      for numeric attributes; bias-corrected Cramer's V < 0.10 for all attribute pairs).
    - Identical seed produces identical SyntheticCorpus and config_hash.
P9 (L3 + L2): Sequence packing & exact 4M-token accounting:
    - pack_sequences produces exact context_length sequences with zero -100 masks.
    - build_pretrain_dataset(..., context_length=256, token_budget=4_000_000) returns
      15,625 sequences totaling exactly 4,000,000 input tokens and 4,000,000 target tokens,
      with realized fact_bearing_tokens + filler_tokens accounting recorded.
    - Fact-bearing documents and filler documents are shuffled/interleaved throughout the
      packed stream (both first half and second half of packed sequences contain fact-bearing
      tokens, avoiding catastrophic forgetting in a pure-filler tail).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st

from slm.data import (
    EXPOSURE_BUCKETS,
    LANG_CONDITIONS,
    SYNTHETIC_SPLITS,
    CopyDataset,
    EncodedExample,
    EvalProbe,
    OverfitDataset,
    SyntheticCorpus,
    build_pretrain_dataset,
    collate_batch,
    encode_lm_text,
    encode_qa_pair,
    generate_synthetic_corpus,
    make_copy_dataset,
    make_overfit_fact_dataset,
    pack_sequences,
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


def test_p3_encode_qa_pair_bpe_trailing_space_alignment():
    from pathlib import Path
    from slm.tokenizer import ByteBPETokenizer

    tok_path = Path("data/processed/tokenizer.json")
    if not tok_path.is_file():
        pytest.skip("locked BPE tokenizer not present")
    bpe = ByteBPETokenizer.load(tok_path)
    prompt = "Give the ingredient A used for Kale: "
    answer = "velgrain"
    ex = encode_qa_pair(prompt, answer, bpe, max_length=64)
    expected_p = bpe.encode("Give the ingredient A used for Kale:")
    expected_a = bpe.encode(" velgrain", add_eos=True)
    assert list(ex.input_ids) == expected_p + expected_a[:-1]
    assert list(ex.target_ids[len(expected_p) - 1 :]) == expected_a
    # Full concatenated text matches pretraining BPE tokenization without isolated trailing space.
    assert list(ex.input_ids) == bpe.encode(prompt + answer)

    # Explicit opt-out preserves raw boundary.
    ex_raw = encode_qa_pair(prompt, answer, bpe, max_length=64, align_trailing_space=False)
    assert list(ex_raw.input_ids) == bpe.encode(prompt) + bpe.encode(answer, add_eos=True)[:-1]


_MISSING = object()


class _StubTokenizer:
    """ByteTokenizer wrapper with a configurable (or absent) vocab_size."""

    def __init__(self, vocab_size: object = _MISSING) -> None:
        self._inner = ByteTokenizer()
        self.eos_id = self._inner.eos_id
        if vocab_size is not _MISSING:
            self.vocab_size = vocab_size

    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        return self._inner.encode(text, add_bos=add_bos, add_eos=add_eos)


def test_p3_encode_qa_pair_alignment_adversarial():
    tok = _StubTokenizer()
    for bad in (1, 0, "true"):
        with pytest.raises(ValueError):
            encode_qa_pair(
                "Q: ",
                "velbean",
                tok,
                max_length=64,
                align_trailing_space=bad,  # type: ignore[arg-type]
            )

    aligned = _StubTokenizer(vocab_size=260)

    def target_boundary(ex: EncodedExample) -> int:
        return next(i for i, t in enumerate(ex.target_ids) if t != -100)

    # Whitespace-only prompt is not stripped to empty.
    ex_space = encode_qa_pair(" ", "velbean", aligned, max_length=64)
    assert list(ex_space.input_ids) == aligned.encode(" ") + aligned.encode(
        "velbean", add_eos=True
    )[:-1]
    assert target_boundary(ex_space) == 0

    # Multiple trailing spaces: peel only one space.
    ex_two = encode_qa_pair("Q:  ", "velbean", aligned, max_length=64)
    p_ids = aligned.encode("Q: ")
    a_ids = aligned.encode(" velbean", add_eos=True)
    assert list(ex_two.input_ids) == p_ids + a_ids[:-1]
    assert list(ex_two.target_ids) == [-100] * (len(p_ids) - 1) + a_ids

    # Leading-space answer: no shift or double space.
    ex_lead = encode_qa_pair("Q: ", " velbean", aligned, max_length=64)
    p_ids = aligned.encode("Q: ")
    a_ids = aligned.encode(" velbean", add_eos=True)
    assert list(ex_lead.input_ids) == p_ids + a_ids[:-1]
    assert list(ex_lead.target_ids) == [-100] * (len(p_ids) - 1) + a_ids


def test_p3_align_trailing_space_vocab_size_defaults():
    prompt, answer = "Q: ", "velbean"
    tok = ByteTokenizer()
    unaligned_targets = [-100] * (len(tok.encode(prompt)) - 1) + tok.encode(
        answer, add_eos=True
    )
    aligned_targets = [-100] * (len(tok.encode(prompt[:-1])) - 1) + tok.encode(
        " " + answer, add_eos=True
    )
    assert unaligned_targets != aligned_targets

    for vocab_size in (_MISSING, None, 259, True):
        ex = encode_qa_pair(prompt, answer, _StubTokenizer(vocab_size), max_length=64)
        assert list(ex.target_ids) == unaligned_targets

    ex = encode_qa_pair(prompt, answer, _StubTokenizer(260), max_length=64)
    assert list(ex.target_ids) == aligned_targets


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


# ---------------------------------------------------------------------------
# P5–P9 (Step 3, Section 2 synthetic corpus & packing)
# ---------------------------------------------------------------------------


def test_p5_p6_p7_p8_synthetic_corpus_invariants():
    corpus = generate_synthetic_corpus(seed=0)
    assert isinstance(corpus, SyntheticCorpus)
    assert corpus == generate_synthetic_corpus(seed=0)

    # P5: 1,600 distinct dishes and 3-way split coverage.
    assert len(corpus.dishes) == 1600
    assert len({d.dish_id for d in corpus.dishes}) == 1600
    assert len({d.name for d in corpus.dishes}) == 1600
    by_split = Counter(d.split for d in corpus.dishes)
    assert dict(by_split) == {
        "train_sft": 800,
        "dev_seen": 200,
        "test_seen": 200,
        "dev_unseen": 200,
        "test_unseen": 200,
    }
    dish_by_id = {d.dish_id: d for d in corpus.dishes}

    pretrain_ids = {did for did, _, _ in corpus.pretrain_docs}
    assert all(dish_by_id[did].split in {"train_sft", "dev_seen", "test_seen"} for did in pretrain_ids)
    assert not any(dish_by_id[did].split in {"dev_unseen", "test_unseen"} for did in pretrain_ids)

    sft_ids = {did for did, _, _, _ in corpus.sft_pairs}
    assert all(dish_by_id[did].split == "train_sft" for did in sft_ids)
    assert len(sft_ids) == 800

    for split_name in ("dev_seen", "test_seen", "dev_unseen", "test_unseen"):
        probes = corpus.eval_probes[split_name]
        assert len(probes) == 1600
        assert all(p.split == split_name for p in probes)
        assert all(dish_by_id[p.dish_id].split == split_name for p in probes)

    # P6: Exposure buckets (200 per bucket) and exact per-dish pretraining realization counts.
    pretrain_dishes = [d for d in corpus.dishes if d.split in {"train_sft", "dev_seen", "test_seen"}]
    assert len(pretrain_dishes) == 1200
    bucket_counts = Counter(d.exposure_bucket for d in pretrain_dishes)
    assert {b: bucket_counts[b] for b in EXPOSURE_BUCKETS} == {b: 200 for b in EXPOSURE_BUCKETS}

    doc_langs_by_dish: dict[int, list[str]] = {d.dish_id: [] for d in corpus.dishes}
    for did, lang, _ in corpus.pretrain_docs:
        doc_langs_by_dish[did].append(lang)

    for d in corpus.dishes:
        langs = doc_langs_by_dish[d.dish_id]
        if d.split in {"dev_unseen", "test_unseen"}:
            assert d.exposure_bucket == 0
            assert langs == []
        else:
            if d.lang_condition == "both":
                assert Counter(langs) == {"en": d.exposure_bucket, "id": d.exposure_bucket}
            else:
                assert Counter(langs) == {d.lang_condition: d.exposure_bucket}

    # P7: Template-family holdout disjointness & filler decontamination.
    families = corpus.template_families
    for a, b in [
        ("pretrain", "sft"),
        ("pretrain", "dev"),
        ("pretrain", "test"),
        ("sft", "dev"),
        ("sft", "test"),
        ("dev", "test"),
    ]:
        assert set(families[a]).isdisjoint(families[b]), f"template overlap between {a} and {b}"

    sft_prompts = {prompt for _, _, prompt, _ in corpus.sft_pairs}
    pretrain_texts = {text for _, _, text in corpus.pretrain_docs}
    for split_name, probes in corpus.eval_probes.items():
        eval_prompts = {p.prompt for p in probes}
        assert eval_prompts.isdisjoint(sft_prompts), f"{split_name} prompt leaked into SFT"
        assert eval_prompts.isdisjoint(pretrain_texts)

    forbidden_tokens = {d.name.lower() for d in corpus.dishes} | {
        x.lower() for x in (*corpus.pools.ingredient_a, *corpus.pools.ingredient_b)
    }
    for _, ftext in corpus.filler_docs:
        low = ftext.lower()
        for tok_word in forbidden_tokens:
            assert tok_word not in low, f"filler leaked entity {tok_word!r}"

    # P8: Independence check across all 1,600 dishes.
    cook_times = np.array([d.cook_time for d in corpus.dishes], dtype=np.float64)
    temps_c = np.array([d.temp_c for d in corpus.dishes], dtype=np.float64)
    corr = float(np.corrcoef(cook_times, temps_c)[0, 1])
    assert abs(corr) < 0.10

    def bias_corrected_cramers_v(xs: list[str | int], ys: list[str | int]) -> float:
        x_vals = sorted(set(xs))
        y_vals = sorted(set(ys))
        x_idx = {v: i for i, v in enumerate(x_vals)}
        y_idx = {v: i for i, v in enumerate(y_vals)}
        table = np.zeros((len(x_vals), len(y_vals)), dtype=np.float64)
        for xv, yv in zip(xs, ys):
            table[x_idx[xv], y_idx[yv]] += 1.0
        n = table.sum()
        row_s = table.sum(axis=1, keepdims=True)
        col_s = table.sum(axis=0, keepdims=True)
        expected = (row_s @ col_s) / n
        chi2 = float(((table - expected) ** 2 / np.maximum(expected, 1e-12)).sum())
        phi2 = chi2 / n
        r, c = len(x_vals), len(y_vals)
        phi2_corr = max(0.0, phi2 - ((r - 1) * (c - 1)) / (n - 1))
        r_corr = r - ((r - 1) ** 2) / (n - 1)
        c_corr = c - ((c - 1) ** 2) / (n - 1)
        return float(np.sqrt(phi2_corr / min(r_corr - 1, c_corr - 1)))

    ing_a = [d.ingredient_a for d in corpus.dishes]
    ing_b = [d.ingredient_b for d in corpus.dishes]
    cook_list = [d.cook_time for d in corpus.dishes]
    temp_list = [d.temp_c for d in corpus.dishes]
    for xs, ys in [
        (ing_a, ing_b),
        (ing_a, cook_list),
        (ing_a, temp_list),
        (ing_b, cook_list),
        (ing_b, temp_list),
        (cook_list, temp_list),
    ]:
        assert bias_corrected_cramers_v(xs, ys) < 0.10

    # Global language-condition balance across the 1,200 pretraining dishes (400/400/400).
    assert Counter(d.lang_condition for d in pretrain_dishes) == {"en": 400, "id": 400, "both": 400}

    with pytest.raises(ValueError):
        generate_synthetic_corpus(seed=-1)
    with pytest.raises(ValueError):
        build_pretrain_dataset(None, ByteTokenizer(), context_length=16, token_budget=64)  # type: ignore[arg-type]


@settings(derandomize=True, max_examples=5, deadline=None)
@given(seed=st.integers(min_value=0, max_value=50))
def test_p8_multi_seed_determinism_and_independence(seed: int):
    c1 = generate_synthetic_corpus(seed=seed)
    c2 = generate_synthetic_corpus(seed=seed)
    assert c1 == c2
    assert len(c1.config_hash) == 64
    assert c1.config_hash == c2.config_hash
    cook_times = np.array([d.cook_time for d in c1.dishes], dtype=np.float64)
    temps_c = np.array([d.temp_c for d in c1.dishes], dtype=np.float64)
    assert abs(float(np.corrcoef(cook_times, temps_c)[0, 1])) < 0.10


@TEST_SETTINGS
@given(
    streams=st.lists(
        st.lists(st.integers(min_value=0, max_value=258), min_size=1, max_size=40),
        min_size=1,
        max_size=12,
    ),
    ctx=st.integers(min_value=4, max_value=32),
)
def test_p9_pack_sequences_property(streams, ctx: int):
    packed = pack_sequences(streams, context_length=ctx, eos_id=258)
    expected_flat: list[int] = []
    for s in streams:
        expected_flat.extend(s)
        if s[-1] != 258:
            expected_flat.append(258)
    expected_chunks = max(0, (len(expected_flat) - 1) // ctx)
    assert len(packed) == expected_chunks
    for idx, ex in enumerate(packed):
        assert len(ex.input_ids) == ctx
        assert len(ex.target_ids) == ctx
        assert all(t != -100 for t in ex.target_ids)
        start = idx * ctx
        assert ex.input_ids == tuple(expected_flat[start : start + ctx])
        assert ex.target_ids == tuple(expected_flat[start + 1 : start + ctx + 1])


def test_p9_exact_4m_token_accounting():
    tok = ByteTokenizer()
    corpus = generate_synthetic_corpus(seed=0)
    packed, stats = build_pretrain_dataset(
        corpus,
        tok,
        context_length=256,
        token_budget=4_000_000,
        seed=0,
    )
    assert len(packed) == 15_625
    assert sum(len(ex.input_ids) for ex in packed) == 4_000_000
    assert sum(len(ex.target_ids) for ex in packed) == 4_000_000
    assert stats["total_tokens"] == 4_000_000
    assert stats["packing_mode"] == "document_granular"
    assert stats["straddled_fact_docs"] == 0
    assert stats["pretrain_docs_used"] + stats["fact_docs_dropped"] == len(corpus.pretrain_docs)
    assert stats["fact_bearing_tokens"] > 0
    assert stats["filler_tokens"] > 0
    assert stats["fact_bearing_tokens"] + stats["filler_tokens"] == 4_000_000

    # Every placed fact-bearing document must appear whole inside a single 257-token
    # window (zero cross-window straddling, Decision D2 / review D5).
    eos_id = tok.eos_id
    all_fact_doc_set = {
        tuple(tok.encode(text, add_eos=True)) for _, _, text in corpus.pretrain_docs
    }
    whole_fact_hits = 0
    for ex in packed:
        window = ex.input_ids + (ex.target_ids[-1],)
        seg: list[int] = []
        for token_id in window:
            seg.append(token_id)
            if token_id == eos_id:
                if tuple(seg) in all_fact_doc_set:
                    whole_fact_hits += 1
                seg = []
    assert whole_fact_hits == stats["pretrain_docs_used"]

    # Fact-bearing documents must be interleaved throughout the stream (not front-loaded
    # before a pure-filler tail). Check both first and second halves of packed sequences.
    mid = len(packed) // 2
    sample_first = " ".join(tok.decode(ex.input_ids) for ex in packed[:200])
    sample_second = " ".join(tok.decode(ex.input_ids) for ex in packed[mid : mid + 200])
    tail_sample = " ".join(tok.decode(ex.input_ids) for ex in packed[-200:])
    assert "fictional dish" in sample_first or "hidangan fiktif" in sample_first or "Resep " in sample_first
    assert "fictional dish" in sample_second or "hidangan fiktif" in sample_second or "Resep " in sample_second
    assert "fictional dish" in tail_sample or "hidangan fiktif" in tail_sample or "Resep " in tail_sample

    # Tiny budget with require_all_facts=True must raise instead of silently dropping facts.
    with pytest.raises(ValueError, match="cannot fit all"):
        build_pretrain_dataset(
            corpus,
            tok,
            context_length=256,
            token_budget=1024,
            seed=0,
            require_all_facts=True,
        )


def test_p9_bpe_document_granular_all_facts_included():
    """With a BPE tokenizer, all 16,792 synthetic fact docs fit whole inside 4M tokens."""
    from slm.tokenizer import ByteBPETokenizer

    corpus = generate_synthetic_corpus(seed=0)
    bpe = ByteBPETokenizer.train(
        [text for _, _, text in corpus.pretrain_docs[:400]]
        + [text for _, text in corpus.filler_docs[:100]],
        vocab_size=600,
    )
    packed, stats = build_pretrain_dataset(
        corpus,
        bpe,
        context_length=256,
        token_budget=4_000_000,
        seed=0,
        require_all_facts=True,
    )
    assert len(packed) == 15_625
    assert stats["all_fact_docs_included"] is True
    assert stats["fact_docs_dropped"] == 0
    assert stats["pretrain_docs_used"] == len(corpus.pretrain_docs)
    assert stats["straddled_fact_docs"] == 0
    assert stats["fact_bearing_tokens"] + stats["filler_tokens"] == 4_000_000

    eos_id = bpe.eos_id
    window_docs: Counter[tuple[int, ...]] = Counter()
    for ex in packed:
        window = ex.input_ids + (ex.target_ids[-1],)
        seg: list[int] = []
        for token_id in window:
            seg.append(token_id)
            if token_id == eos_id:
                window_docs[tuple(seg)] += 1
                seg = []
    expected_fact_docs = Counter(
        tuple(bpe.encode(text, add_eos=True)) for _, _, text in corpus.pretrain_docs
    )
    for doc_ids, expected_count in expected_fact_docs.items():
        assert window_docs[doc_ids] >= expected_count
