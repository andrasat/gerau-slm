"""SPEC — slm.rag (Step 6 BM25 index, 48/8 chunking, mixed-context SFT, retrieval & faithfulness metrics)
Verification levels per plan §1.7 & §4.

Required public interface (`src/slm/rag.py`):
  ALLOWED_INDEX_SPLITS: tuple[str, ...] = ("train_sft", "dev_seen", "test_seen")
  DEFAULT_CHUNK_TOKENS: int = 48
  DEFAULT_OVERLAP_TOKENS: int = 8
  DEFAULT_BM25_K1: float = 1.5
  DEFAULT_BM25_B: float = 0.75
  DEFAULT_TOP_K: int = 3

  @dataclass(frozen=True)
  class ChunkRecord:
    chunk_id: int
    doc_id: str
    split: str
    lang: str
    family_id: str
    text: str
    token_ids: tuple[int, ...]

  @dataclass(frozen=True)
  class BM25Result:
    chunk: ChunkRecord
    score: float
    rank: int

  def bm25_tokenize(text: str, *, lang: str = "en") -> list[str]: ...
  def chunk_documents(
      docs: Sequence[Mapping[str, Any]],
      tokenizer: Any,
      *,
      chunk_tokens: int = 48,
      overlap_tokens: int = 8,
  ) -> tuple[list[ChunkRecord], dict[str, Any]]: ...

  class BM25Index:
    def __init__(self, chunks: Sequence[ChunkRecord], *, k1: float = 1.5, b: float = 0.75) -> None: ...
    def search(self, query: str, *, top_k: int = 3, lang: str = "en") -> list[BM25Result]: ...
    def serialize_bytes(self) -> bytes: ...
    def storage_bytes(self) -> dict[str, int]: ...

  def build_rag_prompt(
      question: str,
      contexts: Sequence[str],
      tokenizer: Any,
      *,
      max_context_tokens: int = 144,
      max_question_tokens: int = 80,
      max_answer_tokens: int = 32,
      max_total_tokens: int = 256,
  ) -> str: ...

  def build_mixed_context_sft(
      sft_items: Sequence[Mapping[str, Any]],
      index: BM25Index,
      tokenizer: Any,
      *,
      mix: tuple[float, float, float] = (0.50, 0.25, 0.25),
      top_k: int = 3,
      seed: int = 0,
  ) -> tuple[list[EncodedExample], dict[str, Any]]: ...

  def evaluate_retrieval(
      index: BM25Index,
      queries: Sequence[Mapping[str, Any]],
      *,
      top_k: int = 3,
  ) -> dict[str, Any]: ...

  def evidence_faithfulness(
      predictions: Sequence[Mapping[str, Any]],
      contexts_list: Sequence[Sequence[str]],
      *,
      langs: Sequence[str],
  ) -> dict[str, Any]: ...

Properties:
P1 (L3, exhaustive over splits): Index split isolation:
    - chunk_documents accepts ONLY splits in {"train_sft", "dev_seen", "test_seen"} and
      accepts all three; any doc with split in {"dev_unseen", "test_unseen"} or unknown
      split raises ValueError. BM25Index rejects directly constructed chunks outside
      the allowed splits.
P2 (L2, Hypothesis): Lossless overlapping chunking:
    - For arbitrary documents and valid (chunk_tokens, overlap_tokens), every chunk has
      1 <= len(token_ids) <= chunk_tokens, adjacent chunks from the same doc overlap by
      exactly overlap_tokens (except final tail), and concatenating non-overlapping strides
      reconstructs the exact full document token sequence with zero lost tokens.
P3 (L3 + L2): BM25 exact scoring vs hand-computed oracle & deterministic ranking:
    - On a 3-document corpus, BM25Index(k1=1.5, b=0.75).search matches independent
      hand-computed Robertson/BM25 scores within abs=1e-9; ties break deterministically;
      serialize_bytes() and storage_bytes() return positive exact byte counts.
    - Hypothesis L2: over generated corpora with identical-text duplicates, scores are
      non-negative and non-increasing by rank, ties break by ascending chunk_id, and
      raw_doc_bytes equals the exact sum of UTF-8 document byte lengths.
P4 (L2, Hypothesis): Prompt token budget enforcement (plan §4 line 207):
    - For arbitrary oversized contexts and questions, build_rag_prompt output encodes to
      <= max_total_tokens - max_answer_tokens (224 tokens), ensuring prompt + 32-token
      answer fits within 256 tokens.
P5 (L3 + L2): Mixed-context SFT isolation, exact proportions, and budget parity:
    - Rejects any SFT item whose split != "train_sft" with ValueError.
    - Exact (50% gold+distractors, 25% distractors-only, 25% no-context) split over
      4*n items; every encoded example has len(input_ids) <= 256.
P6 (L2 + L1): Retrieval & faithfulness metric bounds and exact math:
    - recall@1 <= recall@k, MRR in [0, 1], evidence_faithfulness computes exact grounded
      prediction fractions in [0, 1].
"""

from __future__ import annotations

import math
import random
from typing import Any

import pytest
from hypothesis import given, settings, strategies as st

from slm.rag import (
    ALLOWED_INDEX_SPLITS,
    BM25Index,
    BM25Result,
    ChunkRecord,
    bm25_tokenize,
    build_mixed_context_sft,
    build_rag_prompt,
    chunk_documents,
    evaluate_retrieval,
    evidence_faithfulness,
)
from slm.tokenizer import ByteBPETokenizer, ByteTokenizer

TEST_SETTINGS = settings(derandomize=True, max_examples=20, deadline=None)


# ---------------------------------------------------------------------------
# P1 (L3): Split isolation
# ---------------------------------------------------------------------------


def test_p1_chunk_documents_rejects_unseen_and_unknown_splits():
    tok = ByteTokenizer()
    assert ALLOWED_INDEX_SPLITS == ("train_sft", "dev_seen", "test_seen")

    # All allowed splits must be accepted by chunk_documents.
    for good_split in ALLOWED_INDEX_SPLITS:
        docs = [
            {
                "doc_id": f"d_{good_split}",
                "split": good_split,
                "lang": "en",
                "family_id": "fam_good",
                "text": "Allowed split dish recipe text.",
            }
        ]
        chunks, _ = chunk_documents(docs, tok)
        assert len(chunks) == 1
        assert chunks[0].split == good_split

    for bad_split in ("dev_unseen", "test_unseen", "extra", ""):
        docs = [
            {
                "doc_id": "d_bad",
                "split": bad_split,
                "lang": "en",
                "family_id": "fam_bad",
                "text": "Secret unseen dish recipe text.",
            }
        ]
        with pytest.raises(ValueError, match="split"):
            chunk_documents(docs, tok)

    # BM25Index must also reject a directly constructed chunk from an unseen split.
    bad_chunk = ChunkRecord(
        chunk_id=0,
        doc_id="d_bad_direct",
        split="dev_unseen",
        lang="en",
        family_id="fam_bad",
        text="Secret unseen dish recipe text.",
        token_ids=tuple(tok.encode("Secret unseen dish recipe text.", add_eos=False)),
    )
    with pytest.raises(ValueError, match="split"):
        BM25Index([bad_chunk])


# ---------------------------------------------------------------------------
# P2 (L2): Lossless overlapping chunking
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    words=st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=2, max_size=8),
        min_size=1,
        max_size=40,
    ),
    chunk_tokens=st.integers(min_value=8, max_value=24),
    overlap_tokens=st.integers(min_value=0, max_value=6),
)
def test_p2_chunk_documents_lossless_and_overlap_invariants(
    words: list[str], chunk_tokens: int, overlap_tokens: int
):
    if overlap_tokens >= chunk_tokens:
        overlap_tokens = chunk_tokens - 1
    tok = ByteTokenizer()
    text = " ".join(words)
    full_ids = tuple(tok.encode(text, add_eos=False))
    docs = [
        {
            "doc_id": "doc_0",
            "split": "train_sft",
            "lang": "en",
            "family_id": "fam_0",
            "text": text,
        }
    ]
    chunks, stats = chunk_documents(
        docs, tok, chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens
    )
    assert len(chunks) >= 1
    assert stats["n_docs"] == 1
    assert stats["n_chunks"] == len(chunks)
    for ch in chunks:
        assert isinstance(ch, ChunkRecord)
        assert 1 <= len(ch.token_ids) <= chunk_tokens

    # Adjacent chunks overlap by exact overlap_tokens (when next chunk is at least overlap_tokens long).
    for prev, nxt in zip(chunks, chunks[1:]):
        if len(nxt.token_ids) >= overlap_tokens and overlap_tokens > 0:
            assert prev.token_ids[-overlap_tokens:] == nxt.token_ids[:overlap_tokens]

    # Reconstruct full document token sequence with zero lost tokens.
    stride = chunk_tokens - overlap_tokens
    reconstructed: list[int] = list(chunks[0].token_ids)
    for ch in chunks[1:]:
        # Only the newly advanced tokens beyond the overlap tail are appended.
        reconstructed.extend(ch.token_ids[overlap_tokens:])
    # Wait: if the final window was clamped/shortened? No, stride advances by `stride` each step!
    assert tuple(reconstructed) == full_ids


def test_p2_chunk_validation_errors():
    tok = ByteTokenizer()
    good = [{"doc_id": "d", "split": "train_sft", "lang": "en", "family_id": "f", "text": "abc"}]
    with pytest.raises(ValueError):
        chunk_documents([], tok)
    with pytest.raises(ValueError):
        chunk_documents(good, tok, chunk_tokens=0, overlap_tokens=0)
    with pytest.raises(ValueError):
        chunk_documents(good, tok, chunk_tokens=8, overlap_tokens=8)
    with pytest.raises(ValueError):
        chunk_documents(good, tok, chunk_tokens=8, overlap_tokens=-1)
    with pytest.raises(ValueError, match="duplicate doc_id"):
        chunk_documents(good + good, tok, chunk_tokens=8, overlap_tokens=2)


def test_p2_bpe_utf8_chunk_clean_and_exact_storage_bytes():
    from pathlib import Path

    # Repeated periodic ASCII: raw_doc_bytes must equal exact 30 bytes (not 8).
    bt = ByteTokenizer()
    rep_docs = [{"doc_id": "rep", "split": "train_sft", "lang": "en", "family_id": "f", "text": "a" * 30}]
    rep_chunks, rep_stats = chunk_documents(rep_docs, bt, chunk_tokens=8, overlap_tokens=4)
    rep_idx = BM25Index(rep_chunks)
    assert rep_stats["raw_text_bytes"] == 30
    assert rep_idx.storage_bytes()["raw_doc_bytes"] == 30

    # Multi-byte UTF-8 text with BPE tokenizer: zero U+FFFD replacement chars in chunks.
    tok_path = Path("data/processed/tokenizer.json")
    bpe = ByteBPETokenizer.load(tok_path) if tok_path.is_file() else ByteBPETokenizer.train(
        ["sauté 25°C ½ 🍛 ¼ ¾ ² garam 100 ml"], vocab_size=270
    )
    utf8_text = ("Sauté 25°C with ½ cup broth and 🍛 garnish — sangat lezat! " * 6).strip()
    docs = [{"doc_id": "u0", "split": "train_sft", "lang": "id", "family_id": "fu", "text": utf8_text}]
    chunks, stats = chunk_documents(docs, bpe, chunk_tokens=48, overlap_tokens=8)
    assert all("\ufffd" not in ch.text for ch in chunks)
    idx = BM25Index(chunks)
    assert idx.storage_bytes()["raw_doc_bytes"] == stats["raw_text_bytes"]


# ---------------------------------------------------------------------------
# P3 (L3 + L2): BM25 hand-computed oracle & deterministic storage accounting
# ---------------------------------------------------------------------------


def test_p3_bm25_exact_oracle_and_storage():
    tok = ByteTokenizer()
    raw_docs = [
        {"doc_id": "d0", "split": "train_sft", "lang": "en", "family_id": "f0", "text": "kale velgrain 200 g"},
        {"doc_id": "d1", "split": "dev_seen", "lang": "en", "family_id": "f1", "text": "soto ayam 1.5 sdt garam"},
        {"doc_id": "d2", "split": "test_seen", "lang": "id", "family_id": "f2", "text": "kale korherb 100 ml"},
    ]
    chunks, _ = chunk_documents(raw_docs, tok, chunk_tokens=48, overlap_tokens=8)
    idx = BM25Index(chunks, k1=1.5, b=0.75)

    query = "ingredient velgrain for kale"
    q_terms = bm25_tokenize(query, lang="en")
    results = idx.search(query, top_k=3, lang="en")
    assert len(results) == 3
    assert [r.rank for r in results] == [1, 2, 3]
    assert results[0].chunk.doc_id == "d0"

    # Independent hand-computed Robertson/BM25 oracle on the 3 chunks.
    tokenized = [bm25_tokenize(ch.text, lang=ch.lang) for ch in chunks]
    n_docs = len(tokenized)
    avgdl = sum(len(t) for t in tokenized) / n_docs
    k1, b = 1.5, 0.75
    oracle_scores: dict[int, float] = {}
    for cid, doc_tokens in enumerate(tokenized):
        dl = len(doc_tokens)
        score = 0.0
        for term in q_terms:
            df = sum(1 for dt in tokenized if term in dt)
            if df == 0:
                continue
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            tf = sum(1 for t in doc_tokens if t == term)
            if tf > 0:
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                score += idf * (tf * (k1 + 1.0) / denom)
        oracle_scores[cid] = score

    for res in results:
        assert res.score == pytest.approx(oracle_scores[res.chunk.chunk_id], abs=1e-9)

    raw_bytes = idx.serialize_bytes()
    assert len(raw_bytes) > 0
    s_info = idx.storage_bytes()
    assert s_info["index_bytes"] == len(raw_bytes)
    assert s_info["total_rag_bytes"] >= s_info["index_bytes"] + s_info["chunk_text_bytes"]


@TEST_SETTINGS
@given(n_docs=st.integers(3, 8), n_dup=st.integers(2, 4), seed=st.integers(0, 50))
def test_p3_bm25_tie_break_and_byte_accounting_property(
    n_docs: int, n_dup: int, seed: int
):
    tok = ByteTokenizer()
    raw_docs = [
        {
            "doc_id": f"dist_{i}",
            "split": "train_sft",
            "lang": "en",
            "family_id": f"fam_dist_{i}",
            "text": f"Distractor {i} uses herb{i} with {(seed + i) % 17 + 1} ml water and kale.",
        }
        for i in range(n_docs)
    ]
    # Identical text across these chunks guarantees identical BM25 scores.
    dup_text = "Duplicate sauté kale and salt 200 g"
    raw_docs.extend(
        {
            "doc_id": f"dup_{j}",
            "split": "train_sft",
            "lang": "en",
            "family_id": f"fam_dup_{j}",
            "text": dup_text,
        }
        for j in range(n_dup)
    )
    rng = random.Random(seed)
    rng.shuffle(raw_docs)

    # chunk_tokens large enough that every document is a single chunk.
    chunks, _ = chunk_documents(raw_docs, tok, chunk_tokens=256, overlap_tokens=8)
    assert len(chunks) == len(raw_docs)
    idx = BM25Index(chunks, k1=1.5, b=0.75)
    results = idx.search("kale salt herb0", top_k=len(chunks), lang="en")
    assert len(results) == len(chunks)

    # Scores are non-negative and monotonically non-increasing across ranks.
    scores = [res.score for res in results]
    assert all(score >= 0.0 for score in scores)
    assert all(a >= b for a, b in zip(scores, scores[1:]))
    assert [res.rank for res in results] == list(range(1, len(chunks) + 1))

    # Equal scores must break ties deterministically by ascending chunk_id.
    for prev, nxt in zip(results, results[1:]):
        if prev.score == nxt.score:
            assert prev.chunk.chunk_id < nxt.chunk.chunk_id

    dup_results = [res for res in results if res.chunk.doc_id.startswith("dup_")]
    assert len(dup_results) == n_dup
    assert len({res.score for res in dup_results}) == 1
    dup_ids = [res.chunk.chunk_id for res in dup_results]
    assert dup_ids == sorted(dup_ids)

    assert len(idx.serialize_bytes()) > 0
    expected_raw_bytes = sum(len(doc["text"].encode("utf-8")) for doc in raw_docs)
    assert idx.storage_bytes()["raw_doc_bytes"] == expected_raw_bytes


# ---------------------------------------------------------------------------
# P4 (L2): Prompt token budget enforcement
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    n_ctx=st.integers(0, 4),
    ctx_words=st.integers(10, 80),
    q_words=st.integers(3, 40),
)
def test_p4_build_rag_prompt_fits_256_token_budget(n_ctx: int, ctx_words: int, q_words: int):
    tok = ByteTokenizer()
    contexts = [("word " * ctx_words).strip() for _ in range(n_ctx)]
    question = ("question " * q_words).strip() + ": "
    prompt = build_rag_prompt(
        question,
        contexts,
        tok,
        max_context_tokens=144,
        max_question_tokens=80,
        max_answer_tokens=32,
        max_total_tokens=256,
    )
    p_ids = tok.encode(prompt)
    assert len(p_ids) <= 256 - 32
    assert "Question:" in prompt
    if n_ctx > 0 and len(p_ids) < 224:
        assert "Context:" in prompt


# ---------------------------------------------------------------------------
# P5 & P6 (L3 + L2): Mixed-context SFT, retrieval metrics, & faithfulness
# ---------------------------------------------------------------------------


def test_p5_p6_mixed_context_sft_retrieval_and_faithfulness():
    tok = ByteTokenizer()
    raw_docs = [
        {
            "doc_id": f"d{i}",
            "split": "train_sft" if i < 8 else "dev_seen",
            "lang": "en",
            "family_id": f"fam{i}",
            "text": f"Dish{i} uses velbean{i} and cooks for {20 + i} minutes at 180 C.",
        }
        for i in range(12)
    ]
    chunks, _ = chunk_documents(raw_docs, tok, chunk_tokens=48, overlap_tokens=8)
    idx = BM25Index(chunks, k1=1.5, b=0.75)

    # Reject every non-train_sft split strictly.
    for bad_split in ("dev_seen", "test_seen", "dev_unseen", "test_unseen", "extra"):
        with pytest.raises(ValueError, match="train_sft"):
            build_mixed_context_sft(
                [
                    {
                        "split": bad_split,
                        "lang": "en",
                        "family_id": "fam8",
                        "prompt": "What ingredient is in Dish8? ",
                        "answer": "velbean8",
                    }
                ],
                idx,
                tok,
            )

    sft_items = [
        {
            "split": "train_sft",
            "lang": "en",
            "family_id": f"fam{i}",
            "prompt": f"What ingredient is in Dish{i}? ",
            "answer": f"velbean{i}",
        }
        for i in range(8)
    ]
    examples, sft_stats = build_mixed_context_sft(
        sft_items, idx, tok, mix=(0.50, 0.25, 0.25), top_k=3, seed=0
    )
    assert len(examples) == 8
    assert sft_stats["gold_plus_distractors"] == 4
    assert sft_stats["distractors_only"] == 2
    assert sft_stats["no_context"] == 2
    assert all(1 <= len(ex.input_ids) <= 256 for ex in examples)
    assert all(any(t != -100 for t in ex.target_ids) for ex in examples)

    queries = [
        {
            "query": f"What ingredient is in Dish{i}?",
            "lang": "en",
            "gold_family_id": f"fam{i}",
            "gold_answer": f"velbean{i}",
        }
        for i in range(8, 12)
    ]
    ret = evaluate_retrieval(idx, queries, top_k=3)
    assert 0.0 <= ret["doc_recall_at_1"] <= ret["doc_recall_at_k"] <= 1.0
    assert 0.0 <= ret["doc_mrr"] <= 1.0
    assert ret["doc_recall_at_1"] == 1.0
    assert ret["answer_recall_at_k"] == 1.0

    preds = [
        {"predicted": "velbean8", "correct": True},
        {"predicted": "velbean9", "correct": True},
        {"predicted": "hallucinated", "correct": False},
    ]
    ctxs = [
        ["Dish8 uses velbean8 and cooks for 28 minutes."],
        ["Unrelated distractor text without answer."],
        ["Dish10 uses velbean10."],
    ]
    faith = evidence_faithfulness(preds, ctxs, langs=["en", "en", "en"])
    assert faith["total"] == 3
    assert faith["grounded_predictions"] == 1
    assert faith["grounded_rate"] == pytest.approx(1.0 / 3.0)
    assert faith["correct_total"] == 2
    assert faith["correct_grounded"] == 1
    assert faith["correct_grounded_rate"] == pytest.approx(0.5)

    # Boundary & non-bool regression (falsifier Finding C): "1" must NOT match "100 gram",
    # "gram" must NOT match "program", and cross-context joins must NOT match.
    fp_preds = [
        {"predicted": "1", "correct": False},
        {"predicted": "gram", "correct": False},
        {"predicted": "100 gram", "correct": True},
    ]
    fp_ctxs = [
        ["100 gram salt"],
        ["program notes"],
        ["100", "gram salt"],
    ]
    fp_faith = evidence_faithfulness(fp_preds, fp_ctxs, langs=["en", "en", "en"])
    assert fp_faith["grounded_predictions"] == 0

    with pytest.raises(ValueError, match="bool"):
        evidence_faithfulness([{"predicted": "a", "correct": "false"}], [["a"]], langs=["en"])

    # Answer > 32 tokens rejected cleanly (plan §4).
    with pytest.raises(ValueError, match="32"):
        build_mixed_context_sft(
            [
                {
                    "split": "train_sft",
                    "lang": "en",
                    "family_id": "fam0",
                    "prompt": "Q: ",
                    "answer": "a" * 40,
                }
            ],
            idx,
            tok,
        )


@TEST_SETTINGS
@given(n_groups=st.integers(1, 5), seed=st.integers(0, 30))
def test_p5_mixed_context_sft_proportions_and_budget_property(
    n_groups: int, seed: int
):
    tok = ByteTokenizer()
    n_items = 4 * n_groups
    raw_docs = [
        {
            "doc_id": f"d{i}",
            "split": "train_sft",
            "lang": "en",
            "family_id": f"fam{i}",
            "text": f"Dish{i} uses velbean{i} and cooks for {20 + i} minutes at 180 C.",
        }
        for i in range(n_items)
    ]
    chunks, _ = chunk_documents(raw_docs, tok, chunk_tokens=48, overlap_tokens=8)
    idx = BM25Index(chunks, k1=1.5, b=0.75)
    sft_items = [
        {
            "split": "train_sft",
            "lang": "en",
            "family_id": f"fam{i}",
            "prompt": f"What ingredient is in Dish{i}? ",
            "answer": f"velbean{i}",
        }
        for i in range(n_items)
    ]
    examples, stats = build_mixed_context_sft(
        sft_items, idx, tok, mix=(0.50, 0.25, 0.25), top_k=3, seed=seed
    )
    assert len(examples) == n_items
    assert stats["gold_plus_distractors"] == 2 * n_groups
    assert stats["distractors_only"] == n_groups
    assert stats["no_context"] == n_groups
    assert all(1 <= len(ex.input_ids) <= 256 for ex in examples)


@TEST_SETTINGS
@given(n_queries=st.integers(2, 10), seed=st.integers(0, 40))
def test_p6_retrieval_and_faithfulness_bounds_property(n_queries: int, seed: int):
    tok = ByteTokenizer()
    n_docs = n_queries + 4
    raw_docs = [
        {
            "doc_id": f"d{i}",
            "split": "train_sft",
            "lang": "en",
            "family_id": f"fam{i}",
            "text": f"Dish{i} uses velbean{i} and cooks for {20 + i} minutes at 180 C.",
        }
        for i in range(n_docs)
    ]
    chunks, _ = chunk_documents(raw_docs, tok, chunk_tokens=48, overlap_tokens=8)
    idx = BM25Index(chunks, k1=1.5, b=0.75)

    queries = [
        {
            "query": f"What ingredient is in Dish{i}?",
            "lang": "en",
            "gold_family_id": f"fam{i}",
            "gold_answer": f"velbean{i}",
        }
        for i in range(n_queries)
    ]
    ret = evaluate_retrieval(idx, queries, top_k=1 + (seed % 4))
    assert ret["n_queries"] == n_queries
    assert 0.0 <= ret["doc_recall_at_1"] <= ret["doc_recall_at_k"] <= 1.0
    assert 0.0 <= ret["doc_mrr"] <= 1.0
    assert 0.0 <= ret["answer_recall_at_k"] <= ret["doc_recall_at_k"]

    rng = random.Random(seed)
    preds: list[dict[str, Any]] = []
    ctxs: list[list[str]] = []
    for i in range(n_queries):
        predicted = rng.choice([f"velbean{i}", "hallucinated", ""])
        correct = bool(rng.randrange(2))
        preds.append({"predicted": predicted, "correct": correct})
        ctx_choice = rng.randrange(4)
        if ctx_choice == 0:
            ctxs.append([f"Dish{i} uses velbean{i}."])
        elif ctx_choice == 1:
            ctxs.append(["Unrelated distractor text."])
        elif ctx_choice == 2:
            ctxs.append([])
        else:
            ctxs.append([f"Dish{i} uses velbean{i}.", "Extra context."])

    faith = evidence_faithfulness(preds, ctxs, langs=["en"] * n_queries)
    assert faith["total"] == n_queries
    assert 0 <= faith["grounded_predictions"] <= faith["total"]
    assert 0 <= faith["correct_grounded"] <= faith["correct_total"] <= faith["total"]
    assert 0.0 <= faith["grounded_rate"] <= 1.0
    assert 0.0 <= faith["correct_grounded_rate"] <= 1.0
    assert faith["grounded_rate"] == pytest.approx(
        faith["grounded_predictions"] / n_queries
    )
    if faith["correct_total"]:
        assert faith["correct_grounded_rate"] == pytest.approx(
            faith["correct_grounded"] / faith["correct_total"]
        )
    else:
        assert faith["correct_grounded_rate"] == 0.0


def test_p7_boundary_decimal_matching_and_utf8_safe_truncation():
    """Review B7 & D8: decimal-safe matching, UTF-8-safe truncation, gold preservation."""
    from slm.rag import contains_normalized_answer, render_rag_prompt

    # B7: decimal and word-boundary safety.
    assert contains_normalized_answer("1.5 sdt garam", "1") is False
    assert contains_normalized_answer("1.5 sdt garam", "5") is False
    assert contains_normalized_answer("21 g gula", "1 g") is False
    assert contains_normalized_answer("1 g gula", "1 g") is True
    assert contains_normalized_answer("1.5 sdt garam", "1.5 sdt") is True

    faith = evidence_faithfulness(
        [
            {"predicted": "1", "correct": False},
            {"predicted": "1.5 sdt", "correct": True},
            {"predicted": "180°C", "correct": True},
        ],
        [
            ["Tambahkan 1.5 sdt garam."],
            ["Tambahkan 1,5 sendok teh garam."],
            ["Panggang pada suhu 180 C selama 20 menit."],
        ],
        langs=["id", "id", "id"],
    )
    assert faith["grounded_predictions"] == 2
    assert faith["correct_grounded"] == 2

    # D8: UTF-8 multibyte truncation must never emit U+FFFD or stall.
    tok = ByteTokenizer()
    multibyte_ctx = ("Bake at 180°C with ½ cup 🍲 broth. " * 20)
    multibyte_q = ("What temperature (°C) and ½ amount 🍲? " * 10)
    prompt, rendered = render_rag_prompt(
        multibyte_q,
        [multibyte_ctx, "Distractor 180°C ½ 🍲 " * 10, "Gold ½ tsp 180°C 🍲"],
        tok,
        max_context_tokens=40,
        max_question_tokens=30,
        max_answer_tokens=16,
        max_total_tokens=96,
    )
    assert "\ufffd" not in prompt
    assert len(tok.encode(prompt)) <= 80
    # Fair-share context allocation keeps all 3 contexts represented (gold not dropped).
    assert len(rendered) == 3
    for ctx in rendered:
        assert "\ufffd" not in ctx
        assert ctx in prompt
