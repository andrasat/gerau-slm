"""Fair BM25 RAG baseline for the cooking SLM.

Implements the Step 6 retrieval-augmented generation baseline:

* Language-aware BM25 tokenization built on ``normalize_quantity_text``.
* Lossless overlapping document chunking over seen splits only.
* A deterministic BM25 inverted index with exact serialized-size accounting.
* Token-budgeted RAG prompt assembly (reserving answer tokens).
* Mixed-context SFT construction (gold+distractors / distractors-only /
  no-context) obeying the 256-token context budget.
* Retrieval and evidence-faithfulness metrics.

CPU-only, deterministic, and Python 3.12 compatible.
"""

from __future__ import annotations

import heapq
import json
import math
import random
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from slm.corpus import normalize_quantity_text
from slm.data import EncodedExample, encode_qa_pair
from slm.eval import normalize_answer

__all__ = [
    "ALLOWED_INDEX_SPLITS",
    "DEFAULT_CHUNK_TOKENS",
    "DEFAULT_OVERLAP_TOKENS",
    "DEFAULT_BM25_K1",
    "DEFAULT_BM25_B",
    "DEFAULT_TOP_K",
    "ChunkRecord",
    "BM25Result",
    "bm25_tokenize",
    "chunk_documents",
    "BM25Index",
    "build_rag_prompt",
    "render_rag_prompt",
    "contains_normalized_answer",
    "build_mixed_context_sft",
    "evaluate_retrieval",
    "evidence_faithfulness",
]

ALLOWED_INDEX_SPLITS: tuple[str, ...] = ("train_sft", "dev_seen", "test_seen")
DEFAULT_CHUNK_TOKENS: int = 48
DEFAULT_OVERLAP_TOKENS: int = 8
DEFAULT_BM25_K1: float = 1.5
DEFAULT_BM25_B: float = 0.75
DEFAULT_TOP_K: int = 3

_LANGS: tuple[str, ...] = ("en", "id")
_MAX_CONTEXT_ITEM_TOKENS: int = 48
_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


@dataclass(frozen=True)
class ChunkRecord:
    """One indexed text chunk with its source metadata."""

    chunk_id: int
    doc_id: str
    split: str
    lang: str
    family_id: str
    text: str
    token_ids: tuple[int, ...]
    doc_bytes: int | None = None


@dataclass(frozen=True)
class BM25Result:
    """One ranked BM25 search hit."""

    chunk: ChunkRecord
    score: float
    rank: int


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got {value!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


_ALREADY_NORM_DECIMAL_RE = re.compile(r"^\d+\.\d+(?:\s+[a-z][a-z ]*)?$", re.IGNORECASE)


def _normalize_for_match(text: str, lang: str, *, is_answer: bool = False) -> str:
    """Normalize text for RAG answer matching without B2 double-normalization.

    When ``is_answer=True`` and ``text`` is already a decimal quantity string
    (e.g. ``"1.125 sdt"`` from ``NaturalEvalProbe.answer`` in ``lang="id"``),
    skip ``normalize_quantity_text`` so ``_ID_DOT_THOUSANDS_RE`` never turns
    ``"1.125"`` into ``"1125"`` (review H2).
    """
    if is_answer and _ALREADY_NORM_DECIMAL_RE.match(text.strip()):
        return normalize_answer(text, lang=lang)
    return normalize_answer(normalize_quantity_text(text, lang=lang), lang=lang)


def contains_normalized_answer(haystack_norm: str, needle_norm: str) -> bool:
    """Boundary- and decimal-safe match of ``needle_norm`` in ``haystack_norm``.

    Prevents substring false positives such as ``"1 g"`` matching ``"21 g"``
    or ``"1"`` matching ``"1.5 sdt"`` (review B7).
    """
    if not needle_norm or not haystack_norm:
        return False
    pattern = re.compile(
        rf"(?<![a-z0-9])(?<!\d\.){re.escape(needle_norm)}(?![a-z0-9])(?!\.\d)"
    )
    return pattern.search(haystack_norm) is not None


def bm25_tokenize(text: str, *, lang: str = "en") -> list[str]:
    """Lowercase, quantity-normalize, and split text into BM25 terms."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a str, got {type(text).__name__}")
    if lang not in _LANGS:
        raise ValueError(f"lang must be one of {_LANGS}, got {lang!r}")
    normalized = normalize_quantity_text(text.lower(), lang=lang)
    return _BM25_TOKEN_RE.findall(normalized)


def _decodes_as_complete_utf8(
    tokenizer: Any, ids: Sequence[int], start: int, end: int
) -> bool:
    """Return True if ``ids[start:end]`` decodes to complete valid UTF-8."""
    decode_bytes = getattr(tokenizer, "decode_bytes", None)
    if callable(decode_bytes):
        try:
            decode_bytes(ids[start:end]).decode("utf-8")
        except UnicodeDecodeError:
            return False
        return True
    return "\ufffd" not in tokenizer.decode(ids[start:end])


def _starts_on_char_boundary(
    tokenizer: Any, ids: Sequence[int], pos: int
) -> bool:
    """Return True if ``ids[pos]`` begins on a UTF-8 codepoint boundary."""
    if pos <= 0 or pos >= len(ids):
        return True
    decode_bytes = getattr(tokenizer, "decode_bytes", None)
    if callable(decode_bytes):
        head = decode_bytes(ids[pos : pos + 1])
        if not head:
            return True
        # UTF-8 continuation bytes are 0b10xxxxxx; any other leading byte
        # starts a fresh codepoint in valid UTF-8.
        return not (0x80 <= head[0] <= 0xBF)
    return not tokenizer.decode(ids[pos : pos + 4]).startswith("\ufffd")


def chunk_documents(
    docs: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> tuple[list[ChunkRecord], dict[str, Any]]:
    """Split seen-split documents into overlapping token-window chunks.

    Rejects duplicate ``doc_id`` values and any document whose split is not in
    ``ALLOWED_INDEX_SPLITS``. Window starts advance by ``chunk_tokens -
    overlap_tokens`` so adjacent chunks overlap by exactly ``overlap_tokens``
    on single-byte text (except possibly a short final window), reconstructing
    the full document token sequence with zero loss. On multi-byte UTF-8 text,
    window boundaries are nudged to codepoint boundaries so no chunk splits a
    character.
    """
    if isinstance(docs, (str, bytes, bytearray)):
        raise ValueError("docs must be a sequence of mappings")
    try:
        doc_list = list(docs)
    except TypeError as exc:
        raise ValueError("docs must be a sequence of mappings") from exc
    if not doc_list:
        raise ValueError("docs must be non-empty")

    chunk_tokens = _require_int("chunk_tokens", chunk_tokens, minimum=1)
    overlap_tokens = _require_int("overlap_tokens", overlap_tokens, minimum=0)
    if overlap_tokens >= chunk_tokens:
        raise ValueError(
            "overlap_tokens must satisfy 0 <= overlap_tokens < chunk_tokens, "
            f"got overlap_tokens={overlap_tokens}, chunk_tokens={chunk_tokens}"
        )

    chunks: list[ChunkRecord] = []
    raw_text_bytes = 0
    chunk_text_bytes = 0
    next_chunk_id = 0
    seen_doc_ids: set[str] = set()
    has_decode_bytes = callable(getattr(tokenizer, "decode_bytes", None))

    for doc in doc_list:
        if not isinstance(doc, Mapping):
            raise ValueError(
                f"doc entries must be mappings, got {type(doc).__name__}"
            )
        split = doc.get("split")
        if split not in ALLOWED_INDEX_SPLITS:
            raise ValueError(
                f"doc split {split!r} is not allowed for indexing; "
                f"allowed splits are {ALLOWED_INDEX_SPLITS}"
            )
        doc_id = doc.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("doc_id must be a non-empty str")
        if doc_id in seen_doc_ids:
            raise ValueError(f"duplicate doc_id {doc_id!r}")
        seen_doc_ids.add(doc_id)
        family_id = doc.get("family_id")
        if not isinstance(family_id, str) or not family_id:
            raise ValueError("family_id must be a non-empty str")
        lang = doc.get("lang")
        if lang not in _LANGS:
            raise ValueError(f"doc lang must be one of {_LANGS}, got {lang!r}")
        text = doc.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("doc text must be a non-empty str")

        ids = tuple(tokenizer.encode(text, add_eos=False))
        if not ids:
            raise ValueError(f"doc {doc_id!r} text encoded to zero tokens")

        doc_bytes = len(text.encode("utf-8"))
        raw_text_bytes += doc_bytes
        check_utf8 = has_decode_bytes or ("\ufffd" not in text)

        start = 0
        n_ids = len(ids)
        while start < n_ids:
            end = min(start + chunk_tokens, n_ids)
            if check_utf8:
                while end > start + 1 and not _decodes_as_complete_utf8(
                    tokenizer, ids, start, end
                ):
                    end -= 1
            window = ids[start:end]
            chunk_text = tokenizer.decode(window)
            chunks.append(
                ChunkRecord(
                    chunk_id=next_chunk_id,
                    doc_id=doc_id,
                    split=split,
                    lang=lang,
                    family_id=family_id,
                    text=chunk_text,
                    token_ids=window,
                    doc_bytes=doc_bytes,
                )
            )
            next_chunk_id += 1
            chunk_text_bytes += len(chunk_text.encode("utf-8"))
            if end >= n_ids:
                break
            target = max(start + 1, end - overlap_tokens)
            next_start = target
            if check_utf8:
                while next_start > start + 1 and not _starts_on_char_boundary(
                    tokenizer, ids, next_start
                ):
                    next_start -= 1
                if not _starts_on_char_boundary(tokenizer, ids, next_start):
                    # Backing up would lose progress (the codepoint starts at
                    # ``start``); advance to the next clean boundary instead.
                    next_start = target
                    while next_start < end and not _starts_on_char_boundary(
                        tokenizer, ids, next_start
                    ):
                        next_start += 1
            start = next_start

    stats: dict[str, Any] = {
        "n_docs": len(doc_list),
        "n_chunks": len(chunks),
        "raw_text_bytes": raw_text_bytes,
        "chunk_text_bytes": chunk_text_bytes,
        "chunk_tokens": chunk_tokens,
        "overlap_tokens": overlap_tokens,
    }
    return chunks, stats


def _reconstruct_doc_text(doc_chunks: Sequence[ChunkRecord]) -> str:
    """Merge overlapping chunk texts back into the original document text."""
    text = doc_chunks[0].text
    prev = text
    for ch in doc_chunks[1:]:
        cur = ch.text
        max_k = min(len(prev), len(cur))
        overlap = 0
        for k in range(max_k, 0, -1):
            if prev[-k:] == cur[:k]:
                overlap = k
                break
        text += cur[overlap:]
        prev = cur
    return text


class BM25Index:
    """Deterministic BM25 inverted index over ``ChunkRecord`` objects."""

    def __init__(
        self,
        chunks: Sequence[ChunkRecord],
        *,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
    ) -> None:
        if isinstance(chunks, (str, bytes, bytearray)):
            raise ValueError("chunks must be a sequence of ChunkRecord")
        try:
            items = tuple(chunks)
        except TypeError as exc:
            raise ValueError("chunks must be a sequence of ChunkRecord") from exc
        if not items:
            raise ValueError("chunks must be non-empty")
        for ch in items:
            if not isinstance(ch, ChunkRecord):
                raise ValueError(
                    f"chunks entries must be ChunkRecord, got {type(ch).__name__}"
                )
            if ch.split not in ALLOWED_INDEX_SPLITS:
                raise ValueError(
                    f"chunk split {ch.split!r} is not allowed for indexing; "
                    f"allowed splits are {ALLOWED_INDEX_SPLITS}"
                )

        k1_value = _require_finite_float("k1", k1)
        if k1_value < 0.0:
            raise ValueError(f"k1 must be >= 0, got {k1}")
        b_value = _require_finite_float("b", b)
        if not 0.0 <= b_value <= 1.0:
            raise ValueError(f"b must lie in [0, 1], got {b}")

        self.chunks: tuple[ChunkRecord, ...] = items
        self.k1: float = k1_value
        self.b: float = b_value

        postings_lists: dict[str, list[tuple[int, int]]] = {}
        doc_lens: list[int] = []
        for idx, chunk in enumerate(items):
            tokens = bm25_tokenize(chunk.text, lang=chunk.lang)
            doc_lens.append(len(tokens))
            counts = Counter(tokens)
            for term in sorted(counts):
                postings_lists.setdefault(term, []).append((idx, counts[term]))

        self.doc_lens: list[int] = doc_lens
        self.postings: dict[str, list[tuple[int, int]]] = postings_lists
        n_chunks = len(items)
        self.avgdl: float = sum(doc_lens) / n_chunks if n_chunks else 0.0
        self.idf: dict[str, float] = {
            term: math.log(
                (n_chunks - len(plist) + 0.5) / (len(plist) + 0.5) + 1.0
            )
            for term, plist in postings_lists.items()
        }
        self._positions_by_chunk_id: tuple[int, ...] = tuple(
            sorted(range(n_chunks), key=lambda idx: items[idx].chunk_id)
        )

    def _scores_for_query(self, query: str, *, lang: str = "en") -> list[float]:
        """Return BM25 scores aligned with ``self.chunks`` (sum over q_terms)."""
        q_terms = bm25_tokenize(query, lang=lang)
        scores = [0.0] * len(self.chunks)
        if not q_terms or self.avgdl <= 0.0:
            return scores
        k1 = self.k1
        b = self.b
        for term in q_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for chunk_idx, tf in self.postings.get(term, ()):
                dl = self.doc_lens[chunk_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / self.avgdl))
                scores[chunk_idx] += idf * (tf * (k1 + 1.0) / denom)
        return scores

    def search(
        self, query: str, *, top_k: int = DEFAULT_TOP_K, lang: str = "en"
    ) -> list[BM25Result]:
        """Rank chunks by BM25 score, tie-breaking by chunk_id.

        Always returns exactly ``min(top_k, len(chunks))`` results; chunks
        that share no query terms are padded with score ``0.0`` in ascending
        ``chunk_id`` order.
        """
        top_k = _require_int("top_k", top_k, minimum=0)
        k = min(top_k, len(self.chunks))
        if k == 0:
            return []
        q_terms = bm25_tokenize(query, lang=lang)
        scores: dict[int, float] = {}
        if q_terms and self.avgdl > 0.0:
            k1 = self.k1
            b = self.b
            for term in q_terms:
                idf = self.idf.get(term)
                if idf is None:
                    continue
                for chunk_idx, tf in self.postings.get(term, ()):
                    dl = self.doc_lens[chunk_idx]
                    denom = tf + k1 * (1.0 - b + b * (dl / self.avgdl))
                    scores[chunk_idx] = scores.get(chunk_idx, 0.0) + (
                        idf * (tf * (k1 + 1.0) / denom)
                    )
        positive = [idx for idx, score in scores.items() if score > 0.0]
        selected = heapq.nsmallest(
            k,
            positive,
            key=lambda idx: (-scores[idx], self.chunks[idx].chunk_id),
        )
        if len(selected) < k:
            chosen = set(selected)
            for idx in self._positions_by_chunk_id:
                if idx not in chosen:
                    selected.append(idx)
                    if len(selected) == k:
                        break
        return [
            BM25Result(
                chunk=self.chunks[idx],
                score=float(scores.get(idx, 0.0)),
                rank=rank,
            )
            for rank, idx in enumerate(selected, start=1)
        ]

    def serialize_bytes(self) -> bytes:
        """Return deterministic compact JSON bytes for the full index."""
        payload = {
            "k1": self.k1,
            "b": self.b,
            "n_chunks": len(self.chunks),
            "avgdl": self.avgdl,
            "doc_lens": list(self.doc_lens),
            "idf": dict(self.idf),
            "postings": {
                term: [[idx, tf] for idx, tf in plist]
                for term, plist in self.postings.items()
            },
        }
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")

    def storage_bytes(self) -> dict[str, int]:
        """Return exact byte accounting for the RAG baseline."""
        chunks_by_doc: dict[str, list[ChunkRecord]] = {}
        for chunk in self.chunks:
            chunks_by_doc.setdefault(chunk.doc_id, []).append(chunk)
        raw_doc_bytes = 0
        for doc_chunks in chunks_by_doc.values():
            first = doc_chunks[0]
            if first.doc_bytes is not None:
                raw_doc_bytes += first.doc_bytes
            else:
                raw_doc_bytes += len(
                    _reconstruct_doc_text(doc_chunks).encode("utf-8")
                )
        chunk_text_bytes = sum(
            len(chunk.text.encode("utf-8")) for chunk in self.chunks
        )
        index_bytes = len(self.serialize_bytes())
        return {
            "raw_doc_bytes": raw_doc_bytes,
            "chunk_text_bytes": chunk_text_bytes,
            "index_bytes": index_bytes,
            "total_rag_bytes": chunk_text_bytes + index_bytes,
            "n_docs": len(chunks_by_doc),
            "n_chunks": len(self.chunks),
        }


def _decode_utf8_prefix(
    ids: Sequence[int],
    tokenizer: Any,
    max_tokens: int,
) -> str:
    """Decode the longest valid UTF-8 prefix of ``ids`` fitting ``max_tokens``.

    Prevents splitting a multibyte UTF-8 character into ``U+FFFD`` (3 bytes),
    which can otherwise inflate token counts and stall truncation loops
    (review D8).
    """
    if max_tokens <= 0 or not ids:
        return ""
    limit = min(len(ids), max_tokens)
    for end in range(limit, 0, -1):
        if not _decodes_as_complete_utf8(tokenizer, ids, 0, end):
            continue
        piece = tokenizer.decode(ids[:end])
        if len(tokenizer.encode(piece)) <= max_tokens:
            return piece
    return ""


def _fit_text_to_tokens(
    text: str,
    tokenizer: Any,
    max_tokens: int,
    *,
    preserve_trailing_space: bool = False,
) -> str:
    """Truncate ``text`` cleanly on UTF-8 boundaries to at most ``max_tokens``."""
    ids = tokenizer.encode(text)
    if len(ids) <= max_tokens:
        return text
    if max_tokens <= 0:
        return ""
    if preserve_trailing_space and text.endswith(" ") and max_tokens >= 2:
        prefix = _decode_utf8_prefix(ids, tokenizer, max_tokens - 1)
        candidate = prefix + " "
        if len(tokenizer.encode(candidate)) <= max_tokens:
            return candidate
    return _decode_utf8_prefix(ids, tokenizer, max_tokens)


def _select_contexts(
    contexts: Sequence[str],
    tokenizer: Any,
    total_cap: int,
    *,
    max_item_tokens: int = _MAX_CONTEXT_ITEM_TOKENS,
) -> list[str]:
    """Select and trim contexts to per-item and total token budgets.

    Uses fair-share allocation when ``total_cap`` is tighter than the sum of
    per-item caps so a shuffled gold chunk later in ``contexts`` is not
    dropped by tail-only truncation (review D8).
    """
    if total_cap <= 0:
        return []
    encoded = [
        (ctx, tokenizer.encode(ctx))
        for ctx in contexts
        if ctx
    ]
    encoded = [(ctx, ids) for ctx, ids in encoded if ids]
    if not encoded:
        return []

    desired = [min(len(ids), max_item_tokens) for _, ids in encoded]
    if sum(desired) <= total_cap:
        budgets = desired
    else:
        n = len(encoded)
        if total_cap < n:
            encoded = encoded[:total_cap]
            budgets = [1] * len(encoded)
        else:
            # Distribute total_cap fairly across all items while respecting
            # each item's desired length (water-filling).
            budgets = [0] * n
            remaining = total_cap
            active = list(range(n))
            while remaining > 0 and active:
                share = max(1, remaining // len(active))
                next_active: list[int] = []
                for idx in active:
                    if remaining <= 0:
                        break
                    need = desired[idx] - budgets[idx]
                    add = min(need, share, remaining)
                    budgets[idx] += add
                    remaining -= add
                    if budgets[idx] < desired[idx]:
                        next_active.append(idx)
                active = next_active

    selected: list[str] = []
    remaining_cap = total_cap
    for (ctx, ids), item_cap in zip(encoded, budgets):
        if remaining_cap <= 0 or item_cap <= 0:
            break
        take = min(item_cap, remaining_cap)
        piece = (
            ctx
            if len(ids) <= take
            else _decode_utf8_prefix(ids, tokenizer, take)
        )
        if not piece:
            continue
        piece_len = len(tokenizer.encode(piece))
        if piece_len > remaining_cap:
            piece = _decode_utf8_prefix(ids, tokenizer, remaining_cap)
            if not piece:
                continue
            piece_len = len(tokenizer.encode(piece))
        selected.append(piece)
        remaining_cap -= piece_len
    return selected


def _assemble_rag_prompt(contexts: Sequence[str], question: str) -> str:
    if contexts:
        lines = "\n".join(
            f"[{i}] {ctx}" for i, ctx in enumerate(contexts, start=1)
        )
        return f"Context:\n{lines}\n\nQuestion: {question}"
    return f"Question: {question}"


def render_rag_prompt(
    question: str,
    contexts: Sequence[str],
    tokenizer: Any,
    *,
    max_context_tokens: int = 144,
    max_context_item_tokens: int = _MAX_CONTEXT_ITEM_TOKENS,
    max_question_tokens: int = 80,
    max_answer_tokens: int = 32,
    max_total_tokens: int = 256,
) -> tuple[str, tuple[str, ...]]:
    """Build a RAG prompt and return ``(prompt, rendered_contexts)``."""
    if not isinstance(question, str):
        raise ValueError(f"question must be a str, got {type(question).__name__}")
    if isinstance(contexts, (str, bytes, bytearray)):
        raise ValueError("contexts must be a sequence of str")
    try:
        context_list = list(contexts)
    except TypeError as exc:
        raise ValueError("contexts must be a sequence of str") from exc
    for ctx in context_list:
        if not isinstance(ctx, str):
            raise ValueError(
                f"contexts entries must be str, got {type(ctx).__name__}"
            )

    max_context_tokens = _require_int(
        "max_context_tokens", max_context_tokens, minimum=0
    )
    max_context_item_tokens = _require_int(
        "max_context_item_tokens", max_context_item_tokens, minimum=1
    )
    max_question_tokens = _require_int(
        "max_question_tokens", max_question_tokens, minimum=1
    )
    max_answer_tokens = _require_int(
        "max_answer_tokens", max_answer_tokens, minimum=0
    )
    max_total_tokens = _require_int(
        "max_total_tokens", max_total_tokens, minimum=1
    )
    allowed = max_total_tokens - max_answer_tokens
    if allowed < 1:
        raise ValueError(
            "max_total_tokens must exceed max_answer_tokens by at least 1, "
            f"got total={max_total_tokens}, answer={max_answer_tokens}"
        )

    wrapper_tokens = len(tokenizer.encode(_assemble_rag_prompt([], "")))
    q_budget = max(1, max_question_tokens - wrapper_tokens)
    question = _fit_text_to_tokens(
        question,
        tokenizer,
        q_budget,
        preserve_trailing_space=True,
    )

    ctx_cap = max_context_tokens
    selected = _select_contexts(
        context_list,
        tokenizer,
        ctx_cap,
        max_item_tokens=max_context_item_tokens,
    )
    prompt = _assemble_rag_prompt(selected, question)

    while len(tokenizer.encode(prompt)) > allowed:
        if selected:
            overflow = len(tokenizer.encode(prompt)) - allowed
            used = sum(len(tokenizer.encode(ctx)) for ctx in selected)
            new_cap = min(ctx_cap - 1, max(0, used - overflow))
            if new_cap >= ctx_cap:
                new_cap = ctx_cap - 1
            ctx_cap = max(0, new_cap)
            selected = (
                _select_contexts(
                    context_list,
                    tokenizer,
                    ctx_cap,
                    max_item_tokens=max_context_item_tokens,
                )
                if ctx_cap > 0
                else []
            )
            prompt = _assemble_rag_prompt(selected, question)
            continue
        q_ids = tokenizer.encode(question)
        if not q_ids:
            prompt_ids = tokenizer.encode(prompt)
            return _decode_utf8_prefix(prompt_ids, tokenizer, allowed), ()
        overflow = len(tokenizer.encode(prompt)) - allowed
        new_len = max(0, len(q_ids) - max(1, overflow))
        new_question = _fit_text_to_tokens(
            question,
            tokenizer,
            new_len,
            preserve_trailing_space=question.endswith(" "),
        )
        # Shrink guard: guarantee progress even if trailing-space or UTF-8
        # boundaries kept length unchanged.
        if len(tokenizer.encode(new_question)) >= len(q_ids):
            new_question = _decode_utf8_prefix(
                q_ids, tokenizer, max(0, len(q_ids) - 1)
            )
        question = new_question
        prompt = _assemble_rag_prompt([], question)
        if not question and len(tokenizer.encode(prompt)) > allowed:
            prompt_ids = tokenizer.encode(prompt)
            return _decode_utf8_prefix(prompt_ids, tokenizer, allowed), ()

    return prompt, tuple(selected)


def build_rag_prompt(
    question: str,
    contexts: Sequence[str],
    tokenizer: Any,
    *,
    max_context_tokens: int = 144,
    max_context_item_tokens: int = _MAX_CONTEXT_ITEM_TOKENS,
    max_question_tokens: int = 80,
    max_answer_tokens: int = 32,
    max_total_tokens: int = 256,
) -> str:
    """Build a RAG prompt whose encoding fits ``max_total - max_answer`` tokens."""
    prompt, _rendered = render_rag_prompt(
        question,
        contexts,
        tokenizer,
        max_context_tokens=max_context_tokens,
        max_context_item_tokens=max_context_item_tokens,
        max_question_tokens=max_question_tokens,
        max_answer_tokens=max_answer_tokens,
        max_total_tokens=max_total_tokens,
    )
    return prompt


def _top_non_gold_positions(
    index: BM25Index,
    scores: Sequence[float],
    query: str,
    lang: str,
    family_id: str,
    limit: int,
    positions_by_chunk_id: Sequence[int],
) -> list[int]:
    """Return up to ``limit`` non-gold chunk positions ranked by BM25 score.

    Selection is identical to a full sort over every chunk with key
    ``(-score, chunk_id)``: positive-score candidates (collected from the query
    term postings) are pulled with ``heapq.nsmallest``, then any shortfall is
    padded with the lowest-``chunk_id`` remaining non-gold chunks (all of which
    have score 0.0).
    """
    if limit <= 0:
        return []
    candidate_positions: set[int] = set()
    for term in bm25_tokenize(query, lang=lang):
        for chunk_idx, _tf in index.postings.get(term, ()):
            candidate_positions.add(chunk_idx)
    positive = [
        pos
        for pos in candidate_positions
        if index.chunks[pos].family_id != family_id and scores[pos] > 0.0
    ]
    selected = heapq.nsmallest(
        limit,
        positive,
        key=lambda pos: (-scores[pos], index.chunks[pos].chunk_id),
    )
    if len(selected) < limit:
        chosen = set(selected)
        for pos in positions_by_chunk_id:
            if index.chunks[pos].family_id == family_id or pos in chosen:
                continue
            selected.append(pos)
            if len(selected) == limit:
                break
    return selected


def build_mixed_context_sft(
    sft_items: Sequence[Mapping[str, Any]],
    index: BM25Index,
    tokenizer: Any,
    *,
    mix: tuple[float, float, float] = (0.50, 0.25, 0.25),
    top_k: int = DEFAULT_TOP_K,
    seed: int = 0,
    max_answer_tokens: int = 32,
) -> tuple[list[EncodedExample], dict[str, Any]]:
    """Build train_sft examples with mixed retrieval-context regimes.

    Deterministically partitions ``sft_items`` into exact counts of
    ``gold_plus_distractors``, ``distractors_only``, and ``no_context``
    examples, encodes each with a 256-token budget, and rejects any item whose
    split is not ``"train_sft"`` or whose answer exceeds ``max_answer_tokens``.
    """
    if not isinstance(index, BM25Index):
        raise ValueError(
            f"index must be a BM25Index, got {type(index).__name__}"
        )
    if isinstance(sft_items, (str, bytes, bytearray)):
        raise ValueError("sft_items must be a sequence of mappings")
    try:
        items = list(sft_items)
    except TypeError as exc:
        raise ValueError("sft_items must be a sequence of mappings") from exc
    if not items:
        raise ValueError("sft_items must be non-empty")

    if len(mix) != 3:
        raise ValueError(f"mix must have length 3, got {len(mix)}")
    mix_values = tuple(_require_finite_float("mix entry", m) for m in mix)
    if any(m < 0.0 or m > 1.0 for m in mix_values):
        raise ValueError(f"mix entries must lie in [0, 1], got {mix_values}")
    if abs(sum(mix_values) - 1.0) > 1e-6:
        raise ValueError(f"mix must sum to 1.0, got {sum(mix_values)}")
    top_k = _require_int("top_k", top_k, minimum=1)
    seed = _require_int("seed", seed, minimum=0)
    max_answer_tokens = _require_int(
        "max_answer_tokens", max_answer_tokens, minimum=1
    )

    validated: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError(
                f"sft_items entries must be mappings, got {type(item).__name__}"
            )
        split = item.get("split")
        if split != "train_sft":
            raise ValueError(
                f"SFT item split must be 'train_sft', got {split!r}"
            )
        lang = item.get("lang")
        if lang not in _LANGS:
            raise ValueError(f"SFT item lang must be one of {_LANGS}, got {lang!r}")
        family_id = item.get("family_id")
        if not isinstance(family_id, str) or not family_id:
            raise ValueError("SFT item family_id must be a non-empty str")
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("SFT item prompt must be a non-empty str")
        answer = item.get("answer")
        if not isinstance(answer, str) or not answer:
            raise ValueError("SFT item answer must be a non-empty str")
        n_answer_tokens = len(tokenizer.encode(answer, add_eos=True))
        if n_answer_tokens > max_answer_tokens:
            raise ValueError(
                f"SFT item answer has {n_answer_tokens} tokens, exceeding "
                f"max_answer_tokens={max_answer_tokens}"
            )
        validated.append(
            {
                "lang": lang,
                "family_id": family_id,
                "prompt": prompt,
                "answer": answer,
            }
        )

    n_items = len(validated)
    n_gold = int(round(n_items * mix_values[0]))
    n_dist = int(round(n_items * mix_values[1]))
    n_noctx = n_items - n_gold - n_dist
    if n_noctx < 0:
        # Guard against rounding overshoot for unusual mixes.
        n_gold = max(0, n_gold - (-n_noctx))
        n_noctx = n_items - n_gold - n_dist
    if n_noctx < 0:
        n_dist = max(0, n_dist + n_noctx)
        n_noctx = 0

    family_positions: dict[str, list[int]] = {}
    for pos, chunk in enumerate(index.chunks):
        family_positions.setdefault(chunk.family_id, []).append(pos)
    positions_by_chunk_id = sorted(
        range(len(index.chunks)),
        key=lambda pos: index.chunks[pos].chunk_id,
    )

    rng = random.Random(seed)
    labels = (
        ["gold_plus_distractors"] * n_gold
        + ["distractors_only"] * n_dist
        + ["no_context"] * n_noctx
    )
    rng.shuffle(labels)

    examples: list[EncodedExample] = []
    max_prompt_tokens = 0
    max_input_tokens = 0
    max_target_tokens = 0
    counts = {
        "gold_plus_distractors": 0,
        "distractors_only": 0,
        "no_context": 0,
    }

    for item, regime in zip(validated, labels):
        lang = item["lang"]
        family_id = item["family_id"]
        query = item["prompt"]
        answer = item["answer"]

        contexts: list[str] = []
        if regime != "no_context":
            scores = index._scores_for_query(query, lang=lang)
            non_gold_count = len(index.chunks) - len(
                family_positions.get(family_id, ())
            )
            n_distractors = min(
                top_k - 1 if regime == "gold_plus_distractors" else top_k,
                non_gold_count,
            )
            distractor_positions = _top_non_gold_positions(
                index,
                scores,
                query,
                lang,
                family_id,
                n_distractors,
                positions_by_chunk_id,
            )

            if regime == "gold_plus_distractors":
                gold_positions = family_positions.get(family_id, [])
                if gold_positions:
                    answer_norm = _normalize_for_match(
                        answer, lang, is_answer=True
                    )
                    matching = [
                        pos
                        for pos in gold_positions
                        if contains_normalized_answer(
                            _normalize_for_match(
                                index.chunks[pos].text, index.chunks[pos].lang
                            ),
                            answer_norm,
                        )
                    ]
                    pool = matching if matching else gold_positions
                    best_gold = min(
                        pool,
                        key=lambda pos: (
                            -scores[pos],
                            index.chunks[pos].chunk_id,
                        ),
                    )
                    contexts.append(index.chunks[best_gold].text)
                contexts.extend(
                    index.chunks[pos].text for pos in distractor_positions
                )
                if len(contexts) > 1:
                    rng.shuffle(contexts)
            else:
                contexts = [
                    index.chunks[pos].text for pos in distractor_positions
                ]

        prompt = build_rag_prompt(
            query, contexts, tokenizer, max_answer_tokens=max_answer_tokens
        )
        prompt_tokens = len(tokenizer.encode(prompt))
        example = encode_qa_pair(prompt, answer, tokenizer, 256)
        examples.append(example)
        counts[regime] += 1
        max_prompt_tokens = max(max_prompt_tokens, prompt_tokens)
        max_input_tokens = max(max_input_tokens, len(example.input_ids))
        max_target_tokens = max(max_target_tokens, len(example.target_ids))

    stats: dict[str, Any] = {
        "n_examples": len(examples),
        "gold_plus_distractors": counts["gold_plus_distractors"],
        "distractors_only": counts["distractors_only"],
        "no_context": counts["no_context"],
        "max_prompt_tokens": max_prompt_tokens,
        "max_input_tokens": max_input_tokens,
        "max_target_tokens": max_target_tokens,
        "top_k": top_k,
        "seed": seed,
        "mix": list(mix_values),
    }
    return examples, stats


def evaluate_retrieval(
    index: BM25Index,
    queries: Sequence[Mapping[str, Any]],
    *,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Evaluate doc-level and answer-bearing retrieval on query mappings."""
    if not isinstance(index, BM25Index):
        raise ValueError(
            f"index must be a BM25Index, got {type(index).__name__}"
        )
    if isinstance(queries, (str, bytes, bytearray)):
        raise ValueError("queries must be a sequence of mappings")
    try:
        query_list = list(queries)
    except TypeError as exc:
        raise ValueError("queries must be a sequence of mappings") from exc
    if not query_list:
        raise ValueError("queries must be non-empty")
    top_k = _require_int("top_k", top_k, minimum=1)

    hits_at_1 = 0
    hits_at_k = 0
    reciprocal_rank_sum = 0.0
    answer_hits = 0
    elapsed_seconds = 0.0

    for query in query_list:
        if not isinstance(query, Mapping):
            raise ValueError(
                f"queries entries must be mappings, got {type(query).__name__}"
            )
        query_text = query.get("query")
        if not isinstance(query_text, str) or not query_text:
            raise ValueError("query must be a non-empty str")
        lang = query.get("lang")
        if lang not in _LANGS:
            raise ValueError(f"query lang must be one of {_LANGS}, got {lang!r}")
        gold_family_id = query.get("gold_family_id")
        if not isinstance(gold_family_id, str) or not gold_family_id:
            raise ValueError("gold_family_id must be a non-empty str")
        gold_answer = query.get("gold_answer")
        if not isinstance(gold_answer, str) or not gold_answer:
            raise ValueError("gold_answer must be a non-empty str")

        start = time.perf_counter()
        results = index.search(query_text, top_k=top_k, lang=lang)
        elapsed_seconds += time.perf_counter() - start

        doc_hit_ranks = [
            res.rank
            for res in results
            if res.chunk.family_id == gold_family_id
        ]
        if doc_hit_ranks:
            hits_at_k += 1
            reciprocal_rank_sum += 1.0 / doc_hit_ranks[0]
            if doc_hit_ranks[0] == 1:
                hits_at_1 += 1

        gold_norm = _normalize_for_match(gold_answer, lang, is_answer=True)
        answer_hit = bool(gold_norm) and any(
            res.chunk.family_id == gold_family_id
            and contains_normalized_answer(
                _normalize_for_match(res.chunk.text, res.chunk.lang),
                gold_norm,
            )
            for res in results
        )
        if answer_hit:
            answer_hits += 1

    n_queries = len(query_list)
    return {
        "n_queries": n_queries,
        "top_k": top_k,
        "doc_recall_at_1": hits_at_1 / n_queries,
        "doc_recall_at_k": hits_at_k / n_queries,
        "doc_mrr": reciprocal_rank_sum / n_queries,
        "answer_recall_at_k": answer_hits / n_queries,
        "avg_retrieval_ms_dev_only": (elapsed_seconds / n_queries) * 1000.0,
    }


def evidence_faithfulness(
    predictions: Sequence[Mapping[str, Any]],
    contexts_list: Sequence[Sequence[str]],
    *,
    langs: Sequence[str],
) -> dict[str, Any]:
    """Measure how often predictions are grounded in their retrieval contexts."""
    if isinstance(predictions, (str, bytes, bytearray)):
        raise ValueError("predictions must be a sequence of mappings")
    try:
        pred_list = list(predictions)
    except TypeError as exc:
        raise ValueError("predictions must be a sequence of mappings") from exc

    if isinstance(contexts_list, (str, bytes, bytearray)):
        raise ValueError("contexts_list must be a sequence of context sequences")
    try:
        context_lists = list(contexts_list)
    except TypeError as exc:
        raise ValueError("contexts_list must be a sequence of context sequences") from exc

    if isinstance(langs, (str, bytes, bytearray)):
        raise ValueError("langs must be a sequence of language codes")
    try:
        lang_list = list(langs)
    except TypeError as exc:
        raise ValueError("langs must be a sequence of language codes") from exc

    if not (len(pred_list) == len(context_lists) == len(lang_list)):
        raise ValueError(
            "predictions, contexts_list, and langs must have the same length"
        )

    total = len(pred_list)
    grounded_predictions = 0
    correct_total = 0
    correct_grounded = 0

    for prediction, contexts, lang in zip(pred_list, context_lists, lang_list):
        if not isinstance(prediction, Mapping):
            raise ValueError(
                f"predictions entries must be mappings, got "
                f"{type(prediction).__name__}"
            )
        if lang not in _LANGS:
            raise ValueError(f"langs entries must be one of {_LANGS}, got {lang!r}")
        predicted = prediction.get("predicted")
        if not isinstance(predicted, str):
            raise ValueError("prediction 'predicted' must be a str")
        if "correct" not in prediction:
            raise ValueError("prediction missing key 'correct'")
        correct = prediction["correct"]
        if not isinstance(correct, bool):
            raise ValueError("prediction 'correct' must be a bool")

        if isinstance(contexts, (str, bytes, bytearray)):
            raise ValueError("contexts_list entries must be sequences of str")
        try:
            ctx_items = list(contexts)
        except TypeError as exc:
            raise ValueError(
                "contexts_list entries must be sequences of str"
            ) from exc
        normalized_contexts = []
        for ctx in ctx_items:
            if not isinstance(ctx, str):
                raise ValueError("context entries must be str")
            normalized_contexts.append(_normalize_for_match(ctx, lang))
        predicted_norm = _normalize_for_match(
            predicted, lang, is_answer=True
        )
        grounded = any(
            contains_normalized_answer(ctx_norm, predicted_norm)
            for ctx_norm in normalized_contexts
        )
        if not grounded and _ALREADY_NORM_DECIMAL_RE.match(predicted.strip()):
            predicted_alt = _normalize_for_match(
                predicted, lang, is_answer=False
            )
            grounded = any(
                contains_normalized_answer(ctx_norm, predicted_alt)
                for ctx_norm in normalized_contexts
            )

        if grounded:
            grounded_predictions += 1
        if correct:
            correct_total += 1
            if grounded:
                correct_grounded += 1

    return {
        "total": total,
        "grounded_predictions": grounded_predictions,
        "grounded_rate": grounded_predictions / total if total else 0.0,
        "correct_total": correct_total,
        "correct_grounded": correct_grounded,
        "correct_grounded_rate": (
            correct_grounded / correct_total if correct_total else 0.0
        ),
    }
