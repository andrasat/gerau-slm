"""Exact text-exposure lookup for SPEC-IMM-FACTORS (read-only).

API:
    lookup = index(texts)       # precompute full texts, sentences, sentence pairs
    counts = exposure(lookup, rows)
    texts = inventories()       # reconstruct the four seed-0 training inventories

``texts`` in ``exposure(texts, rows)`` is the value returned by ``index``; a
raw iterable of training texts is accepted as a convenience and indexed on the
spot. Each row is ``(prompt, answer)`` with prompt format
``"Name verb noun. Name verb noun. Name verb"``. Counts are per row:
    n         rows seen
    exact     completed full passage ``prompt + " " + answer + "."`` in texts
    context   exact two-sentence initial context in texts
    evidence  both evidence sentences individually present in texts
    answer    completed answer sentence individually present in texts

``inventories()`` rebuilds BIND2 corpora and the original STREAM seed-0
packed rows in memory, checks saved preflight hashes (and stream's pinned row
hashes), and decodes packed rows on BOS boundaries. It never runs preflight or
writes files.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import immersion_balanced_binding as bal
import immersion_stream_binding as stream
from immersion_stage_a import original, read, record_hash
from stream_order_check import ROW_HASHES


@dataclass(frozen=True)
class ExposureIndex:
    texts: frozenset[str]
    sentences: frozenset[str]
    contexts: frozenset[str]


def _sentences(text: str) -> list[str]:
    """Split a passage on sentence boundaries, preserving final periods."""
    if not text:
        return []
    parts = text.split(". ")
    return [part + "." for part in parts[:-1]] + [parts[-1]]


def index(texts: Iterable[str]) -> ExposureIndex:
    """Precompute exact full texts, sentences, and adjacent sentence pairs."""
    full = frozenset(texts)
    sentences: set[str] = set()
    contexts: set[str] = set()
    for text in full:
        sents = _sentences(text)
        sentences.update(sents)
        contexts.update(f"{a} {b}" for a, b in zip(sents, sents[1:], strict=False))
    return ExposureIndex(full, frozenset(sentences), frozenset(contexts))


def exposure(texts: ExposureIndex | Iterable[str], rows: Iterable[tuple[str, str]]) -> Counter:
    """Count exact passage, context, evidence-sentence and answer-sentence hits."""
    lookup = texts if isinstance(texts, ExposureIndex) else index(texts)
    counts: Counter = Counter({key: 0 for key in ("n", "exact", "context", "evidence", "answer")})
    for prompt, answer in rows:
        first, second, query = prompt.split(". ")
        evidence1, evidence2 = f"{first}.", f"{second}."
        counts["n"] += 1
        counts["exact"] += int(f"{prompt} {answer}." in lookup.texts)
        counts["context"] += int(f"{evidence1} {evidence2}" in lookup.contexts)
        counts["evidence"] += int(
            evidence1 in lookup.sentences and evidence2 in lookup.sentences
        )
        counts["answer"] += int(f"{query} {answer}." in lookup.sentences)
    return counts


def _decode_rows(rows: list[dict], tok) -> set[str]:
    """Decode every packed scene using its leading BOS boundaries."""
    texts: set[str] = set()
    for row in rows:
        seq = row["input_ids"][: row["supervised_tokens"]]
        starts = [i for i, token in enumerate(seq) if token == tok.bos_id]
        assert starts and starts[0] == 0
        assert len(starts) == len(row["record_ids"])
        for start, stop in zip(starts, starts[1:] + [len(seq)], strict=True):
            text = tok.decode(seq[start + 1 : stop])
            assert text
            texts.add(text)
    return texts


def inventories() -> dict[str, set[str]]:
    """Return the four seed-0 full training-text inventories including background."""
    base, _, tok = original()
    corpora = bal.build_corpora(base)
    bal_lock = read(bal.OUT / "preflight.json")
    for name in ("control", "bind"):
        assert record_hash(corpora[name]) == bal_lock[f"{name}_corpus_sha256"]

    stream_lock = read(stream.OUT / "preflight.json")
    _, forbidden = stream.build_heldout_stream_sets()
    ctrl_rows, bind_rows, _ = stream.pack_matched_stream_rows(
        base, tok, forbidden, num_rows=stream.STEPS * stream.BATCH_SIZE, seed=0
    )
    decoded: dict[str, set[str]] = {}
    for name, rows in (("control", ctrl_rows), ("bind", bind_rows)):
        row_hash = stream._rows_sha256(rows)
        assert row_hash == stream_lock[f"{name}_rows_sha256"] == ROW_HASHES[name]
        decoded[name] = _decode_rows(rows, tok)

    result = {
        "bal_control": {r["text"] for r in corpora["control"]},
        "bal_bind": {r["text"] for r in corpora["bind"]},
        "stream_control": decoded["control"],
        "stream_bind": decoded["bind"],
    }
    background = {r["text"] for r in base}
    assert all(background <= texts for texts in result.values())
    return result
