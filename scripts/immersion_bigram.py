"""Add-one word bigram baseline for SPEC-IMM-S (scripts/immersion_bigram.py).

Pure standard library. `Bigram(texts)` learns lowercase word/punctuation
bigrams in memory from a list of single-language passages. A sentence-start
marker `<s>` precedes each sentence and `.`/`!`/`?` terminate sentences; no
pairs cross sentence or passage boundaries.

`score(sentence)` returns the summed natural-log probability of the sentence
from `<s>` through its final period (or `!`/`?`; a period is appended when one
is missing). Unseen tokens share one unknown bucket under add-one smoothing
over the observed vocabulary plus unknown.

L1/L2 tests: tests/spec_immersion_bigram.py.
"""
from __future__ import annotations

import math
import re
from collections import Counter

BOS = "<s>"
TERMINATORS = frozenset(".!?")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens and single-character punctuation tokens."""
    return _TOKEN_RE.findall(text.lower())


def sentences(text: str):
    """Yield token lists, each ending in a terminator except possibly the last."""
    current: list[str] = []
    for token in tokenize(text):
        current.append(token)
        if token in TERMINATORS:
            yield current
            current = []
    if current:
        yield current


class Bigram:
    """In-memory add-one word bigram model over training passages."""

    def __init__(self, texts: list[str]):
        self._pairs: Counter[tuple[str, str]] = Counter()
        self._contexts: Counter[str] = Counter()
        vocab: set[str] = set()
        for text in texts:
            for sent in sentences(text):
                prev = BOS
                for token in sent:
                    self._pairs[(prev, token)] += 1
                    self._contexts[prev] += 1
                    vocab.add(token)
                    prev = token
        self.vocab = frozenset(vocab)
        self._denominator_extra = len(self.vocab) + 1  # vocab + unknown bucket

    def logp(self, token: str, prev: str) -> float:
        """Natural log of P(token | prev) with add-one smoothing."""
        count = self._pairs.get((prev, token), 0)
        denominator = self._contexts.get(prev, 0) + self._denominator_extra
        return math.log((count + 1) / denominator)

    def score(self, sentence: str) -> float:
        """Summed natural log probability from <s> through final period."""
        total = 0.0
        for sent in sentences(sentence):
            if sent[-1] not in TERMINATORS:
                sent = sent + ["."]
            prev = BOS
            for token in sent:
                total += self.logp(token, prev)
                prev = token
        return total

    def seen(self, left: str, right: str) -> bool:
        """Whether lowercase training adjacency (left, right) occurred."""
        return (left.lower(), right.lower()) in self._pairs
