"""Minimal byte-level tokenizer with three special tokens.

Vocabulary layout:
  - IDs 0..255 map 1:1 to the raw byte values 0..255.
  - IDs 256, 257, 258 are the special tokens ``<pad>``, ``<bos>``, ``<eos>``.

This is intentionally simple and lossless: any ``bytes`` object round-trips
through ``encode_bytes`` / ``decode_bytes`` and any valid UTF-8 ``str``
round-trips through ``encode`` / ``decode``.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

PAD_ID: int = 256
BOS_ID: int = 257
EOS_ID: int = 258
VOCAB_SIZE: int = 259
BASE_VOCAB_SIZE: int = VOCAB_SIZE
BYTE_VOCAB_SIZE: int = 256

_SPECIAL_IDS = frozenset({PAD_ID, BOS_ID, EOS_ID})

# Fast byte-friendly pre-tokenizer: every string partitions losslessly into
# chunks whose concatenation equals the original string.
_PRETOKENIZE_RE = re.compile(r" ?[^\W\d_]+| ?\d+|\s+|.", re.DOTALL)

__all__ = [
    "PAD_ID",
    "BOS_ID",
    "EOS_ID",
    "VOCAB_SIZE",
    "BASE_VOCAB_SIZE",
    "ByteTokenizer",
    "ByteBPETokenizer",
    "measure_fertility",
]


class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer with fixed special token IDs."""

    def __init__(self) -> None:
        self.vocab_size: int = VOCAB_SIZE
        self.pad_id: int = PAD_ID
        self.bos_id: int = BOS_ID
        self.eos_id: int = EOS_ID
        self.special_tokens: dict[str, int] = {
            "<pad>": PAD_ID,
            "<bos>": BOS_ID,
            "<eos>": EOS_ID,
        }

    def encode_bytes(
        self,
        data: bytes,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode raw bytes into token IDs, optionally wrapped with BOS/EOS."""
        if not isinstance(data, (bytes, bytearray)):
            raise ValueError(
                f"encode_bytes expects bytes or bytearray, got {type(data).__name__}"
            )
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(data)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode_bytes(
        self,
        ids: Sequence[int],
        *,
        skip_special: bool = True,
    ) -> bytes:
        """Decode token IDs back into raw bytes.

        When ``skip_special`` is True, special token IDs are ignored. When it
        is False, any special token ID is rejected with ``ValueError``.
        """
        validated = self._validate_ids(ids, skip_special=skip_special)
        return bytes(validated)

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode a Unicode string as UTF-8 bytes into token IDs."""
        if not isinstance(text, str):
            raise ValueError(
                f"encode expects str, got {type(text).__name__}"
            )
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"text is not valid UTF-8: {exc}") from exc
        return self.encode_bytes(data, add_bos=add_bos, add_eos=add_eos)

    def decode(
        self,
        ids: Sequence[int],
        *,
        skip_special: bool = True,
    ) -> str:
        """Decode token IDs into a Unicode string.

        Invalid UTF-8 byte sequences are replaced with U+FFFD rather than
        raising, since arbitrary sampled token IDs may not be valid UTF-8.
        """
        data = self.decode_bytes(ids, skip_special=skip_special)
        return data.decode("utf-8", errors="replace")

    def _validate_ids(
        self,
        ids: Sequence[int],
        *,
        skip_special: bool,
    ) -> bytearray:
        """Validate token IDs and return their payload bytes."""
        if isinstance(ids, (str, bytes, bytearray)):
            raise ValueError(
                "token IDs must be a sequence of ints, not str/bytes"
            )
        try:
            iterator = iter(ids)
        except TypeError as exc:
            raise ValueError(
                f"token IDs must be iterable, got {type(ids).__name__}"
            ) from exc

        out = bytearray()
        for tok_id in iterator:
            if isinstance(tok_id, bool) or not isinstance(tok_id, int):
                raise ValueError(
                    f"token ID must be an int, got {type(tok_id).__name__}"
                )
            if not 0 <= tok_id < self.vocab_size:
                raise ValueError(
                    f"token ID {tok_id} out of range [0, {self.vocab_size})"
                )
            if tok_id >= BYTE_VOCAB_SIZE:
                if skip_special:
                    continue
                raise ValueError(
                    f"special token ID {tok_id} not allowed with skip_special=False"
                )
            out.append(tok_id)
        return out


class ByteBPETokenizer:
    """Byte-level BPE tokenizer built on top of the 259-token base vocabulary.

    Merge ``i`` creates token ID ``BASE_VOCAB_SIZE + i`` from the pair
    ``(a, b)``. All token IDs decode back to the exact concatenation of their
    constituent byte values, so encoding and decoding are lossless.
    """

    def __init__(self, merges: Sequence[tuple[int, int]] = ()) -> None:
        if isinstance(merges, (str, bytes, bytearray)):
            raise ValueError("merges must be a sequence of (a, b) int pairs")
        try:
            items = list(merges)
        except TypeError as exc:
            raise ValueError(
                f"merges must be iterable, got {type(merges).__name__}"
            ) from exc

        normalized: list[tuple[int, int]] = []
        ranks: dict[tuple[int, int], int] = {}
        token_bytes: list[bytes] = [bytes([i]) for i in range(BYTE_VOCAB_SIZE)]
        token_bytes.extend([b"", b"", b""])  # <pad>, <bos>, <eos>

        for i, item in enumerate(items):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(
                    f"merge {i} must be a pair of ints, got {item!r}"
                )
            a, b = item
            if (
                isinstance(a, bool)
                or not isinstance(a, int)
                or isinstance(b, bool)
                or not isinstance(b, int)
            ):
                raise ValueError(
                    f"merge {i} must contain true ints, got {item!r}"
                )
            new_id = BASE_VOCAB_SIZE + i
            if not (0 <= a < new_id) or not (0 <= b < new_id):
                raise ValueError(
                    f"merge {i} references token ID outside [0, {new_id}): "
                    f"({a}, {b})"
                )
            if a in _SPECIAL_IDS or b in _SPECIAL_IDS:
                raise ValueError(
                    f"merge {i} must not reference special token IDs: "
                    f"({a}, {b})"
                )
            pair = (int(a), int(b))
            if pair in ranks:
                raise ValueError(f"duplicate merge pair {pair!r} at index {i}")
            normalized.append(pair)
            ranks[pair] = i
            token_bytes.append(token_bytes[a] + token_bytes[b])

        self.merges: tuple[tuple[int, int], ...] = tuple(normalized)
        self.vocab_size: int = BASE_VOCAB_SIZE + len(self.merges)
        self.pad_id: int = PAD_ID
        self.bos_id: int = BOS_ID
        self.eos_id: int = EOS_ID
        self.special_tokens: dict[str, int] = {
            "<pad>": PAD_ID,
            "<bos>": BOS_ID,
            "<eos>": EOS_ID,
        }
        self._ranks: dict[tuple[int, int], int] = ranks
        self._token_bytes: list[bytes] = token_bytes
        self._cache: dict[bytes, tuple[int, ...]] = {}

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int,
    ) -> ByteBPETokenizer:
        """Learn BPE merges greedily from texts up to ``vocab_size``."""
        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or vocab_size < BASE_VOCAB_SIZE
        ):
            raise ValueError(
                f"vocab_size must be an int >= {BASE_VOCAB_SIZE}, "
                f"got {vocab_size!r}"
            )
        if isinstance(texts, (str, bytes, bytearray)):
            raise ValueError("texts must be an iterable of str, not a str/bytes")
        try:
            iterator = iter(texts)
        except TypeError as exc:
            raise ValueError(
                f"texts must be iterable, got {type(texts).__name__}"
            ) from exc

        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for text in iterator:
            if not isinstance(text, str):
                raise ValueError(
                    f"texts must contain only str, got {type(text).__name__}"
                )
            try:
                text.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError(f"text is not valid UTF-8: {exc}") from exc
            for chunk in _PRETOKENIZE_RE.findall(text):
                chunk_counts[tuple(chunk.encode("utf-8"))] += 1

        words: list[list[int]] = []
        freqs: list[int] = []
        for chunk, freq in chunk_counts.items():
            words.append(list(chunk))
            freqs.append(freq)

        pair_counts: dict[tuple[int, int], int] = {}
        pair_words: dict[tuple[int, int], set[int]] = {}
        for idx, word in enumerate(words):
            freq = freqs[idx]
            seen: set[tuple[int, int]] = set()
            for pair in zip(word, word[1:]):
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                seen.add(pair)
            for pair in seen:
                pair_words.setdefault(pair, set()).add(idx)

        heap: list[tuple[int, tuple[int, int]]] = [
            (-count, pair) for pair, count in pair_counts.items()
        ]
        heapq.heapify(heap)

        max_merges = vocab_size - BASE_VOCAB_SIZE
        merges: list[tuple[int, int]] = []
        new_id = BASE_VOCAB_SIZE

        while len(merges) < max_merges:
            best_pair: tuple[int, int] | None = None
            best_count = 0
            while heap:
                neg_count, pair = heapq.heappop(heap)
                current = pair_counts.get(pair)
                if current is not None and -neg_count == current:
                    best_pair = pair
                    best_count = current
                    break
            if best_pair is None or best_count < 2:
                break

            a, b = best_pair
            affected = list(pair_words.get(best_pair, ()))
            touched: set[tuple[int, int]] = set()
            for idx in affected:
                word = words[idx]
                freq = freqs[idx]
                old_pairs = set(zip(word, word[1:]))
                for pair in zip(word, word[1:]):
                    remaining = pair_counts.get(pair, 0) - freq
                    if remaining > 0:
                        pair_counts[pair] = remaining
                    else:
                        pair_counts.pop(pair, None)
                    touched.add(pair)
                for pair in old_pairs:
                    members = pair_words.get(pair)
                    if members is not None:
                        members.discard(idx)
                        if not members:
                            pair_words.pop(pair, None)

                new_word: list[int] = []
                i = 0
                n = len(word)
                while i < n:
                    if i + 1 < n and word[i] == a and word[i + 1] == b:
                        new_word.append(new_id)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                words[idx] = new_word

                new_pairs = set(zip(new_word, new_word[1:]))
                for pair in zip(new_word, new_word[1:]):
                    pair_counts[pair] = pair_counts.get(pair, 0) + freq
                    touched.add(pair)
                for pair in new_pairs:
                    pair_words.setdefault(pair, set()).add(idx)

            for pair in touched:
                count = pair_counts.get(pair)
                if count is not None and count > 0:
                    heapq.heappush(heap, (-count, pair))

            merges.append((a, b))
            new_id += 1

        return cls(merges)

    def _bpe_encode_chunk(self, chunk_bytes: bytes) -> tuple[int, ...]:
        cached = self._cache.get(chunk_bytes)
        if cached is not None:
            return cached
        ids: list[int] = list(chunk_bytes)
        ranks = self._ranks
        while len(ids) > 1:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            a, b = best_pair
            merged_id = BASE_VOCAB_SIZE + best_rank
            merged: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    merged.append(merged_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        result = tuple(ids)
        if len(self._cache) > 200_000:
            self._cache.clear()
        self._cache[chunk_bytes] = result
        return result

    def encode_bytes(
        self,
        data: bytes,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode raw bytes into token IDs, optionally wrapped with BOS/EOS."""
        if not isinstance(data, (bytes, bytearray)):
            raise ValueError(
                f"encode_bytes expects bytes or bytearray, got {type(data).__name__}"
            )
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self._bpe_encode_chunk(bytes(data)))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode_bytes(
        self,
        ids: Sequence[int],
        *,
        skip_special: bool = True,
    ) -> bytes:
        """Decode token IDs back into raw bytes."""
        if isinstance(ids, (str, bytes, bytearray, dict, set, frozenset)):
            raise ValueError(
                "token IDs must be a sequence of ints, not "
                f"{type(ids).__name__}"
            )
        try:
            iterator = iter(ids)
        except TypeError as exc:
            raise ValueError(
                f"token IDs must be iterable, got {type(ids).__name__}"
            ) from exc

        out = bytearray()
        for tok_id in iterator:
            if isinstance(tok_id, bool) or not isinstance(tok_id, int):
                raise ValueError(
                    f"token ID must be an int, got {type(tok_id).__name__}"
                )
            if not 0 <= tok_id < self.vocab_size:
                raise ValueError(
                    f"token ID {tok_id} out of range [0, {self.vocab_size})"
                )
            if tok_id in _SPECIAL_IDS:
                if skip_special:
                    continue
                raise ValueError(
                    f"special token ID {tok_id} not allowed with skip_special=False"
                )
            out.extend(self._token_bytes[tok_id])
        return bytes(out)

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode a Unicode string as UTF-8 bytes into token IDs."""
        if not isinstance(text, str):
            raise ValueError(f"encode expects str, got {type(text).__name__}")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"text is not valid UTF-8: {exc}") from exc
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for chunk in _PRETOKENIZE_RE.findall(text):
            ids.extend(self._bpe_encode_chunk(chunk.encode("utf-8")))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(
        self,
        ids: Sequence[int],
        *,
        skip_special: bool = True,
    ) -> str:
        """Decode token IDs into a Unicode string (invalid UTF-8 replaced)."""
        data = self.decode_bytes(ids, skip_special=skip_special)
        return data.decode("utf-8", errors="replace")

    def truncate(self, vocab_size: int) -> ByteBPETokenizer:
        """Return a tokenizer keeping only merges below ``vocab_size``."""
        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or not BASE_VOCAB_SIZE <= vocab_size <= self.vocab_size
        ):
            raise ValueError(
                f"vocab_size must be an int in "
                f"[{BASE_VOCAB_SIZE}, {self.vocab_size}], got {vocab_size!r}"
            )
        keep = vocab_size - BASE_VOCAB_SIZE
        return type(self)(self.merges[:keep])

    def save(self, path: Path) -> None:
        """Write the tokenizer definition as JSON."""
        payload = {
            "format": "slm-byte-bpe-v1",
            "base_vocab_size": BASE_VOCAB_SIZE,
            "special_tokens": dict(self.special_tokens),
            "merges": [[a, b] for a, b in self.merges],
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> ByteBPETokenizer:
        """Load a tokenizer saved with :meth:`save`."""
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"failed to load tokenizer JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("tokenizer JSON must be an object")
        if raw.get("format") != "slm-byte-bpe-v1":
            raise ValueError(f"unsupported tokenizer format: {raw.get('format')!r}")
        base_vocab_size = raw.get("base_vocab_size")
        if (
            isinstance(base_vocab_size, bool)
            or type(base_vocab_size) is not int
            or base_vocab_size != BASE_VOCAB_SIZE
        ):
            raise ValueError(
                f"unsupported base_vocab_size: {base_vocab_size!r}"
            )
        if "special_tokens" in raw and raw["special_tokens"] != {
            "<pad>": PAD_ID,
            "<bos>": BOS_ID,
            "<eos>": EOS_ID,
        }:
            raise ValueError(
                f"unsupported special_tokens: {raw['special_tokens']!r}"
            )
        merges_raw = raw.get("merges")
        if not isinstance(merges_raw, list):
            raise ValueError("tokenizer JSON must contain a 'merges' list")
        merges: list[tuple[int, int]] = []
        for item in merges_raw:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"invalid merge entry: {item!r}")
            merges.append((item[0], item[1]))
        return cls(merges)


def measure_fertility(
    tokenizer: ByteTokenizer | ByteBPETokenizer,
    texts: Sequence[str],
) -> dict[str, float]:
    """Measure tokenizer fertility and compression over a text corpus."""
    if isinstance(texts, (str, bytes, bytearray)):
        raise ValueError("texts must be a sequence of str, not a str/bytes")
    try:
        items = list(texts)
    except TypeError as exc:
        raise ValueError(
            f"texts must be iterable, got {type(texts).__name__}"
        ) from exc
    if not items:
        raise ValueError("texts must be non-empty")

    n_words = 0
    n_bytes = 0
    n_tokens = 0
    for text in items:
        if not isinstance(text, str):
            raise ValueError(
                f"texts must contain only str, got {type(text).__name__}"
            )
        try:
            raw = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"text is not valid UTF-8: {exc}") from exc
        n_words += len(text.split())
        n_bytes += len(raw)
        n_tokens += len(tokenizer.encode(text))

    return {
        "n_texts": len(items),
        "n_words": n_words,
        "n_bytes": n_bytes,
        "n_tokens": n_tokens,
        "tokens_per_word": n_tokens / max(1, n_words),
        "bytes_per_token": n_bytes / max(1, n_tokens),
    }
