"""Minimal byte-level tokenizer with three special tokens.

Vocabulary layout:
  - IDs 0..255 map 1:1 to the raw byte values 0..255.
  - IDs 256, 257, 258 are the special tokens ``<pad>``, ``<bos>``, ``<eos>``.

This is intentionally simple and lossless: any ``bytes`` object round-trips
through ``encode_bytes`` / ``decode_bytes`` and any valid UTF-8 ``str``
round-trips through ``encode`` / ``decode``.
"""

from __future__ import annotations

from collections.abc import Sequence

PAD_ID: int = 256
BOS_ID: int = 257
EOS_ID: int = 258
VOCAB_SIZE: int = 259
BYTE_VOCAB_SIZE: int = 256

__all__ = [
    "PAD_ID",
    "BOS_ID",
    "EOS_ID",
    "VOCAB_SIZE",
    "ByteTokenizer",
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
