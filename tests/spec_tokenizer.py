"""SPEC — slm.tokenizer (Step 1 minimal byte tokenizer)
Verification levels per plan §1.7.

Required public interface (`src/slm/tokenizer.py`):
  PAD_ID: int = 256
  BOS_ID: int = 257
  EOS_ID: int = 258
  VOCAB_SIZE: int = 259

  class ByteTokenizer:
    vocab_size: int = 259
    pad_id: int = 256
    bos_id: int = 257
    eos_id: int = 258
    special_tokens: dict[str, int]  # {"<pad>": 256, "<bos>": 257, "<eos>": 258}

    def encode_bytes(self, data: bytes, *, add_bos: bool = False, add_eos: bool = False) -> list[int]: ...
    def decode_bytes(self, ids: Sequence[int], *, skip_special: bool = True) -> bytes: ...
    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]: ...
    def decode(self, ids: Sequence[int], *, skip_special: bool = True) -> str: ...

Properties:
P1 (L3, exhaustive over all 256 byte values and special constants):
    vocab_size == 259, pad_id == 256, bos_id == 257, eos_id == 258,
    special_tokens == {"<pad>": 256, "<bos>": 257, "<eos>": 258},
    and for every b in 0..255: encode_bytes(bytes([b])) == [b] and
    decode_bytes([b]) == bytes([b]).
P2 (L2, Hypothesis): For all byte strings data:
    decode_bytes(encode_bytes(data)) == data, and
    decode_bytes(encode_bytes(data, add_bos=True, add_eos=True), skip_special=True) == data.
P3 (L2, Hypothesis): For all valid Unicode strings text (no lone surrogates):
    decode(encode(text)) == text, and
    decode(encode(text, add_bos=True, add_eos=True), skip_special=True) == text.
P4 (L2, Hypothesis): Determinism and length/range invariants:
    - Two calls/instances produce identical encode_bytes and encode outputs.
    - len(encode_bytes(data, add_bos=ab, add_eos=ae)) == len(data) + int(ab) + int(ae).
    - Every emitted token ID is a true int in [0, vocab_size); payload IDs are in [0, 256);
      first/last IDs equal bos_id/eos_id iff add_bos/add_eos is True.
P5 (L1 + L2, Hypothesis): Validation rejects invalid inputs with ValueError:
    - L1 pinned cases: encode_bytes rejects non-(bytes, bytearray) inputs (str, int, None, list);
      encode rejects non-str inputs (bytes, int, None) and lone-surrogate strings;
      decode_bytes / decode reject non-iterable or str/bytes inputs, non-int or bool token IDs.
    - L2 Hypothesis: arbitrary out-of-range integer IDs (< 0 or >= vocab_size) are rejected
      with ValueError, and decode_bytes(..., skip_special=False) rejects any special ID
      in {256, 257, 258} placed anywhere in a byte-ID sequence.
P6 (L2, CrossHair backend): encode_bytes/decode_bytes round-trip and length identity hold
    under Z3-guided symbolic byte inputs.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings, strategies as st

from slm.tokenizer import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE, ByteTokenizer

TEST_SETTINGS = settings(derandomize=True, max_examples=100, deadline=None)

# Valid Unicode text excluding lone surrogates (UTF-8 encodable).
VALID_TEXT = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=200)


# ---------------------------------------------------------------------------
# P1 (L3, exhaustive over finite byte domain 0..255 + special IDs)
# ---------------------------------------------------------------------------


def test_p1_constants_and_all_256_bytes():
    tok = ByteTokenizer()
    assert VOCAB_SIZE == 259
    assert PAD_ID == 256
    assert BOS_ID == 257
    assert EOS_ID == 258
    assert tok.vocab_size == 259
    assert tok.pad_id == 256
    assert tok.bos_id == 257
    assert tok.eos_id == 258
    assert tok.special_tokens == {"<pad>": 256, "<bos>": 257, "<eos>": 258}
    assert len({tok.pad_id, tok.bos_id, tok.eos_id}) == 3

    for b in range(256):
        raw = bytes([b])
        ids = tok.encode_bytes(raw)
        assert ids == [b]
        assert tok.decode_bytes(ids) == raw
        assert tok.decode_bytes(ids, skip_special=False) == raw


# ---------------------------------------------------------------------------
# P2–P5 (L2, Hypothesis property tests, derandomized)
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(data=st.binary(max_size=256))
def test_p2_bytes_roundtrip(data: bytes):
    tok = ByteTokenizer()
    assert tok.decode_bytes(tok.encode_bytes(data)) == data
    wrapped = tok.encode_bytes(data, add_bos=True, add_eos=True)
    assert tok.decode_bytes(wrapped, skip_special=True) == data


@TEST_SETTINGS
@given(text=VALID_TEXT)
def test_p3_text_roundtrip(text: str):
    tok = ByteTokenizer()
    assert tok.decode(tok.encode(text)) == text
    wrapped = tok.encode(text, add_bos=True, add_eos=True)
    assert tok.decode(wrapped, skip_special=True) == text


@TEST_SETTINGS
@given(
    data=st.binary(max_size=128),
    add_bos=st.booleans(),
    add_eos=st.booleans(),
)
def test_p4_determinism_length_and_range(data: bytes, add_bos: bool, add_eos: bool):
    tok1 = ByteTokenizer()
    tok2 = ByteTokenizer()
    ids1 = tok1.encode_bytes(data, add_bos=add_bos, add_eos=add_eos)
    ids2 = tok2.encode_bytes(data, add_bos=add_bos, add_eos=add_eos)
    assert ids1 == ids2
    text = data.decode("utf-8", errors="replace")
    assert tok1.encode(text, add_bos=add_bos, add_eos=add_eos) == tok2.encode(
        text, add_bos=add_bos, add_eos=add_eos
    )
    assert len(ids1) == len(data) + int(add_bos) + int(add_eos)
    assert all(type(i) is int and 0 <= i < tok1.vocab_size for i in ids1)

    payload = ids1[int(add_bos) : len(ids1) - int(add_eos)]
    assert all(0 <= i < 256 for i in payload)
    if add_bos:
        assert ids1[0] == tok1.bos_id
    if add_eos:
        assert ids1[-1] == tok1.eos_id


INVALID_ENCODE_BYTES = (None, "hello", 123, [1, 2, 3], 1.5)
INVALID_ENCODE_TEXT = (None, b"hello", 123, ["a"], "\ud800")
INVALID_DECODE_SEQS = (
    None,
    "123",
    b"123",
    123,
    [-1],
    [259],
    [1000],
    [True],
    [False],
    [1.0],
    ["a"],
    [None],
)


@pytest.mark.parametrize("bad", INVALID_ENCODE_BYTES)
def test_p5_encode_bytes_rejects_invalid(bad):
    tok = ByteTokenizer()
    with pytest.raises(ValueError):
        tok.encode_bytes(bad)


@pytest.mark.parametrize("bad", INVALID_ENCODE_TEXT)
def test_p5_encode_rejects_invalid(bad):
    tok = ByteTokenizer()
    with pytest.raises(ValueError):
        tok.encode(bad)


@pytest.mark.parametrize("bad", INVALID_DECODE_SEQS)
def test_p5_decode_rejects_invalid_sequences(bad):
    tok = ByteTokenizer()
    with pytest.raises(ValueError):
        tok.decode_bytes(bad)
    with pytest.raises(ValueError):
        tok.decode(bad)


@TEST_SETTINGS
@given(
    bad_id=st.one_of(
        st.integers(max_value=-1),
        st.integers(min_value=VOCAB_SIZE, max_value=10_000_000),
    ),
    prefix=st.lists(st.integers(min_value=0, max_value=255), max_size=6),
    suffix=st.lists(st.integers(min_value=0, max_value=255), max_size=6),
)
def test_p5_decode_rejects_arbitrary_out_of_range_ids(bad_id, prefix, suffix):
    tok = ByteTokenizer()
    ids = prefix + [bad_id] + suffix
    with pytest.raises(ValueError):
        tok.decode_bytes(ids)
    with pytest.raises(ValueError):
        tok.decode(ids)


@TEST_SETTINGS
@given(
    prefix=st.lists(st.integers(min_value=0, max_value=255), max_size=10),
    special=st.sampled_from([PAD_ID, BOS_ID, EOS_ID]),
    suffix=st.lists(st.integers(min_value=0, max_value=255), max_size=10),
)
def test_p5_decode_bytes_strict_rejects_special(prefix, special, suffix):
    tok = ByteTokenizer()
    ids = prefix + [special] + suffix
    with pytest.raises(ValueError):
        tok.decode_bytes(ids, skip_special=False)


# ---------------------------------------------------------------------------
# P6 (L2, CrossHair backend): symbolic byte round-trip
# ---------------------------------------------------------------------------


@settings(backend="crosshair", max_examples=25, deadline=None, derandomize=True)
@given(data=st.binary(min_size=0, max_size=16), add_bos=st.booleans(), add_eos=st.booleans())
def test_p6_bytes_roundtrip_symbolic(data: bytes, add_bos: bool, add_eos: bool):
    tok = ByteTokenizer()
    ids = tok.encode_bytes(data, add_bos=add_bos, add_eos=add_eos)
    assert len(ids) == len(data) + int(add_bos) + int(add_eos)
    assert tok.decode_bytes(ids, skip_special=True) == data
