"""SPEC — slm.tokenizer (Step 1 ByteTokenizer + Step 4 ByteBPETokenizer)
Verification levels per plan §1.7.

Required public interface (`src/slm/tokenizer.py`):
  PAD_ID: int = 256
  BOS_ID: int = 257
  EOS_ID: int = 258
  VOCAB_SIZE: int = 259
  BASE_VOCAB_SIZE: int = 259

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

  class ByteBPETokenizer:
    vocab_size: int                 # 259 + len(merges)
    pad_id: int = 256
    bos_id: int = 257
    eos_id: int = 258
    special_tokens: dict[str, int]
    merges: tuple[tuple[int, int], ...]

    def __init__(self, merges: Sequence[tuple[int, int]] = ()) -> None: ...
    @classmethod
    def train(cls, texts: Iterable[str], *, vocab_size: int) -> "ByteBPETokenizer": ...
    def truncate(self, vocab_size: int) -> "ByteBPETokenizer": ...
    def encode_bytes(self, data: bytes, *, add_bos: bool = False, add_eos: bool = False) -> list[int]: ...
    def decode_bytes(self, ids: Sequence[int], *, skip_special: bool = True) -> bytes: ...
    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]: ...
    def decode(self, ids: Sequence[int], *, skip_special: bool = True) -> str: ...
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "ByteBPETokenizer": ...

  def measure_fertility(tokenizer: ByteTokenizer | ByteBPETokenizer, texts: Sequence[str]) -> dict[str, float]: ...
  # returns {"n_texts": int, "n_words": int, "n_bytes": int, "n_tokens": int, "tokens_per_word": float, "bytes_per_token": float}

Properties:
P1–P6: (Step 1 ByteTokenizer properties, preserved intact.)
P7 (L2, Hypothesis): ByteBPETokenizer lossless round-trip:
    - For all byte strings data and all valid Unicode strings text:
      bpe.decode_bytes(bpe.encode_bytes(data)) == data,
      bpe.decode(bpe.encode(text)) == text (including add_bos/add_eos with skip_special=True),
      and across truncated vocab cuts.
P8 (L2, Hypothesis): Merge-order, DAG, determinism, and compression invariants:
    - Every merge i at new_id = 259 + i merges (a, b) with 0 <= a < new_id, 0 <= b < new_id,
      and neither a nor b in {PAD_ID, BOS_ID, EOS_ID}.
    - encode_bytes / encode are deterministic; all emitted IDs are true ints in [0, vocab_size);
      len(encode_bytes(data, add_bos=ab, add_eos=ae)) <= len(data) + int(ab) + int(ae).
    - Training twice on identical texts & vocab_size yields identical merges.
P9 (L2, Hypothesis): Vocab truncation & ByteTokenizer base equivalence:
    - bpe.truncate(v).merges == bpe.merges[:v - 259].
    - ByteBPETokenizer(()) matches ByteTokenizer() ID-for-ID on every byte string and text.
P10 (L1 + L2, Hypothesis): JSON save/load round-trip & validation:
    - L2 Hypothesis: save/load preserves exact merges, vocab_size, and encode/decode outputs
      across arbitrary valid ByteBPETokenizer cuts and Unicode inputs.
    - L1 pinned checks: invalid vocab_size (< 259 or > trained vocab_size in truncate), invalid
      merges (referencing special IDs, duplicate pairs, or >= new_id), tampered JSON, and
      out-of-range decode IDs raise ValueError.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from slm.tokenizer import (
    BASE_VOCAB_SIZE,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    ByteBPETokenizer,
    ByteTokenizer,
    measure_fertility,
)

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


# ---------------------------------------------------------------------------
# P7–P10 (Step 4, ByteBPETokenizer)
# ---------------------------------------------------------------------------

_SAMPLE_CORPUS = [
    "Masak nasi goreng dengan bawang merah dan bawang putih selama 15 menit.",
    "Cook fried rice with garlic and shallots for 15 minutes at 180 C.",
    "Tumis rempah-rempah seperti kunyit, jahe, dan lengkuas sampai harum.",
    "Simmer coconut milk with lemongrass, turmeric, and ginger until fragrant.",
    "Tambahkan 1,5 sdt garam dan 2 sdm kecap manis ke dalam wajan.",
    "Add 1.5 tsp salt and 2 tbsp soy sauce into the hot pan.",
]


@TEST_SETTINGS
@given(
    data=st.binary(max_size=128),
    text=VALID_TEXT,
    add_bos=st.booleans(),
    add_eos=st.booleans(),
)
def test_p7_p8_bpe_roundtrip_compression_and_determinism(
    data: bytes, text: str, add_bos: bool, add_eos: bool
):
    assert BASE_VOCAB_SIZE == 259
    bpe1 = ByteBPETokenizer.train(_SAMPLE_CORPUS, vocab_size=310)
    bpe2 = ByteBPETokenizer.train(_SAMPLE_CORPUS, vocab_size=310)
    assert bpe1.merges == bpe2.merges
    assert bpe1.vocab_size <= 310

    # P8: DAG topological order & no merging special IDs.
    specials = {PAD_ID, BOS_ID, EOS_ID}
    for i, (a, b) in enumerate(bpe1.merges):
        new_id = BASE_VOCAB_SIZE + i
        assert 0 <= a < new_id and 0 <= b < new_id
        assert a not in specials and b not in specials

    b_ids = bpe1.encode_bytes(data, add_bos=add_bos, add_eos=add_eos)
    assert all(type(i) is int and 0 <= i < bpe1.vocab_size for i in b_ids)
    assert len(b_ids) <= len(data) + int(add_bos) + int(add_eos)
    assert bpe1.decode_bytes(b_ids, skip_special=True) == data

    t_ids = bpe1.encode(text, add_bos=add_bos, add_eos=add_eos)
    assert t_ids == bpe2.encode(text, add_bos=add_bos, add_eos=add_eos)
    assert bpe1.decode(t_ids, skip_special=True) == text


@TEST_SETTINGS
@given(data=st.binary(max_size=64), text=VALID_TEXT)
def test_p9_bpe_truncate_and_base_equivalence(data: bytes, text: str):
    byte_tok = ByteTokenizer()
    empty_bpe = ByteBPETokenizer(())
    assert empty_bpe.encode_bytes(data) == byte_tok.encode_bytes(data)
    assert empty_bpe.encode(text) == byte_tok.encode(text)

    bpe = ByteBPETokenizer.train(_SAMPLE_CORPUS, vocab_size=300)
    cut = bpe.truncate(275)
    assert cut.vocab_size == min(275, bpe.vocab_size)
    assert cut.merges == bpe.merges[: cut.vocab_size - BASE_VOCAB_SIZE]
    assert cut.decode_bytes(cut.encode_bytes(data)) == data
    assert cut.decode(cut.encode(text)) == text


@TEST_SETTINGS
@given(
    vocab_cut=st.integers(min_value=BASE_VOCAB_SIZE, max_value=300),
    text=VALID_TEXT,
)
def test_p10_bpe_save_load_property(vocab_cut: int, text: str):
    bpe = ByteBPETokenizer.train(_SAMPLE_CORPUS, vocab_size=300).truncate(vocab_cut)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "tokenizer.json"
        bpe.save(path)
        loaded = ByteBPETokenizer.load(path)
        assert loaded.vocab_size == bpe.vocab_size
        assert loaded.merges == bpe.merges
        assert loaded.encode(text) == bpe.encode(text)
        assert loaded.decode(loaded.encode(text)) == text


def test_p10_bpe_save_load_fertility_and_validation():
    bpe = ByteBPETokenizer.train(_SAMPLE_CORPUS, vocab_size=300)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "tokenizer.json"
        bpe.save(path)
        loaded = ByteBPETokenizer.load(path)
        assert loaded.vocab_size == bpe.vocab_size
        assert loaded.merges == bpe.merges
        for s in _SAMPLE_CORPUS:
            assert loaded.encode(s) == bpe.encode(s)
            assert loaded.decode(loaded.encode(s)) == s

    stats = measure_fertility(bpe, _SAMPLE_CORPUS)
    assert stats["n_texts"] == len(_SAMPLE_CORPUS)
    assert stats["tokens_per_word"] > 0.0
    assert stats["bytes_per_token"] >= 1.0

    for bad_merges in ([(PAD_ID, 65)], [(259, 65)], [(65, -1)], [(65, 300)], [(65, 66), (65, 66)]):
        with pytest.raises(ValueError):
            ByteBPETokenizer(bad_merges)
    with pytest.raises(ValueError):
        ByteBPETokenizer.train(_SAMPLE_CORPUS, vocab_size=258)
    with pytest.raises(ValueError):
        bpe.truncate(258)
    with pytest.raises(ValueError):
        bpe.truncate(bpe.vocab_size + 1)
    with pytest.raises(ValueError):
        bpe.decode([bpe.vocab_size])

    # Reject tampered float base_vocab_size or tampered special_tokens in JSON.
    with tempfile.TemporaryDirectory() as tmpdir:
        bad_json = Path(tmpdir) / "bad.json"
        bad_json.write_text('{"format":"slm-byte-bpe-v1","base_vocab_size":259.0,"merges":[]}')
        with pytest.raises(ValueError):
            ByteBPETokenizer.load(bad_json)
        bad_spec = Path(tmpdir) / "bad_spec.json"
        bad_spec.write_text('{"format":"slm-byte-bpe-v1","base_vocab_size":259,"special_tokens":{"<pad>":0},"merges":[]}')
        with pytest.raises(ValueError):
            ByteBPETokenizer.load(bad_spec)

