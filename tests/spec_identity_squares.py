"""SPEC-IMM-IDENTITY (scripts/identity_squares.py) L1 toy bank-construction tests."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCAL = all((ROOT / p).is_file() for p in (
    "data/processed/tokenizer.json",
    "artifacts/immersion_1a/corpus.json",
    "artifacts/immersion_1a/probes.json",
    "configs/immersion_1a/pilot_lock.json",
    "configs/immersion_1a/families.json",
))


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import identity_squares
    return identity_squares


class _ToyTokenizer:
    """Greedy longest-match tokenizer over an explicit token string vocabulary."""

    def __init__(self, tokens):
        self._pieces = sorted(set(tokens), key=lambda token: (-len(token), token))
        self._ids = {piece: idx for idx, piece in enumerate(self._pieces)}
        self._text = {idx: piece for piece, idx in self._ids.items()}
        self.vocab_size = len(self._pieces)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        pos = 0
        while pos < len(text):
            for piece in self._pieces:
                if text.startswith(piece, pos):
                    ids.append(self._ids[piece])
                    pos += len(piece)
                    break
            else:
                raise ValueError(f"cannot tokenize {text!r} at {pos}")
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._text[idx] for idx in ids)


def _actor_tokens(prefixes, suffixes, long_prefixes=(), extra=()):
    tokens = list(suffixes) + list(extra)
    for prefix in (*prefixes, *long_prefixes):
        tokens.extend((prefix, " " + prefix))
    return tokens


def _pools(en_actors=(), id_actors=()):
    return {
        "actor_buckets": {
            "en": {2: tuple(en_actors)},
            "id": {2: tuple(id_actors)},
        },
    }


def _assert_square_structure(tok, square, matches):
    a, b, c, d = square
    assert len({a, b, c, d}) == 4
    # Canonical square (A+x, A+y, B+x, B+y) with one-letter prefixes.
    assert a[0] == b[0] != c[0] == d[0]
    assert a[1:] == c[1:] and b[1:] == d[1:] and a[1:] != b[1:]
    for prefix in ("", " "):
        ids = {name: tok.encode(prefix + name) for name in square}
        assert all(len(value) == 2 for value in ids.values())
        for kind, (left, right) in matches.items():
            same = tuple(x == y for x, y in zip(ids[left], ids[right], strict=True))
            assert same == (
                kind == "first", kind == "last"
            ), (square, prefix, kind, same)


def test_l1_piece_filtering_and_toy_square_invariants(mod):
    suffixes = ("ka", "la", "ma", "aka")
    tokens = _actor_tokens(
        ("A", "B", "C", "D", "E", "R", "M"),
        suffixes,
        extra=("ela", " Bel", "a"),
    )
    tok = _ToyTokenizer(tokens)
    actors = (
        "Aka", "Bka", "Cka", "Dka", "Eka", "Rka", "Maka",
        "Ala", "Ama", "Bela",
    )
    pools = _pools(en_actors=actors)
    prefixes, suffixes_found = mod._piece_sources(tok, pools, "en")
    assert set(prefixes) == {"A", "B", "C", "D", "E", "R", "M"}
    assert set(suffixes_found) == set(suffixes)
    # Bela's pieces change between initial and medial positions.
    assert "ela" not in suffixes_found and "a" not in suffixes_found

    base = [{"text": "cma"}, {"text": "xla"}]
    result = mod.squares(base, tok, pools, "en")
    assert 1 <= len(result) <= mod.MAX_SQUARES
    names = [name for square in result for name in square]
    assert len(names) == len(set(names))
    assert "Cma" not in names  # case-insensitive whole base word
    assert "Raka" not in names  # reserved EVAL_ACTORS
    assert "Bela" not in names and "Ala" not in names  # actor roster
    for square in result:
        _assert_square_structure(
            tok,
            square,
            {
                "first": (square[0], square[1]),
                "last": (square[0], square[2]),
                "neither": (square[0], square[3]),
            },
        )


def test_l1_base_exclusion_whole_word_case_insensitive(mod):
    suffixes = ("ka", "la", "ma")
    tok = _ToyTokenizer(_actor_tokens(("B", "C"), suffixes, long_prefixes=("Xc",)))
    pools = _pools(en_actors=("Bka", "Cka", "Xcla", "Xcma"))

    # B+la = Bla is excluded by the base word; no remaining 2x2 square exists.
    assert mod.squares([{"text": "blA."}], tok, pools, "en") == []
    # A longer base word containing "bla" is not a whole-word match.
    for base in ([], [{"text": "xbla"}], [{"text": "BlaX"}]):
        assert mod.squares(base, tok, pools, "en") == [("Bla", "Bma", "Cla", "Cma")]


def test_l1_reserved_eval_actors_excluded(mod):
    suffixes = ("ka", "aka", "ama")
    tok = _ToyTokenizer(_actor_tokens(("R", "C"), suffixes, long_prefixes=("Xc",)))
    pools = _pools(en_actors=("Rka", "Cka", "Xcaka", "Xcama"))
    prefix_r = tok.encode("R")[0]
    suffix_aka = tok.encode("aka")[0]
    # Raka tokenizes perfectly in both positions, so only EVAL_ACTORS excludes it.
    assert tok.encode("Raka") == [prefix_r, suffix_aka]
    assert tok.encode(" Raka") == [tok.encode(" R")[0], suffix_aka]
    assert mod.squares([], tok, pools, "en") == []


def test_l1_combined_tokenization_mismatch_excluded_in_both_positions(mod):
    suffixes = ("ka", "am", "la")
    tok = _ToyTokenizer(
        _actor_tokens(
            ("A", "B", "C", "D"),
            suffixes,
            long_prefixes=("Xc",),
            extra=("Aam", " Bam"),
        )
    )
    pools = _pools(en_actors=("Aka", "Bka", "Cka", "Dka", "Xcam", "Xcla"))
    # A+am merges in initial position, B+am merges in medial position.
    assert len(tok.encode("Aam")) == 1
    assert len(tok.encode(" Bam")) == 1
    assert tok.encode("Bam") == [tok.encode("B")[0], tok.encode("am")[0]]
    assert mod.squares([], tok, pools, "en") == [("Cam", "Cla", "Dam", "Dla")]


def test_l1_greedy_cap_disjoint_and_deterministic(mod):
    prefixes = tuple("ABCDEFGHIJ")
    suffixes = ("ka", "la", "ma", "na", "ra", "sa", "ta", "va", "wa", "xa", "ya", "za")
    tok = _ToyTokenizer(_actor_tokens(prefixes, suffixes, long_prefixes=("Xc",)))
    actors = tuple(prefix + "ka" for prefix in prefixes) + tuple(
        "Xc" + suffix for suffix in suffixes[1:]
    )
    pools = _pools(en_actors=actors)

    first = mod.squares([], tok, pools, "en")
    second = mod.squares([], tok, pools, "en")
    assert first == second
    assert len(first) == mod.MAX_SQUARES
    assert first == sorted(first)
    names = [name for square in first for name in square]
    assert len(names) == 64 and len(set(names)) == 64
    assert len({name[0] for name in names}) < 64  # prefixes repeat across squares
    assert len({name[1:] for name in names}) < 64  # suffixes repeat across squares
    for square in first:
        _assert_square_structure(
            tok,
            square,
            {
                "first": (square[0], square[1]),
                "last": (square[0], square[2]),
                "neither": (square[0], square[3]),
            },
        )


@pytest.mark.skipif(not LOCAL, reason="local locked immersion artifacts unavailable")
def test_real_locked_squares_counts_and_disjointness(mod):
    import binding_endpoint_check as endpoint
    import immersion_open_binding as opened
    from immersion_restatement import EVAL_ACTORS

    base, _, tok = endpoint.original()
    pools = opened.build_open_pools(base, tok)
    reserved = {name.lower() for pair in EVAL_ACTORS for name in pair}
    for lang in ("en", "id"):
        result = mod.squares(base, tok, pools, lang)
        assert len(result) == mod.MAX_SQUARES
        names = [name for square in result for name in square]
        assert len(names) == 64 and len(set(names)) == 64
        assert not reserved.intersection(name.lower() for name in names)
        for square in result:
            _assert_square_structure(
                tok,
                square,
                {
                    "first": (square[0], square[1]),
                    "last": (square[0], square[2]),
                    "neither": (square[0], square[3]),
                },
            )
