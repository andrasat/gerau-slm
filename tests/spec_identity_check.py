"""L1 examples for matched names and strict complete-set scoring."""
from pathlib import Path

import pytest
import torch


@pytest.fixture
def identity(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import identity_check
    return identity_check


def test_matched_names(identity):
    names = ("Ax", "Ay", "Bx", "By")
    for kind, pairs in identity.pairings(names).items():
        assert sorted(a for pair in pairs for a in pair) == list(names)
        for a, b in pairs:
            assert (a[0] == b[0], a[1] == b[1]) == identity.MATCHES[kind]
    with pytest.raises(AssertionError):
        identity.pairings(("Ax", "Ax", "Bx", "By"))


def test_strict_eights(identity):
    clean = torch.tensor([[3., 1., 0.]] * 16)
    logits = clean.clone()
    logits[8] = torch.tensor([3., 1., 3.])
    logits[11] = torch.tensor([1., 3., 0.])
    stats = identity.score(logits, torch.zeros(16, dtype=torch.long),
                           torch.ones(16, dtype=torch.long), clean)
    assert (stats["hits"], stats["top1"], stats["flips"]) == (15, 14, 1)
    assert (stats["pairs"], stats["both_top1"], stats["eight_top1"]) == (7, 6, 1)


def test_locked_eights(identity):
    root = Path(__file__).resolve().parents[1]
    if not all((root / p).is_file() for p in ("data/processed/tokenizer.json",
                                              "artifacts/immersion_1a/corpus.json")):
        pytest.skip("requires local locked corpus and tokenizer")
    from identity_squares import squares

    base, _, tok = identity.curr.original()
    pools = identity.curr.build_open_pools(base, tok)
    for lang in identity.VALUES:
        labels = squares(base, tok, pools, lang)
        extra = squares(base, tok, pools, lang, diverse=True)
        assert len(extra) == len(labels) == 16
        assert len({name for square in labels + extra for name in square}) == 128
        assert len({v[0] for s in extra for v in s}) > len({v[0] for s in labels for v in s})
        banks, discovery = identity.build(tok, lang, pools, labels)
        assert len(discovery) == 64 and set(discovery) <= set(banks["neither"])
        for bank in banks.values():
            assert len(bank) == 64 * len(labels)
            for batch in identity.routing.batches(bank):
                for i in range(0, len(batch), 8):
                    group = batch[i:i+8]
                    names = {r.ids[r.query_start:r.query_start+2] for r in group}
                    assert len(names) == 2
                    assert len({(r.ids[r.query_start:r.query_start+2], r.target,
                                 r.pos < r.other) for r in group}) == 8
