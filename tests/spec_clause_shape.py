"""L1: top-1, visible-word selection, slot splits and complete eights."""
from pathlib import Path

import pytest
import torch


def test_shape_scores(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from clause_shape import summarize

    class Tokenizer:
        def decode(self, ids):
            assert ids == [2]
            return " extra"

    scores = torch.tensor([[3., 2., 1.]] * 16)
    scores[8, 2] = 4  # Neither visible word, still a forced win.
    scores[10, 1] = 4  # Foil wins.
    scores[13, 1] = 3  # Tie.
    stats = summarize(scores, torch.zeros(16, dtype=torch.long),
                      torch.ones(16, dtype=torch.long), Tokenizer())
    assert stats == dict(n=16, forced=14, top1=13, visible=14, ties=1,
                         eight=1, slot1=6, slot2=7, alternative=[" extra", 1])


def test_patch_alignment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from clause_shape import stem_patch
    from query_probes import Row
    from slm.config import ModelConfig
    from slm.model import TransformerLM

    model = TransformerLM(ModelConfig(n_layers=2, ffn_hidden=16, vocab_size=32,
                                      context_length=8, d_model=32, n_heads=4, head_dim=8)).eval()

    def pair(end):
        return [Row((1, 2, 3, 4, 5, end), 2, 3, 1, 2, True, 3),
                Row((1, 2, 3, 6, 7, end), 3, 2, 2, 1, False, 3)]

    stats = stem_patch(model, pair(8), pair(8))
    assert stats["self"] == stats["same"]
    assert stem_patch(model, pair(8), pair(9))["opposite"]["n"] == 2
    with pytest.raises(AssertionError):
        stem_patch(model, pair(8), pair(9)[::-1])


def test_stem_crossing(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    if not all((root / p).is_file() for p in ("data/processed/tokenizer.json",
                                              "artifacts/immersion_1a/corpus.json")):
        pytest.skip("local tokenizer and corpus required")
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from clause_shape import complete_stems, curr, squares
    from clause_probes import build

    base, _, tok = curr.original()
    pools = curr.build_open_pools(base, tok)
    for lang, text in (("en", " gives the flour."), ("id", " memberi tepung.")):
        labels = squares(base, tok, pools, lang)
        cases = complete_stems(build(base, tok, lang=lang, pools=pools, labels=labels), lang, tok)
        assert len(cases) == 16
        assert text in tok.decode(cases["bare_echo"][0].ids[1:])
        for row, alt in zip(cases["bare_give"], cases["base"], strict=True):
            assert row.ids[row.query_start:] == alt.ids[alt.query_start:]
            assert (row.target, row.foil) == (alt.target, alt.foil)


def test_modifier_positions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from clause_shape import modified
    from query_probes import Row

    row = Row((1, 2, 3, 4, 5), 4, 2, 3, 1, False, 4)
    assert modified(row, 7, False) == Row((1, 7, 2, 3, 7, 4, 5), 4, 2, 5, 2, False, 6)
    assert modified(row, 7, True) == Row((1, 2, 7, 3, 4, 7, 5), 4, 2, 4, 1, False, 6)
