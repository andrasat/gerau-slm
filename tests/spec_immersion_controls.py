"""L1 examples for SPEC-IMM-CONTROL (no local tokenizer/checkpoints needed)."""
from pathlib import Path

import torch


def test_score_one_and_two_token_alternatives(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import immersion_controls as controls

    class Model(torch.nn.Module):
        def forward(self, x):
            # The last prompt token predicts the first answer token. A leading
            # BOS must not shift the slice of logits used to score it.
            return torch.nn.functional.one_hot((x + 1) % 5, num_classes=5).float() * 4

    class Tokenizer:
        bos_id = 4

    def split(tok, text, alt):
        return (int(text),), {"a": (1,), "b": (2, 3)}[alt]

    monkeypatch.setattr(controls, "split_continuation", split)
    r = dict(id="example", measure="primary", language="en", domain="needs",
             prompts=["0", "1"], alternatives=["a", "b"], expected=[0, 1], unseen_words=[])
    a = controls.score(Model(), Tokenizer(), [r], False)
    b = controls.score(Model(), Tokenizer(), [r], True)
    assert a == b
    assert a["summary"]["primary/en/all"]["both"] == 1
    logp = torch.tensor([4., 0., 0., 0., 0.]).log_softmax(0)
    expected = torch.stack([logp[0], logp[1] + logp[0], logp[1], 2 * logp[0]])
    torch.testing.assert_close(torch.tensor(a["items"][0]["scores"]).flatten(), expected)


def test_cues_cross_objects_without_changing_exposure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from collections import Counter
    from immersion_recombine import ALTS, CONFIG, read, render

    inventory = read(CONFIG / "families.json")
    families = {k: v["everyday"] + v["food"] for k, v in inventory.items()}
    cues = {
        domain: {lang: [[f"Clue {side} number {i}." for i in range(4)]
                        for side in "ab"] for lang in ("en", "id")}
        for domain in ("physical", "needs")
    }
    rows = [
        dict(id=f"{lang}/{domain}/{fam}/{slot}/{side}", domain=domain, language=lang,
             family_id=fam, outcome=side, realization_id=slot, anchor=alt,
             text=f"{lang} {fam} {slot} {side}")
        for domain, fs in families.items() for fam in fs
        for lang in ("en", "id") for slot in range(4)
        for side, alt in zip("ab", ALTS[domain][lang], strict=True)
    ]
    a, prefixes = render(rows, cues, families, False)
    b, other = render(rows, cues, families, True)
    assert prefixes == other and len(prefixes) == 32
    assert sum(x != y for x, y in zip(a, b, strict=True)) == 192
    assert Counter(w for x in a for w in x["text"].split()) == Counter(
        w for x in b for w in x["text"].split()
    )
