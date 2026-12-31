"""L3 over generated intervention slots; no checkpoints or corpus required."""
from collections import Counter
from pathlib import Path


def test_slot_prompts_and_keys(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from binding_trajectory import exp, slot_groups

    slots = iter(exp.build_intervention_slots()[0])
    sizes = Counter()
    for lang, kind, options, group in slot_groups():
        sizes[lang, kind] += len(group)
        assert [key for _, key in group] == ([0, 1, 1, 0] if kind.startswith("two") else [0, 1])
        for prompt, key in group:
            row = next(slots)
            assert row["text"].startswith(prompt + " " + options[key])
            query = prompt.split(". ")[-1]
            matched = [s for entity, s in zip(row["context_entities"], row["context"], strict=True)
                       if entity in query]
            assert len(matched) == 1
            assert options[key] in matched[0].rstrip(".").split()
    assert next(slots, None) is None
    assert sizes == {(lang, f"{count}_{task}"): n for lang in ("en", "id")
                     for count in ("single", "two") for task, n in (("object", 32), ("amount", 40))}
