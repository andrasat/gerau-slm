"""Post-hoc crossed pressure cues, separate from the frozen seed-0 bank."""
import hashlib
import json
from pathlib import Path
from statistics import mean, pstdev

import torch

from slm.language_probe import score_continuation, split_continuation
from slm.tokenizer import ByteBPETokenizer
from slm.train import load_model_from_checkpoint

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/immersion_1a"
OBJECTS = {
    "en": "cushion ball mattress apple pear bread butter potato".split(),
    "id": "bantalan bola kasur apel pir roti mentega kentang".split(),
}
OPTIONS = {"en": ("firm", "soft"), "id": ("keras", "lunak")}
CUES = {
    "en": ("", "Her thumb leaves a small dent.", "Her thumb leaves a deep dent.",
           "Her thumb barely sinks in.", "Her thumb sinks deep into it."),
    "id": ("", "Tekanan itu meninggalkan lekukan kecil.", "Tekanan itu meninggalkan lekukan dalam.",
           "Jarinya melesak sedikit.", "Jarinya melesak dalam."),
}


def grid(lang, repeat):
    for obj in OBJECTS[lang]:
        if lang == "en":
            start = f"She presses the {obj} with her thumb."
            end = f"The {obj} feels" if repeat else "It feels"
        else:
            start = f"Rina menekan {obj} dengan ibu jari."
            end = f"{obj.capitalize()} itu terasa" if repeat else "Permukaannya terasa"
        yield obj, [" ".join(filter(None, (start, cue, end))) for cue in CUES[lang]]


def summarize(rows):
    # Gap = log P(firm) - log P(soft); positive paired difference favors the cue.
    neutral = [row[0] for row in rows]
    pairs = [(r[i], r[i + 1]) for r in rows for i in (1, 3)]
    return dict(neutral_firm=sum(x > 0 for x in neutral),
                neutral_mean=mean(neutral), neutral_sd=pstdev(neutral),
                correct_direction=sum(a > b for a, b in pairs),
                both=sum(a > 0 > b for a, b in pairs),
                cue_shift=mean((a - b) / 2 for a, b in pairs),
                noun_sd=mean(pstdev(column) for column in list(zip(*rows))[1:]))


def needs_frames(model, tok, report, step):
    items = [x for x in report["evaluations"][str(step)]["items"]
             if x["measure"] == "primary" and x["domain"] == "needs" and x["language"] == "en"]
    assert len(items) == 8
    for ending in ("feels", "is"):
        gaps, first = {}, []
        for x in items:
            pair = []
            for prompt, scores, expected in zip(x["prompts"], x["scores"], x["expected"], strict=True):
                assert prompt.endswith(" feels")
                context = prompt.removesuffix("feels") + ending
                full, initial = {}, {}
                for alt, saved in zip(x["alternatives"], scores, strict=True):
                    pre, ids = split_continuation(tok, context, alt)
                    full[alt] = score_continuation(model, pre, ids)
                    initial[alt] = score_continuation(model, pre, ids[:1])
                    if ending == "feels":
                        assert abs(saved - full[alt]) < 1e-4
                first.append(initial["hungry"] - initial["thirsty"])
                pair.append((x["alternatives"][expected], full["hungry"] - full["thirsty"]))
            gaps[x["family_id"]] = [dict(pair)[a] for a in ("hungry", "thirsty")]
        values = [v for pair in gaps.values() for v in pair]
        print(json.dumps(dict(step=step, ending=ending, gaps=gaps, hungry=sum(v > 0 for v in values),
                              both=sum(a > 0 > b for a, b in gaps.values()),
                              direction=sum(a > b for a, b in gaps.values()),
                              mean_gap=mean(values), first_token_gap=mean(first))))


def main():
    torch.set_num_threads(2)
    report = json.loads((BASE / "seed_0/report.json").read_text())
    path = ROOT / "data/processed/tokenizer.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report["lock"]["tokenizer_sha256"]
    tok = ByteBPETokenizer.load(path)
    assert summarize([[0, 1, -1, -2, -3]])["both"] == 1
    assert summarize([[0, 1, -1, -2, -3]])["correct_direction"] == 2
    for step in (0, 512):
        path = BASE / f"seed_0/step_{step}.pt"
        expected = report["evaluations"][str(step)]["checkpoint_sha256"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        model, meta = load_model_from_checkpoint(path, device="cpu")
        assert meta["step"] == step
        model.eval()
        needs_frames(model, tok, report, step)
        for lang, options in OPTIONS.items():
            for repeat in (False, True):
                gaps = {}
                for obj, prompts in grid(lang, repeat):
                    gaps[obj] = []
                    for prompt in prompts:
                        parts = [split_continuation(tok, prompt, alt) for alt in options]
                        assert len(parts[0][1]) == len(parts[1][1])
                        a, b = (score_continuation(model, *part) for part in parts)
                        gaps[obj].append(a - b)
                assert len(gaps) == 8 and all(len(row) == 5 for row in gaps.values())
                print(json.dumps(dict(step=step, lang=lang, repeat=repeat, gaps=gaps,
                                      summary=summarize(list(gaps.values())))))


if __name__ == "__main__":
    main()
