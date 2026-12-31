"""Pure number prompt frames for SPEC-IMM-Q quantity controls.

No tokenizer, dataset or model access. Each record supplies two prompts and
separate option lists per prompt. Prompt order is always high then low for
``order`` and ``copy``; ``reference`` repeats the same middle-amount prefix
and compares it against the lower then the higher reference amount.
"""
from __future__ import annotations

LANGUAGES = ("en", "id")
FRAMES = ("water", "milk")
KINDS = ("order", "copy", "reference")
NUMBERS = {
    "en": {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"},
    "id": {2: "dua", 3: "tiga", 4: "empat", 5: "lima", 6: "enam"},
}
# language, frame -> (unit, substance, vessel)
_FRAMES = {
    ("en", "water"): ("spoonfuls", "water", "cup"),
    ("en", "milk"): ("cups", "milk", "jug"),
    ("id", "water"): ("sendok", "air", "gelas"),
    ("id", "milk"): ("cangkir", "susu", "teko"),
}


def _prefix(lang: str, frame: str, amount: int) -> str:
    unit, substance, _ = _FRAMES[lang, frame]
    word = NUMBERS[lang][amount]
    if lang == "en":
        return f"Maya pours {word} {unit} of {substance},"
    return f"Bima menuang {word} {unit} {substance},"


def _compare_options(lang: str, frame: str, amount: int) -> list[str]:
    unit = _FRAMES[lang, frame][0]
    word = NUMBERS[lang][amount]
    if lang == "en":
        return [f"more than {word} {unit}", f"less than {word} {unit}"]
    return [f"lebih banyak daripada {word} {unit}",
            f"lebih sedikit daripada {word} {unit}"]


def _copy_prompt(lang: str, frame: str, amount: int) -> str:
    unit, substance, vessel = _FRAMES[lang, frame]
    word = NUMBERS[lang][amount]
    if lang == "en":
        return (f"Maya pours {word} {unit} of {substance} into the blue "
                f"{vessel}, so the blue {vessel} has")
    return f"Bima menuang {word} {unit} {substance} ke {vessel} biru, jadi {vessel} biru berisi"


def _record(frame: str, low: int, high: int, kind: str, middle: int | None,
            prompts: list[str], options: list[list[str]]) -> dict:
    return {
        "frame": frame,
        "low": low,
        "high": high,
        "kind": kind,
        "middle": middle,
        "prompts": list(prompts),
        "options": [list(option) for option in options],
        "expected": [0, 1],
    }


def frames(lang: str) -> list[dict]:
    """Return all 60 bilingual quantity comparison frames for ``lang``."""
    if not isinstance(lang, str) or lang not in NUMBERS:
        raise ValueError(f"unsupported language: {lang!r}")
    records = []
    for frame in FRAMES:
        for kind in KINDS:
            if kind == "reference":
                for low in range(2, 5):
                    for middle in range(low + 1, 6):
                        for high in range(middle + 1, 7):
                            prompt = _prefix(lang, frame, middle)
                            records.append(_record(
                                frame, low, high, kind, middle,
                                [prompt, prompt],
                                [_compare_options(lang, frame, low),
                                 _compare_options(lang, frame, high)],
                            ))
                continue
            for low in range(2, 6):
                for high in range(low + 1, 7):
                    if kind == "order":
                        records.append(_record(
                            frame, low, high, kind, None,
                            [_prefix(lang, frame, high), _prefix(lang, frame, low)],
                            [_compare_options(lang, frame, low),
                             _compare_options(lang, frame, high)],
                        ))
                    else:
                        copy = [NUMBERS[lang][high], NUMBERS[lang][low]]
                        records.append(_record(
                            frame, low, high, kind, None,
                            [_copy_prompt(lang, frame, high),
                             _copy_prompt(lang, frame, low)],
                            [copy, copy],
                        ))
    return records
