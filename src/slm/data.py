"""Synthetic datasets and encoding helpers for the cooking SLM.

Step 1 tasks: a controlled copy task and a tiny bilingual overfit-fact task,
plus the shared LM/QA encoding helpers and a padding collator.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from slm.tokenizer import ByteTokenizer

__all__ = [
    "CopyDataset",
    "EncodedExample",
    "EvalProbe",
    "OverfitDataset",
    "collate_batch",
    "encode_lm_text",
    "encode_qa_pair",
    "make_copy_dataset",
    "make_overfit_fact_dataset",
]

_IGNORE_INDEX = -100
_COPY_ALPHABET = "abcdefghijklmnopqrstuvwxyz"

_DISH_SYLLABLES = (
    "ba",
    "de",
    "fi",
    "go",
    "ka",
    "le",
    "mi",
    "no",
    "pa",
    "re",
    "si",
    "to",
    "va",
    "ze",
    "ru",
    "sha",
    "mel",
    "tor",
    "dun",
    "vel",
    "quel",
    "zor",
    "lin",
    "mar",
)

_INGREDIENT_SYLLABLES = (
    "vel",
    "kor",
    "mar",
    "lin",
    "bel",
    "sor",
    "tam",
    "rus",
    "zan",
    "pel",
    "dor",
    "nal",
)

_INGREDIENT_SUFFIXES = (
    "fruit",
    "leaf",
    "root",
    "seed",
    "bean",
    "berry",
    "moss",
    "bloom",
    "pod",
    "stalk",
    "nut",
    "herb",
)

_FACT_TYPES = ("ingredient", "cook_time", "temp_c")
_LANGS = ("en", "id")

_TEMPLATES: dict[str, dict[str, tuple[str, str, str]]] = {
    "en": {
        "ingredient": (
            "What is the main ingredient of {dish}? ",
            "Which invented ingredient is used in {dish}? ",
            "Name the ingredient used to make {dish}: ",
        ),
        "cook_time": (
            "How long does {dish} take to cook? ",
            "What is the cooking time for {dish}? ",
            "How many minutes are needed to cook {dish}? ",
        ),
        "temp_c": (
            "At what temperature is {dish} cooked? ",
            "What cooking temperature does {dish} need? ",
            "Give the cooking temperature for {dish}: ",
        ),
    },
    "id": {
        "ingredient": (
            "Apa bahan utama {dish}? ",
            "Bahan apa yang dipakai untuk membuat {dish}? ",
            "Sebutkan bahan untuk membuat {dish}: ",
        ),
        "cook_time": (
            "Berapa lama waktu memasak {dish}? ",
            "Berapa menit yang dibutuhkan untuk memasak {dish}? ",
            "Berapa lama {dish} perlu dimasak? ",
        ),
        "temp_c": (
            "Pada suhu berapa {dish} dimasak? ",
            "Berapa suhu memasak untuk {dish}? ",
            "Sebutkan suhu memasak {dish}: ",
        ),
    },
}


@dataclass(frozen=True)
class EncodedExample:
    input_ids: tuple[int, ...]
    target_ids: tuple[int, ...]


@dataclass(frozen=True)
class EvalProbe:
    dish: str
    lang: str
    fact_type: str
    prompt: str
    answer: str


@dataclass(frozen=True)
class CopyDataset:
    train_examples: tuple[EncodedExample, ...]
    eval_pairs: tuple[tuple[str, str], ...]
    train_targets: frozenset[str]


@dataclass(frozen=True)
class OverfitDataset:
    train_examples: tuple[EncodedExample, ...]
    eval_probes: tuple[EvalProbe, ...]
    dishes: tuple[str, ...]
    train_prompts: frozenset[str]


def _require_int(name: str, value: int, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_nonempty_str(name: str, value: str) -> str:
    if not isinstance(value, str) or len(value) == 0:
        raise ValueError(f"{name} must be a non-empty str")
    return value


def encode_lm_text(
    text: str, tokenizer: ByteTokenizer, max_length: int
) -> EncodedExample:
    """Encode free text for causal LM training (every position is a target)."""
    _require_nonempty_str("text", text)
    _require_int("max_length", max_length, minimum=1)
    ids = tokenizer.encode(text, add_eos=True)
    input_ids = tuple(ids[:-1])
    target_ids = tuple(ids[1:])
    if not 1 <= len(input_ids) <= max_length:
        raise ValueError(
            f"encoded length {len(input_ids)} out of range [1, {max_length}]"
        )
    return EncodedExample(input_ids=input_ids, target_ids=target_ids)


def encode_qa_pair(
    prompt: str,
    answer: str,
    tokenizer: ByteTokenizer,
    max_length: int,
) -> EncodedExample:
    """Encode a QA pair, masking all prompt targets with -100."""
    _require_nonempty_str("prompt", prompt)
    _require_nonempty_str("answer", answer)
    _require_int("max_length", max_length, minimum=1)

    p_ids = tokenizer.encode(prompt)
    a_ids = tokenizer.encode(answer, add_eos=True)
    full = p_ids + a_ids
    input_ids = tuple(full[:-1])
    target_ids = tuple([_IGNORE_INDEX] * (len(p_ids) - 1) + a_ids)
    if not 1 <= len(input_ids) <= max_length:
        raise ValueError(
            f"encoded length {len(input_ids)} out of range [1, {max_length}]"
        )
    return EncodedExample(input_ids=input_ids, target_ids=target_ids)


def _copy_capacity(min_len: int, max_len: int, cap: int) -> int:
    base = len(_COPY_ALPHABET)
    total = 0
    for length in range(min_len, max_len + 1):
        total += base**length
        if total >= cap:
            return cap
    return total


def make_copy_dataset(
    tokenizer: ByteTokenizer,
    *,
    n_train: int = 256,
    n_eval: int = 32,
    min_len: int = 6,
    max_len: int = 12,
    seed: int = 0,
    max_length: int = 64,
) -> CopyDataset:
    """Build a deterministic copy task with disjoint train/eval strings."""
    _require_int("n_train", n_train, minimum=1)
    _require_int("n_eval", n_eval, minimum=1)
    _require_int("min_len", min_len, minimum=1)
    _require_int("max_len", max_len, minimum=min_len)
    _require_int("seed", seed)
    _require_int("max_length", max_length, minimum=1)

    total = n_train + n_eval
    if _copy_capacity(min_len, max_len, total) < total:
        raise ValueError(
            f"cannot draw {total} distinct copy strings from "
            f"lengths [{min_len}, {max_len}]"
        )

    rng = random.Random(seed)
    seen: set[str] = set()
    strings: list[str] = []
    while len(strings) < total:
        length = rng.randint(min_len, max_len)
        candidate = "".join(rng.choice(_COPY_ALPHABET) for _ in range(length))
        if candidate not in seen:
            seen.add(candidate)
            strings.append(candidate)

    train_strings = strings[:n_train]
    eval_strings = strings[n_train:]
    train_examples = tuple(
        encode_qa_pair(f"COPY: {s} -> ", s, tokenizer, max_length)
        for s in train_strings
    )
    eval_pairs = tuple((f"COPY: {s} -> ", s) for s in eval_strings)
    return CopyDataset(
        train_examples=train_examples,
        eval_pairs=eval_pairs,
        train_targets=frozenset(train_strings),
    )


def _syllable_word(
    index: int, syllables: Sequence[str], *, min_syllables: int = 2
) -> str:
    """Injective map from non-negative ints to syllable words."""
    base = len(syllables)
    length = min_syllables
    while base**length <= index:
        length += 1
    digits: list[str] = []
    value = index
    for _ in range(length):
        digits.append(syllables[value % base])
        value //= base
    return "".join(reversed(digits))


def make_overfit_fact_dataset(
    tokenizer: ByteTokenizer,
    *,
    n_dishes: int = 16,
    seed: int = 0,
    max_length: int = 128,
) -> OverfitDataset:
    """Build invented bilingual dishes/facts with held-out QA paraphrases."""
    _require_int("n_dishes", n_dishes, minimum=1)
    _require_int("seed", seed)
    _require_int("max_length", max_length, minimum=1)

    rng = random.Random(seed)
    dish_syllables = list(_DISH_SYLLABLES)
    rng.shuffle(dish_syllables)
    ingredient_syllables = list(_INGREDIENT_SYLLABLES)
    rng.shuffle(ingredient_syllables)

    dishes: list[str] = []
    train_examples: list[EncodedExample] = []
    eval_probes: list[EvalProbe] = []
    train_prompts: set[str] = set()

    for d in range(n_dishes):
        dish = _syllable_word(d, dish_syllables).capitalize()
        dishes.append(dish)

        ingredient = (
            _syllable_word(d, ingredient_syllables)
            + _INGREDIENT_SUFFIXES[d % len(_INGREDIENT_SUFFIXES)]
        )
        minutes = rng.randint(15, 90)
        temp = rng.randrange(150, 231, 5)

        answers = {
            "en": {
                "ingredient": ingredient,
                "cook_time": f"{minutes} minutes",
                "temp_c": f"{temp} C",
            },
            "id": {
                "ingredient": ingredient,
                "cook_time": f"{minutes} menit",
                "temp_c": f"{temp} C",
            },
        }
        declaratives = (
            f"{dish} is a fictional dish made with {ingredient}. "
            f"It takes {minutes} minutes to cook at {temp} C.",
            f"{dish} adalah hidangan fiktif yang terbuat dari {ingredient}. "
            f"Waktu memasaknya {minutes} menit pada suhu {temp} C.",
        )
        for text in declaratives:
            train_examples.append(encode_lm_text(text, tokenizer, max_length))

        held_out = d % 3
        for lang in _LANGS:
            for fact_type in _FACT_TYPES:
                answer = answers[lang][fact_type]
                for t, template in enumerate(_TEMPLATES[lang][fact_type]):
                    prompt = template.format(dish=dish)
                    if t == held_out:
                        eval_probes.append(
                            EvalProbe(
                                dish=dish,
                                lang=lang,
                                fact_type=fact_type,
                                prompt=prompt,
                                answer=answer,
                            )
                        )
                    else:
                        train_examples.append(
                            encode_qa_pair(prompt, answer, tokenizer, max_length)
                        )
                        train_prompts.add(prompt)

    return OverfitDataset(
        train_examples=tuple(train_examples),
        eval_probes=tuple(eval_probes),
        dishes=tuple(dishes),
        train_prompts=frozenset(train_prompts),
    )


def collate_batch(
    examples: Sequence[EncodedExample],
    *,
    pad_id: int,
    max_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of examples into (B, L) int64 input/target tensors."""
    items = tuple(examples)
    if not items:
        raise ValueError("examples must be non-empty")
    _require_int("pad_id", pad_id, minimum=0)
    if max_length is not None:
        _require_int("max_length", max_length, minimum=1)

    for ex in items:
        n_in = len(ex.input_ids)
        n_tgt = len(ex.target_ids)
        if n_in != n_tgt or n_in < 1:
            raise ValueError(
                "each example needs len(input_ids) == len(target_ids) >= 1"
            )

    seq_len = max(len(ex.input_ids) for ex in items)
    if max_length is not None and seq_len > max_length:
        raise ValueError(f"batch length {seq_len} exceeds max_length {max_length}")

    x = torch.full((len(items), seq_len), pad_id, dtype=torch.long)
    y = torch.full((len(items), seq_len), _IGNORE_INDEX, dtype=torch.long)
    for row, ex in enumerate(items):
        n = len(ex.input_ids)
        x[row, :n] = torch.tensor(ex.input_ids, dtype=torch.long)
        y[row, :n] = torch.tensor(ex.target_ids, dtype=torch.long)
    return x, y
