"""Synthetic datasets and encoding helpers for the cooking SLM.

Step 1 tasks: a controlled copy task and a tiny bilingual overfit-fact task,
plus the shared LM/QA encoding helpers and a padding collator.

Step 3 (Section 2): a controlled bilingual synthetic corpus with known facts,
exposure-bucket splits, held-out question template families, and sequence
packing/token accounting.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from slm.tokenizer import ByteTokenizer

__all__ = [
    "CopyDataset",
    "EncodedExample",
    "EvalProbe",
    "EXPOSURE_BUCKETS",
    "LANG_CONDITIONS",
    "OverfitDataset",
    "SYNTHETIC_SPLITS",
    "SyntheticCorpus",
    "SyntheticDish",
    "SyntheticEvalProbe",
    "SyntheticPools",
    "build_pretrain_dataset",
    "collate_batch",
    "encode_lm_text",
    "encode_qa_pair",
    "generate_synthetic_corpus",
    "make_copy_dataset",
    "make_overfit_fact_dataset",
    "pack_sequences",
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


def _should_align_trailing_space(
    tokenizer: Any, align_trailing_space: bool | None
) -> bool:
    if align_trailing_space is not None:
        if not isinstance(align_trailing_space, bool):
            raise ValueError(
                "align_trailing_space must be a bool or None, got "
                f"{type(align_trailing_space).__name__}"
            )
        return align_trailing_space
    vs = getattr(tokenizer, "vocab_size", 259)
    if isinstance(vs, bool) or not isinstance(vs, int):
        vs = 259
    return vs > 259


def encode_qa_pair(
    prompt: str,
    answer: str,
    tokenizer: Any,
    max_length: int,
    *,
    align_trailing_space: bool | None = None,
) -> EncodedExample:
    """Encode a QA pair, masking all prompt targets with -100."""
    _require_nonempty_str("prompt", prompt)
    _require_nonempty_str("answer", answer)
    _require_int("max_length", max_length, minimum=1)
    align = _should_align_trailing_space(tokenizer, align_trailing_space)

    prompt_eff = prompt
    answer_eff = answer
    if (
        align
        and prompt.endswith(" ")
        and len(prompt) > 1
        and not answer.startswith(" ")
    ):
        prompt_eff = prompt[:-1]
        answer_eff = " " + answer

    p_ids = tokenizer.encode(prompt_eff)
    a_ids = tokenizer.encode(answer_eff, add_eos=True)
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


# ---------------------------------------------------------------------------
# Step 3 (Section 2): Synthetic controlled bilingual corpus and packing
# ---------------------------------------------------------------------------

EXPOSURE_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
LANG_CONDITIONS: tuple[str, ...] = ("en", "id", "both")
SYNTHETIC_SPLITS: tuple[str, ...] = (
    "train_sft",
    "dev_seen",
    "test_seen",
    "dev_unseen",
    "test_unseen",
)

_SYNTHETIC_SPLIT_SIZES: dict[str, int] = {
    "train_sft": 800,
    "dev_seen": 200,
    "test_seen": 200,
    "dev_unseen": 200,
    "test_unseen": 200,
}
_PRETRAIN_SPLITS: tuple[str, ...] = ("train_sft", "dev_seen", "test_seen")
_EVAL_SPLIT_FAMILY: dict[str, str] = {
    "dev_seen": "dev",
    "test_seen": "test",
    "dev_unseen": "dev",
    "test_unseen": "test",
}
_SYNTHETIC_FACT_TYPES: tuple[str, ...] = (
    "ingredient_a",
    "ingredient_b",
    "cook_time",
    "temp_c",
)
_SYNTHETIC_EVAL_LANGS: tuple[str, ...] = ("en", "id")

# Per-split exposure-bucket counts aligned with EXPOSURE_BUCKETS. Each bucket
# sums to exactly 200 pretraining dishes across the three seen splits.
_BUCKET_SCHEDULE: dict[str, tuple[int, ...]] = {
    "train_sft": (134, 134, 133, 133, 133, 133),
    "dev_seen": (33, 33, 33, 33, 34, 34),
    "test_seen": (33, 33, 34, 34, 33, 33),
}

_INGREDIENT_A_SYLLABLES: tuple[str, ...] = (
    "vel", "kor", "mar", "lin", "bel", "sor", "tam", "rus",
)
_INGREDIENT_A_SUFFIXES: tuple[str, ...] = ("bean", "fruit", "root", "grain")
_INGREDIENT_B_SYLLABLES: tuple[str, ...] = (
    "zan", "pel", "dor", "nal", "bra", "kru", "flo", "gri",
)
_INGREDIENT_B_SUFFIXES: tuple[str, ...] = ("leaf", "herb", "spice", "seed")
_AMOUNTS: tuple[str, ...] = (
    "50 ml",
    "100 g",
    "100 ml",
    "150 g",
    "1 tsp",
    "200 g",
    "2 tbsp",
    "200 ml",
    "250 g",
    "300 g",
    "2 tsp",
    "3 tbsp",
)

_PRETRAIN_TEMPLATES: dict[str, tuple[str, ...]] = {
    "en": (
        "{dish} is a hearty fictional dish. To make {dish}, combine "
        "{amount_a} of {ingredient_a} with {amount_b} of {ingredient_b}, "
        "then cook for {cook_time} minutes at {temp_c} C. Stir well and "
        "serve warm.",
        "This recipe for {dish} uses {amount_a} of {ingredient_a} and "
        "{amount_b} of {ingredient_b}. Bake it uncovered for {cook_time} "
        "minutes at {temp_c} C until golden and fragrant, then transfer to "
        "a warm plate and enjoy.",
    ),
    "id": (
        "{dish} adalah hidangan fiktif yang gurih. Untuk membuat {dish}, "
        "campurkan {amount_a} {ingredient_a} dengan {amount_b} {ingredient_b}, "
        "lalu masak selama {cook_time} menit pada suhu {temp_c} C. Aduk rata "
        "dan sajikan hangat.",
        "Resep {dish} memakai {amount_a} {ingredient_a} dan {amount_b} "
        "{ingredient_b}. Panggang hidangan ini selama {cook_time} menit pada "
        "suhu {temp_c} C sampai harum, lalu pindahkan ke piring hangat dan "
        "sajikan.",
    ),
}

_QUESTION_TEMPLATES: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "sft": {
        "en": {
            "ingredient_a": (
                "What is ingredient A in {dish}? ",
                "Which ingredient A is used in {dish}? ",
            ),
            "ingredient_b": (
                "What is ingredient B in {dish}? ",
                "Which ingredient B is used in {dish}? ",
            ),
            "cook_time": (
                "How long does {dish} take to cook? ",
                "How many minutes are needed to cook {dish}? ",
            ),
            "temp_c": (
                "At what temperature is {dish} cooked? ",
                "What cooking temperature does {dish} need? ",
            ),
        },
        "id": {
            "ingredient_a": (
                "Apa bahan A dalam {dish}? ",
                "Bahan A apa yang dipakai untuk {dish}? ",
            ),
            "ingredient_b": (
                "Apa bahan B dalam {dish}? ",
                "Bahan B apa yang dipakai untuk {dish}? ",
            ),
            "cook_time": (
                "Berapa lama waktu memasak {dish}? ",
                "Berapa menit yang dibutuhkan untuk memasak {dish}? ",
            ),
            "temp_c": (
                "Pada suhu berapa {dish} dimasak? ",
                "Berapa suhu memasak untuk {dish}? ",
            ),
        },
    },
    "dev": {
        "en": {
            "ingredient_a": (
                "Name ingredient A of {dish}: ",
                "Give the ingredient A used for {dish}: ",
            ),
            "ingredient_b": (
                "Name ingredient B of {dish}: ",
                "Give the ingredient B used for {dish}: ",
            ),
            "cook_time": (
                "What is the cooking time for {dish}? ",
                "Tell me how long {dish} cooks: ",
            ),
            "temp_c": (
                "What temperature should {dish} be cooked at? ",
                "State the cooking temperature for {dish}: ",
            ),
        },
        "id": {
            "ingredient_a": (
                "Sebutkan bahan A untuk {dish}: ",
                "Berikan bahan A yang digunakan dalam {dish}: ",
            ),
            "ingredient_b": (
                "Sebutkan bahan B untuk {dish}: ",
                "Berikan bahan B yang digunakan dalam {dish}: ",
            ),
            "cook_time": (
                "Berapa lama {dish} perlu dimasak? ",
                "Sebutkan waktu memasak {dish}: ",
            ),
            "temp_c": (
                "Sebutkan suhu memasak {dish}: ",
                "Pada suhu apa {dish} harus dimasak? ",
            ),
        },
    },
    "test": {
        "en": {
            "ingredient_a": (
                "In {dish}, what is ingredient A? ",
                "Identify ingredient A in {dish}: ",
            ),
            "ingredient_b": (
                "In {dish}, what is ingredient B? ",
                "Identify ingredient B in {dish}: ",
            ),
            "cook_time": (
                "How much time does {dish} need to cook? ",
                "State the cooking duration for {dish}: ",
            ),
            "temp_c": (
                "Which temperature is used to cook {dish}? ",
                "Report the cooking temperature of {dish}: ",
            ),
        },
        "id": {
            "ingredient_a": (
                "Dalam {dish}, apa bahan A? ",
                "Tentukan bahan A pada {dish}: ",
            ),
            "ingredient_b": (
                "Dalam {dish}, apa bahan B? ",
                "Tentukan bahan B pada {dish}: ",
            ),
            "cook_time": (
                "Berapa durasi memasak {dish}? ",
                "Tentukan lama memasak untuk {dish}: ",
            ),
            "temp_c": (
                "Suhu apa yang dipakai untuk memasak {dish}? ",
                "Tentukan suhu memasak {dish}: ",
            ),
        },
    },
}

_FILLER_CLAUSES: dict[str, tuple[str, ...]] = {
    "en": (
        "Preheat the oven to a moderate heat before starting.",
        "Rinse the fresh vegetables under cool running water.",
        "Chop the aromatics into small even pieces on a clean board.",
        "Warm a wide pan over medium heat until it feels hot.",
        "Add a little cooking oil and let it shimmer gently.",
        "Stir the mixture slowly so that nothing sticks to the pan.",
        "Season lightly with salt and taste as you go.",
        "Simmer until the flavors come together and the sauce thickens.",
        "Turn off the heat and let the dish rest for a few minutes.",
        "Serve the meal while it is still warm and fragrant.",
        "Keep the kitchen tidy and wash the tools afterwards.",
        "Use a wooden spoon to scrape the bottom of the pot.",
        "Cover the pot with a lid so the steam stays trapped.",
        "Let the ingredients sit at room temperature before cooking.",
        "Slice the vegetables thinly so they cook evenly.",
        "Pour the liquid in slowly while stirring the pan.",
        "Check the seasoning once more before serving.",
        "Arrange the food on a warm plate and garnish lightly.",
    ),
    "id": (
        "Panaskan oven pada suhu sedang sebelum mulai memasak.",
        "Cuci sayuran segar di bawah air mengalir yang dingin.",
        "Potong bumbu menjadi bagian kecil di atas talenan bersih.",
        "Panaskan wajan besar di atas api sedang hingga terasa panas.",
        "Tambahkan sedikit minyak sayur lalu panaskan perlahan.",
        "Aduk campuran dengan pelan agar tidak lengket di wajan.",
        "Bumbui dengan garam secukupnya dan cicipi selama memasak.",
        "Didihkan perlahan sampai rasa menyatu dan kuah mengental.",
        "Matikan api dan biarkan hidangan beristirahat beberapa menit.",
        "Sajikan makanan selagi hangat dan harum.",
        "Jaga dapur tetap rapi dan cuci peralatan setelah selesai.",
        "Gunakan sendok kayu untuk mengaduk dasar panci.",
        "Tutup panci dengan tutupnya agar uap tetap di dalam.",
        "Biarkan bahan mencapai suhu ruang sebelum dimasak.",
        "Iris sayuran tipis supaya matang merata.",
        "Tuang cairan perlahan sambil terus mengaduk wajan.",
        "Periksa bumbu sekali lagi sebelum dihidangkan.",
        "Tata makanan di piring hangat dan beri hiasan ringan.",
    ),
}


@dataclass(frozen=True)
class SyntheticPools:
    ingredient_a: tuple[str, ...]
    ingredient_b: tuple[str, ...]
    cook_times: tuple[int, ...]
    temps_c: tuple[int, ...]

    def chance_floor(self) -> dict[str, float]:
        if not (
            self.ingredient_a
            and self.ingredient_b
            and self.cook_times
            and self.temps_c
        ):
            raise ValueError("all answer pools must be non-empty")
        return {
            "ingredient_a": 1.0 / len(self.ingredient_a),
            "ingredient_b": 1.0 / len(self.ingredient_b),
            "cook_time": 1.0 / len(self.cook_times),
            "temp_c": 1.0 / len(self.temps_c),
        }

    def answer_strings(self, fact_type: str, lang: str) -> tuple[str, ...]:
        if lang not in _SYNTHETIC_EVAL_LANGS:
            raise ValueError(f"lang must be one of {_SYNTHETIC_EVAL_LANGS}, got {lang!r}")
        if fact_type == "ingredient_a":
            return tuple(self.ingredient_a)
        if fact_type == "ingredient_b":
            return tuple(self.ingredient_b)
        if fact_type == "cook_time":
            unit = "minutes" if lang == "en" else "menit"
            return tuple(f"{m} {unit}" for m in self.cook_times)
        if fact_type == "temp_c":
            return tuple(f"{t} C" for t in self.temps_c)
        raise ValueError(f"unknown fact_type {fact_type!r}")


@dataclass(frozen=True)
class SyntheticDish:
    dish_id: int
    name: str
    split: str
    exposure_bucket: int
    lang_condition: str
    ingredient_a: str
    amount_a: str
    ingredient_b: str
    amount_b: str
    cook_time: int
    temp_c: int


@dataclass(frozen=True)
class SyntheticEvalProbe:
    dish_id: int
    dish: str
    split: str
    exposure_bucket: int
    lang_condition: str
    eval_lang: str
    fact_type: str
    prompt: str
    answer: str


@dataclass(frozen=True)
class SyntheticCorpus:
    dishes: tuple[SyntheticDish, ...]
    pools: SyntheticPools
    pretrain_docs: tuple[tuple[int, str, str], ...]
    filler_docs: tuple[tuple[str, str], ...]
    sft_pairs: tuple[tuple[int, str, str, str], ...]
    eval_probes: dict[str, tuple[SyntheticEvalProbe, ...]]
    template_families: dict[str, tuple[str, ...]]
    config_hash: str


def _default_pools() -> SyntheticPools:
    ingredient_a = tuple(
        syllable + suffix
        for syllable in _INGREDIENT_A_SYLLABLES
        for suffix in _INGREDIENT_A_SUFFIXES
    )
    ingredient_b = tuple(
        syllable + suffix
        for syllable in _INGREDIENT_B_SYLLABLES
        for suffix in _INGREDIENT_B_SUFFIXES
    )
    return SyntheticPools(
        ingredient_a=ingredient_a,
        ingredient_b=ingredient_b,
        cook_times=tuple(range(15, 75)),
        temps_c=tuple(range(140, 245, 5)),
    )


def _synthetic_dish_names(count: int = 1600) -> tuple[str, ...]:
    names: list[str] = []
    seen: set[str] = set()
    index = 0
    while len(names) < count:
        name = _syllable_word(index, _DISH_SYLLABLES).capitalize()
        index += 1
        if name in seen:
            continue
        seen.add(name)
        names.append(name)
    return tuple(names)


def _fact_answer(dish: SyntheticDish, fact_type: str, lang: str) -> str:
    if fact_type == "ingredient_a":
        return dish.ingredient_a
    if fact_type == "ingredient_b":
        return dish.ingredient_b
    if fact_type == "cook_time":
        unit = "minutes" if lang == "en" else "menit"
        return f"{dish.cook_time} {unit}"
    if fact_type == "temp_c":
        return f"{dish.temp_c} C"
    raise ValueError(f"unknown fact_type {fact_type!r}")


def _pretrain_text(template: str, dish: SyntheticDish) -> str:
    return template.format(
        dish=dish.name,
        ingredient_a=dish.ingredient_a,
        amount_a=dish.amount_a,
        ingredient_b=dish.ingredient_b,
        amount_b=dish.amount_b,
        cook_time=dish.cook_time,
        temp_c=dish.temp_c,
    )


def _make_template_families() -> dict[str, tuple[str, ...]]:
    families: dict[str, tuple[str, ...]] = {
        "pretrain": tuple(
            template
            for lang in _SYNTHETIC_EVAL_LANGS
            for template in _PRETRAIN_TEMPLATES[lang]
        ),
    }
    for family in ("sft", "dev", "test"):
        families[family] = tuple(
            template
            for lang in _SYNTHETIC_EVAL_LANGS
            for fact_type in _SYNTHETIC_FACT_TYPES
            for template in _QUESTION_TEMPLATES[family][lang][fact_type]
        )
    return families


def _make_filler_docs(
    rng: random.Random, per_language: int = 500
) -> tuple[tuple[str, str], ...]:
    docs: list[tuple[str, str]] = []
    for _ in range(per_language):
        for lang in _SYNTHETIC_EVAL_LANGS:
            clauses = _FILLER_CLAUSES[lang]
            first = rng.choice(clauses)
            second = rng.choice(clauses)
            while second == first:
                second = rng.choice(clauses)
            docs.append((lang, f"{first} {second}"))
    return tuple(docs)


def _split_assignment(
    rng: random.Random,
) -> dict[int, tuple[str, int, str]]:
    dish_ids = list(range(sum(_SYNTHETIC_SPLIT_SIZES.values())))
    rng.shuffle(dish_ids)
    assignment: dict[int, tuple[str, int, str]] = {}
    offset = 0
    pretrain_lang_idx = 0
    for split in SYNTHETIC_SPLITS:
        size = _SYNTHETIC_SPLIT_SIZES[split]
        split_ids = dish_ids[offset : offset + size]
        offset += size
        if split in _PRETRAIN_SPLITS:
            position = 0
            for bucket, count in zip(EXPOSURE_BUCKETS, _BUCKET_SCHEDULE[split]):
                group = split_ids[position : position + count]
                position += count
                for dish_id in group:
                    condition = LANG_CONDITIONS[pretrain_lang_idx % len(LANG_CONDITIONS)]
                    pretrain_lang_idx += 1
                    assignment[dish_id] = (split, bucket, condition)
        else:
            for i, dish_id in enumerate(split_ids):
                condition = LANG_CONDITIONS[i % len(LANG_CONDITIONS)]
                assignment[dish_id] = (split, 0, condition)
    return assignment


def _corpus_config_hash(
    *,
    seed: int,
    pools: SyntheticPools,
    template_families: dict[str, tuple[str, ...]],
    filler_doc_count: int,
) -> str:
    config = {
        "seed": seed,
        "pools": {
            "ingredient_a": list(pools.ingredient_a),
            "ingredient_b": list(pools.ingredient_b),
            "cook_times": list(pools.cook_times),
            "temps_c": list(pools.temps_c),
        },
        "dish_syllables": list(_DISH_SYLLABLES),
        "amounts": list(_AMOUNTS),
        "filler_clauses": {
            key: list(value) for key, value in _FILLER_CLAUSES.items()
        },
        "template_families": {
            key: list(value) for key, value in template_families.items()
        },
        "split_sizes": dict(_SYNTHETIC_SPLIT_SIZES),
        "bucket_schedule": {
            key: list(value) for key, value in _BUCKET_SCHEDULE.items()
        },
        "exposure_buckets": list(EXPOSURE_BUCKETS),
        "lang_conditions": list(LANG_CONDITIONS),
        "fact_types": list(_SYNTHETIC_FACT_TYPES),
        "n_dishes": sum(_SYNTHETIC_SPLIT_SIZES.values()),
        "filler_doc_count": filler_doc_count,
    }
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def generate_synthetic_corpus(*, seed: int = 0) -> SyntheticCorpus:
    """Generate the deterministic Section-2 synthetic bilingual corpus."""
    _require_int("seed", seed, minimum=0)
    rng = random.Random(seed)
    pools = _default_pools()
    names = _synthetic_dish_names()
    assignment = _split_assignment(rng)

    dishes: list[SyntheticDish] = []
    for dish_id, name in enumerate(names):
        split, bucket, condition = assignment[dish_id]
        dishes.append(
            SyntheticDish(
                dish_id=dish_id,
                name=name,
                split=split,
                exposure_bucket=bucket,
                lang_condition=condition,
                ingredient_a=rng.choice(pools.ingredient_a),
                amount_a=rng.choice(_AMOUNTS),
                ingredient_b=rng.choice(pools.ingredient_b),
                amount_b=rng.choice(_AMOUNTS),
                cook_time=rng.choice(pools.cook_times),
                temp_c=rng.choice(pools.temps_c),
            )
        )

    template_families = _make_template_families()

    pretrain_docs: list[tuple[int, str, str]] = []
    for dish in dishes:
        if dish.split not in _PRETRAIN_SPLITS:
            continue
        doc_langs = (
            _SYNTHETIC_EVAL_LANGS
            if dish.lang_condition == "both"
            else (dish.lang_condition,)
        )
        for occurrence in range(dish.exposure_bucket):
            for lang in doc_langs:
                variants = _PRETRAIN_TEMPLATES[lang]
                template = variants[(dish.dish_id + occurrence) % len(variants)]
                pretrain_docs.append(
                    (dish.dish_id, lang, _pretrain_text(template, dish))
                )

    sft_pairs: list[tuple[int, str, str, str]] = []
    sft_templates = _QUESTION_TEMPLATES["sft"]
    for dish in dishes:
        if dish.split != "train_sft":
            continue
        for fact_index, fact_type in enumerate(_SYNTHETIC_FACT_TYPES):
            for lang_index, lang in enumerate(_SYNTHETIC_EVAL_LANGS):
                variants = sft_templates[lang][fact_type]
                template = variants[
                    (dish.dish_id + fact_index + lang_index) % len(variants)
                ]
                prompt = template.format(dish=dish.name)
                answer = _fact_answer(dish, fact_type, lang)
                sft_pairs.append((dish.dish_id, lang, prompt, answer))

    eval_probes: dict[str, tuple[SyntheticEvalProbe, ...]] = {}
    for split in ("dev_seen", "test_seen", "dev_unseen", "test_unseen"):
        family = _EVAL_SPLIT_FAMILY[split]
        templates = _QUESTION_TEMPLATES[family]
        probes: list[SyntheticEvalProbe] = []
        for dish in dishes:
            if dish.split != split:
                continue
            for fact_index, fact_type in enumerate(_SYNTHETIC_FACT_TYPES):
                for lang_index, eval_lang in enumerate(_SYNTHETIC_EVAL_LANGS):
                    variants = templates[eval_lang][fact_type]
                    template = variants[
                        (dish.dish_id + fact_index + lang_index) % len(variants)
                    ]
                    probes.append(
                        SyntheticEvalProbe(
                            dish_id=dish.dish_id,
                            dish=dish.name,
                            split=split,
                            exposure_bucket=dish.exposure_bucket,
                            lang_condition=dish.lang_condition,
                            eval_lang=eval_lang,
                            fact_type=fact_type,
                            prompt=template.format(dish=dish.name),
                            answer=_fact_answer(dish, fact_type, eval_lang),
                        )
                    )
        eval_probes[split] = tuple(probes)

    filler_docs = _make_filler_docs(rng)
    config_hash = _corpus_config_hash(
        seed=seed,
        pools=pools,
        template_families=template_families,
        filler_doc_count=len(filler_docs),
    )
    return SyntheticCorpus(
        dishes=tuple(dishes),
        pools=pools,
        pretrain_docs=tuple(pretrain_docs),
        filler_docs=filler_docs,
        sft_pairs=tuple(sft_pairs),
        eval_probes=eval_probes,
        template_families=template_families,
        config_hash=config_hash,
    )


def pack_sequences(
    token_streams: Sequence[Sequence[int]],
    *,
    context_length: int,
    eos_id: int,
) -> tuple[EncodedExample, ...]:
    """Pack token streams into fixed-length causal LM examples.

    Streams are concatenated (appending ``eos_id`` after any stream that does
    not already end with it), then sliced into non-overlapping input blocks of
    ``context_length`` tokens with targets shifted by one position.
    """
    _require_int("context_length", context_length, minimum=1)
    _require_int("eos_id", eos_id, minimum=0)
    streams = tuple(token_streams)
    if not streams:
        raise ValueError("token_streams must be non-empty")

    tokens: list[int] = []
    for stream in streams:
        ids = list(stream)
        tokens.extend(ids)
        if not ids or ids[-1] != eos_id:
            tokens.append(eos_id)

    n_sequences = max(0, (len(tokens) - 1) // context_length)
    examples: list[EncodedExample] = []
    for index in range(n_sequences):
        start = index * context_length
        chunk = tokens[start : start + context_length + 1]
        examples.append(
            EncodedExample(
                input_ids=tuple(chunk[:-1]),
                target_ids=tuple(chunk[1:]),
            )
        )
    return tuple(examples)


def build_pretrain_dataset(
    corpus: SyntheticCorpus,
    tokenizer: Any,
    *,
    context_length: int = 256,
    token_budget: int = 4_000_000,
    seed: int = 0,
    require_all_facts: bool = False,
) -> tuple[tuple[EncodedExample, ...], dict[str, Any]]:
    """Build an exact-budget, document-granular packed pretraining dataset.

    Every included fact-bearing document is placed whole inside a single
    ``context_length + 1`` token window (zero cross-window straddling of
    synthetic facts), and remaining tail slots in each window are filled with
    bilingual filler tokens so all ``token_budget`` tokens are non-padding
    tokens.  When ``require_all_facts`` is True, raises ``ValueError`` if any
    fact-bearing document cannot fit whole within ``token_budget``.
    """
    if not isinstance(corpus, SyntheticCorpus):
        raise ValueError(
            f"corpus must be a SyntheticCorpus, got {type(corpus).__name__}"
        )
    _require_int("context_length", context_length, minimum=1)
    _require_int("token_budget", token_budget, minimum=1)
    _require_int("seed", seed)
    if not isinstance(require_all_facts, bool):
        raise ValueError(
            f"require_all_facts must be a bool, got {require_all_facts!r}"
        )
    if token_budget < context_length:
        raise ValueError("token_budget must be >= context_length")
    if token_budget % context_length != 0:
        raise ValueError("token_budget must be divisible by context_length")

    rng = random.Random(seed)
    n_sequences = token_budget // context_length
    window_len = context_length + 1

    docs = list(corpus.pretrain_docs)
    rng.shuffle(docs)

    # Assign fact-bearing documents whole to windows using a shuffled
    # round-robin order so facts are spread evenly across all windows and
    # never straddle a context boundary.
    window_order = list(range(n_sequences))
    rng.shuffle(window_order)
    windows_whole: list[list[tuple[str, str, list[int]]]] = [
        [] for _ in range(n_sequences)
    ]
    window_used = [0] * n_sequences
    # Track candidate windows with remaining capacity to avoid O(N^2) scans.
    active_windows = list(window_order)
    cursor = 0
    pretrain_docs_used = 0
    fact_docs_dropped = 0

    for _, lang, text in docs:
        if lang not in _SYNTHETIC_EVAL_LANGS:
            raise ValueError(f"unsupported doc lang {lang!r}")
        ids = list(tokenizer.encode(text, add_eos=True))
        if not ids:
            continue
        if len(ids) > window_len:
            if require_all_facts:
                raise ValueError(
                    f"fact document length {len(ids)} exceeds window_len={window_len}"
                )
            ids = ids[:window_len]

        placed = False
        if active_windows:
            n_active = len(active_windows)
            for offset in range(n_active):
                idx_pos = (cursor + offset) % n_active
                w = active_windows[idx_pos]
                if window_used[w] + len(ids) <= window_len:
                    windows_whole[w].append(("fact", lang, ids))
                    window_used[w] += len(ids)
                    pretrain_docs_used += 1
                    placed = True
                    if window_used[w] >= window_len:
                        active_windows.pop(idx_pos)
                        if active_windows:
                            cursor = idx_pos % len(active_windows)
                        else:
                            cursor = 0
                    else:
                        cursor = (idx_pos + 1) % n_active
                    break
        if not placed:
            fact_docs_dropped += 1
            if require_all_facts:
                raise ValueError(
                    f"token_budget={token_budget} cannot fit all "
                    f"{len(docs)} fact-bearing documents without straddling "
                    f"(placed {pretrain_docs_used})"
                )

    filler_by_lang: dict[str, list[str]] = {
        lang: [text for doc_lang, text in corpus.filler_docs if doc_lang == lang]
        for lang in _SYNTHETIC_EVAL_LANGS
    }
    available_langs = [
        lang for lang in _SYNTHETIC_EVAL_LANGS if filler_by_lang[lang]
    ]
    needs_filler = any(used < window_len for used in window_used)
    if needs_filler and not available_langs:
        raise ValueError("corpus.filler_docs has no usable filler texts")

    bags: dict[str, list[str]] = {lang: [] for lang in available_langs}

    def next_filler(lang: str) -> list[int]:
        if not bags[lang]:
            bag = list(filler_by_lang[lang])
            rng.shuffle(bag)
            bags[lang] = bag
        while bags[lang]:
            text = bags[lang].pop()
            ids = list(tokenizer.encode(text, add_eos=True))
            if ids:
                return ids
        raise ValueError(f"no usable filler texts for lang {lang!r}")

    cycle = 0
    filler_docs_used = 0
    fact_by_lang = {"en": 0, "id": 0}
    filler_by_lang_tokens = {"en": 0, "id": 0}
    packed_list: list[EncodedExample] = []

    for w in range(n_sequences):
        whole_items = windows_whole[w]
        used = window_used[w]
        tail_item: tuple[str, str, list[int]] | None = None
        while used < window_len:
            lang = available_langs[cycle % len(available_langs)]
            cycle += 1
            ids = next_filler(lang)
            filler_docs_used += 1
            remaining = window_len - used
            if len(ids) <= remaining:
                whole_items.append(("filler", lang, ids))
                used += len(ids)
            else:
                tail_item = ("filler", lang, ids[:remaining])
                used += remaining

        # Randomize document positions inside each window while keeping any
        # truncated filler piece at the very end so every fact doc stays whole.
        if len(whole_items) > 1:
            rng.shuffle(whole_items)
        window_items = (
            [*whole_items, tail_item] if tail_item is not None else whole_items
        )

        tokens: list[int] = []
        input_remaining = context_length
        for kind, lang, ids in window_items:
            tokens.extend(ids)
            if input_remaining > 0:
                take = min(len(ids), input_remaining)
                if kind == "fact":
                    fact_by_lang[lang] += take
                else:
                    filler_by_lang_tokens[lang] += take
                input_remaining -= take

        if len(tokens) != window_len:
            raise RuntimeError(
                f"internal packing error: expected {window_len} tokens, got {len(tokens)}"
            )
        packed_list.append(
            EncodedExample(
                input_ids=tuple(tokens[:-1]),
                target_ids=tuple(tokens[1:]),
            )
        )

    rng.shuffle(packed_list)
    packed = tuple(packed_list)

    fact_tokens = sum(fact_by_lang.values())
    filler_tokens = sum(filler_by_lang_tokens.values())
    stats: dict[str, Any] = {
        "context_length": context_length,
        "token_budget": token_budget,
        "total_tokens": len(packed) * context_length,
        "n_sequences": len(packed),
        "packing_mode": "document_granular",
        "straddled_fact_docs": 0,
        "fact_docs_total": len(corpus.pretrain_docs),
        "fact_docs_dropped": fact_docs_dropped,
        "all_fact_docs_included": fact_docs_dropped == 0,
        "fact_bearing_tokens": fact_tokens,
        "filler_tokens": filler_tokens,
        "fact_bearing_tokens_by_lang": fact_by_lang,
        "filler_tokens_by_lang": filler_by_lang_tokens,
        "pretrain_docs_used": pretrain_docs_used,
        "filler_docs_used": filler_docs_used,
        "seed": seed,
    }
    return packed, stats
