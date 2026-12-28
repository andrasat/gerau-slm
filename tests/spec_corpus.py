"""SPEC — slm.corpus (Step 4 natural corpus cleaning, family splits, decontamination, EN/ID number normalization)
Verification levels per plan §1.7 & §3.

Required public interface (`src/slm/corpus.py`):
  NATURAL_SPLITS: tuple[str, ...] = ("train_sft", "dev_seen", "test_seen", "dev_unseen", "test_unseen")

  @dataclass(frozen=True)
  class NaturalDoc:
    doc_id: str
    source: str
    lang: str        # "en" or "id"
    kind: str        # "recipe" or "general"
    title: str
    family_key: str
    text: str
    text_sha256: str

  def normalize_family_key(title: str) -> str: ...
  def normalize_quantity_text(text: str, *, lang: str) -> str: ...
  def deduplicate_and_group_families(
      docs: Sequence[NaturalDoc],
      *,
      jaccard_threshold: float = 0.80,
  ) -> tuple[list[NaturalDoc], dict[str, str]]: ...
  def build_family_splits(
      docs: Sequence[NaturalDoc],
      family_map: dict[str, str],
      *,
      seed: int = 0,
      ratios: tuple[float, float, float, float, float] = (0.6, 0.1, 0.1, 0.1, 0.1),
  ) -> dict[str, list[NaturalDoc]]: ...
  def tokenizer_training_corpus(
      splits: dict[str, Sequence[NaturalDoc]],
      *,
      max_chars_per_lang: int = 3_000_000,
      seed: int = 0,
  ) -> tuple[list[str], dict[str, Any]]: ...
  def check_split_decontamination(
      splits: dict[str, Sequence[NaturalDoc]],
      family_map: dict[str, str],
      eval_texts: Sequence[str] = (),
  ) -> dict[str, Any]: ...

Properties:
P1 (L2, Hypothesis + L1 Indonesian/English unit anchors): Language-tagged number/unit normalization:
    - normalize_quantity_text is idempotent on both "en" and "id" for unambiguous inputs
      (strips redundant trailing zeros in ID comma-decimals like "10,000" -> "10", handles
      sentence-final periods like "1,5." / "1.000.", keeps mixed-fraction whitespace strict
      to horizontal spaces/tabs, and rounds non-terminating fractions to 4 decimals like
      "1 2/3" -> "1.6667"; note raw 3-decimal "1,125" -> "1.125" shares syntax with ID
      dot-thousands on re-normalization).
    - Indonesian comma-decimal ("1,5 sdt" -> "1.5 sdt") and dot-thousands ("1.000 ml" -> "1000 ml",
      "1.250,5 g" -> "1250.5 g") normalize cleanly while preserving units and fractions ("1/2" -> "0.5",
      "½" -> "0.5", "1½" -> "1.5").
    - English comma-thousands ("1,000 ml" -> "1000 ml") and dot-decimal ("1.5 tsp" -> "1.5 tsp")
      normalize cleanly.
    - Invalid lang or non-str text raises ValueError.
P2 (L2, Hypothesis): Family key & near-duplicate grouping:
    - normalize_family_key is idempotent for all strings, strips prefixes ("Resep:", "Cookbook:")
      even after parentheticals, and strips parenthetical variants ("Ayam Goreng (Jawa)" -> "ayam goreng").
    - deduplicate_and_group_families removes exact text_sha256 duplicates, groups recipe families
      across languages by ("recipe", family_key) so EN/ID translations of the same dish stay in
      the same family (while general docs group by (lang, "general", family_key)), merges high
      n-gram Jaccard pairs, and rejects duplicate doc_ids among distinct documents.
P3 (L2, Hypothesis + L1 checks): Family-based 3-way split disjointness & coverage:
    - Every input deduplicated doc appears in exactly one of the 5 splits.
    - Zero shared family_id across any pair of splits; zero shared cross-lingual recipe family_key
      across splits; zero shared text_sha256 across splits.
    - Identical inputs + seed yield identical splits.
P4 (L2, Hypothesis + L1 checks): Tokenizer-corpus exclusion & decontamination:
    - tokenizer_training_corpus includes ONLY raw text from {train_sft, dev_seen, test_seen};
      any doc exclusive to {dev_unseen, test_unseen} NEVER appears in the tokenizer corpus.
    - check_split_decontamination catches cross-split family/hash overlap, cross-lingual recipe
      family overlap, and eval-text leakage (including normalized quantity equivalents).
"""

from __future__ import annotations

import hashlib

import pytest
from hypothesis import given, settings, strategies as st

from slm.corpus import (
    NATURAL_SPLITS,
    NaturalDoc,
    build_family_splits,
    check_split_decontamination,
    deduplicate_and_group_families,
    normalize_family_key,
    normalize_quantity_text,
    tokenizer_training_corpus,
)

TEST_SETTINGS = settings(derandomize=True, max_examples=30, deadline=None)


def _doc(
    doc_id: str,
    title: str,
    text: str,
    *,
    lang: str = "id",
    kind: str = "recipe",
    source: str = "test",
) -> NaturalDoc:
    return NaturalDoc(
        doc_id=doc_id,
        source=source,
        lang=lang,
        kind=kind,
        title=title,
        family_key=normalize_family_key(title),
        text=text,
        text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


# ---------------------------------------------------------------------------
# P1 (L1 + L2): EN/ID number & unit normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lang,raw,expected",
    [
        ("id", "1,5 sdt garam", "1.5 sdt garam"),
        ("id", "Tambahkan garam 1,5.", "Tambahkan garam 1.5."),
        ("id", "Gunakan air 1.000.", "Gunakan air 1000."),
        ("id", "10,000 ml air", "10 ml air"),
        ("id", "1.000 ml air", "1000 ml air"),
        ("id", "1.250,5 gram tepung", "1250.5 gram tepung"),
        ("id", "1/2 sdt merica", "0.5 sdt merica"),
        ("id", "1 2/3 sdm kecap", "1.6667 sdm kecap"),
        ("id", "1 ½ sdm kecap", "1.5 sdm kecap"),
        ("id", "1½ sdm kecap", "1.5 sdm kecap"),
        ("en", "1.5 tsp salt", "1.5 tsp salt"),
        ("en", "Step 1\n1/2 tsp salt", "Step 1\n0.5 tsp salt"),
        ("en", "1.5 1/2 cup", "1.5 0.5 cup"),
        ("en", "2026 12/28/2026", "2026 12/28/2026"),
        ("en", "1,000 ml broth", "1000 ml broth"),
        ("en", "1,250.5 g flour", "1250.5 g flour"),
        ("en", "1 1/2 cup milk", "1.5 cup milk"),
        ("en", "¾ tsp pepper", "0.75 tsp pepper"),
    ],
)
def test_p1_quantity_normalization_examples(lang: str, raw: str, expected: str):
    assert normalize_quantity_text(raw, lang=lang) == expected


@TEST_SETTINGS
@given(
    whole=st.integers(min_value=0, max_value=999),
    frac=st.integers(min_value=1, max_value=99),
    lang=st.sampled_from(["en", "id"]),
)
def test_p1_quantity_normalization_idempotent(whole: int, frac: int, lang: str):
    text = f"{whole},{frac} sdt" if lang == "id" else f"{whole}.{frac} tsp"
    once = normalize_quantity_text(text, lang=lang)
    twice = normalize_quantity_text(once, lang=lang)
    assert once == twice
    # Also verify non-terminating fraction 1 2/3 is idempotent in both languages.
    f_once = normalize_quantity_text("1 2/3 sdm", lang=lang)
    assert normalize_quantity_text(f_once, lang=lang) == f_once


def test_p1_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        normalize_quantity_text("1 tsp", lang="fr")
    with pytest.raises(ValueError):
        normalize_quantity_text(123, lang="en")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_split_decontamination({}, {}, eval_texts="abc")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_split_decontamination({}, {}, eval_texts=None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# P2–P4 (L2 + L3): Family dedupe, 3-way splits, tokenizer exclusion, decontamination
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(title=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=60))
def test_p2_normalize_family_key_idempotent(title: str):
    once = normalize_family_key(title)
    twice = normalize_family_key(once)
    assert once == twice


def test_p2_normalize_family_key_bracket_then_prefix_regression():
    assert normalize_family_key("(A) Resep: Soto") == "soto"
    assert normalize_family_key("Resep: Soto Khas 0 (Jawa)") == normalize_family_key("soto khas 0 (Sumatra)")


@TEST_SETTINGS
@given(
    seed=st.integers(min_value=0, max_value=200),
    n_pairs=st.integers(min_value=5, max_value=12),
)
def test_p2_p3_p4_family_splits_and_tokenizer_exclusion(seed: int, n_pairs: int):
    # Create n_pairs EN/ID recipe pairs sharing dish names (cross-lingual families!),
    # plus exact duplicates and near-duplicates.
    raw_docs = []
    for i in range(n_pairs):
        raw_docs.append(
            _doc(
                f"r_id_{i}",
                f"Resep: Soto Khas {i} (Jawa)",
                f"Resep Soto Khas {i}: campurkan {i+1},5 sdt garam dan 1.000 ml kaldu ayam.",
                lang="id",
                kind="recipe",
            )
        )
        raw_docs.append(
            _doc(
                f"r_en_{i}",
                f"Cookbook: Soto Khas {i}",
                f"Recipe for Soto Khas {i}: simmer {i+1}.5 tsp salt in 1,000 ml chicken broth.",
                lang="en",
                kind="recipe",
            )
        )
        raw_docs.append(
            _doc(
                f"g_en_{i}",
                f"Kitchen Note {i}",
                f"General cooking guide number {i} covering heat control and knife safety.",
                lang="en",
                kind="general",
            )
        )
    # Variant sharing family_key with dish 0 and an exact duplicate of dish 1.
    raw_docs.append(
        _doc(
            "r_id_0_var",
            "Soto Khas 0 (Versi Sumatra)",
            "Resep variasi soto 0 dengan santan kental dan serai.",
            lang="id",
            kind="recipe",
        )
    )
    raw_docs.append(
        _doc(
            "r_en_1_dup",
            "Duplicate Soup 1",
            "Recipe for Soto Khas 1: simmer 2.5 tsp salt in 1,000 ml chicken broth.",
            lang="en",
            kind="recipe",
        )
    )
    # Near-duplicate text with different title.
    raw_docs.append(
        _doc(
            "r_id_2_near",
            "Hidangan Kuah Spesial Dua",
            "Resep Soto Khas 2: campurkan 3,5 sdt garam dan 1.000 ml kaldu ayam segar.",
            lang="id",
            kind="recipe",
        )
    )

    deduped, family_map = deduplicate_and_group_families(raw_docs, jaccard_threshold=0.75)
    # Exact duplicate r_en_1_dup removed.
    assert len(deduped) == len(raw_docs) - 1
    # Cross-lingual recipe pairs MUST share family_id!
    assert family_map["r_id_0"] == family_map["r_en_0"] == family_map["r_id_0_var"]
    assert family_map["r_id_2"] == family_map["r_en_2"] == family_map["r_id_2_near"]

    splits1 = build_family_splits(deduped, family_map, seed=seed)
    splits2 = build_family_splits(deduped, family_map, seed=seed)
    assert splits1 == splits2
    assert tuple(splits1.keys()) == NATURAL_SPLITS

    # Zero family_id overlap and zero cross-lingual recipe family_key overlap.
    all_out = [d for docs in splits1.values() for d in docs]
    assert len(all_out) == len(deduped)
    fams_by_split = {s: {family_map[d.doc_id] for d in docs} for s, docs in splits1.items()}
    recipe_keys_by_split = {
        s: {d.family_key for d in docs if d.kind == "recipe"} for s, docs in splits1.items()
    }
    for i, s1 in enumerate(NATURAL_SPLITS):
        for s2 in NATURAL_SPLITS[i + 1 :]:
            assert fams_by_split[s1].isdisjoint(fams_by_split[s2])
            assert recipe_keys_by_split[s1].isdisjoint(recipe_keys_by_split[s2])

    # Tokenizer training corpus must NEVER include dev_unseen or test_unseen texts.
    tok_texts, tok_meta = tokenizer_training_corpus(splits1, max_chars_per_lang=100_000, seed=seed)
    assert set(tok_meta["included_splits"]).issubset({"train_sft", "dev_seen", "test_seen"})
    assert set(tok_meta["excluded_splits"]) == {"dev_unseen", "test_unseen"}
    unseen_texts = {d.text for s in ("dev_unseen", "test_unseen") for d in splits1[s]}
    assert set(tok_texts).isdisjoint(unseen_texts)

    # Decontamination check passes on clean splits and rejects both split overlap & eval leakage.
    report = check_split_decontamination(splits1, family_map, eval_texts=["Q: completely separate?"])
    assert report["clean"] is True
    assert report["family_overlap_count"] == 0
    assert report["hash_overlap_count"] == 0
    assert report["eval_overlap_count"] == 0

    leaked_eval = check_split_decontamination(
        splits1, family_map, eval_texts=[splits1["train_sft"][0].text]
    )
    assert leaked_eval["clean"] is False
    assert leaked_eval["eval_overlap_count"] == 1

    leaked_splits = {k: list(v) for k, v in splits1.items()}
    if leaked_splits["dev_unseen"]:
        leaked_splits["train_sft"].append(leaked_splits["dev_unseen"][0])
        bad_report = check_split_decontamination(leaked_splits, family_map)
        assert bad_report["clean"] is False
        assert bad_report["family_overlap_count"] > 0
