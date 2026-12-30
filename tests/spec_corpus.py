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

  # --- Step 5 (Natural pretraining packing, consensus fact extraction, SFT/eval) ---
  @dataclass(frozen=True) class NaturalFact:
    fact_id: str
    family_id: str
    dish: str
    source: str
    lang: str
    fact_type: str       # "ingredient_quantity", "cook_time", "origin_region"
    subject: str         # ingredient name or ""
    answer: str
    normalized_answer: str
    split: str

  @dataclass(frozen=True) class NaturalEvalProbe:
    dish_id: str
    family_id: str
    dish: str
    split: str
    eval_lang: str
    fact_type: str
    subject: str
    prompt: str
    answer: str
    normalized_answer: str
    lang_condition: str
    exposure_bucket: int = 0

  def extract_natural_facts(
      splits: dict[str, Sequence[NaturalDoc]],
      family_map: dict[str, str],
      *,
      min_consensus: float = 0.80,
      max_train_facts: int = 1000,
      seed: int = 0,
  ) -> tuple[dict[str, list[NaturalFact]], dict[str, Any]]: ...
  def build_natural_sft_and_eval(
      facts_by_split: dict[str, Sequence[NaturalFact]],
      eval_templates: dict[str, Any],
      *,
      seed: int = 0,
  ) -> tuple[tuple[tuple[str, str, str, str], ...], dict[str, tuple[NaturalEvalProbe, ...]]]: ...
  def build_natural_pretrain_dataset(
      splits: dict[str, Sequence[NaturalDoc]],
      tokenizer: Any,
      *,
      context_length: int = 256,
      token_budget: int = 10_000_000,
      seed: int = 0,
  ) -> tuple[tuple[Any, ...], dict[str, Any]]: ...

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
P5 (L2, Hypothesis + L1 consensus oracle): Natural fact extraction & SFT/eval split integrity:
    - Conflicting values within a family (< min_consensus or tie) are discarded; unanimous or
      >= min_consensus facts are retained; train_sft facts <= max_train_facts.
    - build_natural_sft_and_eval emits SFT pairs ONLY from train_sft (zero dev/test_seen or unseen),
      using disjoint "sft" / "dev" / "test" templates per split.
P6 (L3 + L2): Natural pretraining sequence packing:
    - build_natural_pretrain_dataset uses ONLY {train_sft, dev_seen, test_seen} raw texts (zero
      unseen), produces exact token_budget // context_length sequences of context_length tokens
      with zero -100 masks, and reports realized EN/ID and recipe/general token counts summing to token_budget.
"""

from __future__ import annotations

import hashlib

import pytest
from hypothesis import given, settings, strategies as st

from slm.corpus import (
    NATURAL_SPLITS,
    NaturalDoc,
    NaturalEvalProbe,
    NaturalFact,
    build_family_splits,
    build_natural_pretrain_dataset,
    build_natural_sft_and_eval,
    check_split_decontamination,
    deduplicate_and_group_families,
    extract_natural_facts,
    normalize_family_key,
    normalize_quantity_text,
    tokenizer_training_corpus,
)
from slm.tokenizer import ByteTokenizer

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
        ("en", "1.500 tsp salt", "1.5 tsp salt"),
        ("en", "1.0 cup milk", "1 cup milk"),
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


# ---------------------------------------------------------------------------
# P5 & P6 (Step 5): Natural fact consensus, SFT/eval split, and pretrain packing
# ---------------------------------------------------------------------------


def test_p5_p6_natural_fact_consensus_and_pretrain_packing():
    # Two docs in the same family with conflicting cook_time (discarded) vs agreeing ingredient (kept).
    d1 = _doc(
        "lorthgyu_indonesian_recipes:1",
        "Klepon",
        "Klepon Kategori: kue camilan; Asal: Jawa; Waktu: 45 menit; Tingkat kesulitan: mudah. "
        "Bahan: - 250 gram tepung ketan - 100 gram kelapa parut Langkah: 1. Rebus.",
        lang="id",
        kind="recipe",
        source="lorthgyu_indonesian_recipes",
    )
    d2 = _doc(
        "wikimedia_idwikibooks:99",
        "Resep:Klepon",
        "Resep:Klepon Kategori: kue; Asal: Jawa; Waktu: 30 menit; "
        "Bahan-bahan: - 250 gram tepung ketan - 200 gram gula merah Cara memasak: Aduk.",
        lang="id",
        kind="recipe",
        source="wikimedia_idwikibooks",
    )
    d_seen = _doc(
        "gossminn_wikibooks_cookbook:1",
        "Simple Toast",
        "Simple Toast 2 slices bread 1 tbsp butter Time: 5 minutes Instructions: Toast bread.",
        lang="en",
        kind="recipe",
        source="gossminn_wikibooks_cookbook",
    )
    d_unseen = _doc(
        "lorthgyu_indonesian_recipes:2",
        "Secret Unseen Rendang",
        "Secret Unseen Rendang Kategori: utama; Asal: Sumatera; Waktu: 180 menit; "
        "Bahan: - 500 gram daging sapi Langkah: 1. Masak lama.",
        lang="id",
        kind="recipe",
        source="lorthgyu_indonesian_recipes",
    )
    splits = {
        "train_sft": [d1, d2],
        "dev_seen": [d_seen],
        "test_seen": [],
        "dev_unseen": [d_unseen],
        "test_unseen": [],
    }
    family_map = {
        d1.doc_id: "fam_klepon",
        d2.doc_id: "fam_klepon",
        d_seen.doc_id: "fam_toast",
        d_unseen.doc_id: "fam_rendang",
    }

    facts_by_split, f_stats = extract_natural_facts(
        splits, family_map, min_consensus=0.80, max_train_facts=100, seed=0
    )
    assert f_stats["ambiguous_discarded"] >= 1
    assert 0.0 < f_stats["oracle_agreement_ceiling"] <= 1.0
    train_facts = facts_by_split["train_sft"]
    assert all(isinstance(f, NaturalFact) for f in train_facts)
    # Conflicting cook_time (45 vs 30 -> 50% agreement) MUST be discarded; agreeing 250 gram tepung ketan kept.
    assert not any(f.fact_type == "cook_time" and f.family_id == "fam_klepon" for f in train_facts)
    assert any(
        f.fact_type == "ingredient_quantity" and f.normalized_answer == "250 g"
        for f in train_facts
    )

    templates = {
        "sft": {
            "en": {"ingredient_quantity": ["SFT EN {ingredient} {dish}? "], "cook_time": ["SFT T {dish}? "], "origin_region": ["SFT R {dish}? "]},
            "id": {"ingredient_quantity": ["SFT ID {ingredient} {dish}? "], "cook_time": ["SFT W {dish}? "], "origin_region": ["SFT A {dish}? "]},
        },
        "dev": {
            "en": {"ingredient_quantity": ["DEV EN {ingredient} {dish}: "], "cook_time": ["DEV T {dish}: "], "origin_region": ["DEV R {dish}: "]},
            "id": {"ingredient_quantity": ["DEV ID {ingredient} {dish}: "], "cook_time": ["DEV W {dish}: "], "origin_region": ["DEV A {dish}: "]},
        },
        "test": {
            "en": {"ingredient_quantity": ["TEST EN {ingredient} {dish}: "], "cook_time": ["TEST T {dish}: "], "origin_region": ["TEST R {dish}: "]},
            "id": {"ingredient_quantity": ["TEST ID {ingredient} {dish}: "], "cook_time": ["TEST W {dish}: "], "origin_region": ["TEST A {dish}: "]},
        },
    }
    sft_pairs, eval_probes = build_natural_sft_and_eval(facts_by_split, templates, seed=0)
    assert len(sft_pairs) == len(train_facts)
    assert all(p.startswith("SFT ") for _, _, p, _ in sft_pairs)
    assert all(isinstance(pr, NaturalEvalProbe) for pr in eval_probes["dev_seen"])
    assert all(pr.prompt.startswith("DEV ") for pr in eval_probes["dev_seen"])
    assert all(pr.prompt.startswith("DEV ") for pr in eval_probes["dev_unseen"])

    # Natural pretraining packing: must NEVER include Secret Unseen Rendang.
    tok = ByteTokenizer()
    packed, p_stats = build_natural_pretrain_dataset(
        splits, tok, context_length=64, token_budget=512, seed=0
    )
    assert len(packed) == 8
    assert p_stats["total_tokens"] == 512
    assert p_stats["en_tokens"] + p_stats["id_tokens"] == 512
    decoded_all = "\n".join(tok.decode(ex.input_ids) for ex in packed)
    assert "Secret Unseen Rendang" not in decoded_all


_NATURAL_EVAL_TEMPLATES = {
    "sft": {
        "en": {
            "ingredient_quantity": ["SFT EN {ingredient} {dish}? "],
            "cook_time": ["SFT T {dish}? "],
            "origin_region": ["SFT R {dish}? "],
        },
        "id": {
            "ingredient_quantity": ["SFT ID {ingredient} {dish}? "],
            "cook_time": ["SFT W {dish}? "],
            "origin_region": ["SFT A {dish}? "],
        },
    },
    "dev": {
        "en": {
            "ingredient_quantity": ["DEV EN {ingredient} {dish}: "],
            "cook_time": ["DEV T {dish}: "],
            "origin_region": ["DEV R {dish}: "],
        },
        "id": {
            "ingredient_quantity": ["DEV ID {ingredient} {dish}: "],
            "cook_time": ["DEV W {dish}: "],
            "origin_region": ["DEV A {dish}: "],
        },
    },
    "test": {
        "en": {
            "ingredient_quantity": ["TEST EN {ingredient} {dish}: "],
            "cook_time": ["TEST T {dish}: "],
            "origin_region": ["TEST R {dish}: "],
        },
        "id": {
            "ingredient_quantity": ["TEST ID {ingredient} {dish}: "],
            "cook_time": ["TEST W {dish}: "],
            "origin_region": ["TEST A {dish}: "],
        },
    },
}


@TEST_SETTINGS
@given(
    n_agree=st.integers(min_value=1, max_value=4),
    n_conflict=st.integers(min_value=0, max_value=3),
    max_train=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=0, max_value=20),
)
def test_p5_fact_consensus_and_sft_eval_split_integrity(
    n_agree: int, n_conflict: int, max_train: int, seed: int
):
    docs: list[NaturalDoc] = []
    family_map: dict[str, str] = {}

    mixed_docs = [
        _doc(
            f"mixed_agree_{i}",
            f"Mixed Dish {i}",
            f"Resep campuran sepakat {i} Waktu: 45 menit.",
            lang="id",
            kind="recipe",
            source="agree_source",
        )
        for i in range(n_agree)
    ] + [
        _doc(
            f"mixed_conflict_{i}",
            f"Mixed Conflict Dish {i}",
            f"Resep campuran konflik {i} Waktu: 30 menit.",
            lang="id",
            kind="recipe",
            source="conflict_source",
        )
        for i in range(n_conflict)
    ]
    for doc in mixed_docs:
        docs.append(doc)
        family_map[doc.doc_id] = "fam_mixed"

    # Additional unanimous families exercise the train_sft cap.
    for i in range(n_agree):
        doc = _doc(
            f"extra_{i}",
            f"Extra Dish {i}",
            f"Resep tambahan {i} Waktu: {30 + i} menit.",
            lang="id",
            kind="recipe",
            source="extra_source",
        )
        docs.append(doc)
        family_map[doc.doc_id] = f"fam_extra_{i}"

    eval_docs = {
        "dev_seen": _doc("dev_seen_1", "Dev Seen Dish", "Resep dev terlihat Waktu: 20 menit.", lang="id"),
        "test_seen": _doc("test_seen_1", "Test Seen Dish", "Resep uji terlihat Waktu: 25 menit.", lang="id"),
        "dev_unseen": _doc("dev_unseen_1", "Dev Unseen Dish", "Resep dev tersembunyi Waktu: 35 menit.", lang="id"),
        "test_unseen": _doc("test_unseen_1", "Test Unseen Dish", "Resep uji tersembunyi Waktu: 40 menit.", lang="id"),
    }
    for split, doc in eval_docs.items():
        family_map[doc.doc_id] = f"fam_{split}"

    splits = {
        "train_sft": docs,
        "dev_seen": [eval_docs["dev_seen"]],
        "test_seen": [eval_docs["test_seen"]],
        "dev_unseen": [eval_docs["dev_unseen"]],
        "test_unseen": [eval_docs["test_unseen"]],
    }

    if n_conflict == 0 or n_agree > n_conflict:
        top_count, second_count, top_is_agree = n_agree, n_conflict, True
    elif n_conflict > n_agree:
        top_count, second_count, top_is_agree = n_conflict, n_agree, False
    else:
        top_count, second_count, top_is_agree = n_agree, n_conflict, False
    total_mixed = n_agree + n_conflict
    mixed_retained = (
        top_count / total_mixed >= 0.80 and top_count > second_count
    )
    expected_top_answer = "45 menit" if top_is_agree else "30 menit"

    uncapped_facts, uncapped_stats = extract_natural_facts(
        splits, family_map, min_consensus=0.80, max_train_facts=100, seed=seed
    )
    mixed_facts = [
        f
        for f in uncapped_facts["train_sft"]
        if f.family_id == "fam_mixed" and f.fact_type == "cook_time"
    ]
    if mixed_retained:
        assert len(mixed_facts) == 1
        assert mixed_facts[0].normalized_answer == expected_top_answer
        assert uncapped_stats["ambiguous_discarded"] == 0
    else:
        assert mixed_facts == []
        assert uncapped_stats["ambiguous_discarded"] == 1

    facts_by_split, f_stats = extract_natural_facts(
        splits, family_map, min_consensus=0.80, max_train_facts=max_train, seed=seed
    )
    train_facts = facts_by_split["train_sft"]
    expected_pre_cap = n_agree + (1 if mixed_retained else 0)
    assert len(train_facts) <= max_train
    assert len(train_facts) == min(expected_pre_cap, max_train)
    assert f_stats["ambiguous_discarded"] == (0 if mixed_retained else 1)
    assert f_stats["consensus_kept"] == expected_pre_cap + 4

    sft_pairs, eval_probes = build_natural_sft_and_eval(
        facts_by_split, _NATURAL_EVAL_TEMPLATES, seed=seed
    )
    assert len(sft_pairs) == len(train_facts)
    assert all(prompt.startswith("SFT ") for _, _, prompt, _ in sft_pairs)
    assert all(
        not prompt.startswith(("DEV ", "TEST ")) for _, _, prompt, _ in sft_pairs
    )
    train_keys = {
        (f.family_id, f.lang, f.answer) for f in train_facts
    }
    assert all(
        (family_id, lang, answer) in train_keys
        for family_id, lang, _, answer in sft_pairs
    )
    assert sorted(
        (family_id, lang, answer) for family_id, lang, _, answer in sft_pairs
    ) == sorted(train_keys)

    eval_families = {
        f.family_id
        for split in ("dev_seen", "test_seen", "dev_unseen", "test_unseen")
        for f in facts_by_split[split]
    }
    assert {f.family_id for f in train_facts}.isdisjoint(eval_families)

    for split, expected_prefix in (
        ("dev_seen", "DEV "),
        ("dev_unseen", "DEV "),
        ("test_seen", "TEST "),
        ("test_unseen", "TEST "),
    ):
        split_facts = facts_by_split[split]
        probes = eval_probes[split]
        assert len(probes) == len(split_facts) == 1
        assert all(isinstance(pr, NaturalEvalProbe) for pr in probes)
        assert all(pr.prompt.startswith(expected_prefix) for pr in probes)
        assert all(pr.split == split for pr in probes)
        assert {pr.family_id for pr in probes} == {f.family_id for f in split_facts}


def test_p5_fact_extraction_and_template_validation():
    valid_doc = _doc(
        "valid_1",
        "Valid Dish",
        "Resep valid Waktu: 10 menit.",
        lang="id",
        kind="recipe",
    )
    splits = {"train_sft": [valid_doc]}
    family_map = {valid_doc.doc_id: "fam_valid"}

    for bad_consensus in (0.49, 1.01):
        with pytest.raises(ValueError):
            extract_natural_facts(
                splits,
                family_map,
                min_consensus=bad_consensus,
                max_train_facts=10,
            )
    with pytest.raises(ValueError):
        extract_natural_facts(splits, family_map, max_train_facts=0)
    with pytest.raises(ValueError):
        extract_natural_facts(splits, {}, min_consensus=0.80, max_train_facts=10)

    fact = NaturalFact(
        fact_id="train_sft:fam_valid:id:cook_time:none",
        family_id="fam_valid",
        dish="Valid Dish",
        source="test",
        lang="id",
        fact_type="cook_time",
        subject="",
        answer="10 menit",
        normalized_answer="10 menit",
        split="train_sft",
    )
    valid_facts = {"train_sft": [fact]}
    with pytest.raises(ValueError):
        build_natural_sft_and_eval(valid_facts, [], seed=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_natural_sft_and_eval(valid_facts, {}, seed=0)
    missing_test = {
        name: template
        for name, template in _NATURAL_EVAL_TEMPLATES.items()
        if name != "test"
    }
    with pytest.raises(ValueError):
        build_natural_sft_and_eval(valid_facts, missing_test, seed=0)
    missing_lang = {
        "sft": {"en": _NATURAL_EVAL_TEMPLATES["sft"]["en"]},
        "dev": _NATURAL_EVAL_TEMPLATES["dev"],
        "test": _NATURAL_EVAL_TEMPLATES["test"],
    }
    with pytest.raises(ValueError):
        build_natural_sft_and_eval(valid_facts, missing_lang, seed=0)
    missing_fact_type = {
        "sft": {
            "id": {
                "ingredient_quantity": _NATURAL_EVAL_TEMPLATES["sft"]["id"][
                    "ingredient_quantity"
                ]
            }
        },
        "dev": _NATURAL_EVAL_TEMPLATES["dev"],
        "test": _NATURAL_EVAL_TEMPLATES["test"],
    }
    with pytest.raises(ValueError):
        build_natural_sft_and_eval(valid_facts, missing_fact_type, seed=0)


@TEST_SETTINGS
@given(
    n_seq=st.integers(min_value=2, max_value=6),
    lang_mode=st.sampled_from(["both", "en", "id"]),
    seed=st.integers(min_value=0, max_value=20),
)
def test_p6_pretrain_packing_invariants(n_seq: int, lang_mode: str, seed: int):
    context_length = 32
    token_budget = n_seq * context_length
    langs = ("en", "id") if lang_mode == "both" else (lang_mode,)
    splits: dict[str, list[NaturalDoc]] = {
        "train_sft": [],
        "dev_seen": [],
        "test_seen": [],
        "dev_unseen": [
            _doc(
                "dev_unseen_secret",
                "Dev Unseen Secret",
                "SECRET_DEV_UNSEEN_DOC hidden recipe instructions.",
                lang="en",
                kind="recipe",
            )
        ],
        "test_unseen": [
            _doc(
                "test_unseen_secret",
                "Test Unseen Secret",
                "SECRET_TEST_UNSEEN_DOC hidden recipe instructions.",
                lang="id",
                kind="recipe",
            )
        ],
    }
    for lang in langs:
        splits["train_sft"].append(
            _doc(
                f"train_recipe_{lang}",
                f"Train Recipe {lang}",
                f"Train recipe {lang} with salt and water. " * 2,
                lang=lang,
                kind="recipe",
            )
        )
        splits["dev_seen"].append(
            _doc(
                f"dev_general_{lang}",
                f"Dev Guide {lang}",
                f"General cooking guide {lang} about heat and knives. " * 2,
                lang=lang,
                kind="general",
            )
        )
        splits["test_seen"].append(
            _doc(
                f"test_recipe_{lang}",
                f"Test Recipe {lang}",
                f"Test seen recipe {lang} with vegetables and broth. " * 2,
                lang=lang,
                kind="recipe",
            )
        )

    tok = ByteTokenizer()
    packed, stats = build_natural_pretrain_dataset(
        splits,
        tok,
        context_length=context_length,
        token_budget=token_budget,
        seed=seed,
    )
    assert len(packed) == n_seq
    assert stats["total_tokens"] == token_budget
    assert stats["n_sequences"] == n_seq
    assert stats["en_tokens"] + stats["id_tokens"] == token_budget
    assert stats["recipe_tokens"] + stats["general_tokens"] == token_budget
    assert set(stats["included_splits"]) == {"train_sft", "dev_seen", "test_seen"}
    assert set(stats["excluded_splits"]) == {"dev_unseen", "test_unseen"}
    if lang_mode == "en":
        assert stats["en_tokens"] == token_budget
        assert stats["id_tokens"] == 0
    elif lang_mode == "id":
        assert stats["id_tokens"] == token_budget
        assert stats["en_tokens"] == 0

    for ex in packed:
        assert len(ex.input_ids) == context_length
        assert len(ex.target_ids) == context_length
        assert all(target != -100 for target in ex.target_ids)
    decoded = "\n".join(tok.decode(ex.input_ids) for ex in packed)
    assert "SECRET_DEV_UNSEEN_DOC" not in decoded
    assert "SECRET_TEST_UNSEEN_DOC" not in decoded


def test_p6_pretrain_validation_errors():
    tok = ByteTokenizer()
    valid_seen = _doc(
        "seen_1",
        "Seen Dish",
        "Seen recipe with water and salt.",
        lang="en",
        kind="recipe",
    )
    seen_splits = {"train_sft": [valid_seen]}
    unseen_only = {
        "train_sft": [],
        "dev_seen": [],
        "test_seen": [],
        "dev_unseen": [
            _doc(
                "unseen_dev",
                "Unseen Dev",
                "Hidden dev recipe.",
                lang="en",
                kind="recipe",
            )
        ],
        "test_unseen": [
            _doc(
                "unseen_test",
                "Unseen Test",
                "Hidden test recipe.",
                lang="id",
                kind="recipe",
            )
        ],
    }
    with pytest.raises(ValueError, match="no eligible seen"):
        build_natural_pretrain_dataset(
            unseen_only,
            tok,
            context_length=16,
            token_budget=32,
            seed=0,
        )
    with pytest.raises(ValueError, match="divisible"):
        build_natural_pretrain_dataset(
            seen_splits,
            tok,
            context_length=16,
            token_budget=33,
            seed=0,
        )


# ---------------------------------------------------------------------------
# T4 regression suite (review B1-B6, B10)
# ---------------------------------------------------------------------------


def test_t4_b1_b2_b6_ingredient_first_no_double_norm_and_filters():
    """B1 ingredient-first ID lines, B2 1 1/8 sdt, B6 ranges/parens/prep time."""
    id_recipe = _doc(
        "id_sambal_matah",
        "Resep:Sambal Matah",
        "Resep:Sambal Matah\n"
        "Bahan\n"
        "Bawang merah 50 gram\n"
        "Cabai rawit merah 10 gram\n"
        "Serai 3 batang\n"
        "Daun Jeruk 6 lembar\n"
        "1 1/8 sdt garam\n"
        "25-50 gr tapioka\n",
        lang="id",
        kind="recipe",
        source="wikimedia_idwikibooks",
    )
    en_recipe = _doc(
        "en_cake",
        "Simple Sponge Cake",
        "Simple Sponge Cake\n"
        "Prep time: 15 minutes\n"
        "Cook time: 35 minutes\n"
        "Ingredients:\n"
        "2 cups (480 ml) milk\n"
        "2 3/8 kg flour\n"
        "1 to 2 tbsp sugar\n",
        lang="en",
        kind="recipe",
        source="gossminn_wikibooks_cookbook",
    )
    splits = {
        "train_sft": [id_recipe, en_recipe],
        "dev_seen": [],
        "test_seen": [],
        "dev_unseen": [],
        "test_unseen": [],
    }
    fmap = {id_recipe.doc_id: "fam_sambal", en_recipe.doc_id: "fam_cake"}
    facts_by_split, _ = extract_natural_facts(splits, fmap, seed=0)
    facts = facts_by_split["train_sft"]

    by_subj = {(f.lang, f.fact_type, f.subject): f.normalized_answer for f in facts}
    # B1: ingredient-first Indonesian lines bind to their own ingredient, never next line.
    assert by_subj[("id", "ingredient_quantity", "bawang merah")] == "50 g"
    assert by_subj[("id", "ingredient_quantity", "cabai rawit merah")] == "10 g"
    assert by_subj[("id", "ingredient_quantity", "serai")] == "3 batang"
    assert by_subj[("id", "ingredient_quantity", "daun jeruk")] == "6 lembar"
    # B2: 1 1/8 sdt must stay 1.125 sdt (never double-normalized to 1125 sdt).
    assert by_subj[("id", "ingredient_quantity", "garam")] == "1.125 sdt"
    assert by_subj[("en", "ingredient_quantity", "flour")] == "2.375 kg"
    # B6: ranges skipped ("25-50 gr tapioka", "1 to 2 tbsp sugar"),
    # parenthesized conversion skipped ("(480 ml)"), and Prep time excluded.
    assert ("id", "ingredient_quantity", "tapioka") not in by_subj
    assert ("en", "ingredient_quantity", "sugar") not in by_subj
    assert by_subj[("en", "ingredient_quantity", "milk")] == "2 cup"
    assert by_subj[("en", "cook_time", "")] == "35 minutes"


def test_t4_b3_b4_b5_roman_aliases_cross_kind_voting_and_ngram_decontam():
    """B3 Roman/alias/cross-kind grouping, B4 per-doc voting, B5 n-gram decontam."""
    # B3: Roman numerals & EN<->ID aliases share canonical family_key.
    assert normalize_family_key("Coq au Vin I") == normalize_family_key("Coq au Vin II") == "coq au vin"
    assert normalize_family_key("Egg Noodles IV") == normalize_family_key("Egg Noodles I") == "egg noodles"
    assert normalize_family_key("Fried Rice") == normalize_family_key("Resep: Nasi Goreng") == "nasi goreng"
    assert normalize_family_key("Beef Rendang") == normalize_family_key("Rendang Sapi") == "rendang"

    # Cross-kind grouping: general article "Rendang" merges with recipe "Resep: Rendang".
    d_recipe = _doc("r1", "Resep: Rendang Sapi", "Resep Rendang\n500 gram daging sapi", lang="id", kind="recipe")
    d_general = _doc("g1", "Beef Rendang", "Beef Rendang is a traditional Indonesian dish.", lang="en", kind="general")
    d_var = _doc("r2", "Rendang I", "Rendang\n500 gr daging sapi\n500 g daging sapi", lang="id", kind="recipe")
    d_other = _doc("r3", "Rendang II", "Rendang\n300 gram daging sapi", lang="id", kind="recipe")

    deduped, fmap = deduplicate_and_group_families([d_recipe, d_general, d_var, d_other])
    assert len({fmap[d.doc_id] for d in deduped}) == 1

    # B4: per-document voting prevents r2 (mentioning 500 g twice) from out-voting r3 (300 g).
    splits_vote = {
        "train_sft": [d_var, d_other],
        "dev_seen": [],
        "test_seen": [],
        "dev_unseen": [],
        "test_unseen": [],
    }
    facts_tie, stats_tie = extract_natural_facts(splits_vote, fmap, min_consensus=0.80, min_support=2, seed=0)
    assert facts_tie["train_sft"] == []
    assert stats_tie["ambiguous_discarded"] == 1

    # Agreeing 2-doc cluster passes min_support=2 with multi_doc_agreement_ceiling == 1.0.
    splits_agree = {
        "train_sft": [d_recipe, d_var],
        "dev_seen": [],
        "test_seen": [],
        "dev_unseen": [],
        "test_unseen": [],
    }
    facts_ok, stats_ok = extract_natural_facts(splits_agree, fmap, min_consensus=0.80, min_support=2, seed=0)
    assert len(facts_ok["train_sft"]) == 1
    assert facts_ok["train_sft"][0].support_docs == 2
    assert facts_ok["train_sft"][0].normalized_answer == "500 g"
    assert stats_ok["multi_doc_facts_kept"] == 1
    assert stats_ok["singleton_facts_kept"] == 0
    assert stats_ok["multi_doc_agreement_ceiling"] == pytest.approx(1.0)

    # B5: n-gram decontamination catches a short eval item embedded inside a long seen article.
    seen_doc = _doc(
        "seen_art",
        "Kitchen History",
        "Long general article about Indonesian cooking techniques. "
        "How many grams of galangal are required for traditional soto kudus recipe today? "
        "More text follows after the embedded sentence.",
        lang="en",
        kind="general",
    )
    unseen_doc = _doc("unseen_art", "Unrelated Dish", "Completely distinct unseen text.", lang="en", kind="recipe")
    fmap_d = {seen_doc.doc_id: "f_seen", unseen_doc.doc_id: "f_unseen"}
    splits_d = {
        "train_sft": [seen_doc],
        "dev_seen": [],
        "test_seen": [],
        "dev_unseen": [unseen_doc],
        "test_unseen": [],
    }
    decontam_hit = check_split_decontamination(
        splits_d,
        fmap_d,
        eval_texts=["How many grams of galangal are required for traditional soto kudus recipe today?"],
        ngram_n=8,
    )
    assert decontam_hit["clean"] is False
    assert decontam_hit["eval_overlap_count"] == 1
    decontam_clean = check_split_decontamination(
        splits_d,
        fmap_d,
        eval_texts=["How many minutes to simmer purple dragonfruit soup?"],
        ngram_n=8,
    )
    assert decontam_clean["clean"] is True
    assert decontam_clean["eval_overlap_count"] == 0


def test_t4b_m3_m6_extraction_edges_support_docs_and_aliases():
    """T4b M3/M6: trailing connectors, Total time, ID modifiers, support_docs=top_count, hyphen alias."""
    assert (
        normalize_family_key("Stir-Fried Water Spinach")
        == normalize_family_key("Tumis Kangkung")
        == "tumis kangkung"
    )
    en_doc = _doc(
        "en_edges",
        "Herb Soup",
        "Herb Soup\n"
        "Total time: 60 minutes\n"
        "Prep time: 15 minutes; Cook time: 45 minutes\n"
        "Ingredients:\n"
        "1 cup to 2 cups milk\n"
        "2 tbsp sriracha hot sauce or 1 tbsp chili sauce\n"
        "3 ounces cheddar cheese\n"
        "1.5 liters vegetable stock\n",
        lang="en",
        kind="recipe",
    )
    id_doc = _doc(
        "id_edges",
        "Sayur Sup",
        "Sayur Sup\n"
        "Bahan:\n"
        "Wortel 1 buah kecil\n"
        "Kelapa 1/2 butir diparut\n",
        lang="id",
        kind="recipe",
    )
    id_doc2 = _doc(
        "id_edges_2",
        "Es Sari Kacang",
        "Es Sari Kacang\n"
        "Bahan:\n"
        "- 200 ml santan kental dari 1 butir kelapa\n",
        lang="id",
        kind="recipe",
    )
    d1 = _doc("d1", "Soto I", "Soto\n200 gram ayam", lang="id", kind="recipe")
    d2 = _doc("d2", "Soto II", "Soto\n200 gram ayam", lang="id", kind="recipe")
    d3 = _doc("d3", "Soto III", "Soto\n200 gram ayam", lang="id", kind="recipe")
    d4 = _doc("d4", "Soto IV", "Soto\n200 gram ayam", lang="id", kind="recipe")
    d5 = _doc("d5", "Soto V", "Soto\n500 gram ayam", lang="id", kind="recipe")

    fmap = {
        en_doc.doc_id: "f_en",
        id_doc.doc_id: "f_id",
        id_doc2.doc_id: "f_id2",
        d1.doc_id: "f_soto",
        d2.doc_id: "f_soto",
        d3.doc_id: "f_soto",
        d4.doc_id: "f_soto",
        d5.doc_id: "f_soto",
    }
    splits = {
        "train_sft": [en_doc, id_doc, id_doc2, d1, d2, d3, d4, d5],
        "dev_seen": [],
        "test_seen": [],
        "dev_unseen": [],
        "test_unseen": [],
    }
    facts_by_split, _ = extract_natural_facts(splits, fmap, min_consensus=0.80, seed=0)
    facts = facts_by_split["train_sft"]
    by_key = {(f.family_id, f.lang, f.fact_type, f.subject): f for f in facts}

    # M3: "Total time" ignored; "Prep time: 15 minutes; Cook time: 45 minutes" keeps 45 minutes.
    assert by_key[("f_en", "en", "cook_time", "")].normalized_answer == "45 minutes"
    # M3: bogus connector subjects ("to", "or", "dari") rejected / stripped.
    assert ("f_en", "en", "ingredient_quantity", "to") not in by_key
    assert ("f_en", "en", "ingredient_quantity", "or") not in by_key
    assert by_key[("f_en", "en", "ingredient_quantity", "sriracha hot sauce")].normalized_answer == "2 tbsp"
    assert by_key[("f_en", "en", "ingredient_quantity", "cheddar cheese")].normalized_answer == "3 oz"
    assert by_key[("f_en", "en", "ingredient_quantity", "vegetable stock")].normalized_answer == "1.5 l"
    # M3: ID trailing modifiers fall back to ingredient-first head.
    assert by_key[("f_id", "id", "ingredient_quantity", "wortel")].normalized_answer == "1 buah"
    assert by_key[("f_id", "id", "ingredient_quantity", "kelapa")].normalized_answer == "0.5 butir"
    assert by_key[("f_id2", "id", "ingredient_quantity", "santan kental")].normalized_answer == "200 ml"
    # M6/H5: support_docs records winning-answer top_count (4), not total_docs (5).
    assert by_key[("f_soto", "id", "ingredient_quantity", "ayam")].support_docs == 4
    assert by_key[("f_soto", "id", "ingredient_quantity", "ayam")].normalized_answer == "200 g"


def test_t4b_m1_m2_h4_script_guards(tmp_path):
    """T4b M1 Foodista filter, M2 gold template firewall, H4 fail-closed permitted_uses."""
    import importlib.util
    import json
    import sys

    def _load(name: str, rel: str):
        spec = importlib.util.spec_from_file_location(name, rel)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    step4 = _load("step4_mod", "scripts/step4_prepare_corpus.py")
    step5 = _load("step5_mod", "scripts/step5_dense_eval.py")
    audit = _load("audit_mod", "scripts/audit_natural_labels.py")

    # M1: About-without-Ingredients encyclopedia entry rejected by both filter & independent audit.
    about_page = (
        "About\n"
        "Preparation\n"
        "Garlic is a widely used bulb in global cooking traditions across Europe and Asia.\n"
        "Store in a cool dry place away from direct sunlight for several weeks."
    )
    assert step4._is_foodista_recipe("Garlic", about_page) is False
    assert audit._independent_foodista_non_recipe_flag(about_page) is True

    real_recipe = (
        "Garlic Butter Pasta\n"
        "Ingredients\n"
        "2 cups dry pasta\n"
        "3 tbsp unsalted butter\n"
        "2 cloves garlic, minced\n"
        "Directions\n"
        "Boil pasta in salted water until tender, drain well, and stir with melted garlic butter before serving warm."
    )
    assert step4._is_foodista_recipe("Garlic Butter Pasta", real_recipe) is True
    assert audit._independent_foodista_non_recipe_flag(real_recipe) is False

    # M3: NBSP normalization.
    assert step4._clean_multiline_text("2\u00a0tbsp butter") == "2 tbsp butter"

    # H4: _load_permitted_uses fails closed on missing registry.
    with pytest.raises(FileNotFoundError):
        step5._load_permitted_uses(tmp_path / "missing_registry.json")

    # M2: _sample_dev_gold_template never emits sealed test_* probes.
    dev_doc = _doc("d_dev", "Soup", "Soup\n2 cups water", lang="en", kind="recipe", source="gossminn_wikibooks_cookbook")
    test_doc = _doc("d_test", "Secret Cake", "Secret Cake\n3 cups sugar", lang="en", kind="recipe", source="common_pile_foodista_filtered")
    splits = {
        "train_sft": [],
        "dev_seen": [dev_doc],
        "dev_unseen": [],
        "test_seen": [test_doc],
        "test_unseen": [],
    }
    fmap = {"d_dev": "f_dev", "d_test": "f_test"}
    templates = json.loads(open("configs/eval_templates_natural.json", encoding="utf-8").read())
    facts_by_split, _ = extract_natural_facts(splits, fmap, seed=0)
    _, eval_probes = build_natural_sft_and_eval(facts_by_split, templates, seed=0)
    gold = audit._sample_dev_gold_template(
        splits=splits, family_map=fmap, eval_probes=eval_probes, per_lang=5
    )
    assert all(r["split"] in ("dev_seen", "dev_unseen") for r in gold)
    assert all("Secret Cake" not in r["prompt"] for r in gold)

