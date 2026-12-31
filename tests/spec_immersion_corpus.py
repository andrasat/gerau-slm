"""SPEC-IMM-1A review corpus renderer/audit (scripts/immersion_corpus.py) — L1/L2 + finite manifest.

L1: schema/provenance/input hashes, exact inventory validation, null sample
insertion, no transfer rendering, normalized duplicate rejection, counts,
shortcut warnings (actor/opening/color/position), language shares, exact spec
anchors, missing realizations-0 anchors and implicit echoes as flags, separate
within-pair vs unrelated similarity counts, and CLI fail-closed behavior.

L2: Hypothesis properties for anchor matching/sentence position and language
share flags, plus deterministic regeneration and input key-order invariance.

Finite manifest (L3, finite inventory only): enumerate all 1,024 expected IDs,
membership, exact duplicate hashes, outcome balance, vocabulary coverage and
preserved sample records. Prose uses synthetic fixtures only; semantic
equivalence and native Indonesian quality require human review.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from slm.tokenizer import ByteBPETokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
FAMILIES_PATH = REPO_ROOT / "configs" / "immersion_1a" / "families.json"
REAL_TOKENIZER_PATH = REPO_ROOT / "data" / "processed" / "tokenizer.json"
# Test-only override: point to a nonexistent path to exercise missing-tokenizer CI mode.
TOKENIZER_PATH = Path(os.environ.get("IMMERSION_TEST_TOKENIZER_PATH", str(REAL_TOKENIZER_PATH)))
LOCKED_SHA = "91b6098424594d8d33c74b2919047159b3f92a2928c34774655124984a06c7c9"
TEST_SETTINGS = settings(derandomize=True, max_examples=40, deadline=None)
_ACTIVE_TOKENIZER: dict[str, object] = {}
EXPECTED_ANCHORS = {
    "physical": {"en": ("firm", "soft"), "id": ("keras", "lunak")},
    "sensory": {"en": ("sweet", "sour"), "id": ("manis", "asam")},
    "space": {"en": ("inside", "outside"), "id": ("di dalam", "di luar")},
    "quantity": {"en": ("more", "less"), "id": ("lebih banyak", "lebih sedikit")},
    "time": {"en": ("first", "last"), "id": ("pertama", "terakhir")},
    "actions": {"en": ("cut", "fold"), "id": ("memotong", "melipat")},
    "transformations": {"en": ("liquid", "solid"), "id": ("cair", "padat")},
    "needs": {"en": ("hungry", "thirsty"), "id": ("lapar", "haus")},
}


def _load_module():
    path = REPO_ROOT / "scripts" / "immersion_corpus.py"
    spec = importlib.util.spec_from_file_location("immersion_corpus_test_mod", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


MOD = _load_module()


def _fixture_training_texts() -> list[str]:
    samples, scenes = _make_inputs(_families())
    texts = [
        entry[side]
        for lang in MOD.LANGS
        for entry in samples[lang].values()
        for side in MOD.OUTCOMES
    ]
    for domain in MOD.EXPECTED_DOMAINS:
        for entry in scenes[domain].values():
            for lang in MOD.LANGS:
                for pair in entry[lang]:
                    if pair is not None:
                        texts.extend(pair)
    return texts


def _setup_tokenizer_env(tmp_path_factory=None) -> None:
    if _ACTIVE_TOKENIZER:
        return
    path, sha, real = TOKENIZER_PATH, None, False
    if path.is_file():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == LOCKED_SHA, "Existing synthetic tokenizer does not match its lock"
        sha, real = digest, True
    if real:
        tokenizer = ByteBPETokenizer.load(path)
    else:
        base = (
            tmp_path_factory.mktemp("immersion_corpus_tokenizer")
            if tmp_path_factory is not None
            else Path(tempfile.mkdtemp(prefix="immersion_corpus_tokenizer_"))
        )
        path = base / "tokenizer.json"
        tokenizer = ByteBPETokenizer.train(_fixture_training_texts(), vocab_size=300)
        tokenizer.save(path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
    _ACTIVE_TOKENIZER.update(path=path, sha=sha, tokenizer=tokenizer, real=real)


@pytest.fixture(scope="session", autouse=True)
def _tokenizer_env(tmp_path_factory):
    _setup_tokenizer_env(tmp_path_factory)
    yield


@pytest.fixture(autouse=True)
def _substitute_locked_sha_when_missing(_tokenizer_env, monkeypatch):
    if not _ACTIVE_TOKENIZER["real"]:
        monkeypatch.setattr(
            MOD._sample_module(), "LOCKED_TOKENIZER_SHA256", _ACTIVE_TOKENIZER["sha"]
        )


def _active_tokenizer_path() -> Path:
    _setup_tokenizer_env()
    return _ACTIVE_TOKENIZER["path"]


def _active_locked_sha() -> str:
    _setup_tokenizer_env()
    return _ACTIVE_TOKENIZER["sha"]


def _using_real_tokenizer() -> bool:
    _setup_tokenizer_env()
    return bool(_ACTIVE_TOKENIZER["real"])


def _tokenizer() -> ByteBPETokenizer:
    _setup_tokenizer_env()
    return _ACTIVE_TOKENIZER["tokenizer"]


def _sample():
    return MOD._sample_module()


def _families() -> dict:
    return json.loads(FAMILIES_PATH.read_text(encoding="utf-8"))


def _expected_pairs(families: dict) -> list[tuple[str, str, str]]:
    return [
        (domain, setting, families[domain][setting][0])
        for domain in MOD.EXPECTED_DOMAINS
        for setting in MOD.SETTINGS
    ]


def _passage(actor: str, anchor: str, token_base: str, anchor_sentence: int = 1,
             color: str | None = None, include_anchor: bool = True) -> str:
    tokens = [f"{token_base}j{idx}" for idx in range(4)]
    color_bit = f" {color}" if color else ""
    if not include_anchor:
        first = f"{actor} saw{color_bit} {tokens[0]} during {tokens[1]}."
        second = f"They checked {tokens[2]} near {tokens[3]}."
    elif anchor_sentence == 0:
        first = f"{actor} saw{color_bit} {anchor} during {tokens[0]}."
        second = f"They checked {tokens[1]} near {tokens[2]} after {tokens[3]}."
    else:
        first = f"{actor} saw{color_bit} {tokens[0]} during {tokens[1]}."
        second = f"They checked {anchor} near {tokens[2]} after {tokens[3]}."
    return f"{first} {second}"


def _pair_texts(domain: str, lang: str, uid: int, actor: str, *,
                color_shortcuts: bool = False, position_shortcuts: bool = False,
                extra_id: bool = False, include_anchor: bool = True) -> list[str]:
    texts = []
    for index, outcome in enumerate(MOD.OUTCOMES):
        anchor = MOD.DOMAIN_ANCHORS[domain][lang][index]
        anchor_sentence = (0 if index == 0 else 1) if position_shortcuts else 1
        color = None
        if color_shortcuts:
            color = ("red" if index == 0 else "blue") if lang == "en" else (
                "merah" if index == 0 else "biru"
            )
        base = f"w{uid}o{index}"
        text = _passage(
            actor, anchor, base, anchor_sentence=anchor_sentence, color=color,
            include_anchor=include_anchor,
        )
        if extra_id and lang == "id":
            text += f" They added {base}extra beside {base}aside."
        texts.append(text)
    return texts


def _make_inputs(families: dict, **options):
    samples = {"en": {}, "id": {}}
    scenes = {domain: {} for domain in MOD.EXPECTED_DOMAINS}
    uid = 0
    for domain in MOD.EXPECTED_DOMAINS:
        sampled = (families[domain]["everyday"][0], families[domain]["food"][0])
        for lang in MOD.LANGS:
            for family in sampled:
                uid += 1
                actor = f"Actor{uid}"
                texts = _pair_texts(domain, lang, uid, actor, **options)
                samples[lang][family] = {"actor": actor, "a": texts[0], "b": texts[1]}
        for family in families[domain]["everyday"] + families[domain]["food"]:
            entry = {"en": [], "id": []}
            for lang in MOD.LANGS:
                for realization in range(MOD.REALIZATIONS):
                    if family in sampled and realization == 0:
                        entry[lang].append(None)
                    else:
                        uid += 1
                        actor = f"Actor{uid}"
                        entry[lang].append(
                            _pair_texts(
                                domain, lang, uid, actor,
                                include_anchor=realization != 3, **options,
                            )
                        )
            scenes[domain][family] = entry
    return samples, scenes


def _write_fixture(tmp_path: Path, *, mutate_samples=None, mutate_scenes=None, **options):
    families = _families()
    samples, scenes = _make_inputs(families, **options)
    if mutate_samples is not None:
        mutate_samples(samples)
    if mutate_scenes is not None:
        mutate_scenes(scenes)
    inputs_dir = tmp_path / "configs"
    scenes_dir = inputs_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    families_path = inputs_dir / "families.json"
    families_path.write_text(json.dumps(families), encoding="utf-8")
    for lang in MOD.LANGS:
        (inputs_dir / f"{lang}.json").write_text(json.dumps(samples[lang]), encoding="utf-8")
    for domain in MOD.EXPECTED_DOMAINS:
        (scenes_dir / f"{domain}.json").write_text(json.dumps(scenes[domain]), encoding="utf-8")
    return {
        "families": families, "samples": samples, "scenes": scenes,
        "families_path": families_path, "inputs_dir": inputs_dir, "scenes_dir": scenes_dir,
    }


def _build(fixture: dict, **kwargs):
    return MOD.build_corpus(
        families_path=fixture["families_path"],
        inputs_dir=fixture["inputs_dir"],
        scenes_dir=fixture["scenes_dir"],
        tokenizer_path=_active_tokenizer_path(),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# L1: anchor table and helper behavior
# ---------------------------------------------------------------------------


def test_l1_exact_anchor_table_and_matching_helpers():
    families = _families()
    assert MOD.DOMAIN_ANCHORS == EXPECTED_ANCHORS
    for domain in MOD.EXPECTED_DOMAINS:
        assert list(MOD.DOMAIN_ANCHORS[domain]["en"]) == families[domain]["contrast"]

    assert MOD.anchor_status("Maya pressed it; it felt FIRM.", "firm") == "exact"
    assert MOD.anchor_status("She cuts the sheet cleanly.", "cut") == "implicit"
    assert MOD.anchor_status("The ice mulai mencair now.", "cair") == "implicit"
    assert MOD.anchor_status("It felt hard and unyielding.", "firm") == "missing"
    assert MOD.anchor_status("The spoon is di dalam the drawer.", "di dalam") == "exact"
    assert MOD.anchor_status("The spoon is didalam the drawer.", "di dalam") == "implicit"
    assert MOD.anchor_status("Nothing relevant is written here.", "lebih banyak") == "missing"

    assert MOD.sentence_index_of_anchor("One thing. Two firm pieces. Three.", "firm") == 1
    assert MOD.sentence_index_of_anchor("Firm at start. Later soft.", "firm") == 0
    assert MOD.sentence_index_of_anchor("No matching target here.", "firm") is None


def test_prefix_screen_requires_distinct_clues():
    rows = [
        dict(language="en", domain="transformations", family_id="water", realization_id=slot, outcome=side,
             text=f"{prefix} {anchor}.", anchor=anchor)
        for slot, clues in enumerate([("It is", "It is"), ("It flows and is", "It froze and is")])
        for prefix, side, anchor in zip(clues, "ab", ("liquid", "solid"))
    ]
    assert MOD.prefix_screen(rows) == {"en/water": [1]}
    assert MOD.prefix_screen(rows[:-1]) == {"en/water": []}
    for bad in ("Once solid it is liquid.", "It is Liquid."):
        assert MOD.prefix_screen([dict(rows[2], text=bad), rows[3]]) == {"en/water": []}
    assert MOD.first_word("  Maya presses it.  ") == "Maya"


# ---------------------------------------------------------------------------
# L1 + finite manifest: valid fixture, schema, counts, preservation, coverage
# ---------------------------------------------------------------------------


def test_l1_fixture_schema_counts_and_finite_manifest(tmp_path):
    fixture = _write_fixture(tmp_path)
    families, samples = fixture["families"], fixture["samples"]
    artifact = _build(fixture)

    assert artifact["schema"] == MOD.SCHEMA
    assert artifact["status"] == MOD.STATUS == "review_only_ai_assisted_not_approved"
    assert "review-only" in artifact["notice"] and "not approved" in artifact["notice"]
    assert "No training" in artifact["notice"]
    provenance = artifact["provenance"]
    assert provenance["generator_revision"] == MOD.SCRIPT_REVISION
    assert "rights" in provenance and "permitted_use" in provenance
    assert "review only" in provenance["permitted_use"]
    assert "not approved for training" in provenance["permitted_use"]

    tokenizer_info = artifact["tokenizer"]
    active_sha = _active_locked_sha()
    assert tokenizer_info["sha256"] == active_sha == tokenizer_info["locked_sha256"]
    assert tokenizer_info["matches_locked"] is True
    assert tokenizer_info["vocab_size"] == _tokenizer().vocab_size
    if _using_real_tokenizer():
        assert active_sha == LOCKED_SHA
        assert tokenizer_info["vocab_size"] == 12000
    assert artifact["settings"]["jaccard_threshold"] == MOD.DEFAULT_JACCARD_THRESHOLD
    assert artifact["settings"]["min_sentences"] == 2
    assert artifact["settings"]["max_sentences"] == 5
    assert artifact["settings"]["realizations_per_family"] == 4

    inputs = artifact["inputs"]
    for name, path in (
        ("families", fixture["families_path"]),
        ("en", fixture["inputs_dir"] / "en.json"),
        ("id", fixture["inputs_dir"] / "id.json"),
    ):
        assert inputs[name]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    for domain in MOD.EXPECTED_DOMAINS:
        path = fixture["scenes_dir"] / f"{domain}.json"
        assert inputs["scenes"][domain]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    audit = artifact["audit"]
    assert audit["families"]["families_training"] == 64
    assert audit["families"]["families_transfer"] == 32
    assert audit["families"]["families_total"] == 96
    assert audit["training_families"] == 64
    assert audit["sampled_families"] == 16
    assert audit["transfer_families_excluded"] == 32
    assert audit["realizations_per_family"] == 4
    assert audit["records_total"] == 1024
    assert audit["records_per_language"] == {"en": 512, "id": 512}
    assert audit["records_by_setting"] == {"everyday": 384, "food": 640}
    assert audit["records_by_outcome"] == {"a": 512, "b": 512}
    assert audit["records_by_domain"] == {d: 128 for d in MOD.EXPECTED_DOMAINS}
    assert audit["records_by_realization"] == {"0": 256, "1": 256, "2": 256, "3": 256}
    for domain in MOD.EXPECTED_DOMAINS:
        assert audit["records_by_domain_setting"][domain] == {"everyday": 48, "food": 80}
    assert audit["records_by_language_setting"] == {
        "en": {"everyday": 192, "food": 320},
        "id": {"everyday": 192, "food": 320},
    }
    assert audit["records_by_language_outcome"] == {
        "en": {"a": 256, "b": 256}, "id": {"a": 256, "b": 256},
    }
    for lang in MOD.LANGS:
        assert audit["records_by_language_realization"][lang] == {
            "0": 128, "1": 128, "2": 128, "3": 128,
        }
    assert audit["sample_inserted_records"] == 64
    assert audit["scene_records"] == 960
    assert audit["normalized_duplicates"] == 0
    assert audit["exact_duplicate_hashes"] == 0
    assert audit["sentence_counts"] == {"min": 2, "median": 2.0, "mean": 2.0, "max": 2}
    assert audit["similarity"] == {"within_pair": 0, "unrelated": 0, "total": 0}
    assert audit["anchor_status_counts"] == {
        "en": {"exact": 384, "implicit": 0, "missing": 128},
        "id": {"exact": 384, "implicit": 0, "missing": 128},
    }
    assert audit["flag_counts"] == {kind: 0 for kind in MOD.FLAG_KINDS}
    assert artifact["flags"] == []

    shares = audit["language_shares"]
    for metric in ("tokens", "words"):
        assert set(shares[metric]) == {"en", "id"}
        assert sum(shares[metric].values()) == pytest.approx(1.0)
        for lang in MOD.LANGS:
            assert 0.45 <= shares[metric][lang] <= 0.55

    for lang in MOD.LANGS:
        metrics = artifact["metrics"][lang]
        assert metrics["passages"] == 512
        assert metrics["unique_actors"] > 0
        assert metrics["words_total"] == sum(
            len(_sample().word_tokens(r["text"])) for r in artifact["records"] if r["language"] == lang
        )
        assert metrics["tokens_total"] == sum(
            r["token_count"] for r in artifact["records"] if r["language"] == lang
        )
        assert metrics["unique_word_forms"] > 0
        assert metrics["unique_token_ids"] > 0
        assert metrics["sentences_per_passage"] == {
            "min": 2, "median": 2.0, "mean": 2.0, "max": 2,
        }

    records = artifact["records"]
    assert len(records) == 1024
    tokenizer = _tokenizer()

    # Finite manifest: enumerate every expected ID and check canonical order.
    expected_ids: list[str] = []
    for domain in MOD.EXPECTED_DOMAINS:
        for setting in MOD.SETTINGS:
            for family in families[domain][setting]:
                for lang in MOD.LANGS:
                    for realization in range(4):
                        for outcome in MOD.OUTCOMES:
                            expected_ids.append(
                                f"{lang}/{domain}/{setting}/{family}/r{realization}/{outcome}"
                            )
    assert len(expected_ids) == 1024
    assert [r["id"] for r in records] == expected_ids
    assert len(set(expected_ids)) == 1024

    required = {
        "id", "pair_id", "family_id", "language", "domain", "setting", "outcome",
        "realization_id", "wording_id", "actor", "text", "text_sha256",
        "sentence_count", "word_count", "token_count", "anchor", "anchor_status",
        "source", "contrast_label",
    }
    training_ids = {
        family for domain in MOD.EXPECTED_DOMAINS
        for split in ("everyday", "food") for family in families[domain][split]
    }
    transfer_ids = {
        family for domain in MOD.EXPECTED_DOMAINS
        for split in ("transfer_everyday", "transfer_food") for family in families[domain][split]
    }
    assert len(training_ids) == 64 and len(transfer_ids) == 32
    per_family = {}
    per_family_lang_real = {}
    for record in records:
        assert required <= set(record)
        assert record["family_id"] in training_ids
        assert record["family_id"] not in transfer_ids
        assert record["pair_id"] == f"{record['domain']}/{record['setting']}/{record['family_id']}"
        assert record["language"] in MOD.LANGS
        assert record["outcome"] in MOD.OUTCOMES
        assert 0 <= record["realization_id"] <= 3
        assert record["actor"] == MOD.first_word(record["text"])
        assert record["wording_id"] == (
            f"{record['language']}/{record['pair_id']}/w{record['realization_id']}/{record['outcome']}"
        )
        assert record["contrast_label"] == families[record["domain"]]["contrast"][
            MOD.OUTCOMES.index(record["outcome"])
        ]
        assert record["sentence_count"] == _sample().count_sentences(record["text"])
        assert 2 <= record["sentence_count"] <= 5
        assert record["word_count"] == len(_sample().word_tokens(record["text"]))
        assert record["token_count"] == len(tokenizer.encode(record["text"]))
        assert record["text_sha256"] == hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
        outcome_index = MOD.OUTCOMES.index(record["outcome"])
        assert record["anchor"] == MOD.DOMAIN_ANCHORS[record["domain"]][record["language"]][outcome_index]
        expected_status = "missing" if record["realization_id"] == 3 else "exact"
        assert record["anchor_status"] == expected_status
        per_family[record["family_id"]] = per_family.get(record["family_id"], 0) + 1
        key = (record["family_id"], record["language"], record["realization_id"])
        per_family_lang_real[key] = per_family_lang_real.get(key, 0) + 1
    assert per_family == {family: 16 for family in training_ids}
    assert len(per_family_lang_real) == 64 * 2 * 4
    assert set(per_family_lang_real.values()) == {2}
    assert len({r["text_sha256"] for r in records}) == 1024
    assert len({r["id"] for r in records}) == 1024

    # Vocabulary coverage: both outcome alternatives in >=4 distinct passages per language.
    for domain in MOD.EXPECTED_DOMAINS:
        for lang in MOD.LANGS:
            for outcome in MOD.OUTCOMES:
                anchor = MOD.DOMAIN_ANCHORS[domain][lang][MOD.OUTCOMES.index(outcome)]
                matching = [
                    r for r in records if r["language"] == lang and r["domain"] == domain
                    and r["outcome"] == outcome and MOD.anchor_status(r["text"], anchor) == "exact"
                ]
                assert len({r["id"] for r in matching}) >= 4
                assert len(matching) == 3 * 8  # 8 training families x realizations 0..2 per language

    # Preserve reviewed sample at realization 0 only for the 16 sampled families.
    expected_pairs = _expected_pairs(families)
    sampled_ids = {family for _d, _s, family in expected_pairs}
    by_id = {r["id"]: r for r in records}
    for domain, setting, family in expected_pairs:
        for lang in MOD.LANGS:
            sample_entry = samples[lang][family]
            for outcome in MOD.OUTCOMES:
                record = by_id[f"{lang}/{domain}/{setting}/{family}/r0/{outcome}"]
                assert record["text"] == sample_entry[outcome]
                assert record["actor"] == sample_entry["actor"]
                assert record["source"] == "review_sample"
            for realization in (1, 2, 3):
                for outcome in MOD.OUTCOMES:
                    record = by_id[f"{lang}/{domain}/{setting}/{family}/r{realization}/{outcome}"]
                    scene_pair = fixture["scenes"][domain][family][lang][realization]
                    assert record["text"] == scene_pair[MOD.OUTCOMES.index(outcome)]
                    assert record["source"] == f"scenes/{domain}.json"
    for domain in MOD.EXPECTED_DOMAINS:
        for setting in MOD.SETTINGS:
            for family in families[domain][setting]:
                if family in sampled_ids:
                    continue
                for lang in MOD.LANGS:
                    for realization in range(4):
                        for outcome in MOD.OUTCOMES:
                            record = by_id[
                                f"{lang}/{domain}/{setting}/{family}/r{realization}/{outcome}"
                            ]
                            assert record["source"] == f"scenes/{domain}.json"
                            assert record["text"] == fixture["scenes"][domain][family][lang][realization][
                                MOD.OUTCOMES.index(outcome)
                            ]


# ---------------------------------------------------------------------------
# L1: scene inventory and null-slot validation
# ---------------------------------------------------------------------------


def _scene_error(tmp_path: Path, mutate, match: str):
    case_dir = tmp_path / match.replace(" ", "_").replace(".", "").replace("/", "_")[:60]
    fixture = _write_fixture(case_dir, mutate_scenes=mutate)
    with pytest.raises(ValueError, match=match):
        _build(fixture)


def test_l1_scene_inventory_and_null_validation(tmp_path):
    fam = _families()
    transfer = fam["physical"]["transfer_everyday"][0]

    def add_transfer(scenes):
        scenes["physical"][transfer] = copy.deepcopy(scenes["physical"]["toy_ball"])

    def remove_family(scenes):
        del scenes["physical"]["toy_ball"]

    def add_extra(scenes):
        scenes["physical"]["not_in_inventory"] = copy.deepcopy(scenes["physical"]["toy_ball"])

    def sampled_non_null(scenes):
        scenes["physical"]["seat_cushion"]["en"][0] = [
            "Maya saw firm today.", "Maya saw soft today."
        ]

    def non_sampled_null(scenes):
        scenes["physical"]["toy_ball"]["en"][0] = None

    def sampled_late_null(scenes):
        scenes["physical"]["seat_cushion"]["en"][1] = None

    def short_realizations(scenes):
        scenes["physical"]["toy_ball"]["en"] = scenes["physical"]["toy_ball"]["en"][:3]

    def bad_lang_keys(scenes):
        scenes["physical"]["toy_ball"]["fr"] = scenes["physical"]["toy_ball"]["en"]

    def bad_pair_len(scenes):
        scenes["physical"]["toy_ball"]["en"][0] = ["One two three. Four five six."]

    def one_sentence(scenes):
        scenes["physical"]["toy_ball"]["en"][0] = ["Nadia saw firm.", "Nadia saw soft."]

    def six_sentences(scenes):
        text = " ".join(f"Sentence{i} tok{i}." for i in range(6))
        scenes["physical"]["toy_ball"]["en"][0] = [text, text.replace("Nadia", "Nadia")]

    def different_actors(scenes):
        scenes["physical"]["toy_ball"]["en"][0] = [
            "Nadia saw firm now.", "Bima saw soft now."
        ]

    for mutate, match in [
        (add_transfer, "transfer-only"),
        (remove_family, "missing family IDs"),
        (add_extra, "unexpected family IDs"),
        (sampled_non_null, "must be JSON null"),
        (non_sampled_null, "null is not allowed for non-sampled"),
        (sampled_late_null, "null is only allowed at sampled realization 0"),
        (short_realizations, "list of 4 realizations"),
        (bad_lang_keys, "exact keys"),
        (bad_pair_len, r"JSON \[a, b\] pair"),
        (one_sentence, "sentence count 1 outside 2..5"),
        (six_sentences, "sentence count 6 outside 2..5"),
        (different_actors, "same actor"),
    ]:
        _scene_error(tmp_path, mutate, match)


def test_l1_missing_extra_scene_files_and_bad_sample_actor(tmp_path):
    fixture = _write_fixture(tmp_path / "missing")
    (fixture["scenes_dir"] / "needs.json").unlink()
    with pytest.raises(ValueError, match="required input file not found"):
        _build(fixture)

    fixture = _write_fixture(tmp_path / "extra")
    extra = fixture["scenes_dir"] / "extra.json"
    extra.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected scene files"):
        _build(fixture)

    def bad_actor(samples):
        samples["en"]["seat_cushion"]["a"] = "WrongName saw firm near here. They checked soft."

    fixture = _write_fixture(tmp_path / "actor", mutate_samples=bad_actor)
    with pytest.raises(ValueError, match="must start with actor"):
        _build(fixture)


# ---------------------------------------------------------------------------
# L1: duplicates, anchor flags, color/position shortcuts, language shares
# ---------------------------------------------------------------------------


def test_l1_normalized_duplicate_rejected(tmp_path):
    def duplicate_pair(scenes):
        original = scenes["physical"]["toy_ball"]["en"][2]
        scenes["physical"]["toy_ball"]["en"][1] = [
            original[0].upper(), original[1].upper()
        ]

    fixture = _write_fixture(tmp_path, mutate_scenes=duplicate_pair)
    with pytest.raises(ValueError, match="normalized duplicate"):
        _build(fixture)


def test_l1_missing_index0_anchor_and_implicit_echo_flags(tmp_path):
    def mutate(scenes):
        # Non-sampled family, realization 0: remove literal "firm" -> missing anchor.
        entry = scenes["physical"]["toy_ball"]["en"][0]
        scenes["physical"]["toy_ball"]["en"][0] = [
            entry[0].replace("firm", "hard"), entry[1]
        ]
        # Non-sampled family, realization 0: inflected "firmer" -> implicit echo.
        entry = scenes["physical"]["pear_ripeness"]["en"][0]
        scenes["physical"]["pear_ripeness"]["en"][0] = [
            entry[0].replace("firm", "firmer"), entry[1]
        ]
        # Realization 3 missing anchor is not an index-0 missing-anchor flag.
        entry = scenes["physical"]["mattress"]["en"][3]
        scenes["physical"]["mattress"]["en"][3] = [
            entry[0].replace("firm", "hard"), entry[1]
        ]

    fixture = _write_fixture(tmp_path, mutate_scenes=mutate)
    artifact = _build(fixture)
    flags = artifact["flags"]
    assert {f["kind"] for f in flags} == {"missing_anchor", "implicit_echo"}
    missing = [f for f in flags if f["kind"] == "missing_anchor"]
    implicit = [f for f in flags if f["kind"] == "implicit_echo"]
    assert len(missing) == 1
    assert missing[0]["record_id"] == "en/physical/everyday/toy_ball/r0/a"
    assert missing[0]["expected_anchor"] == "firm"
    assert missing[0]["realization_id"] == 0
    assert len(implicit) == 1
    assert implicit[0]["record_id"] == "en/physical/food/pear_ripeness/r0/a"
    assert implicit[0]["expected_anchor"] == "firm"
    assert artifact["audit"]["flag_counts"]["missing_anchor"] == 1
    assert artifact["audit"]["flag_counts"]["implicit_echo"] == 1
    assert artifact["audit"]["anchor_status_counts"]["en"] == {
        "exact": 382, "implicit": 1, "missing": 129,
    }
    by_id = {r["id"]: r for r in artifact["records"]}
    assert by_id["en/physical/everyday/mattress/r3/a"]["anchor_status"] == "missing"


def test_l1_explicit_echo_in_index3_flags_either_alternative(tmp_path):
    def mutate(scenes):
        # Realization 3 must imply the contrast without naming either target.
        entry = scenes["physical"]["toy_ball"]["en"][3]
        actor = MOD.first_word(entry[0])
        scenes["physical"]["toy_ball"]["en"][3] = [
            _passage(actor, "firm", "echo1o0"), entry[1]
        ]
        entry = scenes["physical"]["pear_ripeness"]["en"][3]
        actor = MOD.first_word(entry[0])
        scenes["physical"]["pear_ripeness"]["en"][3] = [
            _passage(actor, "soft", "echo2o0"), entry[1]
        ]

    fixture = _write_fixture(tmp_path, mutate_scenes=mutate)
    artifact = _build(fixture)
    echoes = [f for f in artifact["flags"] if f["kind"] == "explicit_echo"]
    assert {
        (f["record_id"], f["language"], f["domain"], f["outcome"],
         f["realization_id"], tuple(f["anchors"]))
        for f in echoes
    } == {
        ("en/physical/everyday/toy_ball/r3/a", "en", "physical", "a", 3, ("firm",)),
        ("en/physical/food/pear_ripeness/r3/a", "en", "physical", "a", 3, ("soft",)),
    }
    assert artifact["audit"]["flag_counts"]["explicit_echo"] == 2
    assert artifact["audit"]["flag_counts"]["missing_anchor"] == 0
    assert artifact["audit"]["flag_counts"]["implicit_echo"] == 0


def test_l1_color_and_position_shortcut_warnings(tmp_path):
    records = [
        {"id": "1", "language": "en", "outcome": "a", "text": "red cup and red plate."},
        {"id": "2", "language": "en", "outcome": "a", "text": "a red bowl."},
        {"id": "3", "language": "en", "outcome": "b", "text": "a blue cup."},
        {"id": "4", "language": "id", "outcome": "a", "text": "gelas merah itu."},
        {"id": "5", "language": "id", "outcome": "b", "text": "gelas biru itu."},
    ]
    color_flags = MOD.detect_color_flags(records)
    assert color_flags == [{
        "kind": "shortcut_color", "severity": "warning", "language": "en",
        "value": "red", "scope": "color", "outcome_counts": {"a": 2, "b": 0},
    }]

    position_records = []
    for idx in range(4):
        position_records.append({
            "id": f"a{idx}", "language": "en", "domain": "physical",
            "outcome": "a", "anchor": "firm", "text": f"Firm clue {idx}. Later item {idx}.",
        })
        position_records.append({
            "id": f"b{idx}", "language": "en", "domain": "physical",
            "outcome": "b", "anchor": "soft", "text": f"First clue {idx}. Soft outcome {idx}.",
        })
    position_flags = MOD.detect_position_flags(position_records)
    assert {
        (f["kind"], f["language"], f["value"], f["scope"],
         f["outcome_counts"]["a"], f["outcome_counts"]["b"])
        for f in position_flags
    } == {
        ("shortcut_position", "en", "sentence_1", "anchor_sentence", 4, 0),
        ("shortcut_position", "en", "sentence_2", "anchor_sentence", 0, 4),
    }

    fixture = _write_fixture(
        tmp_path, color_shortcuts=True, position_shortcuts=True
    )
    artifact = _build(fixture)
    flags = artifact["flags"]
    colors = [f for f in flags if f["kind"] == "shortcut_color"]
    positions = [f for f in flags if f["kind"] == "shortcut_position"]
    assert len(colors) == 4
    assert {(f["language"], f["value"], f["outcome_counts"]["a"], f["outcome_counts"]["b"])
            for f in colors} == {
        ("en", "red", 256, 0), ("en", "blue", 0, 256),
        ("id", "merah", 256, 0), ("id", "biru", 0, 256),
    }
    assert len(positions) == 4
    assert {(f["language"], f["value"], f["outcome_counts"]["a"], f["outcome_counts"]["b"])
            for f in positions} == {
        ("en", "sentence_1", 192, 0), ("en", "sentence_2", 0, 192),
        ("id", "sentence_1", 192, 0), ("id", "sentence_2", 0, 192),
    }
    assert artifact["audit"]["flag_counts"]["shortcut_color"] == 4
    assert artifact["audit"]["flag_counts"]["shortcut_position"] == 4


def test_l1_language_shares_and_similarity_counts(tmp_path):
    shares = {
        "tokens": {"en": 0.6, "id": 0.4},
        "words": {"en": 0.55, "id": 0.45},
    }
    flags = MOD.language_share_flags(shares)
    assert [(f["kind"], f["language"], f["metric"], f["value"], f["target"]) for f in flags] == [
        ("language_share", "en", "token_share", 0.6, [0.45, 0.55]),
        ("language_share", "id", "token_share", 0.4, [0.45, 0.55]),
    ]

    records = [
        {"id": "en/d/e/f1/a/r0", "pair_id": "d/e/f1", "language": "en", "realization_id": 0,
         "text": "alpha beta gamma delta."},
        {"id": "en/d/e/f1/a/r1", "pair_id": "d/e/f1", "language": "en", "realization_id": 1,
         "text": "alpha beta gamma epsilon."},
        {"id": "en/d/e/f1/b/r0", "pair_id": "d/e/f1", "language": "en", "realization_id": 0,
         "text": "alpha beta gamma zeta."},
        {"id": "id/d/e/f1/a/r0", "pair_id": "d/e/f1", "language": "id", "realization_id": 0,
         "text": "alpha beta gamma eta."},
    ]
    near = _sample().near_duplicate_flags(records, 0.5)
    assert all(flag["same_pair"] for flag in near)  # helper only compares family pair_id
    classified = MOD.classify_near_duplicate_flags(near, records)
    # Only en + same family + same realization 0 (a vs b) is within-pair.
    assert MOD.similarity_counts(classified) == {
        "within_pair": 1, "unrelated": 5, "total": 6,
    }
    by_ids = {(tuple(f["record_ids"]), f["same_pair"]) for f in classified}
    assert by_ids == {
        (("en/d/e/f1/a/r0", "en/d/e/f1/a/r1"), False),
        (("en/d/e/f1/a/r0", "en/d/e/f1/b/r0"), True),
        (("en/d/e/f1/a/r0", "id/d/e/f1/a/r0"), False),
        (("en/d/e/f1/a/r1", "en/d/e/f1/b/r0"), False),
        (("en/d/e/f1/a/r1", "id/d/e/f1/a/r0"), False),
        (("en/d/e/f1/b/r0", "id/d/e/f1/a/r0"), False),
    }

    base_fixture = _write_fixture(tmp_path / "base")
    base_artifact = _build(base_fixture)
    assert base_artifact["audit"]["similarity"] == {
        "within_pair": 0, "unrelated": 0, "total": 0,
    }
    assert base_artifact["audit"]["flag_counts"]["language_share"] == 0

    def near_across_realizations(scenes):
        entry = scenes["physical"]["toy_ball"]["en"]
        actor = MOD.first_word(entry[1][0])
        r2 = entry[2]
        entry[1] = [
            actor + r2[0][len(MOD.first_word(r2[0])):],
            actor + r2[1][len(MOD.first_word(r2[1])):],
        ]

    near_fixture = _write_fixture(tmp_path / "near", mutate_scenes=near_across_realizations)
    near_artifact = _build(near_fixture)
    near_flags = [f for f in near_artifact["flags"] if f["kind"] == "near_duplicate"]
    assert len(near_flags) == 2
    assert all(f["same_pair"] is False for f in near_flags)
    assert near_artifact["audit"]["similarity"] == {
        "within_pair": 0, "unrelated": 2, "total": 2,
    }
    assert near_artifact["audit"]["flag_counts"]["near_duplicate"] == 2

    unbalanced = _write_fixture(tmp_path / "unbalanced", extra_id=True)
    artifact = _build(unbalanced)
    share = artifact["audit"]["language_shares"]["tokens"]
    assert share["id"] > 0.55 and share["en"] < 0.45
    lang_flags = [f for f in artifact["flags"] if f["kind"] == "language_share"]
    assert {f["language"] for f in lang_flags} == {"en", "id"}
    assert all(f["metric"] == "token_share" for f in lang_flags)


# ---------------------------------------------------------------------------
# L1: CLI
# ---------------------------------------------------------------------------


def test_l1_cli_writes_corpus_and_fails_closed(tmp_path):
    if not _using_real_tokenizer():
        pytest.skip(
            "CLI subprocess requires the real locked tokenizer; "
            "use of a temporary tokenizer with a substituted lock is test-only"
        )
    fixture = _write_fixture(tmp_path)
    out = tmp_path / "artifacts" / "immersion_1a" / "corpus.json"
    completed = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "immersion_corpus.py"),
            "--inputs-dir", str(fixture["inputs_dir"]),
            "--tokenizer", str(_active_tokenizer_path()),
            "--out", str(out),
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert out.is_file()
    artifact = json.loads(out.read_text(encoding="utf-8"))
    assert artifact["schema"] == MOD.SCHEMA
    assert artifact["audit"]["records_total"] == 1024
    assert f"wrote {out}" in completed.stdout

    bad_fixture = _write_fixture(tmp_path / "bad", mutate_scenes=lambda s: s["physical"].pop("toy_ball"))
    bad_out = tmp_path / "bad_artifacts" / "corpus.json"
    completed = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "immersion_corpus.py"),
            "--inputs-dir", str(bad_fixture["inputs_dir"]),
            "--tokenizer", str(_active_tokenizer_path()),
            "--out", str(bad_out),
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 2
    assert not bad_out.exists()
    assert "missing family IDs" in completed.stderr


# ---------------------------------------------------------------------------
# L2: Hypothesis properties and deterministic regeneration
# ---------------------------------------------------------------------------


@given(
    anchor=st.sampled_from(["firm", "soft", "keras", "lunak", "cut", "fold", "cair", "padat"]),
    suffix=st.sampled_from(["s", "ed", "ing", "an"]),
    filler=st.lists(st.sampled_from(["qqq", "xxx", "zzz", "yyy"]), min_size=2, max_size=5),
)
@TEST_SETTINGS
def test_l2_anchor_matching_properties(anchor, suffix, filler):
    words = list(filler)
    text = " ".join([*words[:2], anchor, *words[2:]]) + "."
    assert MOD.anchor_status(text, anchor) == "exact"
    assert MOD.anchor_status(text.upper().replace(" ", "   "), anchor) == "exact"
    assert MOD.sentence_index_of_anchor(text, anchor) == 0

    inflected = " ".join([*words[:2], anchor + suffix, *words[2:]]) + "."
    assert MOD.anchor_status(inflected, anchor) == "implicit"
    assert MOD.anchor_status(" ".join(words) + ".", anchor) == "missing"


@given(
    anchor=st.sampled_from([
        "firm", "keras", "cut", "cair", "di dalam", "lebih banyak",
    ]),
    position=st.integers(min_value=0, max_value=4),
    suffix=st.booleans(),
)
@TEST_SETTINGS
def test_l2_anchor_sentence_position_property(anchor, position, suffix):
    sentences = []
    for idx in range(5):
        if idx == position:
            phrase = anchor.upper() if suffix else anchor
            sentences.append(f"qqq {phrase} xxx.")
        else:
            sentences.append(f"qqq yyy zzz.")
    text = " ".join(sentences)
    assert MOD.sentence_index_of_anchor(text, anchor) == position
    assert MOD.sentence_index_of_anchor(text, "notpresent") is None


@given(
    en_tokens=st.integers(min_value=1, max_value=100000),
    id_tokens=st.integers(min_value=1, max_value=100000),
)
@TEST_SETTINGS
def test_l2_language_share_flags_property(en_tokens, id_tokens):
    total = en_tokens + id_tokens
    shares = {
        "tokens": {"en": en_tokens / total, "id": id_tokens / total},
        "words": {"en": en_tokens / total, "id": id_tokens / total},
    }
    assert sum(shares["tokens"].values()) == pytest.approx(1.0)
    flags = MOD.language_share_flags(shares)
    expected = {
        lang for lang, value in shares["tokens"].items()
        if not (0.45 <= value <= 0.55)
    }
    assert {flag["language"] for flag in flags} == expected
    assert len(flags) == len(expected)
    assert all(flag["kind"] == "language_share" for flag in flags)
    assert MOD.language_share_flags(shares) == flags


def test_l2_deterministic_regeneration_and_key_order_invariance(tmp_path):
    fixture = _write_fixture(tmp_path)
    artifact_a = _build(fixture)
    artifact_b = _build(fixture)
    assert artifact_a == artifact_b

    for lang in MOD.LANGS:
        path = fixture["inputs_dir"] / f"{lang}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(dict(reversed(list(raw.items())))), encoding="utf-8")
    for domain in MOD.EXPECTED_DOMAINS:
        path = fixture["scenes_dir"] / f"{domain}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        # Only reverse JSON object key order; realization list order stays intact.
        reordered = {
            family: {"id": payload["id"], "en": payload["en"]}
            for family, payload in reversed(list(raw.items()))
        }
        path.write_text(json.dumps(reordered), encoding="utf-8")

    artifact_c = _build(fixture)
    for key in ("records", "flags", "audit", "metrics", "settings", "tokenizer", "provenance"):
        assert artifact_c[key] == artifact_a[key]
