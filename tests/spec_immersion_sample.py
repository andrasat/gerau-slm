"""SPEC-IMM-1A review-sample tool (scripts/immersion_sample.py) — L1/L2 tests.

L1: fixed bilingual fixtures, exact schema/counts, family inventory validation,
exact-key/entry/sentence/duplicate rejection, near-duplicate and shortcut
flagging, locked tokenizer SHA check, CLI artifact/report rendering, and
negative paths (nothing written on validation failure).

L2: Hypothesis properties for sentence counting bounds, token Jaccard and
normalization invariants, and deterministic regeneration independent of input
key order.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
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


def _load_module():
    path = REPO_ROOT / "scripts" / "immersion_sample.py"
    spec = importlib.util.spec_from_file_location("immersion_sample_test_mod", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


MOD = _load_module()


def _fixture_training_texts() -> list[str]:
    inputs = _valid_inputs(_families())
    return [
        inputs[lang][family][side]
        for lang in MOD.LANGS
        for family in inputs[lang]
        for side in MOD.OUTCOMES
    ]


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
            tmp_path_factory.mktemp("immersion_sample_tokenizer")
            if tmp_path_factory is not None
            else Path(tempfile.mkdtemp(prefix="immersion_sample_tokenizer_"))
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
        monkeypatch.setattr(MOD, "LOCKED_TOKENIZER_SHA256", _ACTIVE_TOKENIZER["sha"])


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


def _families() -> dict:
    return json.loads(FAMILIES_PATH.read_text(encoding="utf-8"))


def _expected_pairs(families: dict) -> list[tuple[str, str, str]]:
    return [
        (domain, setting, families[domain][setting][0])
        for domain in MOD.EXPECTED_DOMAINS
        for setting in MOD.SETTINGS
    ]


def _passage(idx: int, sentences: int = 3) -> str:
    """Unique tokens per idx so valid fixtures never collide or near-match."""
    return " ".join(
        f"tok{idx}x{s}a tok{idx}x{s}b tok{idx}x{s}c." for s in range(sentences)
    )


def _valid_inputs(families: dict) -> dict:
    inputs = {"en": {}, "id": {}}
    idx = 0
    for _domain, _setting, family in _expected_pairs(families):
        for lang in MOD.LANGS:
            inputs[lang][family] = {
                "actor": f"Actor{idx}",
                "a": _passage(idx),
                "b": _passage(idx + 1),
            }
            idx += 2
    return inputs


def _write_fixture(tmp_path: Path, *, families=None, inputs=None):
    families = _families() if families is None else families
    inputs = _valid_inputs(families) if inputs is None else inputs
    inputs_dir = tmp_path / "configs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    families_path = inputs_dir / "families.json"
    families_path.write_text(json.dumps(families), encoding="utf-8")
    for lang in MOD.LANGS:
        (inputs_dir / f"{lang}.json").write_text(
            json.dumps(inputs[lang]), encoding="utf-8"
        )
    return families_path, inputs_dir


def _build(families_path: Path, inputs_dir: Path):
    return MOD.build_sample(
        families_path=families_path,
        inputs_dir=inputs_dir,
        tokenizer_path=_active_tokenizer_path(),
    )


# ---------------------------------------------------------------------------
# L1: valid fixture, schema, metrics, report, CLI
# ---------------------------------------------------------------------------


def test_l1_valid_fixture_artifact_schema_metrics_and_counts(tmp_path):
    families = _families()
    families_path, inputs_dir = _write_fixture(tmp_path)
    artifact, report = _build(families_path, inputs_dir)

    assert artifact["schema"] == MOD.SCHEMA
    assert artifact["status"] == "sample_only_ai_assisted_not_approved"
    assert "AI-assisted" in artifact["notice"] and "not approved" in artifact["notice"]
    assert artifact["provenance"]["generator_revision"] == MOD.SCRIPT_REVISION
    assert "rights" in artifact["provenance"] and "permitted_use" in artifact["provenance"]
    assert "not approved for training" in artifact["provenance"]["permitted_use"]
    active_sha = _active_locked_sha()
    assert artifact["tokenizer"]["sha256"] == active_sha
    assert artifact["tokenizer"]["locked_sha256"] == active_sha
    assert artifact["tokenizer"]["matches_locked"] is True
    assert artifact["tokenizer"]["vocab_size"] == _tokenizer().vocab_size
    if _using_real_tokenizer():
        assert active_sha == LOCKED_SHA
        assert artifact["tokenizer"]["vocab_size"] == 12000
    for name, path in (
        ("families", families_path),
        ("en", inputs_dir / "en.json"),
        ("id", inputs_dir / "id.json"),
    ):
        assert artifact["inputs"][name]["sha256"] == hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    audit = artifact["audit"]
    assert audit["families"]["domains"] == 8
    assert audit["families"]["families_training"] == 64
    assert audit["families"]["families_transfer"] == 32
    assert audit["families"]["families_total"] == 96
    assert audit["families"]["family_ids_unique"] == 96
    assert audit["families"]["split_overlaps"] == 0
    assert audit["expected_keys_per_language"] == 16
    assert audit["pairs_per_language"] == 16
    assert audit["pairs_total"] == 32
    assert audit["records_total"] == 64
    assert audit["records_per_language"] == {"en": 32, "id": 32}
    assert audit["records_by_setting"] == {"everyday": 32, "food": 32}
    assert audit["records_by_outcome"] == {"a": 32, "b": 32}
    assert audit["records_by_domain"] == {d: 8 for d in MOD.EXPECTED_DOMAINS}
    for domain in MOD.EXPECTED_DOMAINS:
        assert audit["records_by_domain_setting"][domain] == {
            "everyday": 4,
            "food": 4,
        }
    assert audit["records_by_language_setting"] == {
        "en": {"everyday": 16, "food": 16},
        "id": {"everyday": 16, "food": 16},
    }
    assert audit["normalized_duplicates"] == 0
    assert audit["sentence_counts"] == {
        "min": 3,
        "median": 3.0,
        "mean": 3.0,
        "max": 3,
    }
    assert audit["flag_counts"] == {
        "near_duplicate": 0,
        "shortcut_actor": 0,
        "shortcut_opening": 0,
    }
    assert artifact["flags"] == []

    for lang in MOD.LANGS:
        metrics = artifact["metrics"][lang]
        assert metrics["passages"] == 32
        assert metrics["unique_actors"] == 16
        assert metrics["words_total"] == 32 * 9
        assert metrics["unique_word_forms"] == 32 * 9
        assert metrics["tokens_total"] > metrics["words_total"]
        assert metrics["unique_token_ids"] > 0
        assert metrics["tokens_per_passage"]["min"] == min(
            r["token_count"] for r in artifact["records"] if r["language"] == lang
        )
        assert metrics["tokens_per_passage"]["max"] == max(
            r["token_count"] for r in artifact["records"] if r["language"] == lang
        )
        assert metrics["sentences_per_passage"] == {
            "min": 3,
            "median": 3.0,
            "mean": 3.0,
            "max": 3,
        }

    records = artifact["records"]
    assert len(records) == 64
    # Canonical order: domain, setting, EN a/b then ID a/b.
    first_four = [(r["domain"], r["setting"], r["language"], r["outcome"]) for r in records[:4]]
    assert first_four == [
        ("physical", "everyday", "en", "a"),
        ("physical", "everyday", "en", "b"),
        ("physical", "everyday", "id", "a"),
        ("physical", "everyday", "id", "b"),
    ]
    assert (records[4]["domain"], records[4]["setting"]) == ("physical", "food")
    contrast = {
        d: families[d]["contrast"] for d in MOD.EXPECTED_DOMAINS
    }
    required = {
        "id", "pair_id", "language", "domain", "setting", "family_id", "outcome",
        "contrast_label", "realization_id", "wording_id", "actor", "text",
        "sentence_count", "word_count", "token_count", "text_sha256",
    }
    tokenizer = _tokenizer()
    for record in records:
        assert required <= set(record)
        assert record["contrast_label"] == contrast[record["domain"]][
            MOD.OUTCOMES.index(record["outcome"])
        ]
        assert record["sentence_count"] == 3
        assert record["word_count"] == 9
        assert record["token_count"] == len(tokenizer.encode(record["text"]))
        assert record["text_sha256"] == hashlib.sha256(
            record["text"].encode("utf-8")
        ).hexdigest()
    assert len({r["id"] for r in records}) == 64

    # Report: not-approved banner, metrics, prompts, per-domain/pair order.
    assert "**Sample only — AI-assisted drafts, not approved.**" in report
    assert "## Human review prompts" in report
    assert "| EN |" in report and "| ID |" in report
    assert "### `physical` — contrast: **firm** / **soft**" in report
    assert "#### `physical/everyday/seat_cushion` (everyday)" in report
    for _domain, _setting, family in _expected_pairs(families):
        assert family in report
    first_pair = [r for r in records if r["pair_id"] == "physical/everyday/seat_cushion"]
    positions = [report.index(r["text"]) for r in first_pair]
    assert positions == sorted(positions)
    assert [f"{r['language'].upper()} {r['outcome'].upper()}" for r in first_pair] == [
        "EN A", "EN B", "ID A", "ID B"
    ]
    assert "**EN A · firm**" in report and "**EN B · soft**" in report
    assert "**ID A · firm**" in report and "**ID B · soft**" in report
    assert "not approved" in report.lower()


def test_l1_cli_writes_artifact_and_report_and_fails_closed(tmp_path, capsys):
    _families_path, inputs_dir = _write_fixture(tmp_path)
    out = tmp_path / "artifacts" / "sample.json"
    report = tmp_path / "review.md"
    rc = MOD.main([
        "--inputs-dir", str(inputs_dir),
        "--tokenizer", str(_active_tokenizer_path()),
        "--out", str(out),
        "--report", str(report),
    ])
    assert rc == 0
    assert out.is_file() and report.is_file()
    artifact = json.loads(out.read_text(encoding="utf-8"))
    assert artifact["schema"] == MOD.SCHEMA
    assert artifact["audit"]["records_total"] == 64
    assert report.read_text(encoding="utf-8").startswith(
        "# Stage 1A immersion review sample (2026-12-30)"
    )
    captured = capsys.readouterr()
    assert f"wrote {out}" in captured.out
    assert f"wrote {report}" in captured.out

    # Invalid input returns non-zero and writes neither artifact nor report.
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    fam = _families()
    inputs = _valid_inputs(fam)
    del inputs["en"]["seat_cushion"]
    (bad_dir / "families.json").write_text(json.dumps(fam), encoding="utf-8")
    for lang in MOD.LANGS:
        (bad_dir / f"{lang}.json").write_text(json.dumps(inputs[lang]), encoding="utf-8")
    bad_out, bad_report = tmp_path / "bad_artifacts" / "sample.json", tmp_path / "bad.md"
    rc = MOD.main([
        "--inputs-dir", str(bad_dir),
        "--tokenizer", str(_active_tokenizer_path()),
        "--out", str(bad_out),
        "--report", str(bad_report),
    ])
    assert rc == 2
    assert not bad_out.exists() and not bad_report.exists()
    assert "missing keys" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# L1: validation and negative paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda f: f.pop("needs"), "domains must equal"),
        (lambda f: f["physical"]["everyday"].pop(), "expected 3 ids, got 2"),
        (lambda f: f["physical"]["food"].pop(), "expected 5 ids, got 4"),
        (lambda f: f["sensory"]["contrast"].pop(), "expected 2 ids, got 1"),
        (lambda f: f["space"]["transfer_food"].pop(), "expected 2 ids, got 1"),
        (lambda f: f["physical"]["food"].__setitem__(1, f["physical"]["food"][0]),
         "duplicate ids"),
        (lambda f: f["physical"]["everyday"].__setitem__(
            0, f["physical"]["transfer_everyday"][0]), "repeated"),
        (lambda f: f["quantity"].pop("transfer_everyday"), "keys must be"),
        (lambda f: f["quantity"].__setitem__("extra", []), "keys must be"),
        (lambda f: f["time"].__setitem__("food", "not-a-list"), "non-empty strings"),
    ],
)
def test_l1_families_inventory_validation(mutation, match):
    families = _families()
    mutation(families)
    with pytest.raises(ValueError, match=match):
        MOD.validate_families(families)


def test_l1_validate_families_real_inventory():
    pairs, audit = MOD.validate_families(_families())
    assert len(pairs) == 16
    assert len({family for _, _, family in pairs}) == 16
    assert pairs[0] == ("physical", "everyday", "seat_cushion")
    assert pairs[1] == ("physical", "food", "apple_slice")
    assert audit["families_total"] == 96
    assert audit["families_training"] == 64
    assert audit["families_transfer"] == 32
    assert audit["per_domain"]["physical"] == {
        "everyday": 3, "food": 5, "transfer_everyday": 2, "transfer_food": 2,
    }


def _invalid_input_case(tmp_path, mutate, match):
    families = _families()
    inputs = _valid_inputs(families)
    mutate(inputs)
    families_path, inputs_dir = _write_fixture(tmp_path, families=families, inputs=inputs)
    with pytest.raises(ValueError, match=match):
        _build(families_path, inputs_dir)


def test_l1_exact_keys_entry_shape_and_sentence_rules(tmp_path):
    def missing_key(i):
        del i["en"]["seat_cushion"]

    def extra_key(i):
        i["id"]["not_in_families"] = {"actor": "X", "a": _passage(900), "b": _passage(901)}

    def extra_entry_field(i):
        i["en"]["seat_cushion"]["c"] = "label"

    def missing_entry_field(i):
        i["id"]["apple_slice"].pop("actor")

    def empty_text(i):
        i["id"]["lemonade"]["a"] = "   "

    def non_string_text(i):
        i["en"]["apple_slice"]["b"] = 42

    def bad_actor(i):
        i["en"]["water_cups"]["actor"] = 7

    def one_sentence(i):
        i["en"]["seat_cushion"]["a"] = _passage(910, sentences=1)

    def six_sentences(i):
        i["id"]["seat_cushion"]["b"] = _passage(911, sentences=6)

    def newline(i):
        i["en"]["seat_cushion"]["a"] = _passage(912) + "\n" + _passage(913)

    def no_terminal_punct(i):
        i["id"]["seat_cushion"]["a"] = "This sentence has no final punctuation"

    def trailing_space(i):
        i["en"]["seat_cushion"]["a"] = _passage(914) + " "

    for mutate, match in [
        (missing_key, "missing keys"),
        (extra_key, "unexpected keys"),
        (extra_entry_field, "exact keys"),
        (missing_entry_field, "exact keys"),
        (empty_text, "non-empty string"),
        (non_string_text, "non-empty string"),
        (bad_actor, "actor must be"),
        (one_sentence, "sentence count 1 outside 2..5"),
        (six_sentences, "sentence count 6 outside 2..5"),
        (newline, "single line"),
        (no_terminal_punct, "sentence punctuation"),
        (trailing_space, "leading/trailing whitespace"),
    ]:
        case_dir = tmp_path / match.replace(" ", "_").replace(".", "")
        case_dir.mkdir(parents=True, exist_ok=True)
        _invalid_input_case(case_dir, mutate, match)

    # Boundary lengths 2 and 5 are accepted.
    families = _families()
    inputs = _valid_inputs(families)
    inputs["en"]["seat_cushion"]["a"] = _passage(920, sentences=2)
    inputs["id"]["seat_cushion"]["b"] = _passage(921, sentences=5)
    families_path, inputs_dir = _write_fixture(tmp_path / "bounds", families=families, inputs=inputs)
    artifact, _report = _build(families_path, inputs_dir)
    by_id = {r["id"]: r for r in artifact["records"]}
    assert by_id["en/physical/everyday/seat_cushion/a"]["sentence_count"] == 2
    assert by_id["id/physical/everyday/seat_cushion/b"]["sentence_count"] == 5
    assert artifact["audit"]["sentence_counts"]["min"] == 2
    assert artifact["audit"]["sentence_counts"]["max"] == 5


def test_l1_normalized_duplicate_rejected(tmp_path):
    families = _families()
    inputs = _valid_inputs(families)
    original = inputs["id"]["seat_cushion"]["a"]
    # Different case and spacing/punctuation, same normalized token sequence.
    varied = "  " + original.upper().replace(" ", "   ") + " "
    inputs["id"]["apple_slice"]["b"] = varied.strip()[:-1] + " !"
    families_path, inputs_dir = _write_fixture(tmp_path, families=families, inputs=inputs)
    with pytest.raises(ValueError, match="normalized duplicate"):
        _build(families_path, inputs_dir)


def test_l1_near_duplicate_tokens_jaccard_flag(tmp_path):
    families = _families()
    inputs = _valid_inputs(families)
    # a vs b of the same pair share 6 of 8 token forms -> Jaccard 0.75.
    inputs["id"]["seat_cushion"]["a"] = "near alpha beta gamma. delta epsilon zeta."
    inputs["id"]["seat_cushion"]["b"] = "near alpha beta gamma. delta epsilon eta."
    families_path, inputs_dir = _write_fixture(tmp_path, families=families, inputs=inputs)
    artifact, report = _build(families_path, inputs_dir)
    near = [f for f in artifact["flags"] if f["kind"] == "near_duplicate"]
    assert len(near) == 1
    flag = near[0]
    assert flag["record_ids"] == [
        "id/physical/everyday/seat_cushion/a",
        "id/physical/everyday/seat_cushion/b",
    ]
    assert flag["same_pair"] is True
    assert flag["jaccard"] == pytest.approx(0.75)
    assert artifact["audit"]["flag_counts"]["near_duplicate"] == 1
    assert "`near_duplicate` (same pair, jaccard=0.75)" in report

    # Custom threshold above the observed score suppresses the flag.
    _artifact2, _report2 = MOD.build_sample(
        families_path=families_path,
        inputs_dir=inputs_dir,
        tokenizer_path=_active_tokenizer_path(),
        jaccard_threshold=0.80,
    )
    assert all(f["kind"] != "near_duplicate" for f in _artifact2["flags"])


def test_l1_opening_and_actor_shortcut_warnings(tmp_path):
    families = _families()
    inputs = _valid_inputs(families)
    # Template opening repeated only for outcome a in EN.
    for idx, family in enumerate(("seat_cushion", "apple_slice", "lemonade", "salad_dressing")):
        inputs["en"][family]["a"] = (
            f"shared opening tok{idx}a tok{idx}b. tok{idx}c tok{idx}d tok{idx}e. tok{idx}f tok{idx}g tok{idx}h."
        )
    # Repeated first word only for outcome b in ID (distinct second words).
    for idx, family in enumerate(("pencil_case", "spoon_drawer", "water_cups")):
        inputs["id"][family]["b"] = (
            f"onlyone second{idx}a tok{idx}b. tok{idx}c tok{idx}d tok{idx}e. tok{idx}f tok{idx}g tok{idx}h."
        )
    families_path, inputs_dir = _write_fixture(tmp_path, families=families, inputs=inputs)
    artifact, report = _build(families_path, inputs_dir)
    openings = [f for f in artifact["flags"] if f["kind"] == "shortcut_opening"]
    prefix_flags = [f for f in openings if f["scope"] == "first_two_words"]
    word_flags = [f for f in openings if f["scope"] == "first_word"]
    assert any(
        f["language"] == "en"
        and f["value"] == "shared opening"
        and f["outcome_counts"] == {"a": 4, "b": 0}
        for f in prefix_flags
    )
    assert any(
        f["language"] == "id"
        and f["value"] == "onlyone"
        and f["outcome_counts"] == {"a": 0, "b": 3}
        for f in word_flags
    )
    assert artifact["audit"]["flag_counts"]["shortcut_opening"] == len(openings)
    assert "`shortcut_opening` [en, first_two_words]" in report
    assert "`shortcut_opening` [id, first_word]" in report

    # Actor shortcut check is outcome-based even though valid inputs share one
    # actor per pair (so valid fixtures never trigger it).
    synthetic = [
        {"id": "1", "language": "en", "actor": "A", "outcome": "a", "text": "x1 y1. x2 y2."},
        {"id": "2", "language": "en", "actor": "A", "outcome": "a", "text": "x3 y3. x4 y4."},
        {"id": "3", "language": "en", "actor": "B", "outcome": "a", "text": "x5 y5. x6 y6."},
        {"id": "4", "language": "en", "actor": "B", "outcome": "b", "text": "x7 y7. x8 y8."},
    ]
    flags = MOD.detect_shortcut_flags(synthetic)
    actor_flags = [f for f in flags if f["kind"] == "shortcut_actor"]
    assert [(f["language"], f["value"], f["outcome_counts"]) for f in actor_flags] == [
        ("en", "A", {"a": 2, "b": 0})
    ]


def test_l1_tokenizer_sha_lock_and_input_errors(tmp_path):
    fake = tmp_path / "tokenizer.json"
    fake.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch") as excinfo:
        MOD.load_locked_tokenizer(fake)
    active_sha = _active_locked_sha()
    assert active_sha in str(excinfo.value)
    if _using_real_tokenizer():
        assert LOCKED_SHA in str(excinfo.value)

    with pytest.raises(ValueError, match="not found"):
        MOD.load_locked_tokenizer(tmp_path / "missing.json")

    families_path, inputs_dir = _write_fixture(tmp_path)
    with pytest.raises(ValueError, match="required input file not found"):
        MOD.build_sample(
            families_path=families_path,
            inputs_dir=tmp_path / "no_inputs",
            tokenizer_path=_active_tokenizer_path(),
        )
    with pytest.raises(ValueError, match="jaccard_threshold"):
        MOD.build_sample(
            families_path=families_path,
            inputs_dir=inputs_dir,
            tokenizer_path=_active_tokenizer_path(),
            jaccard_threshold=0.0,
        )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        MOD.build_sample(
            families_path=families_path,
            inputs_dir=inputs_dir,
            tokenizer_path=fake,
        )


# ---------------------------------------------------------------------------
# L2: Hypothesis properties
# ---------------------------------------------------------------------------


@given(
    sentences=st.integers(min_value=1, max_value=8),
    words=st.lists(
        st.from_regex(r"[a-z]{3,8}", fullmatch=True), min_size=1, max_size=4
    ),
)
@TEST_SETTINGS
def test_l2_sentence_count_and_passage_bounds(sentences, words):
    text = " ".join(" ".join(words) + "." for _ in range(sentences))
    assert MOD.count_sentences(text) == sentences
    errors = MOD._passage_errors("a", text)
    if 2 <= sentences <= 5:
        assert errors == []
    else:
        assert len(errors) == 1
        assert "sentence count" in errors[0]


@given(
    tokens_a=st.lists(st.sampled_from(["Alpha", "beta", "Gamma", "delta"]), max_size=10),
    tokens_b=st.lists(st.sampled_from(["alpha", "Beta", "gamma", "Delta"]), max_size=10),
)
@TEST_SETTINGS
def test_l2_token_jaccard_and_normalization_properties(tokens_a, tokens_b):
    ja = MOD.token_jaccard(tokens_a, tokens_b)
    jb = MOD.token_jaccard(tokens_b, tokens_a)
    set_a, set_b = set(tokens_a), set(tokens_b)
    expected = 0.0 if not (set_a | set_b) else len(set_a & set_b) / len(set_a | set_b)
    assert 0.0 <= ja <= 1.0
    assert ja == pytest.approx(jb)
    assert ja == pytest.approx(expected)
    if tokens_a:
        assert MOD.token_jaccard(tokens_a, list(reversed(tokens_a))) == 1.0
    text = " ".join(tokens_a) + "."
    assert MOD.normalize_text(text) == MOD.normalize_text(MOD.normalize_text(text))
    assert MOD.normalize_text(text) == MOD.normalize_text(
        "  " + text.upper().replace(" ", "   ") + "?! "
    )


def test_l2_deterministic_regeneration_and_key_order_invariance(tmp_path):
    families = _families()
    inputs = _valid_inputs(families)
    families_path, inputs_dir = _write_fixture(tmp_path, families=families, inputs=inputs)
    artifact_a, report_a = _build(families_path, inputs_dir)
    artifact_b, report_b = _build(families_path, inputs_dir)
    assert artifact_a == artifact_b
    assert report_a == report_b

    # Reversed key order in en/id inputs must not change records, audit, metrics,
    # flags, or the rendered report (only input file SHA-256 can differ).
    for lang in MOD.LANGS:
        reordered = dict(reversed(list(inputs[lang].items())))
        (inputs_dir / f"{lang}.json").write_text(json.dumps(reordered), encoding="utf-8")
    artifact_c, report_c = _build(families_path, inputs_dir)
    for key in ("records", "flags", "audit", "metrics", "settings", "tokenizer", "provenance"):
        assert artifact_c[key] == artifact_a[key]
    assert report_c == report_a
