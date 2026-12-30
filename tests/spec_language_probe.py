"""SPEC — slm.language_probe v2 (SPEC-LANG-1 paired bilingual probes).

L1 examples: hand-checked v2 items, boundary examples, direct forward-pass
scoring parity, constant preference/ties, model scoring order invariance,
real Step 5 tokenizer boundaries, artifact verification negative paths.
L2 properties: pair alignment/reordering invariance, continuation boundary,
and model scoring invariance to alternative reordering.  L0 behavior is
reported by scripts/language_eval.py.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import string
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from hypothesis import assume, given, settings, strategies as st

from slm.config import ModelConfig
from slm.language_probe import (
    ITEM_VERSION,
    LANGS,
    MIN_ITEMS_PER_SKILL_LANG,
    SKILLS,
    PairedItem,
    build_items,
    continuation_text,
    counterbalance_summary,
    evaluate_item,
    evaluate_pair,
    score_alternatives,
    score_continuation,
    split_continuation,
    validate_item,
    validate_items,
)
from slm.model import TransformerLM
from slm.tokenizer import ByteBPETokenizer, ByteTokenizer

TEST_SETTINGS = settings(derandomize=True, max_examples=100, deadline=None)
FAST_SETTINGS = settings(derandomize=True, max_examples=25, deadline=None)
_SAFE_WORD = st.text(alphabet=string.ascii_letters + string.digits, min_size=1, max_size=8)
_SAFE_PROMPT = st.lists(_SAFE_WORD, min_size=1, max_size=5).map(" ".join)


def _sample_bpe() -> ByteBPETokenizer:
    samples = [
        "Rina punya gelas berwarna merah. Budi punya gelas berwarna biru. ",
        "Maya has the red cup. Tom has the blue cup. Maya's cup is red. ",
        "Pisau dipakai untuk memotong. Kasur dipakai untuk tidur. ",
        "You use a knife to cut. At night you go to bed to sleep. ",
        "Saya membeli nasi. Setiap pagi kami berlari. ",
        "I bought some rice. Every morning we run. ",
    ]
    return ByteBPETokenizer.train(samples * 3, vocab_size=320)


_SAMPLE_BPE_TOK = _sample_bpe()
_BYTE_TOKENIZER = ByteTokenizer()


def _tiny_model(vocab_size: int) -> TransformerLM:
    torch.manual_seed(0)
    cfg = ModelConfig(
        n_layers=2, ffn_hidden=32, vocab_size=vocab_size, context_length=256,
        d_model=16, n_heads=2, head_dim=8,
    )
    return TransformerLM(cfg)


_TINY_MODEL = _tiny_model(_SAMPLE_BPE_TOK.vocab_size).eval()


# ---------------------------------------------------------------------------
# L1: v2 item set, hand-checked examples, counterbalance
# ---------------------------------------------------------------------------


def test_l1_item_counts_parallel_version_and_validation():
    assert ITEM_VERSION == "v2"
    items = build_items()
    info = validate_items(items)
    assert info["total_items"] >= 3 * len(LANGS) * MIN_ITEMS_PER_SKILL_LANG
    for skill in SKILLS:
        counts = info["counts_by_skill_lang"][skill]
        assert set(counts) == set(LANGS)
        assert counts["en"] >= MIN_ITEMS_PER_SKILL_LANG
        assert counts["en"] == counts["id"]
    assert len({i.item_id for i in items}) == len(items)
    for item in items:
        assert item.expected[0] != item.expected[1]
        assert len(item.alternatives) == 2 and item.alternatives[0] != item.alternatives[1]
        assert len(item.prompts) == 2 and item.prompts[0] != item.prompts[1]


def test_l1_hand_checked_v2_examples():
    items = {i.item_id: i for i in build_items()}
    wc_en = items["wc_en_01"]
    assert (wc_en.prompts, wc_en.alternatives, wc_en.expected) == (
        ("I bought some", "Every morning we"), ("rice", "run"), (0, 1)
    )
    assert items["wc_id_01"].prompts == ("Saya membeli", "Setiap pagi kami")
    assert items["wc_id_01"].alternatives == ("nasi", "berlari")
    assert items["wc_en_02"].alternatives == ("sing", "bread")  # slot counterbalance
    assert items["wc_en_05"].prompts == ("He bought some", "After dinner he will")
    assert items["wc_en_07"].prompts == ("Mother cleaned the", "On Saturday we")
    assert items["wc_en_07"].alternatives == ("kitchen", "climb")
    assert items["wc_en_08"].prompts == ("They walked to the", "In class we")
    assert items["wc_en_08"].alternatives == ("listen", "river")  # slot swap
    assert items["wc_en_08"].expected == (1, 0)
    assert items["wc_id_05"].prompts == ("Ayah membeli", "Setelah makan dia akan")
    assert items["wc_id_07"].prompts == ("Ibu membersihkan", "Pada hari Sabtu kami")
    assert items["wc_id_07"].alternatives == ("dapur", "memanjat")
    assert items["wc_id_08"].prompts == ("Mereka berjalan ke", "Di kelas kami")
    assert items["wc_id_08"].alternatives == ("mendengarkan", "sungai")

    oa_en = items["oa_en_01"]
    assert oa_en.prompts == ("You use a knife to", "At night you go to bed to")
    assert (oa_en.alternatives, oa_en.expected) == (("cut", "sleep"), (0, 1))
    oa_id = items["oa_id_01"]
    assert oa_id.prompts == ("Pisau dipakai untuk", "Kasur dipakai untuk")
    assert oa_id.alternatives == ("memotong", "tidur")
    assert items["oa_en_05"].prompts == ("You use soap to", "You use a towel to")
    assert items["oa_en_05"].alternatives == ("wash", "dry")
    assert items["oa_id_04"].prompts == ("Pensil dipakai untuk", "Sapu dipakai untuk")
    assert items["oa_id_04"].alternatives == ("membersihkan", "menulis")  # slot swap
    assert items["oa_id_04"].expected == (1, 0)
    assert items["oa_en_07"].prompts == ("You use a key to", "You use a phone to")
    assert items["oa_en_07"].alternatives == ("open", "talk")
    assert items["oa_id_07"].prompts == ("Kunci dipakai untuk", "Telepon dipakai untuk")
    assert items["oa_id_07"].alternatives == ("membuka", "berbicara")

    all_text = [t for i in items.values() for t in (*i.prompts, *i.alternatives)]
    joined = " ".join(all_text).lower()
    assert "a soap" not in joined
    assert "memakai" not in joined
    assert "menyapu" not in joined
    assert "menelepon" not in joined
    oa_en_3 = items["oa_en_03"]
    assert "car" not in " ".join(oa_en_3.prompts).lower()
    assert "carry" not in oa_en_3.alternatives

    # Property examples remain exactly as in v1.
    pt_en = items["pt_en_01"]
    assert pt_en.alternatives == ("red", "blue")
    assert pt_en.prompts == (
        "Maya has the red cup. Tom has the blue cup. Maya's cup is",
        "Maya has the blue cup. Tom has the red cup. Maya's cup is",
    )
    assert pt_en.expected == (0, 1) and pt_en.property_clause_position == 1
    pt_id = items["pt_id_01"]
    assert pt_id.alternatives == ("merah", "biru")
    assert pt_id.prompts == (
        "Rina punya gelas berwarna merah. Budi punya gelas berwarna biru. Gelas Rina berwarna",
        "Rina punya gelas berwarna biru. Budi punya gelas berwarna merah. Gelas Rina berwarna",
    )
    assert pt_id.expected == (0, 1)


def test_l1_counterbalance_property_and_slot_positions():
    balance = counterbalance_summary(build_items())
    for skill in SKILLS:
        for lang in LANGS:
            entry = balance[skill][lang]
            assert entry["n_items"] == MIN_ITEMS_PER_SKILL_LANG
            assert entry["expected_a_index"] == {"0": 4, "1": 4}
            if skill == "property_tracking":
                assert entry["property_clause_position"] == {"1": 4, "2": 4}
                assert set(entry["clause_x_expected_a"].values()) == {2}
                assert len(entry["clause_x_expected_a"]) == 4


def test_l1_validation_rejects_bad_items_including_bool_clause():
    items = build_items()
    sample = items[0]
    bad_cases = [
        replace(sample, expected=(0, 0)),
        replace(sample, prompts=("I bought some ", "Every morning we")),
        replace(sample, alternatives=(" rice", "run")),
        replace(sample, alternatives=("rice", "rice")),
        replace(sample, property_clause_position=1),
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            validate_item(bad)
    with pytest.raises(ValueError):
        validate_items(items + (items[0],))
    with pytest.raises(ValueError):
        validate_items(items[:-1])
    pt_item = next(i for i in items if i.skill == "property_tracking")
    for bad_pos in (None, True, False, 1.0, "1", 0, 3):
        with pytest.raises(ValueError):
            validate_item(replace(pt_item, property_clause_position=bad_pos))


# ---------------------------------------------------------------------------
# L1: boundary convention, special/negative token rejection, scoring
# ---------------------------------------------------------------------------


class _StubTokenizer:
    pad_id, bos_id, eos_id = 256, 257, 258

    def __init__(self, mapping: dict[str, list[int]]) -> None:
        self.mapping = mapping

    def encode(self, text: str) -> list[int]:
        return list(self.mapping[text])

    def decode(self, ids) -> str:
        return " merah"


def test_l1_boundary_examples_and_rejects_bad_token_ids():
    prompt, alternative = "Rina punya gelas berwarna", "merah"
    assert continuation_text(prompt, alternative) == "Rina punya gelas berwarna merah"
    prefix_ids, alt_ids = split_continuation(_SAMPLE_BPE_TOK, prompt, alternative)
    assert tuple(_SAMPLE_BPE_TOK.encode(prompt)) == prefix_ids
    assert tuple(_SAMPLE_BPE_TOK.encode(f"{prompt} {alternative}")) == prefix_ids + alt_ids
    assert _SAMPLE_BPE_TOK.decode(alt_ids) == " merah"
    assert _SAMPLE_BPE_TOK.eos_id not in alt_ids and _SAMPLE_BPE_TOK.bos_id not in prefix_ids
    bp, ba = split_continuation(_BYTE_TOKENIZER, prompt, alternative)
    assert tuple(_BYTE_TOKENIZER.encode(prompt)) == bp
    assert _BYTE_TOKENIZER.decode(ba) == " merah"
    with pytest.raises(ValueError):
        split_continuation(_SAMPLE_BPE_TOK, prompt + " ", alternative)
    with pytest.raises(ValueError):
        split_continuation(_SAMPLE_BPE_TOK, prompt, " merah")
    with pytest.raises(ValueError):
        split_continuation(_SAMPLE_BPE_TOK, prompt, "merah ")

    full = "P merah"
    # Negative token IDs rejected in prefix and alternative.
    for prefix, suffix in (([-1, 65], [32, 77]), ([65], [32, -2])):
        stub = _StubTokenizer({"P": prefix, full: prefix + suffix})
        with pytest.raises(ValueError, match="negative"):
            split_continuation(stub, "P", "merah")
    # Special token IDs rejected in prefix and alternative (not only suffix).
    for prefix, suffix in (([257, 65], [32, 77]), ([65], [32, 258]), ([65], [256, 32])):
        stub = _StubTokenizer({"P": prefix, full: prefix + suffix})
        with pytest.raises(ValueError, match="special"):
            split_continuation(stub, "P", "merah")


def test_l1_scoring_matches_direct_forward_and_does_not_update_weights():
    prompt, alternatives = "Rina punya gelas berwarna", ["merah", "biru"]
    before = {k: v.detach().clone() for k, v in _TINY_MODEL.state_dict().items()}
    prefix_ids, alt_ids = split_continuation(_SAMPLE_BPE_TOK, prompt, alternatives[0])
    got = score_continuation(_TINY_MODEL, prefix_ids, alt_ids)
    with torch.no_grad():
        logits = _TINY_MODEL(torch.tensor([list(prefix_ids) + list(alt_ids)], dtype=torch.long))
        log_probs = torch.log_softmax(logits[0].float(), dim=-1)
        manual = math.fsum(
            float(log_probs[len(prefix_ids) - 1 + j, int(tok)].item())
            for j, tok in enumerate(alt_ids)
        )
    assert got == pytest.approx(manual, abs=1e-6) and math.isfinite(got)
    scores = score_alternatives(_TINY_MODEL, _SAMPLE_BPE_TOK, prompt, alternatives)
    assert scores[0] == pytest.approx(got, abs=1e-6)
    rev = score_alternatives(_TINY_MODEL, _SAMPLE_BPE_TOK, prompt, list(reversed(alternatives)))
    assert rev == pytest.approx((scores[1], scores[0]), abs=1e-6)
    after = _TINY_MODEL.state_dict()
    assert all(torch.equal(value, after[name]) for name, value in before.items())

    item = next(i for i in build_items() if i.item_id == "pt_id_01")
    result = evaluate_item(_TINY_MODEL, _SAMPLE_BPE_TOK, item)
    for row in result["prompts"]:
        expected_scores = score_alternatives(
            _TINY_MODEL, _SAMPLE_BPE_TOK, row["prompt"], row["alternatives"]
        )
        assert row["scores"] == pytest.approx(expected_scores, abs=1e-6)
        assert row["correct"] == (
            row["scores"][row["expected_index"]] > row["scores"][1 - row["expected_index"]]
        )
        for entry in row["tokenization"]:
            assert entry["full_tokens"] == entry["prefix_tokens"] + entry["alternative_tokens"]
            assert len(entry["alternative_token_ids"]) == entry["alternative_tokens"]
            assert "".join(entry["alternative_token_texts"]).startswith(" ")


def test_l1_constant_preference_and_ties():
    item = next(i for i in build_items() if i.item_id == "wc_en_01")
    constant = evaluate_pair(item, ((-1.0, -2.0), (-1.0, -2.0)))
    assert constant["prompt_correct"] == [True, False]
    assert constant["both_correct"] is False
    assert constant["signed_shift"] == 0.0
    assert sum(constant["prompt_correct"]) / 2 == 0.5
    ties = evaluate_pair(item, ((2.0, 2.0), (-1.0, 1.0)))
    assert ties["ties"] == [True, False]
    assert ties["prompt_correct"] == [False, True]
    assert ties["both_correct"] is False and ties["margins"] == [0.0, 2.0]
    assert ties["signed_shift"] == 1.0
    for bad in (((1.0, 2.0), (1.0,)), ((float("nan"), 2.0), (1.0, 2.0))):
        with pytest.raises(ValueError):
            evaluate_pair(item, bad)


def test_l1_real_step5_tokenizer_boundaries_all_items():
    tok_path = Path("data/processed/tokenizer.json")
    if not tok_path.is_file():
        pytest.skip("local Step 5 tokenizer absent")
    tokenizer = ByteBPETokenizer.load(tok_path)
    assert tokenizer.vocab_size == 12000
    for item in build_items():
        for prompt in item.prompts:
            for alt in item.alternatives:
                prefix_ids, alt_ids = split_continuation(tokenizer, prompt, alt)
                assert prefix_ids and alt_ids
                assert tuple(tokenizer.encode(f"{prompt} {alt}")) == prefix_ids + alt_ids
                assert tokenizer.decode(alt_ids) == f" {alt}"
                assert tokenizer.eos_id not in alt_ids


# ---------------------------------------------------------------------------
# L2: property tests
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(prompt=_SAFE_PROMPT, alternative=_SAFE_WORD)
def test_l2_split_continuation_boundary_property(prompt, alternative):
    prefix_ids, alt_ids = split_continuation(_SAMPLE_BPE_TOK, prompt, alternative)
    full_ids = tuple(_SAMPLE_BPE_TOK.encode(prompt + " " + alternative))
    assert prefix_ids == tuple(_SAMPLE_BPE_TOK.encode(prompt))
    assert full_ids == prefix_ids + alt_ids and alt_ids
    assert _SAMPLE_BPE_TOK.decode(alt_ids) == " " + alternative
    assert _SAMPLE_BPE_TOK.eos_id not in alt_ids


@TEST_SETTINGS
@given(
    prompt_a=_SAFE_PROMPT, prompt_b=_SAFE_PROMPT,
    alt0=_SAFE_WORD, alt1=_SAFE_WORD,
    exp0=st.integers(min_value=0, max_value=1),
    row_a=st.tuples(
        st.floats(min_value=-10, max_value=10, allow_nan=False, allow_infinity=False),
        st.floats(min_value=-10, max_value=10, allow_nan=False, allow_infinity=False),
    ),
    row_b=st.tuples(
        st.floats(min_value=-10, max_value=10, allow_nan=False, allow_infinity=False),
        st.floats(min_value=-10, max_value=10, allow_nan=False, allow_infinity=False),
    ),
)
def test_l2_pair_alignment_and_reordering_property(
    prompt_a, prompt_b, alt0, alt1, exp0, row_a, row_b
):
    assume(prompt_a != prompt_b and alt0 != alt1)
    item = PairedItem("prop", "word_class", "en", (alt0, alt1), (prompt_a, prompt_b), (exp0, 1 - exp0))
    validate_item(item)
    swapped = PairedItem("prop", "word_class", "en", (alt1, alt0), (prompt_a, prompt_b), (1 - exp0, exp0))
    validate_item(swapped)
    scores = (row_a, row_b)
    swapped_scores = ((row_a[1], row_a[0]), (row_b[1], row_b[0]))
    first = evaluate_pair(item, scores)
    assert first == evaluate_pair(swapped, swapped_scores)
    assert first["both_correct"] == (first["margins"][0] > 0 and first["margins"][1] > 0)
    assert first["prompt_correct"] == [first["margins"][0] > 0, first["margins"][1] > 0]
    assert first["ties"] == [first["margins"][0] == 0, first["margins"][1] == 0]
    assert first["signed_shift"] == pytest.approx((first["margins"][0] + first["margins"][1]) / 2)


@FAST_SETTINGS
@given(prompt=_SAFE_PROMPT, alt0=_SAFE_WORD, alt1=_SAFE_WORD)
def test_l2_model_scoring_invariance_to_alternative_reordering(prompt, alt0, alt1):
    assume(alt0 != alt1)
    ab = score_alternatives(_TINY_MODEL, _SAMPLE_BPE_TOK, prompt, [alt0, alt1])
    ba = score_alternatives(_TINY_MODEL, _SAMPLE_BPE_TOK, prompt, [alt1, alt0])
    assert ab[0] == pytest.approx(ba[1], abs=1e-6)
    assert ab[1] == pytest.approx(ba[0], abs=1e-6)


# ---------------------------------------------------------------------------
# L1: script artifact verification negative paths and summary shape
# ---------------------------------------------------------------------------


def _load_eval_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "language_eval.py"
    spec = importlib.util.spec_from_file_location("language_eval_test_mod", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_EVAL = _load_eval_module()


def _fake_artifact(tmp_path: Path):
    step5 = tmp_path / "step5"
    run_dir = step5 / "seed_0"
    run_dir.mkdir(parents=True)
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_bytes(b"fake-tokenizer")
    tok_sha = hashlib.sha256(b"fake-tokenizer").hexdigest()
    pre = run_dir / "ckpt_pretrain.pt"
    post = run_dir / "ckpt_post_sft.pt"
    pre.write_bytes(b"pretrain-bytes")
    post.write_bytes(b"post-sft-bytes")
    summary = {
        "stage": "synthetic",
        "variant": "dense_small",
        "seed": 0,
        "model_config": {"vocab_size": 12000, "routed_layers": []},
        "tokenizer": {"path": f"data/{tok_path.name}", "vocab_size": 12000, "sha256": tok_sha},
        "run_signature": {
            "stage": "synthetic", "variant": "dense_small", "seed": 0,
            "tokenizer_sha256": tok_sha, "vocab_size": 12000, "smoke": False,
        },
        "pretrain": {"ckpt_path": str(pre), "ckpt_sha256": hashlib.sha256(b"pretrain-bytes").hexdigest()},
        "sft": {"ckpt_path": str(post), "ckpt_sha256": hashlib.sha256(b"post-sft-bytes").hexdigest()},
    }
    summary_path = run_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    return step5, tok_path, tok_sha, summary, summary_path, pre, post


def _write(path: Path, summary: dict) -> None:
    path.write_text(json.dumps(summary), encoding="utf-8")


def test_l1_script_accepts_realistic_artifact_and_checks_signature():
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        step5, tok_path, tok_sha, summary, path, _, _ = _fake_artifact(Path(td))
        ver, out = _EVAL._verify_seed_artifacts(0, step5, tok_path, tok_sha)
        assert out == summary
        assert ver["tokenizer_sha256_match"] is True
        assert ver["run_signature_smoke"] is False
        for stage in ("pretrain", "post_sft"):
            assert ver["checkpoints"][stage]["ckpt_sha256_match"] is True


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda s: s["run_signature"].__setitem__("smoke", True), "smoke"),
        (lambda s: s.__setitem__("smoke", True), "smoke"),
        (lambda s: s["run_signature"].pop("smoke"), "smoke"),
        (lambda s: s["run_signature"].__setitem__("smoke", "false"), "smoke"),
        (lambda s: s.pop("run_signature"), "run_signature"),
        (lambda s: s.__setitem__("stage", "natural"), "stage"),
        (lambda s: s.__setitem__("variant", "dense_large"), "variant"),
        (lambda s: s["run_signature"].__setitem__("stage", "natural"), "stage"),
        (lambda s: s["run_signature"].__setitem__("variant", "dense_large"), "variant"),
        (lambda s: s.__setitem__("seed", False), "seed"),
        (lambda s: s.__setitem__("seed", "0"), "seed"),
        (lambda s: s.__setitem__("seed", 0.0), "seed"),
        (lambda s: s["run_signature"].__setitem__("seed", False), "seed"),
        (lambda s: s["run_signature"].__setitem__("seed", "0"), "seed"),
        (lambda s: s["tokenizer"].__setitem__("sha256", "0" * 64), "SHA-256"),
        (lambda s: s["run_signature"].__setitem__("tokenizer_sha256", "0" * 64), "tokenizer_sha256"),
        (lambda s: s["run_signature"].__setitem__("vocab_size", "12000"), "vocab_size"),
        (lambda s: s["tokenizer"].__setitem__("vocab_size", True), "vocab_size"),
    ],
)
def test_l1_script_rejects_bad_identity_metadata(tmp_path, mutate, match):
    step5, tok_path, tok_sha, summary, path, _, _ = _fake_artifact(tmp_path)
    mutate(summary)
    _write(path, summary)
    with pytest.raises(RuntimeError, match=match):
        _EVAL._verify_seed_artifacts(0, step5, tok_path, tok_sha)


def test_l1_script_rejects_bad_checkpoint_files_and_paths(tmp_path):
    step5, tok_path, tok_sha, summary, path, pre, post = _fake_artifact(tmp_path)
    pre.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _EVAL._verify_seed_artifacts(0, step5, tok_path, tok_sha)

    step5, tok_path, tok_sha, summary, path, pre, post = _fake_artifact(tmp_path / "b")
    post.unlink()
    with pytest.raises(FileNotFoundError):
        _EVAL._verify_seed_artifacts(0, step5, tok_path, tok_sha)

    step5, tok_path, tok_sha, summary, path, pre, post = _fake_artifact(tmp_path / "c")
    summary["pretrain"]["ckpt_path"] = str(tmp_path / "c" / "other.pt")
    _write(path, summary)
    with pytest.raises(RuntimeError, match="path mismatch"):
        _EVAL._verify_seed_artifacts(0, step5, tok_path, tok_sha)

    step5, tok_path, tok_sha, summary, path, pre, post = _fake_artifact(tmp_path / "d")
    path.unlink()
    with pytest.raises(FileNotFoundError):
        _EVAL._verify_seed_artifacts(0, step5, tok_path, tok_sha)


def test_l1_summary_shape_has_clause_breakdown_and_renamed_margin():
    prompts = [
        {"correct": True, "tie": False, "margin": 0.5, "property_clause_position": 1},
        {"correct": False, "tie": False, "margin": -0.2, "property_clause_position": 2},
    ]
    pairs = [
        {"both_correct": False, "prompt_correct": [True, False], "signed_shift": 0.15,
         "property_clause_position": 1},
        {"both_correct": False, "prompt_correct": [False, False], "signed_shift": -0.1,
         "property_clause_position": 2},
    ]
    cell = _EVAL._summarize_cell(
        prompts, pairs, stage="pretrain", lang="en", skill="property_tracking",
        seed=0, by_clause_position=True,
    )
    assert "prompt_margin_abs_mean" in cell and "pair_margin_abs_mean" not in cell
    assert cell["prompt_margin_abs_mean"] == pytest.approx(0.35)
    assert set(cell["by_clause_position"]) == {"1", "2"}
    assert cell["by_clause_position"]["1"]["prompts_correct"] == 1
    assert cell["by_clause_position"]["2"]["pairs_total"] == 1
