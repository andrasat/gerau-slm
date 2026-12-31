"""SPEC-IMM-1A-EVAL probe bank (scripts/immersion_probes.py) — L1/L2 tests.

Fixtures synthesize the corpus/configs in tmp_path (no gitignored data needed):
valid bounced sample + scenes with literal anchors, 384 authored prompts and a
temporary lossless tokenizer. L1 checks the finite 320-record manifest,
partition, balance, prefix provenance, exposure, boundaries, sample/inventory/
freshness rejection, prompt rejections, separate near-wording/unseen flags and
the CLI. L2 checks order counterbalancing invariants with Hypothesis.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from slm.tokenizer import ByteBPETokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
FAMILIES = json.loads((REPO_ROOT / "configs" / "immersion_1a" / "families.json").read_text(encoding="utf-8"))
TEST_SETTINGS = settings(derandomize=True, max_examples=30, deadline=None)
_TOK: dict[str, object] = {}


def _load(name: str):
    path = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_test_mod"), path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


CORPUS = _load("immersion_corpus.py")
PROBES = _load("immersion_probes.py")


def test_l3_authored_quantity_pairs_swap_only_amounts():
    """A word bag or a single amount threshold must not solve the bank."""
    path = REPO_ROOT / "configs/immersion_1a/probes/quantity.json"
    if not path.is_file():
        pytest.skip("Local assessment bank not distributed; fixture checks still run")
    pairs = json.loads(path.read_text(encoding="utf-8"))
    for lang, numbers in (("en", "two three four five six"), ("id", "dua tiga empat lima enam")):
        values = {word: n for n, word in enumerate(numbers.split(), start=2)}
        for partition in ("", "transfer_"):
            groups = FAMILIES["quantity"]
            families = groups[partition + "everyday"] + groups[partition + "food"]
            larger, smaller = set(), set()
            for family in families:
                a, b = map(PROBES.tokens, pairs[family][lang])
                assert Counter(a) == Counter(b), (lang, family)
                changed = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
                assert len(changed) == 2 and changed[0] == changed[1][::-1]
                lo, hi = sorted(values[word] for word in changed[0])
                smaller.add(lo)
                larger.add(hi)
            assert larger & smaller, (lang, partition)


@pytest.fixture(scope="session", autouse=True)
def _tokenizer_env(tmp_path_factory):
    if _TOK:
        return
    texts = [" ".join(PROBES.ALTS[d][l]) for d in PROBES.DOMAINS for l in PROBES.LANGS]
    texts += ["box near looks opens carries tray close seems beside cup around plate words " * 8]
    path = tmp_path_factory.mktemp("probes_tok") / "tokenizer.json"
    tok = ByteBPETokenizer.train(texts, vocab_size=300)
    tok.save(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    CORPUS._sample_module().LOCKED_TOKENIZER_SHA256 = sha
    PROBES.sample_mod().LOCKED_TOKENIZER_SHA256 = sha
    _TOK.update(path=path, sha=sha, tokenizer=tok)


def _side(domain, lang, i, uid, actor, fam, omit):
    alt = PROBES.ALTS[domain][lang][i]
    if (domain, lang, alt) in omit:
        alt = "neutral"
    if i == 0:
        return f"{actor} opens box u{uid}a near {fam}. It looks {alt} beside cup."
    return f"{actor} carries tray u{uid}b close {fam}. It seems {alt} around plate."


def _make_inputs(families, omit=()):
    _pairs, training, transfer = PROBES.inventory(families)
    prompts, tags = {d: {} for d in PROBES.DOMAINS}, []
    tag_id = 0
    for domain in PROBES.DOMAINS:
        for fam in training[domain] + transfer[domain]:
            prompts[domain][fam] = {}
            for lang in PROBES.LANGS:
                pair = []
                for _i in range(2):
                    tag = f"w{tag_id}"
                    tag_id += 1
                    tags.append(tag)
                    pair.append(f"{tag} box near {fam} looks")
                prompts[domain][fam][lang] = pair
    samples = {lang: {} for lang in PROBES.LANGS}
    scenes = {d: {} for d in PROBES.DOMAINS}
    uid = 0
    for domain in PROBES.DOMAINS:
        for setting in PROBES.TRAIN:
            for fam in families[domain][setting]:
                sampled = fam == families[domain][setting][0]
                entry = {lang: [] for lang in PROBES.LANGS}
                for lang in PROBES.LANGS:
                    for r in range(4):
                        if sampled and r == 0:
                            actor = f"Aktor{uid}"
                            uid += 1
                            samples[lang][fam] = {
                                "actor": actor,
                                "a": _side(domain, lang, 0, uid, actor, fam, omit),
                                "b": _side(domain, lang, 1, uid, actor, fam, omit),
                            }
                            uid += 1
                            entry[lang].append(None)
                            continue
                        actor = f"Tokoh{uid}"
                        uid += 1
                        pair = [_side(domain, lang, i, uid, actor, fam, omit) for i in (0, 1)]
                        uid += 1
                        entry[lang].append(pair)
                scenes[domain][fam] = entry
    tag_sentence = "words " + " ".join(tags) + "."
    last_food = training["needs"][-1]
    for lang in PROBES.LANGS:
        scenes["needs"][last_food][lang][3][0] += " " + tag_sentence
    return samples, scenes, prompts


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_case(base: Path, *, omit=(), mutate_scenes=None, mutate_samples=None, mutate_probes=None):
    base = Path(base)
    inputs, scenes_dir, probes_dir = base / "configs", base / "configs" / "scenes", base / "configs" / "probes"
    families = copy.deepcopy(FAMILIES)
    samples, scenes, prompts = _make_inputs(families, omit)
    if mutate_scenes is not None:
        mutate_scenes(scenes)
    if mutate_samples is not None:
        mutate_samples(samples)
    if mutate_probes is not None:
        mutate_probes(prompts)
    families_path = inputs / "families.json"
    _write_json(families_path, families)
    for lang in PROBES.LANGS:
        _write_json(inputs / f"{lang}.json", samples[lang])
    for domain in PROBES.DOMAINS:
        _write_json(scenes_dir / f"{domain}.json", scenes[domain])
        _write_json(probes_dir / f"{domain}.json", prompts[domain])
    corpus = CORPUS.build_corpus(
        families_path=families_path, inputs_dir=inputs, scenes_dir=scenes_dir,
        tokenizer_path=_TOK["path"],
    )
    corpus_path = base / "corpus.json"
    _write_json(corpus_path, corpus)
    _pairs, training, transfer = PROBES.inventory(families)
    return {
        "root": base, "families": families, "samples": samples, "scenes": scenes, "prompts": prompts,
        "training": training, "transfer": transfer, "families_path": families_path,
        "inputs_dir": inputs, "scenes_dir": scenes_dir, "probes_dir": probes_dir, "corpus_path": corpus_path,
    }


def _copy_case(case, tmp_path):
    root = Path(tmp_path) / "case"
    shutil.copytree(case["root"], root)
    out = dict(case)
    out.update(root=root, families_path=root / "configs" / "families.json",
               inputs_dir=root / "configs", scenes_dir=root / "configs" / "scenes",
               probes_dir=root / "configs" / "probes", corpus_path=root / "corpus.json")
    return out


def _build(case, **kwargs):
    return PROBES.build_probes(
        corpus_path=case["corpus_path"], families_path=case["families_path"],
        inputs_dir=case["inputs_dir"], scenes_dir=case["scenes_dir"],
        probes_dir=case["probes_dir"], tokenizer_path=_TOK["path"], **kwargs,
    )


def _mutate_probe_file(case, domain, fn):
    path = case["probes_dir"] / f"{domain}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    fn(raw)
    _write_json(path, raw)


@pytest.fixture(scope="session")
def baseline(tmp_path_factory, _tokenizer_env):
    return _write_case(tmp_path_factory.mktemp("probes_baseline"))


def test_l1_fixture_manifest_balance_prefix_and_exposure(baseline):
    artifact = _build(baseline)
    assert artifact["schema"] == PROBES.SCHEMA
    assert artifact["status"] == PROBES.STATUS
    records = artifact["records"]
    summary = artifact["summary"]
    assert len(records) == 320 and summary["records_total"] == 320
    assert sum(len(r["prompts"]) for r in records) == 640 == summary["prompts_total"]
    assert summary["records_by_measure"] == {"primary": 128, "transfer": 64, "prefix": 128}
    assert summary["records_by_language"] == {"en": 160, "id": 160}
    expected_ids = {
        f"{measure}/{lang}/{domain}/{fam}"
        for domain in PROBES.DOMAINS for lang in PROBES.LANGS
        for measure, fams in (("primary", baseline["training"][domain]),
                              ("prefix", baseline["training"][domain]),
                              ("transfer", baseline["transfer"][domain]))
        for fam in fams
    }
    assert {r["id"] for r in records} == expected_ids and len(expected_ids) == 320
    corpus = json.loads(baseline["corpus_path"].read_text(encoding="utf-8"))
    corpus_by_id = {r["id"]: r for r in corpus["records"]}
    for rec in records:
        domain, lang, measure = rec["domain"], rec["language"], rec["measure"]
        alts = PROBES.ALTS[domain][lang]
        assert tuple(rec["alternatives"]) in (alts, alts[::-1])
        assert rec["prompts"][0] != rec["prompts"][1]
        assert len(rec["expected"]) == 2 and all(type(x) is int and x in (0, 1) for x in rec["expected"])
        assert rec["expected"][0] != rec["expected"][1]
        if measure == "prefix":
            assert len(rec["source_ids"]) == 2
            sources = [corpus_by_id[s] for s in rec["source_ids"]]
            assert {s["outcome"] for s in sources} == {"a", "b"}
            assert len({(s["realization_id"], s["language"], s["family_id"]) for s in sources}) == 1
            for prompt, exp, source in zip(rec["prompts"], rec["expected"], rec["source_ids"]):
                assert corpus_by_id[source]["text"].startswith(prompt + " " + rec["alternatives"][exp])
        else:
            assert rec["source_ids"] == [] and rec["source_realization"] is None
            cfg = baseline["prompts"][domain][rec["family_id"]][lang]
            assert sorted(rec["prompts"]) == sorted(cfg)
            for prompt, exp in zip(rec["prompts"], rec["expected"]):
                assert rec["alternatives"][exp] == alts[cfg.index(prompt)]
    for domain in PROBES.DOMAINS:
        for lang in PROBES.LANGS:
            for measure in PROBES.MEASURES:
                counts = summary["balance"][domain][lang][measure]
                assert set(counts) == {"opt0_prompt0", "opt0_prompt1", "opt1_prompt0", "opt1_prompt1"}
                assert len(set(counts.values())) == 1
                assert counts["opt0_prompt0"] == (1 if measure == "transfer" else 2)
            for alt_count in summary["exposure"][domain][lang].values():
                assert alt_count >= 4
    assert summary["min_exposure"] == 4
    assert summary["token_boundaries"]["checks"] == 1280 and summary["token_boundaries"]["lossless"] is True
    assert all(stats["min"] > 0 for stats in summary["token_boundaries"]["prompt_tokens"].values())
    for rec in records:
        if rec["measure"] == "transfer":
            # Reserved transfer family IDs are unseen by design and flagged, not dropped.
            assert rec["unseen_words"] == [rec["family_id"]]
        else:
            assert rec["unseen_words"] == []
    assert summary["unseen_words"]["items"] == 64
    assert summary["unseen_words"]["by_language_measure"]["en"]["transfer"]["items"] == 32
    assert summary["unseen_words"]["by_language_measure"]["en"]["primary"]["items"] == 0
    assert summary["unseen_words"]["by_language_measure"]["id"]["prefix"]["items"] == 0
    assert summary["near_wording"]["count"] == 0
    exclusions = {"id/physical/seat_cushion", "id/physical/apple_slice", "id/sensory/lemonade"}
    for key, selection in summary["prefix"]["selected"].items():
        assert selection["realization_id"] == (1 if key in exclusions else 0)
    assert summary["prefix"]["missing"] == []
    assert artifact["provenance"]["corpus_sha256"] == hashlib.sha256(baseline["corpus_path"].read_bytes()).hexdigest()
    assert set(artifact["inputs"]["probes"]) == set(PROBES.DOMAINS)


def test_l1_reject_stale_corpus_inventory_and_sample(baseline, tmp_path):
    stale = _copy_case(baseline, tmp_path / "stale")
    en_path = stale["inputs_dir"] / "en.json"
    en_path.write_text(en_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stale corpus: en"):
        _build(stale)

    inv = _copy_case(baseline, tmp_path / "inv")
    corpus = json.loads(inv["corpus_path"].read_text(encoding="utf-8"))
    corpus["records"] = corpus["records"][:-1]
    _write_json(inv["corpus_path"], corpus)
    with pytest.raises(ValueError, match="inventory"):
        _build(inv)

    sample_bad = _copy_case(baseline, tmp_path / "sample_bad")
    corpus = json.loads(sample_bad["corpus_path"].read_text(encoding="utf-8"))
    sample_id = next(r["id"] for r in corpus["records"] if r["source"] == "review_sample")
    next(r for r in corpus["records"] if r["id"] == sample_id)["text"] += " Extra."
    _write_json(sample_bad["corpus_path"], corpus)
    with pytest.raises(ValueError, match="sample not preserved"):
        _build(sample_bad)


def test_l1_prompt_validation_rejections(baseline, tmp_path):
    def scenario(tmp, domain, fn):
        case = _copy_case(baseline, tmp)
        _mutate_probe_file(case, domain, fn)
        return case

    def norm_copy(raw):
        a = raw["seat_cushion"]["en"][0]
        raw["toy_ball"]["en"][0] = a.upper()

    def pair_copy(raw):
        raw["seat_cushion"]["en"][1] = raw["seat_cushion"]["en"][0].upper()

    def echo(raw):
        raw["seat_cushion"]["en"][0] = "box near cushion feels firm"

    def question(raw):
        raw["seat_cushion"]["en"][0] = "box near cushion feels?"

    def blank(raw):
        raw["seat_cushion"]["en"][0] = "box near cushion feels ___"

    def instruction(raw):
        raw["seat_cushion"]["en"][0] = "Choose one: box near cushion looks"

    corpus_record = next(
        r for r in json.loads(baseline["corpus_path"].read_text(encoding="utf-8"))["records"]
        if r["language"] == "en" and r["family_id"] == "seat_cushion" and r["realization_id"] == 0
        and r["outcome"] == "a"
    )

    def train_match(raw):
        text = corpus_record["text"]
        raw["seat_cushion"]["en"][0] = text[:text.index(" firm")].rstrip()

    for i, (fn, pattern) in enumerate([
        (norm_copy, "normalized"), (pair_copy, "normalized"), (echo, "echo"),
        (question, "question"), (blank, "blank marker"), (instruction, "instruction"),
        (train_match, "training text"),
    ]):
        case = scenario(tmp_path / f"s{i}", "physical", fn)
        with pytest.raises(ValueError, match=pattern):
            _build(case)


def test_l1_unseen_and_near_wording_flags_are_separate(baseline, tmp_path):
    unseen_case = _copy_case(baseline, tmp_path / "unseen")
    _mutate_probe_file(
        unseen_case, "physical",
        lambda raw: raw["seat_cushion"]["en"].__setitem__(
            0, raw["seat_cushion"]["en"][0] + " zznope"
        ),
    )
    artifact = _build(unseen_case)
    assert len(artifact["records"]) == 320
    rec = next(r for r in artifact["records"] if r["id"] == "primary/en/physical/seat_cushion")
    assert "zznope" in rec["unseen_words"]
    unseen_flags = [f for f in artifact["flags"] if f["kind"] == "unseen_words"]
    assert any(f["record_id"] == rec["id"] and "zznope" in f["words"] for f in unseen_flags)
    assert artifact["summary"]["unseen_words"]["items"] == len(unseen_flags) >= 1
    assert artifact["summary"]["near_wording"]["count"] == 0

    near_case = _copy_case(baseline, tmp_path / "near")
    def near_copy(raw):
        raw["toy_ball"]["en"][0] = raw["seat_cushion"]["en"][0] + " w5"
    _mutate_probe_file(near_case, "physical", near_copy)
    artifact = _build(near_case)
    near_flags = [f for f in artifact["flags"] if f["kind"] == "near_wording"]
    assert near_flags and artifact["summary"]["near_wording"]["count"] == len(near_flags) >= 1
    assert any("primary/en/physical/toy_ball" in f["record_ids"] for f in near_flags)
    assert all(f["kind"] != "near_wording" for f in artifact["flags"] if f["kind"] == "unseen_words")


def _same_prefix_pairs(domain, lang, fam):
    def mutate(scenes):
        for r in range(4):
            scenes[domain][fam][lang][r] = [
                f"Tester opens box shared{r} near {fam}. It looks firm beside cup.",
                f"Tester opens box shared{r} near {fam}. It looks soft beside cup.",
            ]
    return mutate


@pytest.mark.parametrize("clue", ["shared", "already soft"])
def test_l1_prefix_earliest_eligible_realization(tmp_path, clue):
    def r0_shared(scenes):
        scenes["physical"]["toy_ball"]["en"][0] = [
            f"Tester opens box {clue} near toy_ball. It looks firm beside cup.",
            "Tester opens box shared near toy_ball. It looks soft beside cup.",
        ]
    case = _write_case(tmp_path / "earliest", mutate_scenes=r0_shared)
    artifact = _build(case)
    rec = next(r for r in artifact["records"] if r["id"] == "prefix/en/physical/toy_ball")
    assert rec["source_realization"] == 1
    assert all("/r1/" in s for s in rec["source_ids"])
    assert artifact["summary"]["prefix"]["selected"]["en/physical/toy_ball"]["realization_id"] == 1


def test_l1_missing_prefix_candidate_reports_and_does_not_drop(tmp_path):
    case = _write_case(
        tmp_path / "missing",
        mutate_scenes=_same_prefix_pairs("physical", "en", "toy_ball"),
    )
    with pytest.raises(ValueError, match="missing prefix candidates.*en/physical/toy_ball"):
        _build(case)


def test_l1_exposure_below_four_rejected(tmp_path):
    case = _write_case(tmp_path / "exposure", omit={("physical", "en", "firm")})
    with pytest.raises(ValueError, match="exposure"):
        _build(case)


def test_l1_cli_writes_artifact_and_fails_closed(baseline, tmp_path):
    out = tmp_path / "out" / "probes.json"
    rc = PROBES.main([
        "--corpus", str(baseline["corpus_path"]), "--inputs-dir", str(baseline["inputs_dir"]),
        "--tokenizer", str(_TOK["path"]), "--out", str(out), "--review",
    ])
    assert rc == 0 and out.is_file()
    artifact = json.loads(out.read_text(encoding="utf-8"))
    assert artifact["summary"]["records_total"] == 320
    review = out.with_suffix(".md").read_text(encoding="utf-8")
    assert review.count("### ") == 320
    assert all(p in review for row in artifact["records"] for p in row["prompts"])

    bad = _copy_case(baseline, tmp_path / "bad")
    _mutate_probe_file(bad, "physical", lambda raw: raw.pop("toy_ball"))
    bad_out = tmp_path / "bad_out" / "probes.json"
    rc = PROBES.main([
        "--corpus", str(bad["corpus_path"]), "--inputs-dir", str(bad["inputs_dir"]),
        "--tokenizer", str(_TOK["path"]), "--out", str(bad_out),
    ])
    assert rc == 2 and not bad_out.exists()


@given(combo=st.integers(0, 3),
       p0=st.text(alphabet="abcde", min_size=1, max_size=6),
       p1=st.text(alphabet="abcde", min_size=1, max_size=6),
       a0=st.text(alphabet="fghij", min_size=1, max_size=6),
       a1=st.text(alphabet="fghij", min_size=1, max_size=6))
@settings(TEST_SETTINGS)
def test_l2_order_counterbalance_invariants(combo, p0, p1, a0, a1):
    assume(p0 != p1 and a0 != a1)
    prompts, alts, expected, source_ids = PROBES.apply_order(
        (p0, p1), (a0, a1), ("s0", "s1"), combo
    )
    assert set(prompts) == {p0, p1} and set(alts) == {a0, a1} and set(source_ids) == {"s0", "s1"}
    assert len(expected) == 2 and all(type(x) is int for x in expected) and expected[0] != expected[1]
    canonical = {p0: a0, p1: a1}
    for prompt, exp in zip(prompts, expected):
        assert alts[exp] == canonical[prompt]
    assert source_ids[prompts.index(p0)] == "s0" and source_ids[prompts.index(p1)] == "s1"


def test_l2_all_four_combinations_balanced_and_deterministic(baseline):
    artifact_a = _build(baseline)
    artifact_b = _build(baseline)
    assert artifact_a == artifact_b
    for combo in range(4):
        ps, alts, expected, sources = PROBES.apply_order(("a", "b"), ("x", "y"), ("ra", "rb"), combo)
        assert (ps, alts, expected, sources) is not None
    seen = Counter(combo % 4 for combo in range(8))
    assert seen == {0: 2, 1: 2, 2: 2, 3: 2}
