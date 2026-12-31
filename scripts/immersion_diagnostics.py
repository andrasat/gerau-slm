"""Post hoc L0 diagnostics for SPEC-IMM-1A seed 0 (questions 1, 2 and 4)."""
from __future__ import annotations
import json, math, statistics, sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from immersion_pilot import check_inputs, record_hash  # noqa: E402
from immersion_sample import word_tokens  # noqa: E402
CONFIG, ART = ROOT / "configs/immersion_1a", ROOT / "artifacts/immersion_1a"
STEPS, LANGS = ("0", "128", "256", "512"), ("en", "id")
FIELDS = ("prompts", "alternatives", "expected", "measure", "language", "domain", "family_id")
CAVEATS = ["L0 post hoc; no fitting, selection, or change to the frozen screen.",
           "One training arm cannot identify a lexical-diversity effect; halves describe this run only.",
           "Wording, language, family and domain are confounded; four families per cell differ by content.",
           "A matched multi-seed follow-up balancing lexical variation across domains is needed, not run here."]
def margins(scores, expected):
    return [float(scores[i][expected[i]]) - float(scores[i][1 - expected[i]]) for i in (0, 1)]
def variation(texts):
    sets = [set(word_tokens(t)) for t in texts]
    assert len(sets) == 4 and all(sets)
    return statistics.fmean(1.0 - len(a & b) / len(a | b) for a, b in combinations(sets, 2))
def l1_checks():
    scores, expected = [[-1.0, -2.0], [-3.5, -1.0]], [0, 1]
    m = margins(scores, expected)
    assert m == [1.0, 2.5] and sum(m) / 2 == 1.75 and [x > 0 for x in m] == [True, True]
    assert abs(variation(["a b", "a b", "b c", "c d"]) - 2 / 3) < 1e-12
def check_finite(value):
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for item in value:
            check_finite(item)
    elif isinstance(value, float):
        assert math.isfinite(value)
def load():
    lock = json.loads((CONFIG / "pilot_lock.json").read_text())
    corpus = json.loads((ART / "corpus.json").read_text())["records"]
    probes = json.loads((ART / "probes.json").read_text())["records"]
    report = json.loads((ART / "seed_0/report.json").read_text())
    check_inputs(lock, corpus, probes)
    assert record_hash(corpus) == lock["corpus_records_sha256"]
    assert record_hash(probes) == lock["probes_records_sha256"]
    assert report["spec"] == lock["spec"] and report["lock"] == lock
    return corpus, probes, report
def build_steps(probes, report):
    by_id = {p["id"]: p for p in probes}
    assert set(report["evaluations"]) == set(STEPS)
    out = {}
    for step in STEPS:
        items = report["evaluations"][step]["items"]
        assert len(items) == len(probes) and {it["id"] for it in items} == set(by_id)
        rows = []
        for it in items:
            p = by_id[it["id"]]
            assert all(it[k] == p[k] for k in FIELDS)
            assert len(it["scores"]) == 2 and all(len(s) == 2 and all(math.isfinite(x) for x in s) for s in it["scores"])
            pr = [(r["prompt"], r["expected"], r["expected_index"]) for r in it["prompt_rows"]]
            assert pr == [(p["prompts"][i], p["alternatives"][p["expected"][i]], p["expected"][i]) for i in (0, 1)]
            m = margins(it["scores"], p["expected"]); corr = [x > 0 for x in m]; shift = sum(m) / 2
            assert all(abs(m[i] - it["margins"][i]) < 1e-9 for i in (0, 1))
            assert corr == it["prompt_correct"] and all(corr) == it["both_correct"]
            assert abs(shift - it["signed_shift"]) < 1e-12 and it["unchanged_winner"] == (
                it["winners"][0] is not None and it["winners"][0] == it["winners"][1])
            rows.append({"p": p, "m": m, "corr": corr, "shift": shift, "both": all(corr),
                         "equal": it["equal_lengths"], "unchanged": it["unchanged_winner"]})
        out[int(step)] = rows
    return out
def pick(rows, measure="primary", lang=None, equal=None, domain=None):
    return [r for r in rows if r["p"]["measure"] == measure and (lang is None or r["p"]["language"] == lang)
            and (equal is None or r["equal"] == equal) and (domain is None or r["p"]["domain"] == domain)]
def cell(rows):
    mean = statistics.fmean(r["shift"] for r in rows) if rows else 0.0; both = sum(r["both"] for r in rows)
    return {"pairs": len(rows), "positive_pairs": sum(r["shift"] > 0 for r in rows), "mean_margin": mean,
            "both_correct": both, "both_rate": both / len(rows) if rows else 0.0}
def trajectory(steps, measure):
    return {str(s): {lang: {"all": cell(pick(rows, measure, lang)), "equal": cell(pick(rows, measure, lang, True))}
                     for lang in LANGS} for s, rows in steps.items()}
def unchanged_512(steps):
    out = {}
    for lang in LANGS:
        for name, eq in (("all", None), ("equal", True)):
            shifts = [r["shift"] for r in pick(steps[512], "primary", lang, eq) if r["unchanged"]]
            mean = statistics.fmean(shifts) if shifts else 0.0
            out.setdefault(lang, {})[name] = {"pairs": len(shifts), "positive_pairs": sum(x > 0 for x in shifts),
                "gt_0_1_pairs": sum(x > 0.1 for x in shifts), "mean_shift": mean,
                "mean_positive": mean > 0, "mean_gt_0_1": mean > 0.1}
    return out
def error_flow(steps):
    first = {r["p"]["id"]: r for r in steps[0]}
    out = {}
    for lang in LANGS:
        for name, eq in (("all", None), ("equal", True)):
            rows = pick(steps[512], "primary", lang, eq)
            wb = imp = nw = wr = 0; deltas = []
            for r in rows:
                prev = first[r["p"]["id"]]
                for i in (0, 1):
                    c0, c5 = prev["corr"][i], r["corr"][i]
                    if not c0 and not c5:
                        wb += 1; delta = r["m"][i] - prev["m"][i]; deltas.append(delta); imp += delta > 0
                    elif c0 and not c5: nw += 1
                    elif not c0 and c5: wr += 1
            out.setdefault(lang, {})[name] = {"prompts": 2 * len(rows), "wrong_both": wb,
                "improved_among_wrong_both": imp, "median_delta_wrong_both": statistics.median(deltas) if deltas else None,
                "new_wrong": nw, "wrong_to_right": wr}
    return out
def domain_summary(steps):
    return {str(step): {lang: {d: cell(pick(rows, "primary", lang, None, d))
            for d in sorted({r["p"]["domain"] for r in rows if r["p"]["language"] == lang})}
            for lang in LANGS} for step, rows in steps.items()}
def lexical_summary(corpus, steps):
    texts = defaultdict(list)
    for r in corpus:
        texts[r["language"], r["family_id"], r["outcome"]].append(r["text"])
    var = {(lang, fam): (variation(texts[lang, fam, "a"]) + variation(texts[lang, fam, "b"])) / 2
           for lang in LANGS for fam in sorted({r["family_id"] for r in corpus})}
    assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in var.values())
    primary512 = {(r["p"]["language"], r["p"]["family_id"]): r for r in steps[512] if r["p"]["measure"] == "primary"}
    out = {}
    for lang in LANGS:
        for domain in sorted({r["domain"] for r in corpus if r["language"] == lang}):
            fams = sorted({r["family_id"] for r in corpus if r["language"] == lang and r["domain"] == domain})
            assert len(fams) == 8
            ordered = sorted(fams, key=lambda f: (var[lang, f], f))
            def group(selected):
                rows = [primary512[lang, f] for f in selected]
                return {"families": selected, "mean_variation": statistics.fmean(var[lang, f] for f in selected),
                        "success": sum(r["both"] for r in rows), "n": len(rows),
                        "mean_shift_512": statistics.fmean(r["shift"] for r in rows)}
            out.setdefault(lang, {})[domain] = {"lower4": group(ordered[:4]), "higher4": group(ordered[4:])}
    return {"by_language_domain": out, "caveats": CAVEATS}
def main():
    l1_checks()
    corpus, probes, report = load()
    assert len(corpus) == 1024 and len(probes) == 320
    realizations = defaultdict(set)
    for r in corpus:
        realizations[r["language"], r["family_id"], r["outcome"]].add(r["realization_id"])
    assert len(realizations) == 256 and all(v == {0, 1, 2, 3} for v in realizations.values())
    def families(lang, measure=None):
        rows = corpus if measure is None else [p for p in probes if p["measure"] == measure]
        return {(r["family_id"], r["domain"]) for r in rows if r["language"] == lang}
    assert families("en") == families("id") == families("en", "primary") == families("id", "primary")
    steps = build_steps(probes, report)
    summary = {"spec": report["spec"],
        "verification": {"L1": "synthetic arithmetic and identity assertions passed",
                         "L3": "record hashes, finite values and inventories passed"},
        "primary_trajectories": trajectory(steps, "primary"),
        "prefix_trajectories": trajectory(steps, "prefix"),
        "unchanged_winner_primary_512": unchanged_512(steps),
        "error_flow_primary_0_to_512": error_flow(steps),
        "domain_primary": domain_summary(steps),
        "lexical_variation": lexical_summary(corpus, steps)}
    check_finite(summary)
    print(json.dumps(summary, indent=1, sort_keys=True, allow_nan=False))
if __name__ == "__main__":
    main()
