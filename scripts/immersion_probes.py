"""Deterministic review-only probe bank for SPEC-IMM-1A-EVAL.

Consumes artifacts/immersion_1a/corpus.json (local review only), checks hash
freshness against configs/immersion_1a, exact training inventory and reviewed
sample preservation, then reads separately authored probes/<domain>.json
(12 families x {en,id} x [prompt_a, prompt_b]) and derives prefix controls from
complete training records. Writes artifacts/immersion_1a/probes.json with 320
balanced paired records. No model, training, scoring or prompt tuning occurs.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from slm.language_probe import split_continuation

ROOT = Path(__file__).resolve().parents[1]
REV, SCHEMA, CORPUS_SCHEMA = "immersion-probes-v1", "immersion-1a-probes-v1", "immersion-1a-corpus-v1"
STATUS = "review_only_pending_independent_review"
DOMAINS = ("physical", "sensory", "space", "quantity", "time", "actions", "transformations", "needs")
LANGS, MEASURES, OUTCOMES = ("en", "id"), ("primary", "transfer", "prefix"), ("a", "b")
TRAIN, TRANSFER = ("everyday", "food"), ("transfer_everyday", "transfer_food")
MIN_EXPOSURE, DEFAULT_JACCARD = 4, 0.60
INPUTS_DIR, TOKENIZER = ROOT / "configs" / "immersion_1a", ROOT / "data" / "processed" / "tokenizer.json"
DEFAULT_CORPUS, DEFAULT_OUT = ROOT / "artifacts" / "immersion_1a" / "corpus.json", ROOT / "artifacts" / "immersion_1a" / "probes.json"
ALTS = {
    "physical": {"en": ("firm", "soft"), "id": ("keras", "lunak")},
    "sensory": {"en": ("sweet", "sour"), "id": ("manis", "asam")},
    "space": {"en": ("inside", "outside"), "id": ("di dalam", "di luar")},
    "quantity": {"en": ("more", "less"), "id": ("lebih banyak", "lebih sedikit")},
    "time": {"en": ("first", "last"), "id": ("pertama", "terakhir")},
    "actions": {"en": ("cut", "fold"), "id": ("memotong", "melipat")},
    "transformations": {"en": ("liquid", "solid"), "id": ("cair", "padat")},
    "needs": {"en": ("hungry", "thirsty"), "id": ("lapar", "haus")},
}
BLANK_RE = re.compile(r"(_{2,}|\.\.\.|…|\[\s*(?:blank|answer)\s*\])", re.I)
INSTRUCT_RE = re.compile(r"(?:^|[.!?]\s+)(?:answer|reply|respond|choose|select|write|jawab|pilih|tulis|balas)\b", re.I)
_SAMPLE = None


def sample_mod():
    global _SAMPLE
    if _SAMPLE is None:
        path = Path(__file__).resolve().with_name("immersion_sample.py")
        spec = importlib.util.spec_from_file_location("immersion_sample_for_probes", path)
        _SAMPLE = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_SAMPLE)
    return _SAMPLE


def tokens(text):
    return sample_mod().word_tokens(text)


def norm(text):
    return sample_mod().normalize_text(text)


def has_phrase(text, phrase):
    toks, needle = tokens(text), tokens(phrase)
    return bool(needle) and any(toks[i:i + len(needle)] == needle for i in range(len(toks) - len(needle) + 1))


def boundary(tok, prompt, alt):
    """Reuse SPEC-LANG-1 split_continuation; require lossless round-trips."""
    pid, aid = split_continuation(tok, prompt, alt)
    if tok.decode(pid) != prompt or tok.decode(tuple(pid) + tuple(aid)) != f"{prompt} {alt}":
        raise ValueError("tokenizer boundary is not lossless")
    return pid, aid


def inventory(families):
    pairs, _ = sample_mod().validate_families(families)
    training, transfer = {}, {}
    for d in DOMAINS:
        if tuple(families[d]["contrast"]) != ALTS[d]["en"]:
            raise ValueError(f"{d}: families contrast differs from spec alternatives")
        training[d] = list(families[d]["everyday"]) + list(families[d]["food"])
        transfer[d] = list(families[d]["transfer_everyday"]) + list(families[d]["transfer_food"])
    return pairs, training, transfer


def fresh(corpus, fpath, indir, sdir, tokpath):
    mod = sample_mod()
    if corpus.get("schema") != CORPUS_SCHEMA:
        raise ValueError(f"unexpected corpus schema: {corpus.get('schema')!r}")
    recorded = corpus.get("inputs")
    if not isinstance(recorded, dict):
        raise ValueError("corpus inputs provenance missing")
    files = {"families": fpath, "en": indir / "en.json", "id": indir / "id.json"}
    files.update({f"scenes/{d}": sdir / f"{d}.json" for d in DOMAINS})
    scene_recs = recorded.get("scenes") if isinstance(recorded.get("scenes"), dict) else {}
    infos = {}
    for key, path in files.items():
        if not path.is_file():
            raise ValueError(f"required config not found: {path}")
        sha = mod._file_sha(path)
        rec = scene_recs.get(key.split("/")[1]) if key.startswith("scenes/") else recorded.get(key)
        if not isinstance(rec, dict) or rec.get("sha256") != sha:
            raise ValueError(f"stale corpus: {key} sha256 mismatch")
        infos[key] = {"path": mod._rel(path), "sha256": sha}
    tok, tok_sha = mod.load_locked_tokenizer(tokpath)
    lock, tok_rec = mod.LOCKED_TOKENIZER_SHA256, corpus.get("tokenizer")
    if not isinstance(tok_rec, dict) or tok_rec.get("sha256") != tok_sha or tok_rec.get("locked_sha256") != lock:
        raise ValueError("stale corpus: tokenizer sha256/lock mismatch")
    infos["tokenizer"] = {"path": mod._rel(tokpath), "sha256": tok_sha, "locked_sha256": lock,
                          "matches_locked": True, "vocab_size": tok.vocab_size}
    return tok, infos


def corpus_index(corpus, samples, pairs, families):
    recs, errors = corpus.get("records"), []
    if not isinstance(recs, list):
        raise ValueError("corpus records must be a list")
    expected = {
        f"{l}/{d}/{s}/{f}/r{r}/{o}": (l, d, s, f, r, o)
        for d in DOMAINS for s in TRAIN for f in families[d][s]
        for l in LANGS for r in range(4) for o in OUTCOMES
    }
    fields = ("language", "domain", "setting", "family_id", "realization_id", "outcome")
    by_id = {}
    for rec in recs:
        rid = rec.get("id") if isinstance(rec, dict) else None
        if rid not in expected:
            errors.append(f"unexpected record {rid!r}")
        elif rid in by_id:
            errors.append(f"duplicate record id {rid!r}")
        elif tuple(rec.get(k) for k in fields) != expected[rid]:
            errors.append(f"{rid}: metadata mismatch")
        else:
            by_id[rid] = rec
    if len(recs) != len(expected) or set(by_id) != set(expected):
        errors.append(f"corpus inventory must be exactly {len(expected)} records, got {len(recs)}")
    sample_mod().validate_inputs(samples, pairs)
    for d, s, fam in pairs:
        for lang in LANGS:
            entry = samples[lang][fam]
            for out in OUTCOMES:
                rid = f"{lang}/{d}/{s}/{fam}/r0/{out}"
                rec = by_id.get(rid)
                if rec and (rec.get("source") != "review_sample" or rec.get("text") != entry[out]
                            or rec.get("actor") != entry["actor"]):
                    errors.append(f"{rid}: reviewed sample not preserved")
    if errors:
        raise ValueError("invalid corpus inventory/sample preservation:\n  - " + "\n  - ".join(errors))
    return {(r["language"], r["domain"], r["family_id"], r["realization_id"], r["outcome"]): r for r in by_id.values()}


def exposure(index):
    counts, errors, recs = {}, [], list(index.values())
    for d in DOMAINS:
        counts[d] = {l: {} for l in LANGS}
        for lang in LANGS:
            for alt in ALTS[d][lang]:
                n = sum(r["language"] == lang and has_phrase(r["text"], alt) for r in recs)
                counts[d][lang][alt] = n
                if n < MIN_EXPOSURE:
                    errors.append(f"{d}/{lang}/{alt!r}: exposure {n} < {MIN_EXPOSURE}")
    return counts, errors


def prompt_errors(prompt, alts):
    if not isinstance(prompt, str) or not prompt or prompt != prompt.strip():
        return ["must be a non-empty trimmed string"]
    errors = []
    if "\n" in prompt or "\r" in prompt:
        errors.append("must be one line")
    if BLANK_RE.search(prompt):
        errors.append("must not contain a blank marker")
    if "?" in prompt or prompt.endswith((".", "!", "?")):
        errors.append("must be an unfinished non-question sentence")
    if INSTRUCT_RE.search(prompt):
        errors.append("must not contain embedded instructions")
    if not tokens(prompt):
        errors.append("must contain word tokens")
    errors.extend(f"direct answer echo {a!r}" for a in alts if has_phrase(prompt, a))
    return errors


def load_probes(pdir, training, transfer, tok):
    if not pdir.is_dir():
        raise ValueError(f"probes directory not found: {pdir}")
    extra = sorted(p.name for p in pdir.glob("*.json") if p.name not in {f"{d}.json" for d in DOMAINS})
    if extra:
        raise ValueError(f"unexpected probe files: {extra}")
    configs, infos, errors, seen = {}, {}, [], {}
    for d in DOMAINS:
        path = pdir / f"{d}.json"
        if not path.is_file():
            errors.append(f"missing probe file: {path.name}")
            continue
        raw = sample_mod()._load_json(path)
        infos[d] = {"path": sample_mod()._rel(path), "sha256": sample_mod()._file_sha(path)}
        ids = training[d] + transfer[d]
        if not isinstance(raw, dict):
            errors.append(f"probes/{d}.json must map family IDs to prompts")
            continue
        configs[d] = raw
        if missing := sorted(set(ids) - set(raw)):
            errors.append(f"{d}: missing family IDs {missing}")
        if extra_ids := sorted(set(raw) - set(ids)):
            errors.append(f"{d}: unexpected family IDs {extra_ids}")
        for fam in ids:
            entry = raw.get(fam)
            if not isinstance(entry, dict) or set(entry) != set(LANGS):
                errors.append(f"{d}/{fam}: must map exact keys ['en', 'id']")
                continue
            for lang in LANGS:
                where, pair, alts = f"{d}/{fam}/{lang}", entry[lang], ALTS[d][lang]
                if not isinstance(pair, list) or len(pair) != 2:
                    errors.append(f"{where}: must be [prompt_a, prompt_b]")
                    continue
                for i, prompt in enumerate(pair):
                    errors.extend(f"{where}[{i}]: {e}" for e in prompt_errors(prompt, alts))
                    if not isinstance(prompt, str):
                        continue
                    key = norm(prompt)
                    if key in seen:
                        errors.append(f"{where}[{i}]: normalized copy of {seen[key]}")
                    seen.setdefault(key, f"{where}[{i}]")
                    for alt in alts:
                        try:
                            boundary(tok, prompt, alt)
                        except ValueError as exc:
                            errors.append(f"{where}[{i}]: boundary {alt!r}: {exc}")
                if all(isinstance(p, str) and p for p in pair) and norm(pair[0]) == norm(pair[1]):
                    errors.append(f"{where}: prompts are normalized copies")
    if errors:
        raise ValueError("invalid immersion probe configs:\n  - " + "\n  - ".join(errors))
    return configs, infos


def training_match(prompt, rec_tokens):
    toks, width = tokens(prompt), len(tokens(prompt))
    return any(rec[i:i + width] == toks for rec in rec_tokens for i in range(len(rec) - width + 1))


def derive_prefix(index, lang, domain, fam, alts, tok):
    reasons = {}
    for r in range(4):
        # Editorial exclusions: the reviewed sample supplies the evidence
        # only after the answer on one or both sides. Keep it for exposure.
        if r == 0 and lang == "id" and fam in {"seat_cushion", "apple_slice", "lemonade"}:
            reasons[r] = "post-answer clue in reviewed sample"
            continue
        prompts, source_ids, ok = [], [], True
        for i, out in enumerate(OUTCOMES):
            rec = index.get((lang, domain, fam, r, out))
            if rec is None:
                ok = False
                break
            text, alt, hit = rec["text"], alts[i], None
            for m in re.finditer(r"(?<!\w)" + re.escape(alt) + r"(?!\w)", text):
                prompt = text[:m.start()].rstrip()
                if not prompt or not text.startswith(prompt + " " + alt) or any(
                    has_phrase(prompt, choice) for choice in alts
                ):
                    continue
                try:
                    pid, aid = boundary(tok, prompt, alt)
                    for other in alts:
                        boundary(tok, prompt, other)
                except ValueError:
                    continue
                full = tuple(pid) + tuple(aid)
                if tuple(tok.encode(text))[:len(full)] != full:
                    continue
                hit = (prompt, rec["id"])
                break
            if hit is None:
                ok = False
                break
            prompts.append(hit[0])
            source_ids.append(hit[1])
        if not ok:
            reasons[r] = "no exact literal continuation candidate"
        elif norm(prompts[0]) == norm(prompts[1]):
            reasons[r] = "identical pre-anchor prompts"
        else:
            return {"prompts": tuple(prompts), "source_ids": tuple(source_ids), "realization_id": r}, reasons
    return None, reasons


def apply_order(prompts, alternatives, source_ids, combo):
    opt, pr = bool(combo & 1), bool(combo & 2)
    out_alts = alternatives[::-1] if opt else alternatives
    out_prompts = prompts[::-1] if pr else prompts
    base = 1 if opt else 0
    expected, src = [base, 1 - base], list(source_ids)
    if pr:
        expected, src = expected[::-1], src[::-1]
    return out_prompts, out_alts, expected, src


def near_flags(records, threshold):
    entries = [(r, i, tokens(p)) for r in records for i, p in enumerate(r["prompts"])]
    flags = []
    for (ra, ia, ta), (rb, ib, tb) in combinations(entries, 2):
        if ra["language"] != rb["language"] or ra["id"] == rb["id"]:
            continue
        score = sample_mod().token_jaccard(ta, tb)
        if score >= threshold:
            flags.append({"kind": "near_wording", "severity": "warning", "language": ra["language"],
                          "record_ids": [ra["id"], rb["id"]], "prompt_ids": [f"{ra['id']}#p{ia}", f"{rb['id']}#p{ib}"],
                          "measures": [ra["measure"], rb["measure"]], "jaccard": round(score, 4)})
    return flags


def validate_bank(records, index, training, transfer, tok):
    expected_ids = {f"{kind}/{l}/{d}/{fam}" for d in DOMAINS for l in LANGS
                    for kind, fams in (("primary", training[d]), ("prefix", training[d]), ("transfer", transfer[d]))
                    for fam in fams}
    errors, by_id = [], {r["id"]: r for r in records}
    if len(by_id) != len(records) or set(by_id) != expected_ids:
        errors.append(f"record partition membership/IDs mismatch: got {len(records)} records")
    corpus_ids, seen, p_lens, a_lens = {r["id"]: r for r in index.values()}, {}, {l: [] for l in LANGS}, {l: [] for l in LANGS}
    for rid, rec in by_id.items():
        lang, domain, measure = rec["language"], rec["domain"], rec["measure"]
        alts, prompts, expected, src = ALTS[domain][lang], rec["prompts"], rec["expected"], rec["source_ids"]
        if tuple(rec["alternatives"]) not in (alts, alts[::-1]):
            errors.append(f"{rid}: alternatives do not match domain pair")
        if len(prompts) != 2 or norm(prompts[0]) == norm(prompts[1]):
            errors.append(f"{rid}: prompts must be two distinct strings")
        for prompt in prompts:
            key = norm(prompt)
            if key in seen:
                errors.append(f"{rid}: normalized prompt duplicates {seen[key]}")
            seen[key] = rid
        if (not isinstance(expected, list) or len(expected) != 2
                or any(type(x) is not int or x not in (0, 1) for x in expected) or expected[0] == expected[1]):
            errors.append(f"{rid}: expected must be two reversed int indices")
        if measure == "prefix":
            if len(src) != 2 or len(set(src)) != 2 or any(s not in corpus_ids for s in src):
                errors.append(f"{rid}: prefix requires two valid source_ids")
            else:
                srecs = [corpus_ids[s] for s in src]
                meta = {(x["language"], x["domain"], x["family_id"], x["realization_id"]) for x in srecs}
                if meta != {(lang, domain, rec["family_id"], rec["source_realization"])} or {x["outcome"] for x in srecs} != {"a", "b"}:
                    errors.append(f"{rid}: prefix source_ids must be same realization/outcomes a,b")
                elif len(expected) == 2 and all(type(x) is int and x in (0, 1) for x in expected):
                    for prompt, exp, source in zip(prompts, expected, src):
                        if not corpus_ids[source]["text"].startswith(prompt + " " + rec["alternatives"][exp]):
                            errors.append(f"{rid}: prefix continuation mismatch for {source}")
        elif src:
            errors.append(f"{rid}: source_ids only allowed for prefix")
        for prompt in prompts:
            for alt in rec["alternatives"]:
                try:
                    pid, aid = boundary(tok, prompt, alt)
                    p_lens[lang].append(len(pid))
                    a_lens[lang].append(len(aid))
                except ValueError as exc:
                    errors.append(f"{rid}: boundary {alt!r}: {exc}")
    balance = {}
    for d in DOMAINS:
        balance[d] = {}
        for lang in LANGS:
            balance[d][lang] = {}
            for m in MEASURES:
                cell = [r for r in by_id.values() if (r["domain"], r["language"], r["measure"]) == (d, lang, m)]
                counts = Counter(f"opt{int(r['option_swapped'])}_prompt{int(r['prompt_swapped'])}" for r in cell)
                if cell and (len(counts) != 4 or max(counts.values()) - min(counts.values()) > 1):
                    errors.append(f"{d}/{lang}/{m}: option/prompt order unbalanced {dict(counts)}")
                balance[d][lang][m] = {f"opt{o}_prompt{p}": counts.get(f"opt{o}_prompt{p}", 0) for o in (0, 1) for p in (0, 1)}
    if errors:
        raise ValueError("invalid probe bank:\n  - " + "\n  - ".join(errors))
    stat = lambda v: {"min": min(v), "max": max(v)} if v else {"min": 0, "max": 0}
    return {"balance": balance, "token_boundaries": {
        "checks": sum(len(p_lens[l]) for l in LANGS), "lossless": True,
        "prompt_tokens": {l: stat(p_lens[l]) for l in LANGS}, "alternative_tokens": {l: stat(a_lens[l]) for l in LANGS}}}


def build_probes(*, corpus_path, families_path, inputs_dir, scenes_dir, probes_dir, tokenizer_path,
                 jaccard_threshold=DEFAULT_JACCARD):
    if not 0.0 < jaccard_threshold <= 1.0:
        raise ValueError("jaccard_threshold must be in (0, 1]")
    mod = sample_mod()
    corpus_path = Path(corpus_path)
    corpus = mod._load_json(corpus_path)
    families = mod._load_json(Path(families_path))
    pairs, training, transfer = inventory(families)
    tok, fresh_infos = fresh(corpus, Path(families_path), Path(inputs_dir), Path(scenes_dir), Path(tokenizer_path))
    samples = {l: mod._load_json(Path(inputs_dir) / f"{l}.json") for l in LANGS}
    index = corpus_index(corpus, samples, pairs, families)
    expo, expo_errors = exposure(index)
    if expo_errors:
        raise ValueError("insufficient alternative exposure:\n  - " + "\n  - ".join(expo_errors))
    configs, probe_infos = load_probes(Path(probes_dir), training, transfer, tok)
    train_toks = {l: [tokens(r["text"]) for r in index.values() if r["language"] == l] for l in LANGS}
    matches = [f"{d}/{fam}/{l}[{i}]" for d in DOMAINS for fam in training[d] + transfer[d]
               for l in LANGS for i, p in enumerate(configs[d][fam][l]) if training_match(p, train_toks[l])]
    if matches:
        raise ValueError("prompts match training text outside prefix control: " + ", ".join(matches[:8]))
    prefix_items, prefix_selected, missing = {}, {}, []
    for d in DOMAINS:
        for l in LANGS:
            for fam in training[d]:
                derived, reasons = derive_prefix(index, l, d, fam, ALTS[d][l], tok)
                key = f"{l}/{d}/{fam}"
                if derived is None:
                    missing.append({"key": key, "reasons": reasons})
                else:
                    prefix_items[d, l, fam] = derived
                    prefix_selected[key] = {"realization_id": derived["realization_id"], "source_ids": list(derived["source_ids"])}
    if missing:
        raise ValueError(f"missing prefix candidates (no substitution or silent drop): {[m['key'] for m in missing]}; details {missing[:3]}")
    records = []
    for d in DOMAINS:
        for m in MEASURES:
            for l in LANGS:
                fams = training[d] if m != "transfer" else transfer[d]
                for cell_i, fam in enumerate(fams):
                    if m == "prefix":
                        item = prefix_items[d, l, fam]
                        prompts, source_ids, realization = item["prompts"], item["source_ids"], item["realization_id"]
                    else:
                        prompts, source_ids, realization = tuple(configs[d][fam][l]), (), None
                    combo = cell_i % 4
                    ps, alts, expected, ordered_sources = apply_order(prompts, ALTS[d][l], source_ids, combo)
                    records.append({"id": f"{m}/{l}/{d}/{fam}", "family_id": fam, "domain": d, "measure": m, "language": l,
                                    "prompts": list(ps), "alternatives": list(alts), "expected": expected,
                                    "source_ids": ordered_sources, "source_realization": realization,
                                    "option_swapped": bool(combo & 1), "prompt_swapped": bool(combo & 2)})
    checked = validate_bank(records, index, training, transfer, tok)
    vocab = {l: {w for r in index.values() if r["language"] == l for w in tokens(r["text"])} for l in LANGS}
    unseen_flags, unseen_forms = [], {l: {m: {"items": 0, "words": set()} for m in MEASURES} for l in LANGS}
    for rec in records:
        words = sorted({w for p in rec["prompts"] for w in tokens(p)} - vocab[rec["language"]])
        rec["unseen_words"] = words
        if words:
            unseen_flags.append({"kind": "unseen_words", "severity": "warning", "record_id": rec["id"],
                                 "language": rec["language"], "domain": rec["domain"], "measure": rec["measure"], "words": words})
            bucket = unseen_forms[rec["language"]][rec["measure"]]
            bucket["items"] += 1
            bucket["words"].update(words)
    near = near_flags(records, jaccard_threshold)
    unseen_summary = {l: {m: {"items": unseen_forms[l][m]["items"], "word_forms": sorted(unseen_forms[l][m]["words"])}
                          for m in MEASURES} for l in LANGS}
    corpus_sha = mod._file_sha(corpus_path)
    summary = {
        "records_total": len(records), "prompts_total": sum(len(r["prompts"]) for r in records),
        "records_by_measure": {m: sum(r["measure"] == m for r in records) for m in MEASURES},
        "records_by_language": {l: sum(r["language"] == l for r in records) for l in LANGS},
        "records_by_domain": {d: sum(r["domain"] == d for r in records) for d in DOMAINS},
        "exposure": expo, "min_exposure": MIN_EXPOSURE,
        "prefix": {"selected": prefix_selected, "missing": []},
        "balance": checked["balance"], "token_boundaries": checked["token_boundaries"],
        "unseen_words": {"items": len(unseen_flags), "by_language": {l: sum(f["language"] == l for f in unseen_flags) for l in LANGS},
                         "by_language_measure": unseen_summary},
        "near_wording": {"count": len(near), "by_language": {l: sum(f["language"] == l for f in near) for l in LANGS},
                         "by_measure_pair": dict(Counter("+".join(sorted(f["measures"])) for f in near)),
                         "by_language_measure_pair": {l: dict(Counter("+".join(sorted(f["measures"])) for f in near
                                                                     if f["language"] == l)) for l in LANGS}},
        "flag_counts": {"near_wording": len(near), "unseen_words": len(unseen_flags)},
    }
    return {
        "schema": SCHEMA, "status": STATUS,
        "notice": "Deterministic review-only probe bank; independent human review required; no training or scoring here.",
        "provenance": {
            "generator_revision": REV,
            "origin": "configs/immersion_1a/probes/*.json authored separately; prefix prompts derived from complete training records",
            "rights": "project-authored drafts; internal review pending editorial/rights review",
            "permitted_use": "human review only; not approved for training, evaluation, or redistribution",
            "corpus_sha256": corpus_sha, "tokenizer_sha256": fresh_infos["tokenizer"]["sha256"],
            "corpus_generator_revision": corpus.get("provenance", {}).get("generator_revision"),
        },
        "inputs": {"corpus": {"path": mod._rel(corpus_path), "sha256": corpus_sha},
                   "families": fresh_infos["families"], "en": fresh_infos["en"], "id": fresh_infos["id"],
                   "scenes": {d: fresh_infos[f"scenes/{d}"] for d in DOMAINS}, "probes": probe_infos,
                   "tokenizer": fresh_infos["tokenizer"]},
        "settings": {"jaccard_threshold": jaccard_threshold, "min_exposure": MIN_EXPOSURE,
                     "measures": list(MEASURES), "languages": list(LANGS)},
        "summary": summary, "flags": near + unseen_flags, "records": records,
    }


def review_text(bank):
    """Present cues without the expected answer first; keep assessment data local."""
    lines = ["# Stage 1A assessment review", "",
             "Read both prompts before opening the key. Can either answer fit both scenes?",
             "Report ambiguous items by ID. Prefixes test recall only, not generalization.", ""]
    related = {}
    for flag in bank["flags"]:
        if flag["kind"] == "near_wording":
            a, b = flag["record_ids"]
            related.setdefault(a, set()).add(b)
            related.setdefault(b, set()).add(a)
    for measure in MEASURES:
        lines.extend([f"## {measure.title()}", ""])
        for row in bank["records"]:
            if row["measure"] != measure:
                continue
            key = row["id"]
            choices = row["alternatives"]
            answers = " / ".join(choices[i] for i in row["expected"])
            lines.extend([f"### {key}", "", "Choices: " + " / ".join(choices), "",
                          *(f"{i}. {p} …" for i, p in enumerate(row["prompts"], 1)), "",
                          f"<details><summary>Answer key</summary>{answers}</details>", ""])
            if row["unseen_words"]:
                lines.extend(["Unseen forms: " + ", ".join(row["unseen_words"]), ""])
            if key in related:
                lines.extend(["Similar wording: " + ", ".join(sorted(related[key])), ""])
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Build the SPEC-IMM-1A-EVAL review probe bank (review only).")
    p.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    p.add_argument("--inputs-dir", type=Path, default=INPUTS_DIR)
    p.add_argument("--scenes-dir", type=Path, default=None)
    p.add_argument("--probes-dir", type=Path, default=None)
    p.add_argument("--families", type=Path, default=None)
    p.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--review", action="store_true", help="Also write a sibling .md review")
    p.add_argument("--jaccard-threshold", type=float, default=DEFAULT_JACCARD)
    args = p.parse_args(argv)
    try:
        artifact = build_probes(corpus_path=args.corpus, families_path=args.families or args.inputs_dir / "families.json",
                                inputs_dir=args.inputs_dir, scenes_dir=args.scenes_dir or args.inputs_dir / "scenes",
                                probes_dir=args.probes_dir or args.inputs_dir / "probes",
                                tokenizer_path=args.tokenizer, jaccard_threshold=args.jaccard_threshold)
        out = Path(args.out)
        if args.review and out.suffix == ".md":
            raise ValueError("assessment JSON and review paths must differ")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.review:
            out.with_suffix(".md").write_text(review_text(artifact), encoding="utf-8")
    except (ValueError, OSError) as exc:
        print(f"immersion_probes: error: {exc}", file=sys.stderr)
        return 2
    s = artifact["summary"]
    print(f"wrote {args.out}")
    print(f"probes: {s['records_total']} records, flags={s['flag_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
