"""SPEC-IMM-MECH: paired query-routing probe banks on locked IND/RESTATEMENT evals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import immersion_induction as ind
import immersion_restatement as rst
from immersion_probes import boundary
from immersion_stage_a import read, record_hash

_FRAMES = rst.TRAIN_OBJ_FRAMES


@dataclass(frozen=True)
class Row:
    ids: tuple[int, ...]
    target: int
    foil: int
    pos: int
    other: int
    original: bool
    query_start: int


def _parse_clause(tpl: str, text: str) -> tuple[str, str]:
    before, rest = tpl.split("{a}", 1)
    mid, after = rest.split("{x}", 1)
    assert text.startswith(before) and text.endswith(after), (tpl, text)
    inner = text[len(before):len(text) - len(after)]
    actor, sep, value = inner.partition(mid)
    assert sep == mid and actor and value, (tpl, text)
    assert actor == actor.strip() and value == value.strip()
    assert " " not in actor and " " not in value, (tpl, text)
    assert tpl.format(a=actor, x=value) == text
    return actor, value


def _parse_query(tpl: str, text: str) -> tuple[str, str]:
    assert "{x}" not in tpl
    before, after = tpl.split("{a}", 1)
    assert text.startswith(before) and text.endswith(after), (tpl, text)
    actor = text[len(before):len(text) - len(after)]
    assert actor and actor == actor.strip() and " " not in actor
    assert tpl.format(a=actor) == text
    verb = after.strip()
    assert verb and after == " " + verb and " " not in verb
    return actor, verb


def _parse_prompt(prompt: str, lang: str, frame: int) -> dict[str, Any]:
    s_tpl, q_tpl = _FRAMES[lang][frame]
    assert s_tpl.startswith("{a} ") and s_tpl.endswith(".")
    assert q_tpl.startswith("{a} ")
    parts = prompt.split(". ")
    assert len(parts) == 3, prompt
    c1, c2, query = parts[0] + ".", parts[1] + ".", parts[2]
    a1, v1 = _parse_clause(s_tpl, c1)
    a2, v2 = _parse_clause(s_tpl, c2)
    qa, verb = _parse_query(q_tpl, query)
    assert a1 != a2 and v1 != v2 and qa in (a1, a2)
    assert f"{c1} {c2} {query}" == prompt
    return {"frame": frame, "c1": c1, "c2": c2, "a1": a1, "v1": v1,
            "a2": a2, "v2": v2, "qa": qa, "verb": verb}


def _match_frame(prompt: str, lang: str) -> dict[str, Any]:
    matches = []
    for frame in range(len(_FRAMES[lang])):
        try:
            matches.append(_parse_prompt(prompt, lang, frame))
        except AssertionError:
            pass
    assert len(matches) == 1, (prompt, len(matches))
    return matches[0]


def _prefix_before_value(tpl: str, actor: str) -> str:
    assert tpl.count("{x}") == 1
    head = tpl.split("{x}")[0].format(a=actor)
    assert head.endswith(" ")
    return head[:-1]


def _slot(tok: Any, ids: tuple[int, ...], prefix: str, value: str) -> tuple[int, int]:
    pre, alt = boundary(tok, prefix, value)
    assert len(alt) == 1, (prefix, value, alt)
    idx = 1 + len(pre)
    assert tok.decode(pre) == prefix
    assert ids[:idx] == (tok.bos_id, *pre), (prefix, value)
    assert idx < len(ids) and ids[idx] == alt[0], (prefix, value)
    return idx, alt[0]


def _check_actor(tok: Any, ids: tuple[int, ...], start: int, actor: str, lead: bool) -> None:
    enc = tuple(tok.encode((" " if lead else "") + actor))
    assert len(enc) == 2, (actor, enc)
    assert ids[start:start + 2] == enc, (actor, start, ids[start:start + 2], enc)


def _encode_prompt(tok: Any, evidence: str, q_text: str) -> tuple[str, tuple[int, ...], int, tuple[int, ...]]:
    prompt = f"{evidence} {q_text}"
    pre, q_ids = boundary(tok, evidence, q_text)
    ids = (tok.bos_id, *tok.encode(prompt))
    assert ids[1:1 + len(pre)] == pre and ids[1 + len(pre):] == q_ids
    assert tok.decode(ids[1:]) == prompt and tok.decode(pre) == evidence
    return prompt, ids, 1 + len(pre), q_ids


def _make_row(tok: Any, lang: str, p: dict[str, Any], query_actor: str,
              original: bool) -> tuple[Row, int]:
    s_tpl, q_tpl = _FRAMES[lang][p["frame"]]
    assert p["c1"] == s_tpl.format(a=p["a1"], x=p["v1"])
    assert p["c2"] == s_tpl.format(a=p["a2"], x=p["v2"])
    assert query_actor in (p["a1"], p["a2"])
    evidence = f"{p['c1']} {p['c2']}"
    q_text = q_tpl.format(a=query_actor)
    prompt, ids, q_start, q_ids = _encode_prompt(tok, evidence, q_text)
    assert prompt == f"{evidence} {q_text}"
    _check_actor(tok, ids, 1, p["a1"], lead=False)
    c1_tokens = tuple(tok.encode(p["c1"]))
    assert ids[1:1 + len(c1_tokens)] == c1_tokens
    _check_actor(tok, ids, 1 + len(c1_tokens), p["a2"], lead=True)
    _check_actor(tok, ids, q_start, query_actor, lead=True)
    assert tok.decode(q_ids[2:]) == " " + p["verb"]
    pos1, tok1 = _slot(tok, ids, _prefix_before_value(s_tpl, p["a1"]), p["v1"])
    pos2, tok2 = _slot(tok, ids, f"{p['c1']} {_prefix_before_value(s_tpl, p['a2'])}", p["v2"])
    assert pos1 != pos2 and tok1 != tok2 and pos1 < q_start and pos2 < q_start
    if query_actor == p["a1"]:
        pos, target, other, foil = pos1, tok1, pos2, tok2
    else:
        pos, target, other, foil = pos2, tok2, pos1, tok1
    assert len(ids) <= 256
    row = Row(ids=ids, target=target, foil=foil, pos=pos, other=other, original=original,
              query_start=q_start)
    assert row.ids[row.pos] == row.target and row.ids[row.other] == row.foil
    return row, q_start


def _check_pair(tok: Any, orig: Row, opp: Row, q_start: int,
                actor_a: str, actor_b: str, verb: str) -> None:
    assert orig.original is True and opp.original is False
    assert actor_a != actor_b and verb
    assert len(orig.ids) == len(opp.ids) <= 256
    assert orig.ids[:q_start] == opp.ids[:q_start]
    assert orig.ids[q_start + 2:] == opp.ids[q_start + 2:]
    enc_a = tuple(tok.encode(" " + actor_a))
    enc_b = tuple(tok.encode(" " + actor_b))
    assert len(enc_a) == len(enc_b) == 2
    assert orig.ids[q_start:q_start + 2] == enc_a
    assert opp.ids[q_start:q_start + 2] == enc_b
    assert orig.ids[q_start:q_start + 2] != opp.ids[q_start:q_start + 2]
    assert tok.decode(orig.ids[q_start + 2:]) == " " + verb
    assert orig.target == opp.foil and orig.foil == opp.target
    assert orig.pos == opp.other and orig.other == opp.pos
    assert orig.target != orig.foil and orig.pos != orig.other
    assert orig.ids[orig.pos] == orig.target and orig.ids[orig.other] == orig.foil
    assert opp.ids[opp.pos] == opp.target and opp.ids[opp.other] == opp.foil
    assert orig.pos < q_start and orig.other < q_start


def _parse_ind_set(
    item: dict[str, Any], lang: str, set_index: int
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], int, list[str]]:
    assert item["language"] == lang
    assert item["id"] == f"{lang}/unseen_2tok/{set_index:02d}"
    alts = item["alternatives"]
    assert len(alts) == 2 and alts[0] != alts[1]
    frame = set_index % len(_FRAMES[lang])
    parsed = []
    for row in item["rows"]:
        p = _parse_prompt(row["prompt"], lang, frame)
        assert {p["v1"], p["v2"]} == set(alts)
        ans = p["v1"] if p["qa"] == p["a1"] else p["v2"]
        other = p["v2"] if p["qa"] == p["a1"] else p["v1"]
        assert ans == alts[row["key"]] and other == alts[1 - row["key"]]
        parsed.append((row, p))
    assert len(parsed) == 4
    assert {row["mention_order"] for row, _ in parsed} == {0, 1}
    assert len({p["qa"] for _, p in parsed}) == 1
    assert len({p["verb"] for _, p in parsed}) == 1
    orders = {(p["a1"], p["a2"]) for _, p in parsed}
    assert len(orders) == 2
    assert len({(p["a1"], p["a2"], p["v1"], p["v2"]) for _, p in parsed}) == 4
    for order in orders:
        group = [p for _, p in parsed if (p["a1"], p["a2"]) == order]
        assert len(group) == 2
        assert group[0]["v1"] == group[1]["v2"] and group[0]["v2"] == group[1]["v1"]
    return parsed, frame, alts


def _ind_bank(tok: Any, sets: list[dict[str, Any]], lang: str) -> list[Row]:
    out: list[Row] = []
    for set_index, item in enumerate(sets):
        parsed, _, _ = _parse_ind_set(item, lang, set_index)
        for row, p in parsed:
            orig, q_start = _make_row(tok, lang, p, p["qa"], True)
            assert tok.decode(orig.ids[1:]) == row["prompt"]
            other = p["a2"] if p["qa"] == p["a1"] else p["a1"]
            opp, q_start2 = _make_row(tok, lang, p, other, False)
            assert q_start2 == q_start
            _check_pair(tok, orig, opp, q_start, p["qa"], other, p["verb"])
            out.extend([orig, opp])
    assert len(out) == 128
    return out


def _values_bank(tok: Any, sets: list[dict[str, Any]], lang: str) -> list[Row]:
    out: list[Row] = []
    for set_index, item in enumerate(sets):
        parsed, frame, alts = _parse_ind_set(item, lang, set_index)
        repl = rst.EVAL_OBJECTS[lang][set_index % 4]
        assert len(repl) == 2 and repl[0] != repl[1]
        mapping = {alts[0]: repl[0], alts[1]: repl[1]}
        s_tpl, _ = _FRAMES[lang][frame]
        for _, p in parsed:
            v1, v2 = mapping[p["v1"]], mapping[p["v2"]]
            assert v1 != v2
            pv = dict(p, v1=v1, v2=v2,
                      c1=s_tpl.format(a=p["a1"], x=v1),
                      c2=s_tpl.format(a=p["a2"], x=v2))
            orig, q_start = _make_row(tok, lang, pv, pv["qa"], True)
            other = pv["a2"] if pv["qa"] == pv["a1"] else pv["a1"]
            opp, q_start2 = _make_row(tok, lang, pv, other, False)
            assert q_start2 == q_start
            _check_pair(tok, orig, opp, q_start, pv["qa"], other, pv["verb"])
            out.extend([orig, opp])
    assert len(out) == 128
    return out


def _both_bank(tok: Any, eval_sets: list[dict[str, Any]], lang: str) -> list[Row]:
    items = [s for s in eval_sets if s["group"] == "familiar_object" and s["language"] == lang]
    assert len(items) == 8
    out: list[Row] = []
    for item in items:
        alts = item["alternatives"]
        assert len(alts) == 2 and alts[0] != alts[1]
        assert [r["kind"] for r in item["rows"]] == ["single", "single", "first", "first", "second", "second"]
        groups: dict[tuple[Any, ...], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        for row in item["rows"]:
            if row["kind"] not in ("first", "second"):
                continue
            p = _match_frame(row["prompt"], lang)
            assert {p["v1"], p["v2"]} == set(alts)
            ans = p["v1"] if p["qa"] == p["a1"] else p["v2"]
            other = p["v2"] if p["qa"] == p["a1"] else p["v1"]
            assert ans == alts[row["key"]] and other == alts[1 - row["key"]]
            key = (p["frame"], p["a1"], p["v1"], p["a2"], p["v2"])
            groups.setdefault(key, []).append((row, p))
        assert len(groups) == 2
        for group in groups.values():
            assert len(group) == 2
            (r1, p1), (r2, p2) = group
            assert (r1["kind"], r2["kind"]) == ("first", "second")
            assert p1["verb"] == p2["verb"] and p1["qa"] != p2["qa"]
            assert (p1["frame"], p1["a1"], p1["v1"], p1["a2"], p1["v2"]) == (
                p2["frame"], p2["a1"], p2["v1"], p2["a2"], p2["v2"])
            other = p1["a2"] if p1["qa"] == p1["a1"] else p1["a1"]
            assert p2["qa"] == other
            orig, q_start = _make_row(tok, lang, p1, p1["qa"], True)
            opp, q_start2 = _make_row(tok, lang, p2, p2["qa"], False)
            assert q_start2 == q_start
            _check_pair(tok, orig, opp, q_start, p1["qa"], p2["qa"], p1["verb"])
            assert tok.decode(orig.ids[1:]) == r1["prompt"]
            assert tok.decode(opp.ids[1:]) == r2["prompt"]
            out.extend([orig, opp])
    assert len(out) == 32
    return out


def banks(base: list[dict[str, Any]], tok: Any) -> dict[tuple[str, str], list[Row]]:
    pools = ind.build_open_target_pools(base, tok, size=240)
    _, unseen_2tok, _, _ = ind.build_ind_eval_sets(pools)
    preflight = read(ind.OUT / "preflight.json")
    assert record_hash(unseen_2tok) == preflight["eval_sha256"]["unseen_2tok"]
    eval_sets = rst.build_eval_sets()
    rst_lock = read(rst.OUT / "preflight.json")
    assert record_hash(eval_sets) == rst_lock["eval_sets_sha256"]

    out: dict[tuple[str, str], list[Row]] = {}
    for lang in ("en", "id"):
        sets = [s for s in unseen_2tok if s["language"] == lang]
        assert len(sets) == 16
        out["ind", lang] = _ind_bank(tok, sets, lang)
        out["values", lang] = _values_bank(tok, sets, lang)
        out["both", lang] = _both_bank(tok, eval_sets, lang)
    assert sum(len(v) for (name, _), v in out.items() if name == "ind") == 256
    assert sum(len(v) for (name, _), v in out.items() if name == "values") == 256
    assert sum(len(v) for (name, _), v in out.items() if name == "both") == 64
    return out
