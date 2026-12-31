"""SPEC-IMM-IDENTITY-ROLES: can the selector change roles on frozen CURRIC endpoints?

Four conditions on the same neither-shared name pairs and first value pair:
1. frame0: first Stage-1 frame (positive control, same as SPEC-IMM-IDENTITY).
2. repeat: identical statement, query repeats the statement verb.
3. same_direction: reciprocal transfer evidence and query in the same direction.
4. reverse_direction: identical transfer evidence, query in the opposite direction.

A failure on same_direction precludes attributing reverse_direction failures
specifically to role reversal. Perfect transfer scores could still reflect a
same-verb versus different-verb shortcut.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import batched, permutations, product
import json
import re

import torch

import identity_check
import immersion_curriculum_binding as curr
from immersion_open_binding import OPEN_ACTOR_FRAMES
import query_probes as probes
import query_routing as routing
import reciprocal_roles

VALUES = identity_check.VALUES
CONDITIONS = ("frame0", "repeat", "same_direction", "reverse_direction")
TRANSFER = ("same_direction", "reverse_direction")
DIRECTION_NAMES = {0: "gives", 1: "gets"}
DIRECTIONS = (0, 1)


@dataclass(frozen=True)
class Case:
    condition: str
    pair: tuple[str, str]
    order: tuple[str, str]
    values: tuple[str, str]
    direction: int | None
    query_direction: int | None
    query_actor: str
    evidence: str
    query_text: str
    prompt: str
    answer: str
    foil: str


@dataclass(frozen=True)
class Group:
    condition: str
    pair: tuple[str, str]
    direction: int | None
    rows: tuple[probes.Row, ...]


def _repeat_verb(statement: str) -> str:
    verb = statement.split("{x}")[0].format(a="").strip()
    assert verb and " " not in verb, statement
    return verb


def _transfer_clause(lang: str, direction: int, actor: str, value: str, other: str) -> str:
    verb, prep = reciprocal_roles.FRAMES[lang][direction]
    return f"{actor} {verb} {value} {prep} {other}."


def render(lang: str, pair: tuple[str, str]) -> dict[str, list[tuple[int | None, tuple[Case, ...]]]]:
    """Pure EN/ID renderings for one ordered name pair and its first value pair."""
    assert lang in VALUES and lang in reciprocal_roles.FRAMES
    pair = tuple(pair)
    assert len(pair) == 2 and pair[0] != pair[1]
    values = tuple(VALUES[lang][0])
    assert len(values) == 2 and values[0] != values[1]
    out: dict[str, list[tuple[int | None, tuple[Case, ...]]]] = {
        condition: [] for condition in CONDITIONS
    }

    statement, query = curr.TRAIN_OBJ_FRAMES[lang][0]
    repeat_query = "{a} " + _repeat_verb(statement)
    for condition, query_template in (("frame0", query), ("repeat", repeat_query)):
        cases = []
        for order, assignment in product(permutations(pair), permutations(values)):
            a, b = order
            x, y = assignment
            evidence = f"{statement.format(a=a, x=x)} {statement.format(a=b, x=y)}"
            for query_actor, answer, foil in ((a, x, y), (b, y, x)):
                query_text = query_template.format(a=query_actor)
                cases.append(Case(
                    condition=condition, pair=pair, order=order, values=assignment,
                    direction=None, query_direction=None, query_actor=query_actor,
                    evidence=evidence, query_text=query_text,
                    prompt=f"{evidence} {query_text}", answer=answer, foil=foil,
                ))
        assert len(cases) == 8
        out[condition].append((None, tuple(cases)))

    for condition, reverse in (("same_direction", False), ("reverse_direction", True)):
        for direction in DIRECTIONS:
            query_direction = 1 - direction if reverse else direction
            query_verb = reciprocal_roles.FRAMES[lang][query_direction][0]
            cases = []
            for order, assignment in product(permutations(pair), permutations(values)):
                names = order
                vals = assignment
                evidence = " ".join(
                    _transfer_clause(lang, direction, names[i], vals[i], names[1 - i])
                    for i in (0, 1)
                )
                for subject in (0, 1):
                    query_actor = names[subject]
                    source = subject if query_direction == direction else 1 - subject
                    answer, foil = vals[source], vals[1 - source]
                    query_text = f"{query_actor} {query_verb}"
                    cases.append(Case(
                        condition=condition, pair=pair, order=order, values=assignment,
                        direction=direction, query_direction=query_direction,
                        query_actor=query_actor, evidence=evidence,
                        query_text=query_text, prompt=f"{evidence} {query_text}",
                        answer=answer, foil=foil,
                    ))
            assert len(cases) == 8
            out[condition].append((direction, tuple(cases)))
    return out


def _validate_renderings(lang: str, pair: tuple[str, str], rendered) -> None:
    values = tuple(VALUES[lang][0])
    for condition in CONDITIONS:
        expected_groups = 1 if condition in ("frame0", "repeat") else 2
        assert len(rendered[condition]) == expected_groups
        for direction, cases in rendered[condition]:
            assert len(cases) == 8
            assert Counter(c.query_actor for c in cases) == Counter({pair[0]: 4, pair[1]: 4})
            assert Counter(c.answer for c in cases) == Counter({values[0]: 4, values[1]: 4})
            for case in cases:
                assert case.pair == pair and case.condition == condition
                assert case.direction == direction
                assert case.query_actor in pair
                assert {case.answer, case.foil} == set(values)
                assert case.answer != case.foil
                assert case.prompt == f"{case.evidence} {case.query_text}"
                assert case.query_text.startswith(case.query_actor + " ")
                for name in pair:
                    assert re.search(rf"\b{re.escape(name)}\b", case.prompt)
            for c1, c2 in batched(cases, 2):
                assert c1.order == c2.order and c1.values == c2.values
                assert c1.evidence == c2.evidence and c1.prompt != c2.prompt
                assert (c1.query_actor, c2.query_actor) == (c1.order[0], c1.order[1])
                assert (c1.answer, c1.foil) == (c2.foil, c2.answer)

    frame = {(c.order, c.values, c.query_actor): c for c in rendered["frame0"][0][1]}
    repeat = {(c.order, c.values, c.query_actor): c for c in rendered["repeat"][0][1]}
    assert set(frame) == set(repeat)
    for key, case in frame.items():
        other = repeat[key]
        assert case.evidence == other.evidence
        assert (case.answer, case.foil) == (other.answer, other.foil)

    same = [c for _, cases in rendered["same_direction"] for c in cases]
    reverse = [c for _, cases in rendered["reverse_direction"] for c in cases]
    same_idx = {(c.direction, c.order, c.values, c.query_actor): c for c in same}
    reverse_idx = {(c.direction, c.order, c.values, c.query_actor): c for c in reverse}
    assert set(same_idx) == set(reverse_idx)
    for key, case in same_idx.items():
        other = reverse_idx[key]
        assert case.evidence == other.evidence
        assert case.query_direction != other.query_direction
        assert (case.answer, case.foil) == (other.foil, other.answer)

    same_q = {(c.query_direction, c.order, c.values, c.query_actor): c for c in same}
    reverse_q = {(c.query_direction, c.order, c.values, c.query_actor): c for c in reverse}
    assert set(same_q) == set(reverse_q)
    for key, case in same_q.items():
        other = reverse_q[key]
        assert case.query_text == other.query_text
        assert case.direction != other.direction
        assert (case.answer, case.foil) == (other.foil, other.answer)


def _clauses(lang: str, condition: str, order: tuple[str, str],
             assignment: tuple[str, str], direction: int | None):
    a, b = order
    x, y = assignment
    if condition in ("frame0", "repeat"):
        statement, _ = curr.TRAIN_OBJ_FRAMES[lang][0]
        clause1 = statement.format(a=a, x=x)
        clause2 = statement.format(a=b, x=y)
        prefix1 = probes._prefix_before_value(statement, a)
        prefix2 = f"{clause1} {probes._prefix_before_value(statement, b)}"
    else:
        assert direction in DIRECTIONS
        verb, prep = reciprocal_roles.FRAMES[lang][direction]
        clause1 = f"{a} {verb} {x} {prep} {b}."
        clause2 = f"{b} {verb} {y} {prep} {a}."
        prefix1 = f"{a} {verb}"
        prefix2 = f"{clause1} {b} {verb}"
    return clause1, clause2, prefix1, prefix2


def _encode_row(tok, case: Case, clause1: str, prefix1: str, prefix2: str,
                query_suffix: str) -> probes.Row:
    prompt, ids, q_start, q_ids = probes._encode_prompt(
        tok, case.evidence, case.query_text)
    assert prompt == case.prompt
    first = tuple(tok.encode(clause1))
    assert ids[1:1 + len(first)] == first
    probes._check_actor(tok, ids, 1, case.order[0], lead=False)
    probes._check_actor(tok, ids, 1 + len(first), case.order[1], lead=True)
    probes._check_actor(tok, ids, q_start, case.query_actor, lead=True)
    assert tok.decode(q_ids[2:]) == " " + query_suffix
    pos1, tok1 = probes._slot(tok, ids, prefix1, case.values[0])
    pos2, tok2 = probes._slot(tok, ids, prefix2, case.values[1])
    assert pos1 != pos2 and tok1 != tok2
    if case.answer == case.values[0]:
        assert case.foil == case.values[1]
        pos, target, other, foil = pos1, tok1, pos2, tok2
    else:
        assert case.answer == case.values[1] and case.foil == case.values[0]
        pos, target, other, foil = pos2, tok2, pos1, tok1
    assert pos < q_start and other < q_start and pos != other
    assert ids[pos] == target and ids[other] == foil
    assert tok.decode([target]) == " " + case.answer
    assert tok.decode([foil]) == " " + case.foil
    assert len(ids) <= 256
    return probes.Row(
        ids=ids, target=target, foil=foil, pos=pos, other=other,
        original=case.query_actor == case.order[0], query_start=q_start,
    )


def _encode_group(tok, lang: str, condition: str, pair: tuple[str, str],
                  direction: int | None, cases: tuple[Case, ...]) -> Group:
    rows = []
    for c1, c2 in batched(cases, 2):
        assert c1.order == c2.order and c1.values == c2.values
        assert c1.evidence == c2.evidence
        assert (c1.query_actor, c2.query_actor) == (c1.order[0], c1.order[1])
        query_suffix = c1.query_text[len(c1.query_actor) + 1:]
        assert query_suffix
        assert c1.query_text == f"{c1.query_actor} {query_suffix}"
        assert c2.query_text == f"{c2.query_actor} {query_suffix}"
        clause1, _, prefix1, prefix2 = _clauses(
            lang, condition, c1.order, c1.values, direction)
        r1 = _encode_row(tok, c1, clause1, prefix1, prefix2, query_suffix)
        r2 = _encode_row(tok, c2, clause1, prefix1, prefix2, query_suffix)
        assert r1.query_start == r2.query_start
        probes._check_pair(tok, r1, r2, r1.query_start,
                           c1.order[0], c1.order[1], query_suffix)
        rows.extend((r1, r2))
    assert len(rows) == 8
    return Group(condition=condition, pair=pair, direction=direction, rows=tuple(rows))


def build(base, tok, lang: str, pools, labels) -> dict[str, list[Group]]:
    """Build and L3-validate all four condition banks for one language."""
    assert lang in VALUES
    labels = [tuple(square) for square in labels]
    assert 0 < len(labels) <= 16
    pairs = []
    for square in labels:
        assert len(square) == 4 and len(set(square)) == 4
        pairs.extend(identity_check.pairings(square)["neither"])
    assert all(len(pair) == 2 and pair[0] != pair[1] for pair in pairs)
    assert len(set(pairs)) == len(pairs)
    names = {name for pair in pairs for name in pair}
    assert len(names) == 4 * len(labels)

    background = {
        word.lower() for row in base for word in re.findall(r"[A-Za-z]+", row["text"])
    }
    actors = {
        actor.lower()
        for buckets in pools["actor_buckets"].values()
        for bucket in buckets.values() for actor in bucket
    }
    for name in names:
        assert name.lower() not in background, name
        assert name.lower() not in actors, name

    values = tuple(VALUES[lang][0])
    assert len(values) == 2 and values[0] != values[1]
    assert all(value in pools["open_targets"][lang]
               for pair in VALUES[lang] for value in pair)

    open_templates = {
        template for frames in OPEN_ACTOR_FRAMES[lang] for template in frames
    }
    for verb, prep in reciprocal_roles.FRAMES[lang]:
        assert f"{{a}} {verb} {{x}} {prep} {{b}}." not in open_templates
        assert f"{{a}} {verb}" not in open_templates

    known = {tok.bos_id}
    for row in base:
        known.update(tok.encode(row["text"]))
    special = {tok.bos_id, tok.pad_id, tok.eos_id}

    banks: dict[str, list[Group]] = {condition: [] for condition in CONDITIONS}
    prompts: set[str] = set()
    id_rows: set[tuple[int, ...]] = set()
    for pair in pairs:
        rendered = render(lang, pair)
        _validate_renderings(lang, pair, rendered)
        for condition in CONDITIONS:
            for direction, cases in rendered[condition]:
                group = _encode_group(tok, lang, condition, pair, direction, cases)
                for row in group.rows:
                    assert row.ids[0] == tok.bos_id
                    assert not special.difference({tok.bos_id}).intersection(row.ids)
                    assert set(row.ids) <= known
                    assert row.ids not in id_rows
                    id_rows.add(row.ids)
                for case in cases:
                    assert case.prompt not in prompts
                    prompts.add(case.prompt)
                banks[condition].append(group)

    expected_rows = 48 * len(pairs)
    assert sum(len(g.rows) for group in banks.values() for g in group) == expected_rows
    return banks


def row_flags(logits, target, foil):
    """Strict forced and unrestricted top-1 flags per row; ties fail top-1."""
    idx = torch.arange(len(target))
    forced = logits[idx, target] > logits[idx, foil]
    best, second = logits.topk(2).values.T
    top1 = (logits[idx, target] == best) & (best > second)
    return forced.tolist(), top1.tolist()


@torch.inference_mode()
def predict(model, rows) -> dict[tuple[int, ...], tuple[bool, bool]]:
    """Grouped-by-length CPU forward; retain only per-row booleans, not logits."""
    assert rows
    out = {}
    for batch in routing.batches(rows):
        x = torch.tensor([row.ids for row in batch], dtype=torch.long)
        logits = model(x)[:, -1]
        assert torch.isfinite(logits).all()
        target = torch.tensor([row.target for row in batch], dtype=torch.long)
        foil = torch.tensor([row.foil for row in batch], dtype=torch.long)
        forced, top1 = row_flags(logits, target, foil)
        for row, hit, best in zip(batch, forced, top1, strict=True):
            assert row.ids not in out
            out[row.ids] = (bool(hit), bool(best))
    assert len(out) == len(rows)
    return out


def summarize(groups, predicted) -> Counter:
    stats = Counter()
    for group in groups:
        assert len(group.rows) == 8
        flags = [predicted[row.ids] for row in group.rows]
        forced = [flag[0] for flag in flags]
        top1 = [flag[1] for flag in flags]
        stats["n"] += len(group.rows)
        stats["hits"] += sum(forced)
        stats["top1"] += sum(top1)
        stats["eight_forced"] += all(forced)
        stats["eight_top1"] += all(top1)
        if group.direction is not None:
            label = DIRECTION_NAMES[group.direction]
            stats[f"{label}_eight_forced"] += all(forced)
            stats[f"{label}_eight_top1"] += all(top1)
    return stats


def transfer_all32(groups, predicted) -> Counter:
    by_pair = defaultdict(list)
    for group in groups:
        assert group.condition in TRANSFER and group.direction in DIRECTIONS
        by_pair[group.pair].append(group)
    stats = Counter()
    for pair, pair_groups in by_pair.items():
        assert len(pair_groups) == 4
        rows = [row for group in pair_groups for row in group.rows]
        assert len(rows) == 32
        flags = [predicted[row.ids] for row in rows]
        stats["pairs"] += 1
        stats["n"] += len(rows)
        stats["hits"] += sum(flag[0] for flag in flags)
        stats["top1"] += sum(flag[1] for flag in flags)
        stats["all32_forced"] += all(flag[0] for flag in flags)
        stats["all32_top1"] += all(flag[1] for flag in flags)
    return stats


def main():
    from identity_squares import squares

    torch.set_num_threads(2)
    base, _, tok = curr.original()
    pools = curr.build_open_pools(base, tok)
    banks = {}
    for lang in VALUES:
        labels = squares(base, tok, pools, lang)
        banks[lang] = build(base, tok, lang, pools, labels)
        rows = {
            condition: sum(len(group.rows) for group in banks[lang][condition])
            for condition in CONDITIONS
        }
        print(json.dumps(dict(
            lang=lang, squares=len(labels), digest=curr.record_hash(labels), rows=rows,
        )))
    for arm in curr.ARMS:
        model, _ = routing.checkpoint(curr, arm, 8192)
        for lang, conditions in banks.items():
            groups = [group for condition in CONDITIONS for group in conditions[condition]]
            rows = [row for group in groups for row in group.rows]
            predicted = predict(model, rows)
            for condition in CONDITIONS:
                stats = summarize(conditions[condition], predicted)
                print(json.dumps(dict(
                    arm=arm, lang=lang, condition=condition, **stats,
                )))
            transfer_groups = [
                group for condition in TRANSFER for group in conditions[condition]
            ]
            stats = transfer_all32(transfer_groups, predicted)
            print(json.dumps(dict(
                arm=arm, lang=lang, condition="transfer_all32", **stats,
            )))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
