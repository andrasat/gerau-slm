"""SPEC-IMM-1A probe scoring (slm.immersion_score) — L1/L2 tests.

L1: exact toy-score metrics (strict reversal, constant winner, ties), token
lengths and equal-length slicing, schema/JSON output, validation errors,
option-order reversal end to end, model eval/no-grad/CPU behavior and an
independent direct forward-pass comparison.  L2: Hypothesis property for
option-order reversal invariance.  No checkpoints, training or downloads.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from slm.config import ModelConfig
from slm.immersion_score import (
    LANGS,
    MEASURES,
    _item_from_scores,
    _validate_record,
    evaluate_probes,
)
from slm.language_probe import split_continuation
from slm.model import TransformerLM
from slm.tokenizer import ByteTokenizer

TEST_SETTINGS = settings(derandomize=True, max_examples=50, deadline=None)
_BYTE_TOKENIZER = ByteTokenizer()


def _toy_record(**overrides):
    record = {
        "id": "en/physical/family_a/primary",
        "family_id": "family_a",
        "domain": "physical",
        "language": "en",
        "measure": "primary",
        "prompts": ["The cushion feels", "When pressed the cushion feels"],
        "alternatives": ["firm", "soft"],
        "expected": [0, 1],
    }
    record.update(overrides)
    return record


def _tokens(alt_lengths=((2, 2), (2, 2)), prefix_lengths=(5, 6)):
    return [
        [
            {
                "prefix_tokens": prefix_lengths[p],
                "alternative_tokens": alt_lengths[p][a],
                "full_tokens": prefix_lengths[p] + alt_lengths[p][a],
            }
            for a in range(2)
        ]
        for p in range(2)
    ]


class _TrackingModel(torch.nn.Module):
    """Deterministic CPU model recording eval mode, grad mode and device."""

    def __init__(self, vocab_size: int = 259, *, zero: bool = False) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.zero = zero
        self.config = SimpleNamespace(context_length=256)
        self.calls: list[dict[str, object]] = []
        self.register_buffer("weight", torch.zeros(1))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        self.calls.append(
            {
                "training": self.training,
                "grad_enabled": torch.is_grad_enabled(),
                "device": ids.device.type,
            }
        )
        seq = ids.shape[1]
        if self.zero:
            return torch.zeros((1, seq, self.vocab_size))
        row = torch.linspace(-1.0, 1.0, self.vocab_size)
        return row.view(1, 1, -1).expand(1, seq, -1).clone()


def _summary_records():
    return [
        _toy_record(),
        _toy_record(
            id="en/physical/family_b/primary",
            family_id="family_b",
            prompts=["The apple feels", "After stewing the apple feels"],
            alternatives=["firm", "squishy"],
            expected=[1, 0],
        ),
        _toy_record(
            id="id/sensory/family_c/transfer",
            family_id="family_c",
            domain="sensory",
            language="id",
            measure="transfer",
            prompts=["Rasa minuman itu", "Setelah dicicipi rasa minuman itu"],
            alternatives=["manis", "asam"],
            expected=[0, 1],
        ),
    ]


# ---------------------------------------------------------------------------
# L1: toy scores, constant winner, ties, token lengths
# ---------------------------------------------------------------------------


def test_l1_toy_scores_strict_reversal_constant_winner_and_ties():
    record = _validate_record(_toy_record(), 0)
    tokens = _tokens()

    both = _item_from_scores(
        record, ((-1.0, -2.0), (-2.0, -1.0)), tokens
    )
    assert both["scores"] == [[-1.0, -2.0], [-2.0, -1.0]]
    assert both["margins"] == [1.0, 1.0]
    assert both["both_correct"] is True
    assert both["prompt_correct"] == [True, True]
    assert both["correct_prompts"] == 2
    assert both["ties"] == [False, False]
    assert both["winners"] == [0, 1]
    assert both["unchanged_winner"] is False
    assert both["signed_shift"] == 1.0
    assert both["expected_alternatives"] == ["firm", "soft"]
    assert both["prompt_rows"][0]["winner_alternative"] == "firm"
    assert both["prompt_rows"][1]["winner_alternative"] == "soft"

    constant = _item_from_scores(
        record, ((-1.0, -2.0), (-1.0, -2.0)), tokens
    )
    assert constant["both_correct"] is False
    assert constant["prompt_correct"] == [True, False]
    assert constant["correct_prompts"] == 1
    assert constant["margins"] == [1.0, -1.0]
    assert constant["signed_shift"] == 0.0
    assert constant["winners"] == [0, 0]
    assert constant["unchanged_winner"] is True

    both_wrong = _item_from_scores(
        record, ((-2.0, -1.0), (-1.0, -2.0)), tokens
    )
    assert both_wrong["prompt_correct"] == [False, False]
    assert both_wrong["correct_prompts"] == 0
    assert both_wrong["winners"] == [1, 0]
    assert both_wrong["unchanged_winner"] is False

    tied = _item_from_scores(
        record, ((2.0, 2.0), (-1.0, 1.0)), tokens
    )
    assert tied["ties"] == [True, False]
    assert tied["tie_prompts"] == 1
    assert tied["has_tie"] is True
    assert tied["prompt_correct"] == [False, True]
    assert tied["margins"] == [0.0, 2.0]
    assert tied["both_correct"] is False
    assert tied["signed_shift"] == 1.0
    assert tied["winners"] == [None, 1]
    assert tied["prompt_rows"][0]["winner_alternative"] is None
    assert tied["unchanged_winner"] is False

    all_tied = _item_from_scores(
        record, ((0.0, 0.0), (0.0, 0.0)), tokens
    )
    assert all_tied["ties"] == [True, True]
    assert all_tied["both_correct"] is False
    assert all_tied["unchanged_winner"] is False
    assert all_tied["signed_shift"] == 0.0


def test_l1_token_lengths_and_equal_slice_flags():
    record = _validate_record(_toy_record(), 0)
    tokens = _tokens(alt_lengths=((3, 3), (2, 4)), prefix_lengths=(5, 7))
    item = _item_from_scores(
        record, ((-1.0, -2.0), (-2.0, -1.0)), tokens
    )
    assert item["equal_lengths"] is False
    assert item["token_lengths"] == {
        "prefix_tokens": [5, 7],
        "alternative_tokens": [[3, 3], [2, 4]],
        "full_tokens": [[8, 8], [9, 11]],
        "equal_by_prompt": [True, False],
        "equal_lengths": False,
    }
    assert item["prompt_rows"][0]["equal_lengths"] is True
    assert item["prompt_rows"][1]["equal_lengths"] is False
    assert item["prompt_rows"][1]["tokenization"][0] == {
        "alternative": "firm",
        "prefix_tokens": 7,
        "alternative_tokens": 2,
        "full_tokens": 9,
    }

    equal = _item_from_scores(
        record, ((-1.0, -2.0), (-2.0, -1.0)), _tokens()
    )
    assert equal["equal_lengths"] is True
    assert equal["token_lengths"]["equal_by_prompt"] == [True, True]


# ---------------------------------------------------------------------------
# L1: end-to-end evaluate_probes schema, summary and JSON serializability
# ---------------------------------------------------------------------------


def test_l1_evaluate_probes_schema_counts_and_summary():
    tokenizer = _BYTE_TOKENIZER
    model = _TrackingModel()
    model.train()
    records = _summary_records()
    result = evaluate_probes(model, tokenizer, records)

    assert set(result) == {"items", "summary"}
    assert json.loads(json.dumps(result)) == result
    items = result["items"]
    assert [item["id"] for item in items] == [r["id"] for r in records]
    assert model.training is True
    assert model.calls
    assert all(call["training"] is False for call in model.calls)
    assert all(call["grad_enabled"] is False for call in model.calls)
    assert all(call["device"] == "cpu" for call in model.calls)

    first = items[0]
    assert first["both_correct"] is False
    assert sum(first["prompt_correct"]) == 1
    assert first["unchanged_winner"] is True
    assert first["equal_lengths"] is True
    assert first["token_lengths"]["alternative_tokens"] == [[5, 5], [5, 5]]
    assert first["token_lengths"]["prefix_tokens"] == [
        len(tokenizer.encode(first["prompts"][0])),
        len(tokenizer.encode(first["prompts"][1])),
    ]
    for row in first["prompt_rows"]:
        for entry in row["tokenization"]:
            assert entry["full_tokens"] == (
                entry["prefix_tokens"] + entry["alternative_tokens"]
            )
            assert entry["alternative_tokens"] == len(
                tokenizer.encode(" " + entry["alternative"])
            )

    for item in items:
        assert item["prompt_rows"][0]["expected"] == item[
            "expected_alternatives"
        ][0]
        assert item["margins"] == pytest.approx(
            [
                item["scores"][0][item["expected"][0]]
                - item["scores"][0][1 - item["expected"][0]],
                item["scores"][1][item["expected"][1]]
                - item["scores"][1][1 - item["expected"][1]],
            ]
        )
        assert item["signed_shift"] == pytest.approx(
            (item["margins"][0] + item["margins"][1]) / 2.0
        )

    assert items[1]["equal_lengths"] is False  # firm vs squishy
    assert items[2]["equal_lengths"] is False  # manis vs asam
    summary = result["summary"]
    assert sum(item["both_correct"] for item in items) == sum(
        summary["by_language"][lang]["pairs_both_correct"] for lang in LANGS
    )
    assert summary["pairs_total"] == 3
    slices = summary["by_measure_language_slice"]
    assert sum(c["pairs_total"] for k, c in slices.items() if k.endswith("/all")) == 3
    assert summary["prompts_total"] == 6
    assert set(summary["by_language"]) == set(LANGS)
    assert set(summary["by_measure"]) == set(MEASURES)
    assert summary["by_language"]["en"]["pairs_total"] == 2
    assert summary["by_language"]["id"]["pairs_total"] == 1
    assert summary["by_measure"]["primary"]["pairs_total"] == 2
    assert summary["by_measure"]["transfer"]["pairs_total"] == 1
    assert summary["by_measure"]["prefix"]["pairs_total"] == 0
    assert summary["by_measure"]["prefix"]["pair_accuracy"] == 0.0
    assert summary["by_domain"]["physical"]["pairs_total"] == 2
    assert summary["by_domain"]["sensory"]["pairs_total"] == 1
    assert summary["by_equal_lengths"]["equal"]["pairs_total"] == 1
    assert summary["by_equal_lengths"]["unequal"]["pairs_total"] == 2
    assert summary["by_equal_lengths"]["equal"]["pairs_equal_lengths"] == 1
    assert summary["by_equal_lengths"]["unequal"]["pairs_equal_lengths"] == 0

    for key in ("by_language", "by_measure", "by_domain", "by_equal_lengths"):
        cells = summary[key].values()
        assert sum(cell["pairs_total"] for cell in cells) == summary["pairs_total"]
        assert sum(cell["prompts_total"] for cell in cells) == summary[
            "prompts_total"
        ]
    assert summary["pairs_both_correct"] + summary["pairs_one_correct"] + summary[
        "pairs_none_correct"
    ] == summary["pairs_total"]
    assert summary["pair_signed_shift_sum"] == pytest.approx(
        math.fsum(item["signed_shift"] for item in items)
    )


def test_l1_zero_logits_are_ties_and_eval_mode_restored():
    model = _TrackingModel(zero=True)
    model.eval()
    result = evaluate_probes(model, _BYTE_TOKENIZER, [_toy_record()])
    assert model.training is False  # restored to prior eval mode
    item = result["items"][0]
    assert item["ties"] == [True, True]
    assert item["tie_prompts"] == 2
    assert item["both_correct"] is False
    assert item["unchanged_winner"] is False
    assert item["signed_shift"] == 0.0
    assert result["summary"]["prompts_ties"] == 2


def test_l1_option_order_reversal_end_to_end():
    model = _TrackingModel()
    tokenizer = _BYTE_TOKENIZER
    original = _toy_record(id="original", expected=[0, 1])
    swapped = _toy_record(
        id="swapped",
        alternatives=["soft", "firm"],
        expected=[1, 0],
    )
    a = evaluate_probes(model, tokenizer, [original])["items"][0]
    b = evaluate_probes(model, tokenizer, [swapped])["items"][0]

    for prompt_index in range(2):
        assert a["scores"][prompt_index] == pytest.approx(
            list(reversed(b["scores"][prompt_index]))
        )
        assert a["prompt_rows"][prompt_index]["alternative_token_lengths"] == list(
            reversed(
                b["prompt_rows"][prompt_index]["alternative_token_lengths"]
            )
        )
    assert a["both_correct"] == b["both_correct"]
    assert a["prompt_correct"] == b["prompt_correct"]
    assert a["ties"] == b["ties"]
    assert a["margins"] == pytest.approx(b["margins"])
    assert a["signed_shift"] == pytest.approx(b["signed_shift"])
    assert a["unchanged_winner"] == b["unchanged_winner"]
    assert a["equal_lengths"] == b["equal_lengths"]
    for wa, wb in zip(a["winners"], b["winners"]):
        assert wb == (None if wa is None else 1 - wa)


# ---------------------------------------------------------------------------
# L1: direct forward-pass parity and no weight updates
# ---------------------------------------------------------------------------


def test_l1_independent_forward_pass_and_no_weight_updates():
    torch.manual_seed(0)
    cfg = ModelConfig(
        n_layers=2,
        ffn_hidden=32,
        vocab_size=_BYTE_TOKENIZER.vocab_size,
        context_length=256,
        d_model=16,
        n_heads=2,
        head_dim=8,
        dropout=0.0,
    )
    model = TransformerLM(cfg)
    model.train()
    record = _toy_record()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    manual_rows = []
    for prompt in record["prompts"]:
        row = []
        for alternative in record["alternatives"]:
            prefix_ids, alt_ids = split_continuation(
                _BYTE_TOKENIZER, prompt, alternative
            )
            ids = list(prefix_ids) + list(alt_ids)
            with torch.no_grad():
                logits = model(torch.tensor([ids], dtype=torch.long))
                log_probs = torch.log_softmax(logits[0].float(), dim=-1)
                score = math.fsum(
                    float(
                        log_probs[len(prefix_ids) - 1 + j, int(tok)].item()
                    )
                    for j, tok in enumerate(alt_ids)
                )
            row.append(score)
        manual_rows.append(row)

    result = evaluate_probes(model, _BYTE_TOKENIZER, [record])
    assert model.training is True
    item = result["items"][0]
    assert item["scores"][0] == pytest.approx(manual_rows[0], abs=1e-6)
    assert item["scores"][1] == pytest.approx(manual_rows[1], abs=1e-6)
    assert item["token_lengths"]["alternative_tokens"] == [
        [
            len(_BYTE_TOKENIZER.encode(" " + alt))
            for alt in record["alternatives"]
        ]
        for _ in record["prompts"]
    ]
    after = model.state_dict()
    assert all(torch.equal(value, after[name]) for name, value in before.items())
    assert all(param.grad is None for param in model.parameters())


# ---------------------------------------------------------------------------
# L1: validation failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda r: r.pop("id"), "missing required key"),
        (lambda r: r.__setitem__("language", "fr"), "invalid language"),
        (lambda r: r.__setitem__("measure", "other"), "invalid measure"),
        (lambda r: r.__setitem__("expected", [0, 0]), "reverse"),
        (lambda r: r.__setitem__("expected", [True, 1]), "ints in"),
        (lambda r: r.__setitem__("prompts", ["same", "same"]), "prompts must be distinct"),
        (lambda r: r.__setitem__("alternatives", ["firm", "firm"]), "alternatives must be distinct"),
        (lambda r: r.__setitem__("prompts", ["The cushion feels ", "Other"]), "stripped"),
        (lambda r: r.__setitem__("family_id", ""), "non-empty"),
        (lambda r: r.__setitem__("domain", 7), "non-empty"),
    ],
)
def test_l1_validation_rejects_bad_records(mutate, match):
    record = _toy_record()
    mutate(record)
    model = _TrackingModel()
    with pytest.raises(ValueError, match=match):
        evaluate_probes(model, _BYTE_TOKENIZER, [record])
    assert model.calls == []


def test_l1_validation_duplicate_ids_and_bad_collection():
    first = _toy_record()
    second = _toy_record()
    with pytest.raises(ValueError, match="duplicate record id"):
        evaluate_probes(_TrackingModel(), _BYTE_TOKENIZER, [first, second])
    with pytest.raises(ValueError, match="sequence of mappings"):
        evaluate_probes(_TrackingModel(), _BYTE_TOKENIZER, "not records")
    assert _summary_records()


# ---------------------------------------------------------------------------
# L2: Hypothesis option-order reversal property on toy scores
# ---------------------------------------------------------------------------


@given(
    exp0=st.integers(min_value=0, max_value=1),
    row_a=st.tuples(
        st.floats(min_value=-10, max_value=10, allow_nan=False, allow_infinity=False),
        st.floats(min_value=-10, max_value=10, allow_nan=False, allow_infinity=False),
    ),
    row_b=st.tuples(
        st.floats(min_value=-10, max_value=10, allow_nan=False, allow_infinity=False),
        st.floats(min_value=-10, max_value=10, allow_nan=False, allow_infinity=False),
    ),
    lens=st.tuples(
        st.tuples(st.integers(1, 8), st.integers(1, 8)),
        st.tuples(st.integers(1, 8), st.integers(1, 8)),
    ),
)
@TEST_SETTINGS
def test_l2_option_order_reversal_invariant(exp0, row_a, row_b, lens):
    scores = (row_a, row_b)
    swapped_scores = ((row_a[1], row_a[0]), (row_b[1], row_b[0]))
    lens_a = tuple(tuple(row) for row in lens)
    lens_b = ((lens[0][1], lens[0][0]), (lens[1][1], lens[1][0]))
    record = _validate_record(
        _toy_record(expected=[exp0, 1 - exp0]), 0
    )
    swapped = _validate_record(
        _toy_record(
            alternatives=["soft", "firm"],
            expected=[1 - exp0, exp0],
        ),
        0,
    )
    a = _item_from_scores(record, scores, _tokens(lens_a))
    b = _item_from_scores(swapped, swapped_scores, _tokens(lens_b))

    assert a["both_correct"] == b["both_correct"]
    assert a["prompt_correct"] == b["prompt_correct"]
    assert a["ties"] == b["ties"]
    assert a["margins"] == pytest.approx(b["margins"])
    assert a["signed_shift"] == pytest.approx(b["signed_shift"])
    assert a["unchanged_winner"] == b["unchanged_winner"]
    assert a["equal_lengths"] == b["equal_lengths"]
    for wa, wb in zip(a["winners"], b["winners"]):
        assert wb == (None if wa is None else 1 - wa)
