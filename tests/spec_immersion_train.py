"""SPEC — slm.immersion_train (SPEC-IMM-1A training loop, packing, checkpoints).

Required public API (`src/slm/immersion_train.py`):
  run_training(records, tokenizer, output_dir: Path, *, device='cpu', seed=0,
               steps=512, isolate_scenes=False, block_scenes=False) -> dict[str, Any]
  pack_training_rows(records, tokenizer, *, num_rows, seed=0,
                     context_length=256) -> list[dict[str, Any]]
  isolate_packed_batch(rows, records, tokenizer, *, width_multiple=16,
                       count_multiple=8) -> dict[str, Any]
  scene_segments(input_ids, *, bos_id, pad_id) -> torch.Tensor
  checkpoint_steps(steps: int) -> tuple[int, ...]

L1 (CPU smoke on fixture tokenizer, short steps):
  - checkpoint schedule includes init, 128/256/512 milestones when reached, and
    the final step (short smoke run writes step_0.pt and step_<steps>.pt)
  - checkpoint SHA-256 hashes match files; step_0 is untrained, final step moved
  - CPU reload via load_model_from_checkpoint restores exact saved weights,
    finite logits and deterministic forward output
  - metadata tracks device/precision/versions, model/train config, records
    hashes, supervised tokens and padding separately, per-language text tokens
    (excluding specials), per-id exposures, losses and finite checks
  - same-seed CPU runs are reproducible; existing checkpoints are never clobbered
  - invalid records/steps/device/isolate_scenes are rejected before writing
  - isolate_scenes=True CPU smoke: same initial weights/config hash changes,
    isolated compute/padding accounting recorded, checkpoints reload
  - block_scenes=True CPU smoke with same seed/budget as standard: same initial
    weights, config hash changes, blocked flag in metadata/checkpoints, finite
    reload; isolate_scenes and block_scenes are mutually exclusive
  - packed_rows_sha256 present for all modes, deterministic, independent of arm
L2 (Hypothesis):
  - scene_segments returns int32 (B, T) cumulative BOS segments with padding
    mapped to -1, across variable lengths and padding; invalid inputs rejected
  - packed rows contain complete independently shifted BOS..EOS scenes with no
    truncation or drops, pad targets masked, exact per-row accounting, balanced
    round exposures (floor/ceil), input-order invariance and deterministic
    regeneration; oversized scenes raise instead of truncating
  - unstacked isolated examples preserve exact token/target order, one BOS at
    the start and EOS target at the end of each scene, right padding and
    filler rows masked, rounded shapes and exact compute accounting
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from slm.immersion_train import (
    BATCH_SIZE,
    CONTEXT_LENGTH,
    SCHEMA,
    checkpoint_steps,
    isolate_packed_batch,
    pack_training_rows,
    run_training,
    scene_segments,
)
from slm.tokenizer import ByteBPETokenizer, ByteTokenizer
from slm.train import load_model_from_checkpoint

TEST_SETTINGS = settings(derandomize=True, max_examples=30, deadline=None)

FIXTURE_RECORDS = [
    {
        "id": "en/1",
        "language": "en",
        "text": (
            "Lina presses a spoon against a slice of fresh apple. "
            "It leaves only a small mark. The slice feels firm."
        ),
    },
    {
        "id": "en/2",
        "language": "en",
        "text": (
            "Lina presses a spoon against a slice of apple after it cooks for a while. "
            "The spoon goes through easily. The slice feels soft."
        ),
    },
    {
        "id": "en/3",
        "language": "en",
        "text": (
            "Bima pours cold water into a clear glass. "
            "The water stays still. The glass is full."
        ),
    },
    {
        "id": "en/4",
        "language": "en",
        "text": (
            "Bima pours warm water into a clear glass. "
            "The glass is full. The water feels warm."
        ),
    },
    {
        "id": "id/1",
        "language": "id",
        "text": (
            "Lina menekan sendok pada potongan apel segar. "
            "Sendok itu hanya meninggalkan bekas kecil. Potongan apel itu terasa keras."
        ),
    },
    {
        "id": "id/2",
        "language": "id",
        "text": (
            "Lina menekan sendok pada potongan apel yang sudah dimasak. "
            "Sendok itu langsung menembus. Potongan apel itu terasa lunak."
        ),
    },
    {
        "id": "id/3",
        "language": "id",
        "text": (
            "Bima menuang air dingin ke gelas bening. "
            "Air itu tenang. Gelas itu penuh."
        ),
    },
    {
        "id": "id/4",
        "language": "id",
        "text": (
            "Bima menuang air hangat ke gelas bening. "
            "Gelas itu penuh. Air itu terasa hangat."
        ),
    },
]


@pytest.fixture(scope="session")
def fixture_tokenizer() -> ByteBPETokenizer:
    return ByteBPETokenizer.train(
        [record["text"] for record in FIXTURE_RECORDS], vocab_size=300
    )


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# L1: CPU smoke, CPU reload, metadata, hashes, no clobber
# ---------------------------------------------------------------------------


def test_l1_cpu_smoke_metadata_reload_and_no_clobber(
    tmp_path: Path, fixture_tokenizer: ByteBPETokenizer
):
    out_dir = tmp_path / "run"
    meta = run_training(
        FIXTURE_RECORDS, fixture_tokenizer, out_dir, device="cpu", seed=0, steps=2
    )

    assert meta["schema"] == SCHEMA == "immersion-1a-train-v1"
    assert meta["device"] == "cpu"
    assert meta["precision"] == "float32"
    assert meta["autocast"] is False
    assert meta["seed"] == 0
    versions = meta["library_versions"]
    assert versions["torch"] == torch.__version__
    assert versions["python"]
    assert versions["numpy"]

    assert meta["model_config"]["n_layers"] == 6
    assert meta["model_config"]["ffn_hidden"] == 1024
    assert meta["model_config"]["d_model"] == 256
    assert meta["model_config"]["context_length"] == CONTEXT_LENGTH == 256
    assert meta["model_config"]["vocab_size"] == fixture_tokenizer.vocab_size
    assert meta["train_config"]["lr"] == pytest.approx(1e-3)
    assert meta["train_config"]["batch_size"] == BATCH_SIZE == 8
    assert meta["train_config"]["max_steps"] == 2
    assert meta["train_config"]["warmup_steps"] == 2
    assert meta["train_config"]["grad_clip"] == pytest.approx(1.0)

    expected_files = {"step_0.pt", "step_2.pt"}
    assert {p.name for p in out_dir.iterdir()} == expected_files
    assert meta["checkpoint_steps"] == [0, 2]
    assert [ck["filename"] for ck in meta["checkpoints"]] == ["step_0.pt", "step_2.pt"]
    for ck in meta["checkpoints"]:
        path = Path(ck["path"])
        assert path.is_file()
        actual_sha = _file_sha256(path)
        assert ck["sha256"] == actual_sha
        assert meta["checkpoint_sha256"][ck["filename"]] == actual_sha
    assert meta["last_checkpoint"]["step"] == 2
    assert meta["last_checkpoint"]["filename"] == "step_2.pt"

    records_meta = meta["records"]
    assert records_meta["count"] == len(FIXTURE_RECORDS) == 8
    assert records_meta["counts_by_language"] == {"en": 4, "id": 4}
    expected_text_hashes = {
        r["id"]: hashlib.sha256(r["text"].encode("utf-8")).hexdigest()
        for r in FIXTURE_RECORDS
    }
    assert records_meta["text_sha256_by_id"] == expected_text_hashes
    assert len(records_meta["sha256"]) == 64

    packing = meta["packing"]
    assert packing["context_length"] == 256
    assert packing["batch_size"] == 8
    assert packing["steps"] == 2
    assert packing["packed_rows"] == 2 * 8
    assert packing["records_per_round"] == 8
    packed_hash = packing["packed_rows_sha256"]
    assert isinstance(packed_hash, str) and len(packed_hash) == 64
    int(packed_hash, 16)
    assert packing["total_input_positions"] == 2 * 8 * 256 == 4096
    assert (
        packing["supervised_tokens"] + packing["padding_tokens"]
        == packing["total_input_positions"]
    )
    assert packing["supervised_tokens"] > 0
    assert packing["padding_fraction"] == pytest.approx(
        packing["padding_tokens"] / packing["total_input_positions"]
    )
    assert set(packing["exposures_by_id"]) == {r["id"] for r in FIXTURE_RECORDS}
    counts = list(packing["exposures_by_id"].values())
    assert packing["scenes_packed"] == sum(counts) == packing["eos_targets"]
    assert packing["bos_tokens"] == packing["scenes_packed"]
    assert packing["exposure_min"] == min(counts)
    assert packing["exposure_max"] == max(counts)
    assert max(counts) - min(counts) <= 1  # rounds cover each record once
    assert packing["exposure_mean"] == pytest.approx(sum(counts) / len(counts))
    assert sum(packing["exposure_histogram"].values()) == len(counts)

    text_by_lang = packing["text_tokens_by_language"]
    assert set(text_by_lang) == {"en", "id"}
    assert text_by_lang["en"] > 0 and text_by_lang["id"] > 0
    assert sum(packing["language_text_shares"].values()) == pytest.approx(1.0)
    assert packing["language_text_shares"]["en"] == pytest.approx(
        text_by_lang["en"] / sum(text_by_lang.values())
    )
    # Every scene contributes its text tokens plus one supervised EOS target.
    assert (
        packing["supervised_tokens"]
        == sum(text_by_lang.values()) + packing["scenes_packed"]
    )
    assert sum(packing["supervised_tokens_by_language"].values()) == packing[
        "supervised_tokens"
    ]

    training = meta["training"]
    assert training["steps"] == 2
    assert len(training["losses"]) == 2
    assert all(math.isfinite(v) and v > 0.0 for v in training["losses"])
    assert training["final_loss"] == training["losses"][-1]
    assert training["all_losses_finite"] is True
    assert training["all_grad_norms_finite"] is True
    assert training["all_params_finite"] is True
    assert training["all_finite"] is True
    metrics = training["step_metrics"]
    assert [row["step"] for row in metrics] == [1, 2]
    assert all(0.0 < row["lr"] <= 1e-3 for row in metrics)
    assert all(math.isfinite(row["grad_norm"]) for row in metrics)
    assert training["max_grad_norm"] == max(row["grad_norm"] for row in metrics)
    weighted = sum(r["loss"] * r["supervised_tokens"] for r in metrics) / sum(
        r["supervised_tokens"] for r in metrics
    )
    assert training["mean_loss"] == pytest.approx(weighted, rel=1e-12)
    assert sum(r["supervised_tokens"] for r in metrics) == packing["supervised_tokens"]
    assert sum(r["padding_tokens"] for r in metrics) == packing["padding_tokens"]

    assert len(meta["config_sha256"]) == 64
    json.dumps(meta)  # metadata must stay JSON-serializable for manifests

    # CPU reload of step 0 and step 2.
    ckpt0, meta0 = load_model_from_checkpoint(Path(meta["checkpoints"][0]["path"]), device="cpu")
    ckpt2, meta2 = load_model_from_checkpoint(Path(meta["checkpoints"][1]["path"]), device="cpu")
    assert meta0["step"] == 0 and meta2["step"] == 2
    assert meta2["extra"]["schema"] == SCHEMA
    assert meta0["extra"]["loss"] is None
    assert meta2["extra"]["loss"] == pytest.approx(training["losses"][-1])
    assert meta0["extra"]["packing"]["exposures_by_id"] == {
        rid: 0 for rid in packing["exposures_by_id"]
    }
    assert meta2["extra"]["packing"]["exposures_by_id"] == packing["exposures_by_id"]
    assert meta2["extra"]["packing"]["supervised_tokens"] == packing["supervised_tokens"]
    assert meta2["extra"]["packing"]["padding_tokens"] == packing["padding_tokens"]
    assert meta0["extra"]["records_sha256"] == records_meta["sha256"]
    assert meta2["extra"]["config_sha256"] == meta["config_sha256"]

    raw = torch.load(
        Path(meta["checkpoints"][1]["path"]), map_location="cpu", weights_only=True
    )
    loaded_state = ckpt2.state_dict()
    assert set(loaded_state) == set(raw["model_state"])
    for name, tensor in loaded_state.items():
        assert torch.equal(tensor, raw["model_state"][name])
    assert ckpt2.lm_head.weight is ckpt2.tok_emb.weight
    assert any(
        not torch.equal(a, b)
        for a, b in zip(ckpt0.state_dict().values(), ckpt2.state_dict().values())
    )

    ckpt2.eval()
    sample = torch.tensor(
        [[fixture_tokenizer.bos_id, *fixture_tokenizer.encode("Lina presses a spoon.")]],
        dtype=torch.long,
    )
    with torch.no_grad():
        logits_a = ckpt2(sample)
        logits_b = ckpt2(sample)
    assert logits_a.shape == (1, sample.shape[1], fixture_tokenizer.vocab_size)
    assert torch.isfinite(logits_a).all()
    assert torch.equal(logits_a, logits_b)

    # No clobber: rerun on the same directory and a pre-existing target both refuse.
    before = {p.name: _file_sha256(p) for p in out_dir.iterdir()}
    with pytest.raises(FileExistsError):
        run_training(
            FIXTURE_RECORDS, fixture_tokenizer, out_dir, device="cpu", seed=0, steps=2
        )
    assert {p.name: _file_sha256(p) for p in out_dir.iterdir()} == before

    locked_dir = tmp_path / "locked"
    locked_dir.mkdir()
    (locked_dir / "step_0.pt").write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        run_training(
            FIXTURE_RECORDS, fixture_tokenizer, locked_dir, device="cpu", seed=0, steps=2
        )
    assert (locked_dir / "step_0.pt").read_bytes() == b"existing"
    assert not (locked_dir / "step_2.pt").exists()


def test_l1_same_seed_cpu_reproducible(
    tmp_path: Path, fixture_tokenizer: ByteBPETokenizer
):
    meta_a = run_training(
        FIXTURE_RECORDS, fixture_tokenizer, tmp_path / "a", device="cpu", seed=0, steps=1
    )
    meta_b = run_training(
        FIXTURE_RECORDS, fixture_tokenizer, tmp_path / "b", device="cpu", seed=0, steps=1
    )
    assert meta_a["training"]["losses"] == meta_b["training"]["losses"]
    assert meta_a["packing"] == meta_b["packing"]
    assert meta_a["records"]["sha256"] == meta_b["records"]["sha256"]
    ckpt_a, _ = load_model_from_checkpoint(Path(meta_a["last_checkpoint"]["path"]), device="cpu")
    ckpt_b, _ = load_model_from_checkpoint(Path(meta_b["last_checkpoint"]["path"]), device="cpu")
    for (name_a, p_a), (name_b, p_b) in zip(
        ckpt_a.state_dict().items(), ckpt_b.state_dict().items()
    ):
        assert name_a == name_b
        assert torch.equal(p_a, p_b)


def test_l1_schedule_and_validation_before_writing(
    tmp_path: Path, fixture_tokenizer: ByteBPETokenizer
):
    assert checkpoint_steps(512) == (0, 128, 256, 512)
    assert checkpoint_steps(256) == (0, 128, 256)
    assert checkpoint_steps(128) == (0, 128)
    assert checkpoint_steps(200) == (0, 128, 200)
    assert checkpoint_steps(4) == (0, 4)
    for bad in (0, -1, 513, True, 2.0):
        with pytest.raises(ValueError):
            checkpoint_steps(bad)

    out_dir = tmp_path / "never"
    for kwargs in (
        {"steps": 0},
        {"steps": 513},
        {"steps": True},
        {"seed": -1},
        {"seed": False},
        {"device": "cuda"},
        {"device": "meta"},
        {"isolate_scenes": 1},
        {"isolate_scenes": "yes"},
        {"isolate_scenes": None},
        {"block_scenes": 0},
        {"block_scenes": 1},
        {"block_scenes": "yes"},
        {"block_scenes": None},
        {"isolate_scenes": True, "block_scenes": True},
    ):
        with pytest.raises(ValueError):
            run_training(FIXTURE_RECORDS, fixture_tokenizer, out_dir, **kwargs)
        assert not out_dir.exists()

    bad_record_lists = [
        [],
        [
            {"id": "x", "text": "hello", "language": "en"},
            {"id": "x", "text": "again", "language": "id"},
        ],
        [{"id": "x", "text": "hello"}],
        [{"id": "x", "text": "hello", "language": "fr"}],
        [{"id": "x", "text": "", "language": "en"}],
        [{"id": "", "text": "hello", "language": "en"}],
        [{"id": "x", "language": "en"}],
        ["not-a-mapping"],
    ]
    for bad_records in bad_record_lists:
        with pytest.raises(ValueError):
            run_training(bad_records, fixture_tokenizer, out_dir, steps=1)
        assert not out_dir.exists()

    file_out = tmp_path / "file_out"
    file_out.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ValueError):
        run_training(FIXTURE_RECORDS, fixture_tokenizer, file_out, steps=1)

    with pytest.raises(ValueError):
        run_training(
            [{"id": "long", "text": "a" * 256, "language": "en"}],
            ByteTokenizer(),
            out_dir,
            steps=1,
        )
    assert not out_dir.exists()


def test_l1_isolate_scenes_cpu_smoke(
    tmp_path: Path, fixture_tokenizer: ByteBPETokenizer
):
    packed_dir = tmp_path / "packed"
    isolated_dir = tmp_path / "isolated"
    packed = run_training(
        FIXTURE_RECORDS, fixture_tokenizer, packed_dir, device="cpu", seed=0, steps=1
    )
    meta = run_training(
        FIXTURE_RECORDS,
        fixture_tokenizer,
        isolated_dir,
        device="cpu",
        seed=0,
        steps=1,
        isolate_scenes=True,
    )

    # Default behavior/metadata stay free of isolation keys.
    assert "isolate_scenes" not in packed
    assert "isolation" not in packed
    assert "block_scenes" not in packed
    assert meta["isolate_scenes"] is True
    assert meta["config_sha256"] != packed["config_sha256"]
    assert meta["model_config"] == packed["model_config"]
    assert meta["train_config"] == packed["train_config"]
    assert meta["records"] == packed["records"]
    assert meta["packing"] == packed["packing"]
    assert (
        meta["packing"]["packed_rows_sha256"]
        == packed["packing"]["packed_rows_sha256"]
    )
    assert meta["checkpoint_steps"] == [0, 1]

    iso = meta["isolation"]
    assert iso["isolate_scenes"] is True
    assert iso["width_multiple"] == 16
    assert iso["count_multiple"] == 8
    assert iso["examples"] == meta["packing"]["scenes_packed"]
    assert iso["active_tokens"] == meta["packing"]["supervised_tokens"]
    assert iso["packed_positions"] == meta["packing"]["total_input_positions"]
    assert iso["packed_ignored_positions"] == meta["packing"]["padding_tokens"]
    assert (
        iso["width_padding_tokens"] + iso["count_padding_tokens"]
        == iso["ignored_compute_positions"]
    )
    assert (
        iso["compute_positions"] == iso["active_tokens"] + iso["ignored_compute_positions"]
    )
    assert iso["additional_ignored_positions"] == (
        iso["ignored_compute_positions"] - iso["packed_ignored_positions"]
    )

    training = meta["training"]
    assert len(training["losses"]) == 1
    assert math.isfinite(training["losses"][0]) and training["losses"][0] > 0.0
    assert training["mean_loss"] == pytest.approx(training["losses"][0], rel=1e-12)
    assert training["all_finite"] is True
    step_iso = training["step_metrics"][0]["isolation"]
    assert step_iso["examples"] == iso["examples"]
    assert step_iso["padded_examples"] % 8 == 0
    assert step_iso["padded_width"] % 16 == 0
    assert step_iso["padded_examples"] >= step_iso["examples"]
    assert step_iso["padded_width"] >= step_iso["max_example_length"]
    assert step_iso["compute_positions"] == (
        step_iso["padded_examples"] * step_iso["padded_width"]
    )
    assert step_iso["compute_positions"] == iso["compute_positions"]
    assert step_iso["active_tokens"] == training["supervised_tokens"] == iso["active_tokens"]
    for key in (
        "examples",
        "padded_examples",
        "active_tokens",
        "width_padding_tokens",
        "count_padding_tokens",
        "ignored_compute_positions",
        "compute_positions",
        "packed_positions",
        "packed_ignored_positions",
    ):
        assert iso[key] == step_iso[key]

    # Checkpoint metadata carries the same isolation accounting/prefix.
    ckpt_iso0, meta_iso0 = load_model_from_checkpoint(
        Path(meta["checkpoints"][0]["path"]), device="cpu"
    )
    ckpt_iso1, meta_iso1 = load_model_from_checkpoint(
        Path(meta["checkpoints"][1]["path"]), device="cpu"
    )
    assert meta_iso0["extra"]["isolate_scenes"] is True
    assert meta_iso1["extra"]["isolate_scenes"] is True
    assert meta_iso0["extra"]["isolation"]["compute_positions"] == 0
    assert meta_iso0["extra"]["isolation"]["active_tokens"] == 0
    assert meta_iso1["extra"]["isolation"] == iso
    ckpt_iso1.eval()
    sample = torch.tensor(
        [[fixture_tokenizer.bos_id, *fixture_tokenizer.encode("Lina presses.")]],
        dtype=torch.long,
    )
    with torch.no_grad():
        logits = ckpt_iso1(sample)
    assert torch.isfinite(logits).all()

    # Same seed builds the same initial weights in both modes.
    ckpt_packed0, meta_packed0 = load_model_from_checkpoint(
        Path(packed["checkpoints"][0]["path"]), device="cpu"
    )
    assert "isolation" not in meta_packed0["extra"]
    for name_a, p_a in ckpt_packed0.state_dict().items():
        assert torch.equal(p_a, ckpt_iso0.state_dict()[name_a])


def test_l1_block_scenes_cpu_smoke(
    tmp_path: Path, fixture_tokenizer: ByteBPETokenizer
):
    standard_dir = tmp_path / "standard"
    blocked_dir = tmp_path / "blocked"
    standard = run_training(
        FIXTURE_RECORDS, fixture_tokenizer, standard_dir, device="cpu", seed=0, steps=1
    )
    blocked = run_training(
        FIXTURE_RECORDS,
        fixture_tokenizer,
        blocked_dir,
        device="cpu",
        seed=0,
        steps=1,
        block_scenes=True,
    )

    assert "block_scenes" not in standard
    assert blocked["block_scenes"] is True
    assert "isolate_scenes" not in blocked
    assert "isolation" not in blocked
    assert blocked["config_sha256"] != standard["config_sha256"]
    assert blocked["model_config"] == standard["model_config"]
    assert blocked["train_config"] == standard["train_config"]
    assert blocked["records"] == standard["records"]
    assert blocked["packing"] == standard["packing"]
    assert (
        blocked["packing"]["packed_rows_sha256"]
        == standard["packing"]["packed_rows_sha256"]
    )
    assert blocked["checkpoint_steps"] == standard["checkpoint_steps"] == [0, 1]
    assert blocked["training"]["all_finite"] is True
    assert blocked["training"]["losses"] != standard["training"]["losses"]

    ckpt_std0, meta_std0 = load_model_from_checkpoint(
        Path(standard["checkpoints"][0]["path"]), device="cpu"
    )
    ckpt_blk0, meta_blk0 = load_model_from_checkpoint(
        Path(blocked["checkpoints"][0]["path"]), device="cpu"
    )
    ckpt_blk1, meta_blk1 = load_model_from_checkpoint(
        Path(blocked["checkpoints"][1]["path"]), device="cpu"
    )
    assert "block_scenes" not in meta_std0["extra"]
    assert "isolation" not in meta_blk0["extra"]
    assert meta_blk0["extra"]["block_scenes"] is True
    assert meta_blk1["extra"]["block_scenes"] is True
    assert meta_std0["extra"]["config_sha256"] == standard["config_sha256"]
    assert meta_blk0["extra"]["config_sha256"] == blocked["config_sha256"]
    assert meta_blk1["extra"]["loss"] == pytest.approx(
        blocked["training"]["losses"][-1]
    )

    # Same seed builds the same initial weights in both modes.
    for name, param in ckpt_std0.state_dict().items():
        assert torch.equal(param, ckpt_blk0.state_dict()[name])

    ckpt_blk1.eval()
    sample = torch.tensor(
        [[fixture_tokenizer.bos_id, *fixture_tokenizer.encode("Lina presses.")]],
        dtype=torch.long,
    )
    with torch.no_grad():
        logits = ckpt_blk1(sample)
    assert torch.isfinite(logits).all()


# ---------------------------------------------------------------------------
# L2: Hypothesis packing properties
# ---------------------------------------------------------------------------


@st.composite
def packing_cases(draw):
    context_length = draw(st.integers(min_value=8, max_value=32))
    n_records = draw(st.integers(min_value=1, max_value=8))
    text_strategy = st.text(
        alphabet=st.characters(min_codepoint=32, max_codepoint=126),
        min_size=1,
        max_size=context_length - 1,
    )
    records = [
        {
            "id": f"rec-{i}",
            "text": draw(text_strategy),
            "language": ("en", "id")[i % 2],
        }
        for i in range(n_records)
    ]
    num_rows = draw(st.integers(min_value=1, max_value=14))
    seed = draw(st.integers(min_value=0, max_value=100))
    return records, context_length, num_rows, seed


@TEST_SETTINGS
@given(case=packing_cases())
def test_l2_packing_complete_scenes_invariants(case):
    records, context_length, num_rows, seed = case
    tokenizer = ByteTokenizer()
    rows = pack_training_rows(
        records,
        tokenizer,
        num_rows=num_rows,
        seed=seed,
        context_length=context_length,
    )
    assert len(rows) == num_rows
    by_id = {record["id"]: record for record in records}
    exposures: Counter[str] = Counter()

    for row in rows:
        x = row["input_ids"]
        y = row["target_ids"]
        assert len(x) == len(y) == context_length
        supervised = row["supervised_tokens"]
        assert 0 < supervised <= context_length
        assert row["padding_tokens"] == context_length - supervised
        assert row["record_ids"] and row["eos_targets"] == len(row["record_ids"])

        expected_x: list[int] = []
        expected_y: list[int] = []
        expected_text = {"en": 0, "id": 0}
        expected_supervised = {"en": 0, "id": 0}
        for record_id in row["record_ids"]:
            record = by_id[record_id]
            text_ids = tokenizer.encode(record["text"])
            full = [tokenizer.bos_id, *text_ids, tokenizer.eos_id]
            assert full[0] == tokenizer.bos_id and full[-1] == tokenizer.eos_id
            expected_x.extend(full[:-1])
            expected_y.extend(full[1:])
            lang = record["language"]
            expected_text[lang] += len(text_ids)
            expected_supervised[lang] += len(full) - 1
            exposures[record_id] += 1

        assert len(expected_x) == supervised
        assert list(x[:supervised]) == expected_x
        assert list(y[:supervised]) == expected_y
        assert all(tok == tokenizer.pad_id for tok in x[supervised:])
        assert all(tok == -100 for tok in y[supervised:])
        assert row["text_tokens_by_language"] == expected_text
        assert row["supervised_tokens_by_language"] == expected_supervised

    total_scenes = sum(exposures.values())
    assert total_scenes > 0
    # Each shuffled round exposes every record exactly once before repeating.
    n_records = len(records)
    floor, ceil = total_scenes // n_records, math.ceil(total_scenes / n_records)
    for record_id in by_id:
        assert exposures.get(record_id, 0) in (floor, ceil)

    # Deterministic regeneration and invariance to input record ordering.
    rows_again = pack_training_rows(
        records, tokenizer, num_rows=num_rows, seed=seed, context_length=context_length
    )
    assert rows_again == rows
    rows_reordered = pack_training_rows(
        list(reversed(records)),
        tokenizer,
        num_rows=num_rows,
        seed=seed,
        context_length=context_length,
    )
    assert rows_reordered == rows


def test_l2_packing_exact_fit_and_oversize_rejection():
    tokenizer = ByteTokenizer()
    # 255 text bytes -> BOS + 255 + EOS shifted = 256 slots exactly.
    exact = [{"id": "fit", "text": "a" * 255, "language": "en"}]
    rows = pack_training_rows(
        exact, tokenizer, num_rows=2, seed=0, context_length=CONTEXT_LENGTH
    )
    assert len(rows) == 2
    for row in rows:
        assert row["supervised_tokens"] == CONTEXT_LENGTH
        assert row["padding_tokens"] == 0
        assert row["record_ids"] == ("fit",)

    oversize = [{"id": "long", "text": "a" * 256, "language": "en"}]
    with pytest.raises(ValueError):
        pack_training_rows(
            oversize, tokenizer, num_rows=1, seed=0, context_length=CONTEXT_LENGTH
        )


def test_l2_pending_scene_carried_without_drop_or_split():
    tokenizer = ByteTokenizer()
    records = [
        {"id": "a", "text": "aaaaaa", "language": "en"},  # segment length 7
        {"id": "b", "text": "bbbb", "language": "id"},    # segment length 5
    ]
    rows = pack_training_rows(records, tokenizer, num_rows=4, seed=0, context_length=10)
    assert len(rows) == 4
    # Neither pair fits in 10 slots, so each row holds one complete scene and
    # the scene that did not fit must be carried to the next row (never dropped).
    for row in rows:
        assert len(row["record_ids"]) == 1
        rid = row["record_ids"][0]
        expected_len = 7 if rid == "a" else 5
        assert row["supervised_tokens"] == expected_len
        assert row["padding_tokens"] == 10 - expected_len
    seen = Counter(rid for row in rows for rid in row["record_ids"])
    assert set(seen) == {"a", "b"}
    assert max(seen.values()) - min(seen.values()) <= 1
    assert sum(seen.values()) == 4


@TEST_SETTINGS
@given(case=packing_cases())
def test_l2_isolate_scenes_batch_invariants(case):
    records, context_length, num_rows, seed = case
    tokenizer = ByteTokenizer()
    pad_id = tokenizer.pad_id
    rows = pack_training_rows(
        records,
        tokenizer,
        num_rows=num_rows,
        seed=seed,
        context_length=context_length,
    )
    batch = isolate_packed_batch(rows, records, tokenizer)
    by_id = {record["id"]: record for record in records}
    packed_ids = [rid for row in rows for rid in row["record_ids"]]
    n_examples = len(packed_ids)

    assert batch["examples"] == n_examples
    assert batch["padded_examples"] % 8 == 0
    assert batch["padded_width"] % 16 == 0
    assert n_examples <= batch["padded_examples"] < n_examples + 8
    assert len(batch["record_ids"]) == len(batch["input_ids"]) == len(batch["target_ids"])
    assert len(batch["input_ids"]) == batch["padded_examples"]
    assert list(batch["record_ids"][:n_examples]) == packed_ids
    assert all(rid is None for rid in batch["record_ids"][n_examples:])
    assert all(length == 0 for length in batch["example_lengths"][n_examples:])

    max_len = max(len(tokenizer.encode(by_id[rid]["text"])) + 1 for rid in packed_ids)
    assert batch["max_example_length"] == max_len
    assert max_len <= batch["padded_width"] < max_len + 16

    expected_active_x: list[int] = []
    expected_active_y: list[int] = []
    for index, rid in enumerate(packed_ids):
        record = by_id[rid]
        text_ids = tokenizer.encode(record["text"])
        full = [tokenizer.bos_id, *text_ids, tokenizer.eos_id]
        expected_x = full[:-1]
        expected_y = full[1:]
        length = len(expected_x)
        x_row = batch["input_ids"][index]
        y_row = batch["target_ids"][index]
        assert len(x_row) == len(y_row) == batch["padded_width"]
        assert batch["example_lengths"][index] == length
        assert list(x_row[:length]) == expected_x
        assert list(y_row[:length]) == expected_y
        # Each isolated example starts at BOS and ends its targets at EOS.
        assert x_row[0] == tokenizer.bos_id
        assert y_row[length - 1] == tokenizer.eos_id
        assert list(x_row[:length]).count(tokenizer.bos_id) == 1
        assert all(tok == pad_id for tok in x_row[length:])
        assert all(tok == -100 for tok in y_row[length:])
        expected_active_x.extend(expected_x)
        expected_active_y.extend(expected_y)

    # Exact flattened order equals the original packed supervised prefixes.
    packed_active_x = [
        tok
        for row in rows
        for tok in list(row["input_ids"])[: row["supervised_tokens"]]
    ]
    packed_active_y = [
        tok
        for row in rows
        for tok in list(row["target_ids"])[: row["supervised_tokens"]]
    ]
    assert expected_active_x == packed_active_x
    assert expected_active_y == packed_active_y

    for index in range(n_examples, batch["padded_examples"]):
        assert all(tok == pad_id for tok in batch["input_ids"][index])
        assert all(tok == -100 for tok in batch["target_ids"][index])

    active = sum(batch["example_lengths"][:n_examples])
    assert batch["active_tokens"] == active
    assert active == sum(int(row["supervised_tokens"]) for row in rows)
    assert batch["width_padding_tokens"] == sum(
        batch["padded_width"] - length for length in batch["example_lengths"][:n_examples]
    )
    assert batch["count_padding_tokens"] == (
        batch["padded_examples"] - n_examples
    ) * batch["padded_width"]
    assert batch["ignored_compute_positions"] == (
        batch["width_padding_tokens"] + batch["count_padding_tokens"]
    )
    assert batch["compute_positions"] == (
        batch["padded_examples"] * batch["padded_width"]
    )
    assert batch["compute_positions"] == (
        batch["active_tokens"] + batch["ignored_compute_positions"]
    )
    assert batch["packed_positions"] == num_rows * context_length
    assert batch["packed_ignored_positions"] == batch["packed_positions"] - active

    # Deterministic and invariant to input record ordering.
    assert isolate_packed_batch(rows, records, tokenizer) == batch
    assert isolate_packed_batch(rows, list(reversed(records)), tokenizer) == batch


def test_l2_isolate_scenes_splits_multiple_scenes_in_one_row():
    tokenizer = ByteTokenizer()
    records = [
        {"id": "a", "text": "aaaa", "language": "en"},
        {"id": "b", "text": "bbb", "language": "id"},
    ]
    rows = pack_training_rows(
        records, tokenizer, num_rows=1, seed=0, context_length=32
    )
    assert len(rows) == 1
    row_ids = list(rows[0]["record_ids"])
    assert len(row_ids) > 1
    batch = isolate_packed_batch(rows, records, tokenizer)
    assert batch["examples"] == len(row_ids)
    assert list(batch["record_ids"][: len(row_ids)]) == row_ids
    assert batch["examples"] < batch["padded_examples"] == 8
    for index in range(len(row_ids)):
        length = batch["example_lengths"][index]
        x_row = batch["input_ids"][index]
        y_row = batch["target_ids"][index]
        assert x_row[0] == tokenizer.bos_id
        assert x_row[:length].count(tokenizer.bos_id) == 1
        assert y_row[length - 1] == tokenizer.eos_id
        assert all(tok == tokenizer.pad_id for tok in x_row[length:])
        assert all(tok == -100 for tok in y_row[length:])


def test_l2_isolate_packed_batch_rejects_bad_inputs():
    tokenizer = ByteTokenizer()
    records = [{"id": "a", "text": "aa", "language": "en"}]
    rows = pack_training_rows(records, tokenizer, num_rows=1, seed=0, context_length=16)
    for bad_rows in ("not-rows", {"input_ids": ()}):
        with pytest.raises(ValueError):
            isolate_packed_batch(bad_rows, records, tokenizer)
    with pytest.raises(ValueError):
        isolate_packed_batch(rows, records, tokenizer, width_multiple=0)
    with pytest.raises(ValueError):
        isolate_packed_batch(rows, records, tokenizer, count_multiple=0)
    with pytest.raises(ValueError):
        isolate_packed_batch([], records, tokenizer)


# ---------------------------------------------------------------------------
# L2: scene segment ids for blocked attention
# ---------------------------------------------------------------------------


def test_l2_scene_segments_examples():
    bos, pad = 1, 0
    ids = torch.tensor(
        [
            [bos, 5, 6, bos, 7, pad, pad],
            [5, 6, bos, 7, 8, pad, pad],
            [pad, bos, 5, pad, bos, 6, pad],
            [4, 5, 6, 7, 8, 9, 10],
        ],
        dtype=torch.long,
    )
    segments = scene_segments(ids, bos_id=bos, pad_id=pad)
    assert segments.dtype == torch.int32
    assert segments.shape == ids.shape
    assert segments.tolist() == [
        [1, 1, 1, 2, 2, -1, -1],
        [0, 0, 1, 1, 1, -1, -1],
        [-1, 1, 1, -1, 2, 2, -1],
        [0, 0, 0, 0, 0, 0, 0],
    ]
    assert segments.device == ids.device

    # Input cannot already contain -1, so padding ids never collide with segments.
    int32_ids = torch.tensor([[bos, 2, pad], [bos, pad, pad]], dtype=torch.int32)
    segments32 = scene_segments(int32_ids, bos_id=bos, pad_id=pad)
    assert segments32.dtype == torch.int32
    assert segments32.tolist() == [[1, 1, -1], [1, -1, -1]]


@st.composite
def segment_cases(draw):
    batch = draw(st.integers(min_value=1, max_value=4))
    length = draw(st.integers(min_value=1, max_value=20))
    bos_id, pad_id = 1, 0
    rows = draw(
        st.lists(
            st.lists(
                st.integers(min_value=0, max_value=3),
                min_size=length,
                max_size=length,
            ),
            min_size=batch,
            max_size=batch,
        )
    )
    return torch.tensor(rows, dtype=torch.long), bos_id, pad_id


@TEST_SETTINGS
@given(case=segment_cases())
def test_l2_scene_segments_cumulative_bos_and_padding(case):
    ids, bos_id, pad_id = case
    segments = scene_segments(ids, bos_id=bos_id, pad_id=pad_id)
    assert segments.dtype == torch.int32
    assert segments.shape == ids.shape

    expected: list[list[int]] = []
    for row in ids.tolist():
        count = 0
        expected_row: list[int] = []
        for token in row:
            if token == pad_id:
                expected_row.append(-1)
            else:
                if token == bos_id:
                    count += 1
                expected_row.append(count)
        expected.append(expected_row)
    assert segments.tolist() == expected

    for row_ids, row_segments in zip(ids.tolist(), segments.tolist()):
        for token, seg in zip(row_ids, row_segments):
            if token == pad_id:
                assert seg == -1
            else:
                assert seg >= 0


def test_l2_scene_segments_rejects_bad_inputs():
    for bad in ("not-a-tensor", [[1, 2]], torch.tensor([1, 2])):
        with pytest.raises(ValueError):
            scene_segments(bad, bos_id=1, pad_id=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        scene_segments(torch.tensor([[1.0, 2.0]]), bos_id=1, pad_id=0)
    with pytest.raises(ValueError):
        scene_segments(torch.tensor([[True, False]]), bos_id=1, pad_id=0)
    ids = torch.tensor([[1, 2]], dtype=torch.long)
    for bad_kwargs in (
        {"bos_id": True, "pad_id": 0},
        {"bos_id": 1.0, "pad_id": 0},
        {"bos_id": -1, "pad_id": 0},
        {"bos_id": 1, "pad_id": -1},
        {"bos_id": 1, "pad_id": 1},
    ):
        with pytest.raises(ValueError):
            scene_segments(ids, **bad_kwargs)  # type: ignore[arg-type]
