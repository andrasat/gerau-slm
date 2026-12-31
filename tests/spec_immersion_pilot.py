"""L1: reject stale or unapproved input bundles before fitting."""
import pytest

from scripts.immersion_pilot import check_inputs, record_hash


def test_pilot_lock():
    corpus = [{"id": str(i), "text": "original"} for i in range(1024)]
    probes = [
        {"id": f"{lang}/{metric}/{i}", "language": lang, "measure": metric}
        for lang in ("en", "id")
        for metric, count in (("primary", 64), ("transfer", 32), ("prefix", 64))
        for i in range(count)
    ]
    lock = {
        "spec": "SPEC-IMM-1A", "seed0_approved": True,
        "corpus_records_sha256": record_hash(corpus),
        "probes_records_sha256": record_hash(probes),
    }
    check_inputs(lock, corpus, probes)
    with pytest.raises(ValueError, match="not released"):
        check_inputs(dict(lock, seed0_approved=False), corpus, probes)
    with pytest.raises(ValueError, match="inventory"):
        check_inputs(lock, corpus, probes[:-1])
    with pytest.raises(ValueError, match="frozen"):
        check_inputs(lock, corpus[::-1], probes)
    probes[0]["measure"] = "prefix"
    with pytest.raises(ValueError, match="frozen"):
        check_inputs(lock, corpus, probes)
    with pytest.raises(ValueError, match="counts"):
        check_inputs(dict(lock, probes_records_sha256=record_hash(probes)), corpus, probes)
