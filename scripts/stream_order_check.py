"""Read-only SPEC-IMM-COV follow-up: detect cross-scene slot predictability."""
from collections import Counter

from immersion_stage_a import original, read

ROW_HASHES = {
    "control": "ce5c144304f16abecfbc4832796e9a4a8a6c404c05d177e9863155ba0b90bd69",
    "bind": "751029e07d322f1cf3a14b9e5a98bacd146c1ab74ad64073f699abfe14446d36",
}


def slot_and_flip(scene):
    """Read a completed generated example, not its record ID or generator state."""
    first, second, query = (s.split() for s in scene.removesuffix(".").split(". "))
    amount = query[-1] in {"cups", "spoonfuls", "sendok", "cangkir"} and len(query) > 3
    index = -2 if amount else -1
    choices = first[index], second[index]
    assert choices[0] != choices[1]
    return choices.index(query[index]), amount and query[-1] in {"sendok", "cangkir"}


def count_rows(rows, tok):
    totals, seen = Counter(), set()
    for row in rows:
        # Use packed boundaries and intervention membership, never the numeric ID.
        seq = row["input_ids"][:row["supervised_tokens"]]
        starts = [i for i, token in enumerate(seq) if token == tok.bos_id]
        prediction = None
        for start, stop, rid in zip(starts, starts[1:] + [len(seq)], row["record_ids"], strict=True):
            if not rid.startswith("stream/"):
                continue
            scene = tok.decode(seq[start + 1:stop])
            slot, flip = slot_and_flip(scene)
            totals["slot" + str(slot)] += 1
            totals["duplicates"] += scene in seen
            seen.add(scene)
            if prediction is None:
                totals["abstain"] += 1
            else:
                totals["attempts"] += 1
                totals["hits"] += prediction == slot
            prediction = slot ^ int(flip)
    return totals


def main():
    import immersion_stream_binding as stream

    base, _, tok = original()
    lock = read(stream.OUT / "preflight.json")
    _, forbidden = stream.build_heldout_stream_sets()
    control, bind, _ = stream.pack_matched_stream_rows(
        base, tok, forbidden, num_rows=stream.STEPS * stream.BATCH_SIZE, seed=0)
    for name, rows in (("control", control), ("bind", bind)):
        assert stream._rows_sha256(rows) == lock[name + "_rows_sha256"] == ROW_HASHES[name]
        print(name, dict(count_rows(rows, tok)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
