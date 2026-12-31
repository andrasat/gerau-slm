"""Post-hoc input-only sensitivity check; no model or assessment writes."""
from collections import Counter

import torch
import torch.nn.functional as F

from immersion_controls import OUT, PILOT, digest, load_model_from_checkpoint, original, read, score


def inventory(tok, rows, probes):
    seen = {token for row in rows for token in tok.encode(row["text"])}
    unseen = {r["id"] for r in probes
              if any(i not in seen for text in r["prompts"] for i in tok.encode(text))}
    print(len(seen), "text IDs; affected pairs", Counter(k.split("/")[0] for k in unseen))
    return seen, unseen


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    rows, probes, tok = original()
    seen, affected = inventory(tok, rows, probes)
    for arm in ("repeat", "vary"):
        inventory(tok, read(OUT / f"{arm}.json"), read(OUT / "probes.json"))
    report = read(PILOT / "report.json")["evaluations"]
    for step in (0, 512):
        path = PILOT / f"step_{step}.pt"
        assert digest(path) == report[str(step)]["checkpoint_sha256"]
        model, _ = load_model_from_checkpoint(path, device="cpu")
        weights = model.tok_emb.weight
        assert weights is model.lm_head.weight
        mask = torch.ones(len(weights), dtype=torch.bool)
        mask[[*seen, tok.bos_id, tok.pad_id, tok.eos_id]] = False
        unused = weights[mask]
        print(step, "unused", len(unused), "unused/seen mean norms",
              unused.norm(dim=1).mean().item(), weights[sorted(seen)].norm(dim=1).mean().item(),
              "alignment", F.cosine_similarity(unused, unused.mean(0)).mean().item())
        if step == 0:
            initial = weights.clone()

    def reset_inputs(module, inputs, output):
        ids = inputs[0]
        return torch.where(mask[ids].unsqueeze(-1), initial[ids], output)

    before = weights.clone()
    hook = model.tok_emb.register_forward_hook(reset_inputs)
    try:
        modified = score(model, tok, probes, False)
    finally:
        hook.remove()
    assert torch.equal(weights, before)
    baseline = read(OUT / "baseline.json")["plain"]
    results = Counter()
    for a, b in zip(baseline["items"], modified["items"], strict=True):
        assert a["id"] == b["id"]
        if a["id"] not in affected:
            assert a["scores"] == b["scores"]
            continue
        kind = a["id"].split("/")[0]
        results[kind, "original"] += min(a["margins"]) > 0
        results[kind, "reset"] += min(b["margins"]) > 0
        results[kind, "changed prompt winners"] += sum(
            (x > 0) != (y > 0) for x, y in zip(a["margins"], b["margins"], strict=True)
        )
    print("Affected pairs only:", results)


if __name__ == "__main__":
    main()
