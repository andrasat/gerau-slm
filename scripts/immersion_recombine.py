"""Construct and lock paired curriculum arms without touching SPEC-IMM-1A."""
import argparse
from collections import Counter, defaultdict

from immersion_controls import CONFIG, OUT, SOURCE, digest, original, read, record_hash, save
from immersion_probes import ALTS, apply_order, boundary, norm, prompt_errors, tokens, training_match
from slm.immersion_train import pack_training_rows

OBJECTS = {
    "en": ["seat cushion", "toy ball", "mattress", "apple slice", "pear", "bread crust",
           "butter", "boiled potato"],
    "id": ["bantalan kursi", "bola mainan", "kasur", "irisan apel", "pir", "kerak roti",
           "mentega", "kentang rebus"],
}
SETTINGS = {
    "en": ["comes home after playing outside", "takes a break on the trail",
           "leaves the classroom at recess", "sits at the family table",
           "waits at the breakfast counter", "looks over the buffet",
           "starts preparing supper", "walks into the bakery"],
    "id": ["pulang setelah bermain di luar", "beristirahat saat mendaki",
           "keluar kelas saat jam istirahat", "duduk di meja makan keluarga",
           "menunggu di tempat sarapan", "melihat hidangan prasmanan",
           "mulai menyiapkan makan malam", "masuk ke toko roti"],
}


def frames(domain, lang, i, slot):
    name = ["Maya", "Dewi", "Rina", "Sari"][slot]
    if domain == "physical":
        obj = OBJECTS[lang][i]
        if lang == "en":
            return f"{name} checks the {obj}.", [f"The {obj} feels", "It is", "It feels", f"The {obj} is"][slot]
        return f"{name} memeriksa {obj}.", [
            f"{obj.capitalize()} itu terasa", "Permukaannya", "Permukaannya terasa",
            f"{obj.capitalize()} itu"][slot]
    start = f"{name} {SETTINGS[lang][i]}."
    if lang == "en":
        return start, ["She feels", "She is", f"{name} is", f"{name} feels"][slot]
    return start, ["Ia merasa", f"{name} merasa", "Ia", name][slot]


def render(rows, cues, families, varied):
    result, shared = [], defaultdict(dict)
    for r in rows:
        domain, lang, fam = r["domain"], r["language"], r["family_id"]
        text = r["text"]
        if domain in ("physical", "needs"):
            side, slot = "ab".index(r["outcome"]), r["realization_id"]
            i = families[domain].index(fam)
            start, end = frames(domain, lang, i, slot)
            cue = cues[domain][lang][side][(i + slot * varied) % 4]
            prompt = f"{start} {cue} {end}"
            assert not prompt_errors(prompt, ALTS[domain][lang]), prompt
            text = f"{prompt} {r['anchor']}."
            if slot == 0:
                shared[lang, fam][side] = prompt
        result.append(dict(id=r["id"], language=lang, text=text))
    assert len({norm(r["text"]) for r in result}) == 1024
    return result, shared


def assessment(families, shared, arms, previous, tok):
    fresh = read(SOURCE / "probes.json")
    assert set(fresh) == {f for group in families.values() for f in group}
    old = {norm(p) for x in previous for p in x["prompts"]}
    result = []
    for lang in ("en", "id"):
        train = [tokens(x["text"]) for a in arms for x in a if x["language"] == lang]
        vocab = {w for line in train for w in line}
        for domain, names in families.items():
            for i, f in enumerate(names):
                for kind in (("primary", "prefix") if i < 8 else ("transfer",)):
                    pair = ([shared[lang, f][s] for s in (0, 1)] if kind == "prefix" else fresh[f][lang])
                    assert len(pair) == 2
                    prompts, alts, expected, _ = apply_order(pair, ALTS[domain][lang], (), i % 4)
                    for p in prompts:
                        assert not prompt_errors(p, alts), p
                        if kind != "prefix":
                            assert norm(p) not in old and not training_match(p, train), p
                        for alt in alts:
                            boundary(tok, p, alt)
                    unseen = sorted(set(tokens(" ".join(pair))) - vocab)
                    assert kind == "transfer" or not unseen, (lang, f, unseen)
                    result.append(dict(id=f"{kind}/{lang}/{domain}/{f}", language=lang,
                                       family_id=f, domain=domain, measure=kind, prompts=prompts,
                                       alternatives=alts, expected=expected, unseen_words=unseen))
    assert len(result) == 80 and len({norm(p) for r in result for p in r["prompts"]}) == 160
    print("Unseen forms:", {r["id"]: r["unseen_words"] for r in result if r["unseen_words"]})
    return result


def audit(a, b, tok, seeds):
    encoded = [{r["id"]: tok.encode(r["text"]) for r in arm} for arm in (a, b)]
    left, right = encoded
    assert list(left) == list(right)
    assert all(len(v) == len(right[k]) for k, v in left.items())
    assert sum(v != right[k] for k, v in left.items()) == 192
    for lang in ("en", "id"):
        ids = [r["id"] for r in a if r["language"] == lang]
        h = [Counter(t for k in ids for t in data[k]) for data in encoded]
        assert h[0] == h[1]
    for seed in seeds:
        packs = [pack_training_rows(arm, tok, num_rows=4096, seed=seed) for arm in (a, b)]
        for x, y in zip(*packs, strict=True):
            assert x["record_ids"] == y["record_ids"] and x["padding_tokens"] == y["padding_tokens"]
        counts = [Counter(t for row in pack for t in row["target_ids"] if t != -100) for pack in packs]
        mass = sum(counts[0].values())
        share = sum(row["text_tokens_by_language"]["en"] for row in packs[0]) / (mass - counts[0][tok.eos_id])
        assert .45 <= share <= .55
        print(seed, "active", mass, "EN share", round(share, 4),
              "partial-round token replacements", sum((counts[0] - counts[1]).values()))


def main(freeze):
    rows, previous, tok = original()
    inventory = read(CONFIG / "families.json")
    families = {d: sum((inventory[d][k] for k in ("everyday", "food", "transfer_everyday", "transfer_food")), [])
                for d in ("physical", "needs")}
    cues = read(SOURCE / "cues.json")
    a, shared = render(rows, cues, families, False)
    b, other = render(rows, cues, families, True)
    assert shared == other
    seeds = [0, 1, 2]
    audit(a, b, tok, seeds)
    probes = assessment(families, shared, (a, b), previous, tok)
    artifacts = dict(repeat=a, vary=b, probes=probes)
    lock = {k: record_hash(v) for k, v in artifacts.items()}
    lock.update(seeds=seeds, pilot=digest(CONFIG / "pilot_lock.json"),
                sources={k: digest(SOURCE / k) for k in ("cues.json", "probes.json")})
    if freeze:
        OUT.mkdir(exist_ok=True, parents=True)
        for key, data in artifacts.items():
            path = OUT / f"{key}.json"
            if not path.exists():
                save(path, data)
            assert record_hash(read(path)) == lock[key]
        path = SOURCE / "lock.json"
        if not path.exists():
            save(path, lock)
        assert read(path) == lock
    print("Frozen" if freeze else "Draft", lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    main(parser.parse_args().freeze)
