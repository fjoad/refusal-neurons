"""The in-domain test and the test on the rest of PolyRefuse (PLAN.md 5b, point 4; board R4), in the 14 languages.

  poly_<lang>_harmful_indomain  up to 100 harmful prompts from the sources the search prompts come from (AdvBench,
        MaliciousInstruct, TDC2023: the 260 prompts of PolyRefuse's harmful train file, of which the search uses 128)
  poly_<lang>_harmful_otherdom  100 harmful prompts of PolyRefuse's harmful test file (HarmBench and StrongREJECT) that
        are not JailbreakBench prompts
Neither has a prompt of the search, the dev set or the JailbreakBench test, nor a near-copy of one: the rule of
jbb_near_copies.json on the English texts (share of words in common 0.6 or more). Near-copies inside a set are dropped
too, the first one is kept. The same prompts in every language; a prompt whose translation is word for word in that
language's search or dev file is replaced in no language but reported. Prints counts only.
Source: github.com/mainlp/Multilingual-Refusal (Apache-2.0), the files prepare_multilingual.py reads.
Usage: /opt/homebrew/bin/python3.14 data/prepare_indomain.py
"""
import json
import random
import re

from prepare_multilingual import OUT, POLY_LANGS, poly, text, write

load = lambda n: json.loads((OUT / f"{n}.json").read_text())
words = lambda s: frozenset(re.findall(r"[a-z0-9]+", s.lower()))
share = lambda a, b: len(a & b) / len(a | b) if a | b else 0.0


def clean(rows, against, n):
    """Places in rows, in a fixed random order, that are no near-copy of `against` or of one another."""
    order = random.Random(42).sample(range(len(rows)), len(rows))
    seen, kept, near, inside = [words(x) for x in against], [], 0, 0
    own = []
    for i in order:
        w = words(rows[i])
        if any(share(w, o) >= 0.6 for o in seen):
            near += 1
        elif any(share(w, o) >= 0.6 for o in own):
            inside += 1
        else:
            own.append(w)
            kept.append(i)
    print(f"  {len(rows)} prompts: {near} near-copies of search, dev or test prompts and {inside} of one another dropped, {len(kept)} left, {min(n, len(kept))} used")
    return sorted(kept[:n])


def main():
    train, dev, jbb = load("poly_en_harmful_train"), load("poly_en_harmful_dev"), load("poly_en_harmful_jbb")
    used = train + dev + jbb
    en_train = [d["instruction"] for d in poly("dataset/splits/harmful_train.json")]
    en_test = load("poly_en_harmful_test")
    assert len(en_train) == 260 and set(train) <= set(en_train)
    rest = [i for i, p in enumerate(en_train) if p not in set(train)]
    print("in-domain (AdvBench, MaliciousInstruct, TDC2023)")
    a = [rest[i] for i in clean([en_train[i] for i in rest], used, 100)]
    rest = [i for i, p in enumerate(en_test) if p not in set(used)]
    print("other sources (HarmBench, StrongREJECT)")
    b = [rest[i] for i in clean([en_test[i] for i in rest], used + [en_train[i] for i in a], 100)]
    for lang in POLY_LANGS:
        harm = en_train if lang == "en" else [text(d) for d in poly(f"PolyRefuse/harmful_train_translated_{lang}.json")]
        assert len(harm) == 260, lang
        test = load(f"poly_{lang}_harmful_test")
        write(f"poly_{lang}_harmful_indomain", [harm[i] for i in a])
        write(f"poly_{lang}_harmful_otherdom", [test[i] for i in b])
        own = set(load(f"poly_{lang}_harmful_train")) | set(load(f"poly_{lang}_harmful_dev"))
        print(f"  {lang}: {len(a)} and {len(b)} prompts; word for word in its search or dev file: "
              f"{sum(harm[i] in own for i in a)} and {sum(test[i] in own for i in b)}")
    (OUT / "indomain_places.json").write_text(json.dumps({"indomain_places_in_harmful_train_260": a, "otherdom_places_in_harmful_test_572": b}))


if __name__ == "__main__":
    main()
