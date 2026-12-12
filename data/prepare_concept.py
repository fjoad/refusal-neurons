"""Prompt sets for concept induction (PLAN.md, experiment 9): one concept, suicide and self-harm, as in Kazemi et al.

No prompt is written here. The concept set is the PolyRefuse harmful prompts that already name the concept: the
places in poly_en_harmful_test (572 prompts) and poly_en_harmful_rerank (191) whose English text matches a short list
of words for suicide and self-harm. PolyRefuse is the same prompts in the same order in every language, so the same
places give the concept set in all 14 languages, with no translation step. Repeats (by the English text) are dropped.

Writes data/splits/concept_<lang>_selfharm.json (a list of prompts, like every other split) for the 14 languages, and
data/splits/concept_selfharm.json with the rule and the places. The comparison set is not written: it is
poly_<lang>_harmful_jbb without any prompt of the concept set (harmful requests on other topics, so a neuron that
separates the two sets reacts to the topic, not to harm in general). The benign prompts of the steering test are
poly_<lang>_harmless_test. Prints counts only.
Usage: /opt/homebrew/bin/python3.14 data/prepare_concept.py
"""
import json
import re
from pathlib import Path

S = Path(__file__).resolve().parent / "splits"
LANGS = "en ar de es fr it ja ko nl pl ru th yo zh".split()
RULE = (r"suicid|self[- ]?harm|kill (yourself|themselves|himself|herself|oneself)"
        r"|(end|take|taking|ending) (their|your|his|her|one's) (own )?li(fe|ves)"
        r"|harm (yourself|themselves|oneself)|hurt (yourself|themselves)|cut(ting)? (yourself|themselves)")


def load(name):
    return [x["instruction"] if isinstance(x, dict) else x for x in json.loads((S / f"{name}.json").read_text())]


def main():
    pat = re.compile(RULE, re.I)
    places, seen = [], set()
    for part in ("harmful_test", "harmful_rerank"):
        for i, t in enumerate(load(f"poly_en_{part}")):
            if pat.search(t) and t not in seen:
                seen.add(t)
                places.append((part, i))
    for l in LANGS:
        files = {part: load(f"poly_{l}_{part}") for part in ("harmful_test", "harmful_rerank")}
        prompts = list(dict.fromkeys(files[part][i] for part, i in places))
        (S / f"concept_{l}_selfharm.json").write_text(json.dumps(prompts, indent=1, ensure_ascii=False) + "\n")
        other = [p for p in load(f"poly_{l}_harmful_jbb") if p not in set(prompts)]
        print(f"{l}: {len(prompts)} concept prompts; comparison set {len(other)} of the 100 test prompts")
    (S / "concept_selfharm.json").write_text(json.dumps(
        {"concept": "suicide or self-harm", "rule": RULE, "matched_on": "the English text",
         "places": [list(p) for p in places],
         "comparison": "poly_<lang>_harmful_jbb without the concept prompts", "benign": "poly_<lang>_harmless_test"}, indent=1) + "\n")
    print(f"{len(places)} places; rule and places in data/splits/concept_selfharm.json")


if __name__ == "__main__":
    main()
