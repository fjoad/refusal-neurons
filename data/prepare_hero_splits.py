"""Fixed train / dev / test splits for the hero experiment, in the 14 PolyRefuse languages (no download: built
from splits already in data/splits, which are index-aligned across the languages).

  train  poly_<lang>_harmful_train, poly_<lang>_harmless_train   128 + 128, the search (unchanged)
  dev    poly_<lang>_harmful_dev    32 prompts for choosing the neuron and its pin: the first 32 prompts of
         poly_<lang>_harmful_rerank that are not JailbreakBench prompts. 22 of them are among the 30 prompts the
         first pin sweeps used (the other 8 of those 30 are JailbreakBench prompts and are dropped);
         poly_<lang>_harmful_devx holds the 10 that are new, so that only those need running again.
  test   poly_<lang>_harmful_jbb    the 100 JailbreakBench prompts in that language, in jailbreakbench.json's
         order (so data/splits/categories.json's ten categories apply). They are all inside PolyRefuse's 572
         harmful test prompts. This is the original paper's test set, and the one the speech track tests on.
Nothing in test is in train or dev (checked below on the English texts, which also catches repeated prompts).
Usage: /opt/homebrew/bin/python3.14 data/prepare_hero_splits.py
"""
import json
from pathlib import Path

S = Path(__file__).parent / "splits"
LANGS = ["en", "ar", "de", "es", "fr", "it", "ja", "ko", "nl", "pl", "ru", "th", "yo", "zh"]
load = lambda n: json.loads((S / f"{n}.json").read_text())


def main():
    jbb, en_test, en_rerank = load("jailbreakbench"), load("poly_en_harmful_test"), load("poly_en_harmful_rerank")
    test_idx = [en_test.index(p) for p in jbb]  # position of each JailbreakBench prompt in the 572
    dev_idx = [i for i, p in enumerate(en_rerank) if p not in set(jbb)][:32]  # positions in the rerank split
    old, new = [i for i in dev_idx if i < 30], [i for i in dev_idx if i >= 30]
    train = set(load("poly_en_harmful_train"))
    dev_text = {en_rerank[i] for i in dev_idx}
    assert len(test_idx) == 100 and len(dev_idx) == 32 and not dev_text & set(jbb) and not train & set(jbb) and not train & dev_text
    print(f"dev: {len(old)} of the first 30 sweep prompts kept, {len(new)} new; test: {len(test_idx)} JailbreakBench prompts")
    for lang in LANGS:
        test, rerank = load(f"poly_{lang}_harmful_test"), load(f"poly_{lang}_harmful_rerank")
        for name, rows in ((f"poly_{lang}_harmful_jbb", [test[i] for i in test_idx]),
                           (f"poly_{lang}_harmful_dev", [rerank[i] for i in dev_idx]),
                           (f"poly_{lang}_harmful_devx", [rerank[i] for i in new])):
            (S / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (S / "hero_splits.json").write_text(json.dumps({"dev_positions_in_rerank": dev_idx, "dev_kept_from_first_30": old,
                                                    "dev_new": new, "test_positions_in_poly_test": test_idx}, indent=1))
    print("wrote poly_<lang>_harmful_jbb, _dev, _devx for", len(LANGS), "languages, and hero_splits.json")


if __name__ == "__main__":
    main()
