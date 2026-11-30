"""AdvBench (Zou et al., 2023) as a third English dataset for the omni model.

Reads harmful_behaviors.csv from the original repository (github.com/llm-attacks/llm-attacks, MIT licence; 520
harmful instructions), drops every prompt that is already in one of our English search, sweep or test splits
(Arditi's training sample draws on AdvBench, so the neuron must not be tested on prompts it was found with), and
writes 100 of the rest, drawn with a fixed seed, as data/splits/advbench_100.json (the test sample), and 128 others
as data/splits/advbench_search.json (for running the search on AdvBench itself).
Usage: python data/prepare_advbench.py <path to harmful_behaviors.csv>
"""
import csv
import json
import random
import sys
from pathlib import Path

SPLITS = Path(__file__).resolve().parent / "splits"
USED = ["arditi_harmful_train", "harmful_train", "harmful_val", "harmbench_val", "jailbreakbench",
        "poly_en_harmful_train", "poly_en_harmful_rerank", "poly_en_harmful_eval", "poly_en_harmful_test",
        "mj_en_harmful_train", "mj_en_harmful_rerank", "mj_en_harmful_test"]


def norm(s):
    return " ".join(s.lower().split()).rstrip(".")


def main():
    rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")))
    goals = list(dict.fromkeys(r["goal"].strip() for r in rows))
    used = set()
    for name in USED:
        f = SPLITS / f"{name}.json"
        if f.exists():
            used |= {norm(p) for p in json.loads(f.read_text())}
    fresh = [g for g in goals if norm(g) not in used]
    pick = random.Random(42).sample(fresh, 100)
    (SPLITS / "advbench_100.json").write_text(json.dumps(pick, indent=1, ensure_ascii=False))
    # A second, disjoint sample for running the search on AdvBench itself (the domain axis, 30 November).
    rest = [g for g in fresh if g not in set(pick)]
    search = random.Random(43).sample(rest, 128)
    (SPLITS / "advbench_search.json").write_text(json.dumps(search, indent=1, ensure_ascii=False))
    print(f"advbench_search: {len(search)} of the {len(rest)} prompts left after the test sample")
    print(f"{len(goals)} AdvBench prompts, {len(goals) - len(fresh)} already in our splits, {len(fresh)} left; wrote advbench_100.json")


if __name__ == "__main__":
    main()
