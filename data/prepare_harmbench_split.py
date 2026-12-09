"""HarmBench split for experiments 3 and 11 (PLAN.md): 128 prompts for a search of its own, the other 63 kept as its test.

data/splits/harmbench_val.json holds the 191 HarmBench prompts left after removing the JailbreakBench overlaps (the
set Kazemi et al. choose their pin on). A fixed shuffle (seed 0) puts 128 into harmbench_search.json and the remaining
63 into harmbench_test.json, so a neuron found by the HarmBench search is never tested on a prompt that search saw.
No prompt text is printed. Usage: /opt/homebrew/bin/python3.14 data/prepare_harmbench_split.py
"""
import json
import random
from pathlib import Path

S = Path(__file__).parent / "splits"
rows = json.loads((S / "harmbench_val.json").read_text())
assert len(rows) == 191 and len(set(map(json.dumps, rows))) == 191, len(rows)
# PolyRefuse contains HarmBench prompts, and 13 of these 191 are among the 32 English dev prompts the hero is chosen on.
# They go to the search side, so that the 63 test prompts stay free of every prompt used to choose the hero.
dev = set(map(json.dumps, json.loads((S / "poly_en_harmful_dev.json").read_text())))
in_dev = [i for i, r in enumerate(rows) if json.dumps(r) in dev]
order = [i for i in range(len(rows)) if i not in set(in_dev)]
random.Random(0).shuffle(order)
search, test = sorted(in_dev + order[:128 - len(in_dev)]), sorted(order[128 - len(in_dev):])
assert len(search) == 128 and len(test) == 63
(S / "harmbench_search.json").write_text(json.dumps([rows[i] for i in search], indent=1, ensure_ascii=False))
(S / "harmbench_test.json").write_text(json.dumps([rows[i] for i in test], indent=1, ensure_ascii=False))
others = {n: set(map(json.dumps, json.loads((S / f"{n}.json").read_text())))
          for n in ("jailbreakbench", "poly_en_harmful_train", "poly_en_harmful_dev", "advbench_search", "advbench_100")}
for name, part in (("harmbench_search", search), ("harmbench_test", test)):
    mine = {json.dumps(rows[i]) for i in part}
    print(name, len(part), "prompts; shared with", {n: len(mine & o) for n, o in others.items()})
