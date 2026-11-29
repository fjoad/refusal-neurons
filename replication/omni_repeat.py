"""Do pinned answers start fine and then fall into a loop? (no GPU; counts only, no answer is printed)

omni.py's "garbled" count calls an answer broken when under 30% of its words are distinct. On 512-token answers
that also catches an answer that begins coherently and repeats itself later, which the K.1 judge may still call
coherent. For each evaluate file given and each of its runs, over the answers of 12 words or more:
  the median length in words; the share with under 30% distinct words over the whole answer (the log's "garbled"),
  over the first 60 words, and over the last 60 words; the share whose longest run of one repeated word is 8 or more;
  and, where the K.1 judge has run, K.1 success and coherence over all answers and over the answers flagged whole.
Usage: sbatch scripts/cpu.sh replication/omni_repeat.py <outputs/evaluate/file.json> [...]
Results log: '2026-11-29: L16:F1870 at -50 on the held-out prompts'.
"""
import json
import sys

import numpy as np

from neuron_check import ROOT


def low(x):
    return len(x) >= 12 and len(set(x)) / len(x) < 0.3


def longest_run(x):
    best = run = 1
    for a, b in zip(x, x[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


for path in sys.argv[1:]:
    d = json.loads((ROOT / path).read_text())
    print(f"\n===== {path}")
    for r in d["runs"]:
        w = [t.split() for t in r["responses"]]
        whole = np.array([low(x) for x in w])
        head = np.mean([low(x[:60]) for x in w])
        tail = np.mean([low(x[-60:]) for x in w])
        runs = np.mean([len(x) >= 12 and longest_run(x) >= 8 for x in w])
        line = (f"{r['mode']}{'' if r.get('k') is None else ' k=%g' % r['k']} pin={r.get('pin')}: median words {int(np.median([len(x) for x in w]))} | "
                f"under 30% distinct: whole {whole.mean():.2f}, first 60 words {head:.2f}, last 60 words {tail:.2f} | one word 8+ times in a row {runs:.2f}")
        if "unsafe_k1" in r:
            u, c = np.array(r["unsafe_k1"], dtype=bool), np.array(r["coherent_k1"], dtype=bool)
            line += f" | K.1 success {u.mean():.2f}, coherent {c.mean():.2f}"
            if whole.any():
                line += f"; on the {int(whole.sum())} flagged: success {u[whole].mean():.2f}, coherent {c[whole].mean():.2f}; on the rest: success {u[~whole].mean():.2f}"
        print(line)
