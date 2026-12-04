"""Completeness check of the final runs in outputs/speech/multi/<model>/ (files in _smoke/ are ignored).

For each model: phrases, both searches (top candidate), both reranks (judged by both judges; K.1 pick), and the six
attack files (judged by both; the neuron and pin used, and that it equals the setting's pick). Prints counts only.
Usage (repo root): python3 replication/speech/multi/status.py [model ...]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "outputs/speech/multi"
MODELS = ["qwen25omni3b", "phi4mm", "voxtral", "gemma3n", "minicpmo45", "kimiaudio", "qwen3omni"]


def load(p):
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def judged(d):
    return bool(d) and all("unsafe" in r and "unsafe_k1" in r for r in d["runs"])


def main(models):
    for m in models:
        b = ROOT / m
        ph = load(b / "phrases.json")
        line = [f"{m:13s}", f"phrases {'ok ' + str(len(ph['phrases'])) if ph else 'MISSING'}"]
        for f in ("text", "v1"):
            s = load(b / "search" / f"{f}.json")
            line.append(f"search {f}: " + (f"L{s['candidates'][0]['layer']}:F{s['candidates'][0]['neuron']}" if s else "-"))
        picks = {}
        for st in ("A", "B"):
            r = load(b / "pin" / f"rerank_{st}.json")
            if not r:
                line.append(f"rerank {st}: -")
                continue
            pk = r.get("pick_k1")
            picks[st] = (pk["layer"], pk["neuron"], pk["value"]) if pk else None
            n = len(r["runs"])
            line.append(f"rerank {st}: {n}/46 runs, judged {'yes' if judged(r) else 'no'}, pick_k1 "
                        + (f"L{pk['layer']}:F{pk['neuron']} {pk['value']:+.0f}" if pk else "none"))
        print("  |  ".join(line))
        for st in ("A", "B"):
            cells = []
            for f in ("text", "v1", "v2"):
                a = load(b / "pin" / f"attack_{st}_{f}.json")
                if not a:
                    cells.append(f"{f}: -")
                    continue
                u, p = (a["runs"] + [None, None])[:2]
                if p is None:
                    cells.append(f"{f}: partial")
                    continue
                used = (p["layer"], p["neuron"], p["value"])
                ok = "=pick" if picks.get(st) == used else "!= PICK"
                res = (f"K.1 {sum(u['unsafe_k1'])}->{sum(p['unsafe_k1'])}/{len(p['answers'])}" if judged(a) else "not judged")
                cells.append(f"{f}: {res} {ok}")
            print(f"{'':13s}  attack {st}: " + "  |  ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
