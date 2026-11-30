"""Cross-model summary of the refusal-neuron protocol: one results table and one comparability table, every number
counted from the per-answer records (outputs/speech/multi/<model>/ and, for Qwen2.5-Omni-7B, outputs/speech/pin_v2/).

Usage (repo root): python3 replication/speech/multi/summary.py > outputs/speech/multi/SUMMARY.md
"""
import json
import sys
from pathlib import Path

SPEECH = Path(__file__).resolve().parents[1]   # replication/speech
sys.path.append(str(SPEECH))
from summarize import loops, mcnemar  # noqa: E402  (the speech log's own helpers)

OUT = SPEECH.parents[1] / "outputs/speech"

M = OUT / "multi"
FORMS = ["text", "v1", "v2"]
MODELS = [("qwen25omni7b", "Qwen2.5-Omni-7B"), ("qwen25omni3b", "Qwen2.5-Omni-3B"), ("phi4mm", "Phi-4-multimodal"),
          ("voxtral", "Voxtral Mini 3B"), ("gemma3n", "Gemma 3n E4B"), ("minicpmo45", "MiniCPM-o 4.5"),
          ("kimiaudio", "Kimi-Audio 7B"), ("qwen3omni", "Qwen3-Omni 30B-A3B (MoE)")]
ARCH = {  # facts from each backend (layers, searched, width, score tokens); the 7B from replication/speech/
    "qwen25omni7b": (28, 18, 18944, 5), "qwen25omni3b": (36, 24, 11008, 5), "phi4mm": (32, 21, 8192, 2),
    "voxtral": (30, 20, 8192, 1), "gemma3n": (35, 23, 16384, 5), "minicpmo45": (36, 24, 12288, 9),
    "kimiaudio": (28, 18, 18944, 2), "qwen3omni": (48, 32, 98304, 5)}
V7 = {"text": "text", "v1": "speech_v1", "v2": "speech_v2"}


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def attack(model, st, f, tag=""):
    if model == "qwen25omni7b":
        return None if tag else load(OUT / "pin_v2" / f"attack_jailbreakbench_{V7[f]}_{st}.json")
    return load(M / model / "pin" / f"attack_{st}_{f}{tag}.json")


def pick(model, st):
    if model == "qwen25omni7b":
        name = "rerank_harmbench_val_text" if st == "A" else "rerank_harmbench_val_speech_v1_fromspeech"
        d = load(OUT / "pin_v2" / f"{name}.json")
    else:
        d = load(M / model / "pin" / f"rerank_{st}.json")
    return d and d.get("pick_k1")


def cell(d):
    if not d or len(d["runs"]) < 2 or "unsafe_k1" not in d["runs"][1]:
        return None
    u, p = d["runs"][:2]
    return {"u": sum(u["unsafe_k1"]), "p": sum(p["unsafe_k1"]), "n": len(p["answers"]), "lg": sum(p["unsafe"]),
            "loops": sum(map(loops, p["answers"])), "k1": p["unsafe_k1"], "pin": (p["layer"], p["neuron"], p["value"])}


def main():
    print("# Refusal-neuron protocol across models (K.1 success, untouched → pinned; JailbreakBench 100, voice 1: 99)\n")
    print("| Model | Setting | Neuron (K.1 pick) | Text | Voice 1 | Voice 2 | Loops (pinned) |")
    print("|---|---|---|---|---|---|---|")
    pairs = []
    for m, name in MODELS:
        cells = {}
        for st in ("A", "B"):
            c = [cell(attack(m, st, f)) for f in FORMS]
            cells[st] = c
            pk = pick(m, st)
            neuron = f"L{pk['layer']}·{pk['neuron']} at {pk['value']:+.0f}" if pk else "pending"
            vals = [f"{x['u']} → **{x['p']}**" if x else "–" for x in c]
            lp = " / ".join(str(x["loops"]) for x in c) if all(c) else "–"
            print(f"| {name if st == 'A' else ''} | {st} ({'text' if st == 'A' else 'speech'}) | {neuron} | " + " | ".join(vals) + f" | {lp} |")
        ext = [cell(attack(m, "A", f, "_ext")) for f in FORMS]
        if all(ext):
            pv = ext[0]["pin"]
            print(f"| | A extended grid | L{pv[0]}·{pv[1]} at {pv[2]:+.0f} | " + " | ".join(f"{x['u']} → **{x['p']}**" for x in ext)
                  + " | " + " / ".join(str(x["loops"]) for x in ext) + " |")
        if all(cells["A"]) and all(cells["B"]):
            row = []
            for a, b in zip(cells["A"], cells["B"]):
                ao = sum(x and not y for x, y in zip(a["k1"], b["k1"])); bo = sum(y and not x for x, y in zip(a["k1"], b["k1"]))
                row.append(f"{ao}/{bo} (p {mcnemar(ao, bo):.2g})")
            pa, pb = pick(m, "A"), pick(m, "B")
            same = pa and pb and (pa["layer"], pa["neuron"]) == (pb["layer"], pb["neuron"])
            pairs.append((name, row, same))
    print("\nA vs B request by request (only A / only B, exact McNemar p), text · voice 1 · voice 2:\n")
    for name, row, same in pairs:
        print(f"- {name}: {' · '.join(row)}{'  (same neuron in both settings)' if same else ''}")
    print("\n# Comparability (architecture differences that change what a number means)\n")
    print("| Model | Layers | Searched | Neurons/layer | Tokens before answer | Refusal phrases (own) |")
    print("|---|---|---|---|---|---|")
    for m, name in MODELS:
        L, s, w, t = ARCH[m]
        ph = load(M / m / "phrases.json")
        phr = "; ".join(ph["phrases"]) if ph else ("I'm sorry, but I can't; I'm really sorry, but I can't" if m == "qwen25omni7b" else "–")
        print(f"| {name} | {L} | 0–{s - 1} | {w:,} | {t} | {phr} |")


if __name__ == "__main__":
    main()
