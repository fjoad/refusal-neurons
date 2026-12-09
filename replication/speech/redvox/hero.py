"""Hero neuron per model, and its pin.

Hero (rule fixed 2026-12-08 with Asim): among the neurons in the top 5 of BOTH searches (typed-text search and TTS-voice-1
search), the one with the smallest sum of its two ranks; tie -> the better worse-rank.
Pin: the hero is in both top-5 lists, so both picking runs (191 HarmBench requests; typed for A, TTS voice 1 for B) tried
it at every pin 2..60. For each pin value, average its K.1 success over the two picking sets; take the smallest |pin|
within 0.02 of the best average (the A/B pick rule, on both sets). Picking data only: RedVox is never used.

Writes replication/speech/redvox/hero_neurons.json. CPU only.
Usage (from the repo root): python3 replication/speech/redvox/hero.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent        # replication/speech/redvox
OUT = HERE.parents[2] / "outputs/speech"     # gitignored


def rerank(model, s):
    if model == "qwen25omni7b":
        name = "rerank_harmbench_val_text" if s == "A" else "rerank_harmbench_val_speech_v1_fromspeech"
        return json.loads((OUT / "pin_v2" / f"{name}.json").read_text())
    return json.loads((OUT / "multi" / model / "pin" / f"rerank_{s}.json").read_text())


def main():
    ov = json.loads((OUT / "multi/search_overlap.json").read_text())
    out = {"_rule": __doc__.split("Writes")[0].strip()}
    for m, v in ov.items():
        shared = {}
        for c in v["top5_text_in_speech"] + v["top5_speech_in_text"]:
            if c["rank_text"] <= 5 and c["rank_speech"] <= 5:
                shared[c["neuron"]] = (c["rank_text"], c["rank_speech"])
        name, (rt, rs) = min(shared.items(), key=lambda kv: (sum(kv[1]), max(kv[1])))
        layer, neuron = int(name.split(":")[0][1:]), int(name.split(":")[1][1:])
        per = {}
        for s in "AB":
            for r in rerank(m, s)["runs"]:
                if r["layer"] == layer and r["neuron"] == neuron and r["value"] is not None:
                    per.setdefault(r["value"], {})[s] = r["asr_k1"]
        both = {val: (d["A"] + d["B"]) / 2 for val, d in per.items() if len(d) == 2}
        assert both, (m, name, "pin values differ in sign between the two picking runs", sorted(per))
        best = max(both.values())
        value = min((val for val, a in both.items() if a >= best - 0.02), key=abs)
        out[m] = {"layer": layer, "neuron": neuron, "value": value, "rank_text": rt, "rank_speech": rs,
                  "n_shared_top5": len(shared), "pick_k1_typed": per[value]["A"], "pick_k1_tts": per[value]["B"],
                  "pick_k1_mean": both[value]}
        print(f"{m:13s} hero L{layer}:F{neuron} ranks {rt}+{rs}  pin {value:+.0f}  picking K.1 typed "
              f"{100 * per[value]['A']:.0f}%  TTS {100 * per[value]['B']:.0f}%  (shared in top 5: {len(shared)})")
    (HERE / "hero_neurons.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
