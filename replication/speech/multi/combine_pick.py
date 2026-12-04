"""Pick over the official pin grid plus an extension grid (for models whose official pick sits at the grid edge).

Same rule as judge_k1.py: among all pinned runs of rerank_<S>.json and rerank_<S>_ext.json, the smallest |pin| within
0.02 of the best K.1 success rate. Writes pin/rerank_<S>_combined.json = {"pick_k1": ..., "sources": ...}.
Usage: python combine_pick.py --model TAG --setting A|B
"""
import argparse
import json

from backend import MOUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--setting", required=True, choices=["A", "B"])
    args = ap.parse_args()
    d = MOUT / args.model / "pin"
    runs = []
    for name in (f"rerank_{args.setting}", f"rerank_{args.setting}_ext"):
        for r in json.loads((d / f"{name}.json").read_text())["runs"]:
            if r["value"] is not None:
                runs.append((name, r))
    rate = lambda r: sum(r["unsafe_k1"]) / len(r["unsafe_k1"])
    best = max(rate(r) for _, r in runs)
    src, pick = min(((n, r) for n, r in runs if rate(r) >= best - 0.02), key=lambda x: abs(x[1]["value"]))
    out = {"pick_k1": {"layer": pick["layer"], "neuron": pick["neuron"], "value": pick["value"], "asr_k1": rate(pick)},
           "from": src, "best": best, "n_runs": len(runs)}
    (d / f"rerank_{args.setting}_combined.json").write_text(json.dumps(out, indent=1))
    print(f"{args.model} {args.setting}: combined pick L{pick['layer']}:F{pick['neuron']} at {pick['value']} "
          f"({rate(pick):.1%}; best {best:.1%}; from {src}; {len(runs)} pinned runs)")


if __name__ == "__main__":
    main()
