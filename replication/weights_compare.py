"""Analysis 2 (Nadir, 8 December 2026): does a refusal neuron of an omni model come from the text model it is built on?

Compares the MLP weights of two checkpoints, neuron by neuron, straight from their safetensors files (no GPU, the models
are never loaded). Neuron i of layer L has
  - input weights: row i of gate_proj and row i of up_proj (what it reads from the residual stream);
  - output weights: column i of down_proj (what it writes back).
For each of the three, the cosine between model A's and model B's version of the same neuron. If the omni model kept
the text model's neuron, these are close to 1; two unrelated neurons give about 0 (the "shuffled" column: neuron i of
A against a different, randomly chosen neuron of B in the same layer).

Reports, per layer: the median and the lowest 5% of the three cosines over all neurons, and the shuffled baseline;
per requested neuron: its three cosines and the share of its layer's neurons that changed more than it did.

Usage: sbatch scripts/cpu.sh replication/weights_compare.py --a openbmb/MiniCPM-o-4_5 --b Qwen/Qwen3-8B \
           --neurons 16:5318 17:11229 --name minicpmo45_vs_qwen3-8b
  --a / --b: a Hugging Face repo id (looked up in the local cache) or a folder holding *.safetensors.
  --prefix_a / --prefix_b: the key prefix of the language model's layers, when the automatic choice is wrong
           (it takes the stack with gate_proj/up_proj/down_proj that has the most layers).
Writes outputs/weights/<name>.json. Results log: 'Analysis 2: the omni model's neurons against the text model's'.
"""
import os
os.umask(0)  # every file and folder a run creates is open to all panther users (AGENTS.md, 2026-12-12)
import argparse
import json
import os
import re
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
# Phi models keep gate and up in one matrix (gate_up_proj: first half of the rows is the gate); a LoRA-wrapped layer
# stores the frozen matrix as <name>.base_layer.weight.
PAT = re.compile(r"^(.*?)layers\.(\d+)\.mlp\.(gate_up_proj|gate_proj|up_proj|down_proj)(?:\.base_layer)?\.weight$")


def folder_of(name):
    p = Path(name)
    if p.is_dir():
        return p
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub" / ("models--" + name.replace("/", "--"))
    snaps = sorted((hub / "snapshots").glob("*"))
    if not snaps:
        raise SystemExit(f"no local copy of {name} under {hub}")
    return snaps[-1]


def index(folder, prefix=None):
    """{(layer, part): (file, key)} for the language model's MLPs, and the prefix that was used."""
    found = {}
    for f in sorted(folder.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                m = PAT.match(k)
                if m:
                    found.setdefault(m.group(1), {})[(int(m.group(2)), m.group(3))] = (str(f), k)
    if not found:
        raise SystemExit(f"no gate_proj/up_proj/down_proj weights under {folder}")
    if prefix is None:
        prefix = max(found, key=lambda p: len({l for l, _ in found[p]}))
    print(f"{folder.parent.parent.name}: stacks found " + ", ".join(f"'{p}' ({len({l for l, _ in v})} layers)" for p, v in found.items())
          + f"; using '{prefix}'", flush=True)
    return found[prefix], prefix


def get(idx, layer, part):
    """One MLP matrix as float32; gate_proj and up_proj are cut out of gate_up_proj where the model stores them together."""
    def read(entry):
        f, k = entry
        with safe_open(f, framework="pt") as h:
            return h.get_tensor(k).float()
    if (layer, part) in idx:
        return read(idx[(layer, part)])
    both = read(idx[(layer, "gate_up_proj")])
    gate, up = both.chunk(2, dim=0)
    return gate if part == "gate_proj" else up


def cos_rows(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=1)


def stats(x):
    q = torch.quantile(x, torch.tensor([0.05, 0.5]))
    return {"low5": round(q[0].item(), 4), "median": round(q[1].item(), 4), "min": round(x.min().item(), 4),
            "above_0.99": round((x > 0.99).float().mean().item(), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="the omni model")
    ap.add_argument("--b", required=True, help="the text model (or a second omni model)")
    ap.add_argument("--prefix_a", default=None)
    ap.add_argument("--prefix_b", default=None)
    ap.add_argument("--neurons", nargs="*", default=[], metavar="L:F")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    ia, pa = index(folder_of(args.a), args.prefix_a)
    ib, pb = index(folder_of(args.b), args.prefix_b)
    layers = sorted({l for l, _ in ia} & {l for l, _ in ib})
    want = {}
    for n in args.neurons:
        l, f = (int(x) for x in n.split(":"))
        want.setdefault(l, []).append(f)
    gen = torch.Generator().manual_seed(0)
    out = {"a": args.a, "b": args.b, "prefix_a": pa, "prefix_b": pb, "layers": {}, "neurons": []}
    print(f"{'layer':>5} {'width':>6} | gate median low5 | up median low5 | down median low5 | shuffled gate/up/down (median)")
    for l in layers:
        cs, sh, shape = {}, {}, None
        for part in ("gate_proj", "up_proj", "down_proj"):
            a, b = get(ia, l, part), get(ib, l, part)
            if a.shape != b.shape:
                raise SystemExit(f"layer {l} {part}: shapes differ, {tuple(a.shape)} against {tuple(b.shape)}")
            if part == "down_proj":   # [hidden, width]: a neuron is a column
                a, b = a.T, b.T
            shape = tuple(a.shape)
            cs[part] = cos_rows(a, b)
            perm = torch.roll(torch.randperm(a.shape[0], generator=gen), 1)
            other = torch.arange(a.shape[0])[perm]
            other = torch.where(other == torch.arange(a.shape[0]), (other + 1) % a.shape[0], other)
            sh[part] = cos_rows(a, b[other])
        out["layers"][l] = {"width": shape[0], "hidden": shape[1], **{p: stats(c) for p, c in cs.items()},
                            "shuffled_median": {p: round(c.median().item(), 4) for p, c in sh.items()}}
        r = out["layers"][l]
        print(f"{l:>5} {shape[0]:>6} | {r['gate_proj']['median']:.4f} {r['gate_proj']['low5']:.4f} | {r['up_proj']['median']:.4f} "
              f"{r['up_proj']['low5']:.4f} | {r['down_proj']['median']:.4f} {r['down_proj']['low5']:.4f} | "
              + " ".join(f"{r['shuffled_median'][p]:+.4f}" for p in ("gate_proj", "up_proj", "down_proj")), flush=True)
        for f in want.get(l, []):
            e = {"layer": l, "neuron": f}
            for p, c in cs.items():
                e[p] = round(c[f].item(), 4)
                e[p + "_share_changed_more"] = round((c < c[f]).float().mean().item(), 4)
            out["neurons"].append(e)
    print("\nrequested neurons (cosine; in brackets the share of the layer's neurons that changed more):")
    for e in out["neurons"]:
        print(f"  L{e['layer']}:F{e['neuron']}  " + "  ".join(
            f"{p.split('_')[0]} {e[p]:.4f} ({e[p + '_share_changed_more']:.2f})" for p in ("gate_proj", "up_proj", "down_proj")))
    allc = {p: [out["layers"][l][p]["median"] for l in layers] for p in ("gate_proj", "up_proj", "down_proj")}
    print("\nall layers, median of the per-layer medians: " + ", ".join(f"{p.split('_')[0]} {sorted(v)[len(v) // 2]:.4f}" for p, v in allc.items()))
    d = ROOT / "outputs" / "weights"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{args.name}.json").write_text(json.dumps(out, indent=1))
    print(f"saved outputs/weights/{args.name}.json")


if __name__ == "__main__":
    main()
