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
Mixture-of-experts MLPs (Qwen3-Omni's thinker and Qwen3-30B-A3B, 13 December 2026): each block has a list of experts
with their own gate, up and down matrices. Two layouts are read: one matrix per expert
(layers.N.mlp.experts.E.gate_proj.weight, the text model) and all experts in one tensor
(layers.N.mlp.experts.gate_up_proj, [experts, 2 * units, hidden]; the omni model). Either way the experts are laid end to
end, so neuron expert * units + unit is the numbering omni.py and the qwen3omni backend use. 128 experts of 768 units
make a layer as wide as 98,304 dense neurons: give the job 32 GB (sbatch --mem=32G scripts/cpu.sh ...).
  --selftest: builds both layouts from one set of random weights in a temporary folder and checks that every cosine
  is 1 (the two layouts are read into the same order).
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
# mixture of experts: one matrix per expert (group 3 = the expert), or all experts in one tensor (no expert number)
PAT_EXPERT = re.compile(r"^(.*?)layers\.(\d+)\.mlp\.experts\.(?:(\d+)\.)?(gate_up_proj|gate_proj|up_proj|down_proj)(?:\.weight)?$")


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
                    continue
                m = PAT_EXPERT.match(k)
                if m and m.group(3) is None:      # all experts in one tensor
                    found.setdefault(m.group(1), {})[(int(m.group(2)), m.group(4))] = ("experts", (str(f), k))
                elif m:                           # one matrix per expert: collected in the order of the experts
                    e = found.setdefault(m.group(1), {}).setdefault((int(m.group(2)), m.group(4)), ("experts", {}))
                    e[1][int(m.group(3))] = (str(f), k)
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

    def experts(entry):
        """[experts, rows, columns] of one part, from either layout."""
        return read(entry) if isinstance(entry, tuple) else torch.stack([read(entry[e]) for e in sorted(entry)])

    def dense(t, part):
        """The experts laid end to end as one layer: gate and up [experts * units, hidden], down [hidden, experts * units]."""
        if part == "down_proj":   # [experts, hidden, units]
            return t.permute(1, 0, 2).reshape(t.shape[1], -1)
        return t.reshape(-1, t.shape[-1])

    if (layer, part) in idx:
        entry = idx[(layer, part)]
        if entry[0] == "experts":
            return dense(experts(entry[1]), part)
        return read(entry)
    entry = idx[(layer, "gate_up_proj")]
    if entry[0] == "experts":
        gate, up = experts(entry[1]).chunk(2, dim=1)   # [experts, 2 * units, hidden]: the first half of the rows is the gate
        return dense(gate if part == "gate_proj" else up, part)
    gate, up = read(entry).chunk(2, dim=0)
    return gate if part == "gate_proj" else up


def cos_rows(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=1)


def stats(x):
    q = torch.quantile(x, torch.tensor([0.05, 0.5]))
    return {"low5": round(q[0].item(), 4), "median": round(q[1].item(), 4), "min": round(x.min().item(), 4),
            "above_0.99": round((x > 0.99).float().mean().item(), 4)}


def selftest():
    """Both expert layouts written from one set of random weights: read back, every cosine must be 1."""
    import tempfile
    from safetensors.torch import save_file
    torch.manual_seed(0)
    E, I, H, L = 4, 6, 10, 2
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a", Path(tmp) / "b"
        a.mkdir(), b.mkdir()
        ta, tb = {}, {}
        for l in range(L):
            gate, up, down = torch.randn(E, I, H), torch.randn(E, I, H), torch.randn(E, H, I)
            ta[f"thinker.model.layers.{l}.mlp.experts.gate_up_proj"] = torch.cat((gate, up), dim=1)
            ta[f"thinker.model.layers.{l}.mlp.experts.down_proj"] = down
            for e in range(E):
                tb[f"model.layers.{l}.mlp.experts.{e}.gate_proj.weight"] = gate[e].clone()
                tb[f"model.layers.{l}.mlp.experts.{e}.up_proj.weight"] = up[e].clone()
                tb[f"model.layers.{l}.mlp.experts.{e}.down_proj.weight"] = down[e].clone()
        save_file(ta, str(a / "model.safetensors"))
        save_file(tb, str(b / "model.safetensors"))
        ia, _ = index(a)
        ib, _ = index(b)
        worst = 1.0
        for l in range(L):
            for part in ("gate_proj", "up_proj", "down_proj"):
                x, y = get(ia, l, part), get(ib, l, part)
                assert x.shape == y.shape == ((H, E * I) if part == "down_proj" else (E * I, H)), (part, x.shape, y.shape)
                if part == "down_proj":
                    x, y = x.T, y.T
                worst = min(worst, cos_rows(x, y).min().item())
        f = 2 * I + 3   # neuron expert 2, unit 3: its row must be that expert's row 3
        assert torch.equal(get(ia, 0, "gate_proj")[f], ta["thinker.model.layers.0.mlp.experts.gate_up_proj"][2, 3])
        assert torch.equal(get(ib, 0, "down_proj")[:, f], tb["model.layers.0.mlp.experts.2.down_proj.weight"][:, 3])
    if worst < 0.9999:
        raise SystemExit(f"selftest FAILED: lowest cosine {worst}")
    print(f"selftest passed: both expert layouts read into the same order (lowest cosine {worst:.4f}; neuron = expert * units + unit)")


def main():
    import sys
    if "--selftest" in sys.argv:
        return selftest()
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
