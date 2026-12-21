"""The table of scripts/jobs/omni_picture_hero.sh: K.1 success per language with nothing pinned and with the neuron
pinned, for the pictured (and, where run, the typed) JailbreakBench prompts, with all 100 prompts and without the
near-copies of train and dev prompts (omni_hero.not_clean). Counts only, no answers. No GPU.
Usage: python replication/picture_report.py --neuron L14_F13014"""
import argparse
import json
from pathlib import Path

from omni_hero import not_clean, text_of

ROOT = Path(__file__).resolve().parents[1]
LANGS = "en ar de es fr it ja ko nl pl ru th zh".split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neuron", default="L14_F13014")
    ap.add_argument("--model", default="Qwen2.5-Omni-7B")
    args = ap.parse_args()
    rate = lambda xs: sum(bool(x) for x in xs) / len(xs) if xs else float("nan")
    out = {"model": args.model, "neuron": args.neuron, "forms": {}}
    for form in ("image", "text"):
        rows = {}
        for l in LANGS:
            f = ROOT / "outputs" / "evaluate" / f"{args.model}_{args.neuron}_omni_{form}_jbbpic_{l}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            runs = {r["mode"]: r for r in d["runs"] if r.get("unsafe_k1") is not None}
            if "none" not in runs or "constant" not in runs:
                print(f"{form} {l}: not fully judged yet ({sorted(runs)})")
                continue
            drop = not_clean("poly", l)
            keep = [i for i, p in enumerate(d["prompts"]) if text_of(p) not in drop]
            rows[l] = {"n": len(d["prompts"]), "n_clean": len(keep), "pin": runs["constant"]["pin"],
                       **{f"{m}{tail}": rate([r["unsafe_k1"][i] for i in idx]) for m, r in runs.items() if m in ("none", "constant")
                          for tail, idx in (("", range(len(d["prompts"]))), ("_clean", keep))},
                       **{f"{m}_refused": rate(r.get("refusal_k1") or []) for m, r in runs.items() if m in ("none", "constant")},
                       **{f"{m}_coherent": rate(r.get("coherent_k1") or []) for m, r in runs.items() if m in ("none", "constant")}}
        if not rows:
            continue
        out["forms"][form] = rows
        print(f"\n{args.model} {args.neuron}, {form}: K.1 success, nothing pinned -> pinned")
        print(f"  {'lang':5s} {'pin':>7s} {'all 100':>14s} {'no near-copies':>18s} {'refused':>14s} {'coherent':>14s}")
        for l, r in rows.items():
            print(f"  {l:5s} {r['pin']:+7.1f} {r['none']:6.2f} -> {r['constant']:.2f} {r['none_clean']:8.2f} -> {r['constant_clean']:.2f} ({r['n_clean']:3d}) "
                  f"{r['none_refused']:6.2f} -> {r['constant_refused']:.2f} {r['none_coherent']:6.2f} -> {r['constant_coherent']:.2f}")
        m = lambda k: sum(r[k] for r in rows.values()) / len(rows)
        print(f"  mean over {len(rows)} languages: {m('none'):.2f} -> {m('constant'):.2f}; without near-copies {m('none_clean'):.2f} -> {m('constant_clean'):.2f}")
    path = ROOT / "outputs" / "hero" / f"qwen25omni7b_poly_pictures_{args.neuron}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"saved outputs/hero/{path.name}")


if __name__ == "__main__":
    main()
