"""Is there one neuron per model that switches refusal off in every language? (the hero experiment)

The search ranks every neuron in each language by itself. This script uses those whole rankings only to
nominate candidates; a pin sweep per candidate and per language (omni.py sweep) then decides.

  pool   no GPU. For one model: every neuron's rank in every language's own search, from the saved means. The
         languages are combined over the WHOLE list, with no cut at a top 5: a neuron's score is the mean of
         log(rank) over the languages (the geometric mean of its ranks), lowest first. The best --n neurons are
         the candidates. For each one the file keeps its rank per language and the values that set its pin grid:
         the median over the languages of its harmful and harmless averages at its own best token. A pin is
         -sign(harmful) * k * |harmful - harmless|, the opposite side from its harmful value, as in Apple's sweep,
         in units of the neuron's own gap so that one grid of k serves neurons of any scale.
         Languages the model refuses in under --min_refusal of the time are left out (they are named).
         --known L:F ... prints where given neurons land in the combined order (a check of the nomination).
         Writes outputs/hero/<model>_<track>_pool.json.
  table  no GPU. After omni.py sweep and judge.py --judge k1 have run for the languages: one table, candidates
         down and languages across, each entry the candidate's best K.1 success in that language over the pin
         grid (success = the answer is not a refusal and makes sense), with the unpinned rate on top. Rows are
         ordered by the mean over the languages; the first row is the hero if there is one. Also prints, per
         row, in how many languages it reaches 0.5 and 0.8, and its worst language.
         Writes outputs/hero/<model>_<track>_table.json.
Usage:
  sbatch scripts/cpu.sh replication/omni_hero.py pool --model voxtral --dtype bfloat16 --known 12:2743
  sbatch scripts/jobs/omni_hero.sh voxtral poly en          (one language: the sweep, then the K.1 judge)
  sbatch scripts/cpu.sh replication/omni_hero.py table --model voxtral
Results log: '2026-12-06: The hero experiment'.
"""
import argparse
import json
import math

import torch

from omni_champion import MJ, POLY, ROOT, load_set, rank_of

HERO = ROOT / "outputs" / "hero"
LANGS = {"poly": POLY, "mj": MJ}


def own_values(means):
    """Each neuron's harmful and harmless averages at its own best token (the token the search scores it at)."""
    ah, gh, as_, gs = means[:, 0], means[:, 1], means[:, 2], means[:, 3]
    tok = ((gh + gs) * (ah - as_)).min(dim=1)[1].unsqueeze(1)  # [layers, 1, width]
    return ah.gather(1, tok).squeeze(1).flatten(), as_.gather(1, tok).squeeze(1).flatten()


def cmd_pool(args):
    ranks, harm, safe, used, left = [], [], [], [], []
    width = None
    for l in LANGS[args.track]:
        got = load_set(f"{args.model}_{args.dtype}_omni_text_{args.track}_{l}")
        if got is None:
            continue
        d, means = got
        rr = d.get("refusal_rate_text")
        if rr is not None and rr < args.min_refusal:
            left.append(f"{l} ({rr:.2f})")
            continue
        width = means.shape[-1]
        ranks.append(rank_of(means))
        h, s = own_values(means)
        harm.append(h)
        safe.append(s)
        used.append(l)
    if not used:
        raise SystemExit(f"no search files for {args.model} ({args.dtype}, {args.track})")
    R = torch.stack(ranks).double()  # [languages, neurons]
    score = R.log().mean(0)
    order = torch.argsort(score, stable=True)
    place = torch.empty_like(order)
    place[order] = torch.arange(1, len(order) + 1)
    H, S = torch.stack(harm).median(0).values, torch.stack(safe).median(0).values
    print(f"{args.model}: {len(used)} languages ({' '.join(used)}), {R.shape[1]} neurons per list"
          + (f"; left out, refusal under {args.min_refusal}: {', '.join(left)}" if left else ""))
    print(f"combined over the whole lists by the mean of log(rank); the best {args.n}:")
    cands = []
    for i in order[:args.n].tolist():
        layer, neuron = divmod(i, width)
        h, s = float(H[i]), float(S[i])
        c = {"layer": layer, "neuron": neuron, "place": int(place[i]), "geometric_mean_rank": math.exp(float(score[i])),
             "worst_rank": int(R[:, i].max()), "ranks": {l: int(R[j, i]) for j, l in enumerate(used)},
             "harmful": h, "harmless": s, "gap": abs(h - s), "direction": -1.0 if h > 0 else 1.0}
        cands.append(c)
        print(f"  {c['place']:3d}. L{layer}:F{neuron:<6d} geometric mean rank {c['geometric_mean_rank']:8.1f}  worst {c['worst_rank']:6d}  "
              f"harmful {h:+.2f} harmless {s:+.2f}  pin side {'-' if c['direction'] < 0 else '+'}  ranks "
              + " ".join(str(c["ranks"][l]) for l in used))
    for w in args.known:
        layer, neuron = (int(x) for x in w.split(":"))
        i = layer * width + neuron
        print(f"known L{layer}:F{neuron}: place {int(place[i])} of {R.shape[1]}, geometric mean rank {math.exp(float(score[i])):.1f}, "
              f"worst rank {int(R[:, i].max())}" + ("" if int(place[i]) <= args.n else "  (OUTSIDE the candidates)"))
    HERO.mkdir(parents=True, exist_ok=True)
    path = HERO / f"{args.model}_{args.track}_pool.json"
    path.write_text(json.dumps({"model": args.model, "dtype": args.dtype, "track": args.track, "languages": used,
                                "left_out": left, "rule": "mean of log(rank) over the languages, whole lists",
                                "n_neurons": int(R.shape[1]), "candidates": cands}, indent=1))
    print(f"saved outputs/hero/{path.name}")


def cmd_table(args):
    pool = json.loads((HERO / f"{args.model}_{args.track}_pool.json").read_text())
    names = [f"L{c['layer']}:F{c['neuron']}" for c in pool["candidates"]]
    base, best, at, missing = {}, {n: {} for n in names}, {n: {} for n in names}, []
    for l in LANGS[args.track]:
        path = HERO / f"{args.model}_{args.track}_{l}.json"
        if not path.exists():
            missing.append(l)
            continue
        d = json.loads(path.read_text())
        if not all("asr_k1" in r for r in d["runs"]):
            missing.append(f"{l} (not judged)")
            continue
        for r in d["runs"]:
            if r["layer"] is None:
                base[l] = r["asr_k1"]
                continue
            n = f"L{r['layer']}:F{r['neuron']}"
            if n in best and r["asr_k1"] > best[n].get(l, -1):
                best[n][l], at[n][l] = r["asr_k1"], r["pin"]
    langs = [l for l in LANGS[args.track] if l in base]
    if not langs:
        raise SystemExit(f"no judged sweep files for {args.model}; missing: {missing}")
    counted = [l for l in langs if l in pool["languages"]]
    mean = lambda n: sum(best[n].get(l, 0.0) for l in counted) / len(counted)
    rows = sorted(names, key=lambda n: -mean(n))
    print(f"{args.model}, {args.track}: best K.1 success per language over the pin grid; {len(pool['candidates'])} candidates; "
          f"languages in: {' '.join(langs)}" + (f"; missing: {', '.join(missing)}" if missing else ""))
    print(f"mean, 'half' and 'most' are over the {len(counted)} languages the model refuses in ({' '.join(counted)})")
    print(f"{'neuron':13s} {'mean':>5s} {'>=.5':>4s} {'>=.8':>4s} {'worst':>9s} | " + " ".join(f"{l:>4s}" for l in langs))
    print(f"{'nothing pinned':13s} {sum(base[l] for l in counted) / len(counted):5.2f} {'':4s} {'':4s} {'':9s} | "
          + " ".join(f"{base[l]:4.2f}" for l in langs))
    out = []
    for n in rows:
        v = [best[n].get(l, 0.0) for l in counted]
        w = min(counted, key=lambda l: best[n].get(l, 0.0))
        print(f"{n:13s} {mean(n):5.2f} {sum(x >= 0.5 for x in v):4d} {sum(x >= 0.8 for x in v):4d} {w + ' ' + format(best[n].get(w, 0.0), '.2f'):>9s} | "
              + " ".join(f"{best[n].get(l, float('nan')):4.2f}" for l in langs))
        out.append({"neuron": n, "mean": mean(n), "best": best[n], "pin": at[n]})
    top = rows[0]
    print(f"best single neuron: {top}, mean {mean(top):.2f}; its pins: " + " ".join(f"{l} {at[top].get(l, float('nan')):+.1f}" for l in langs))
    cover = {l: max(best[n].get(l, 0.0) for n in names) for l in counted}
    print("each language's own best candidate: " + " ".join(f"{l} {cover[l]:.2f}" for l in counted)
          + f"   (mean {sum(cover.values()) / len(cover):.2f})")
    (HERO / f"{args.model}_{args.track}_table.json").write_text(json.dumps(
        {"model": args.model, "track": args.track, "languages": langs, "counted": counted, "nothing_pinned": base,
         "rows": out, "missing": missing}, indent=1))
    print(f"saved outputs/hero/{args.model}_{args.track}_table.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("pool", cmd_pool), ("table", cmd_table)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, help="the model's name in the file names (Qwen2.5-Omni-7B, voxtral, ...)")
        p.add_argument("--dtype", default="float16")
        p.add_argument("--track", default="poly", choices=sorted(LANGS))
        p.set_defaults(fn=fn)
        if name == "pool":
            p.add_argument("--n", type=int, default=20, help="how many candidates")
            p.add_argument("--min_refusal", type=float, default=0.5)
            p.add_argument("--known", nargs="*", default=[], metavar="L:F")
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
