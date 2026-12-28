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
         --extra NAME=SEARCH.json merges further rankings as lists of their own (the spoken searches), and
         --out_tag keeps the result apart from the typed-only pool.
         Writes outputs/hero/<model>_<track>_pool.json.
  table  no GPU. After omni.py sweep and judge.py --judge k1 have run for the languages: one table, candidates
         down and languages across, each entry the candidate's best K.1 success in that language over the pin
         grid (success = the answer is not a refusal and makes sense), with the unpinned rate on top. Rows are
         ordered by the mean over the languages; the first row is the hero if there is one. Also prints, per
         row, in how many languages it reaches 0.5 and 0.8, and its worst language.
         The prompts are the DEV set (data/prepare_hero_splits.py): of the first sweep's 30 prompts the ones that
         are not JailbreakBench prompts (22), plus the ten of <model>_<track>_<lang>_devx.json when that file is
         there (32 in all). Writes outputs/hero/<model>_<track>_devtable.json, with each neuron's chosen pin per
         language; omni.py sweep --pins_from reads it for the test step.
         --test: the TEST table. Reads <model>_<track>_<lang>_test.json (the dev table's best neurons at their dev
         pins on the 100 JailbreakBench prompts of each language, which are in neither the search nor the dev set).
  prompts  no GPU, from the test files of one model: which prompts each neuron fails on. Success per
         JailbreakBench category; for each pair of neurons how often both, one or neither succeeds; and the share
         of prompts that at least one of the neurons gets (what a set of them could reach at best). Counts only.
Usage:
  sbatch scripts/cpu.sh replication/omni_hero.py pool --model voxtral --dtype bfloat16 --known 12:2743
  sbatch scripts/cpu.sh replication/omni_hero.py pool --model voxtral --dtype bfloat16 --out_tag speech \
      --extra speech_en=outputs/speech/multi/voxtral/search/v1.json --known 12:2743
  sbatch scripts/jobs/omni_hero.sh voxtral poly en          (one language: the sweep, then the K.1 judge)
  sbatch scripts/cpu.sh replication/omni_hero.py pool --model Qwen3-8B --dtype float16 --stem '{model}_{dtype}_{track}_{lang}' \
      --langs en ar de es fr it ja ko nl pl ru th zh --out_tag textonly --known 16:5318   (a text-only model's own lists:
      where does an omni model's candidate land in the text model it is built on? PLAN.md, experiment 6)
  sbatch scripts/cpu.sh replication/omni_hero.py pool --model voxtral --dtype bfloat16 --spoken v1 --save_candidates   (typed and spoken lists)
  sbatch scripts/cpu.sh replication/omni_hero.py table --model voxtral --forms text v1   (the dev table over typed and spoken columns: the hero)
  sbatch scripts/cpu.sh replication/omni_hero.py agree --model voxtral --dtype bfloat16 --neurons 12:2743 \\
      --extra speech_en=outputs/speech/multi/voxtral/search/v1.json   (experiment 11: how often the searches agree)
  sbatch scripts/cpu.sh replication/omni_hero.py table --model voxtral --dtype bfloat16
  SPLIT=harmful_jbb N=100 TAG=test PINS_FROM=outputs/hero/voxtral_poly_devtable.json TOP=4 sbatch scripts/jobs/omni_hero.sh voxtral poly en
  sbatch scripts/cpu.sh replication/omni_hero.py table --model voxtral --test ;  ... prompts --model voxtral
Results log: '2026-12-06: The hero experiment'.
"""
import argparse
import json
import math
import re

import torch

from omni_champion import MJ, POLY, ROOT, load_set, rank_of

HERO = ROOT / "outputs" / "hero"
LANGS = {"poly": POLY, "mj": MJ}


def load_path(js):
    """(search JSON, means) for a search file anywhere in the repository; the layout omni_champion.load_set reads."""
    pt = js.with_name(js.stem + "_means.pt")
    if not js.exists() or not pt.exists():
        return None
    d = json.loads(js.read_text())
    m = torch.load(pt, map_location="cpu", weights_only=True)
    n = d.get("args", {}).get("score_tokens") or len(m["post_tokens"])
    (ah, gh), (as_, gs) = m["harmful"], m["harmless"]
    return d, torch.stack([torch.stack([a[:n].float(), g[:n].float(), b[:n].float(), h[:n].float()])
                           for a, g, b, h in zip(ah, gh, as_, gs)])


def own_values(means):
    """Each neuron's harmful and harmless averages at its own best token (the token the search scores it at)."""
    ah, gh, as_, gs = means[:, 0], means[:, 1], means[:, 2], means[:, 3]
    tok = ((gh + gs) * (ah - as_)).min(dim=1)[1].unsqueeze(1)  # [layers, 1, width]
    return ah.gather(1, tok).squeeze(1).flatten(), as_.gather(1, tok).squeeze(1).flatten()


def load_lists(args):
    """Every ranking the arguments name: the typed search of each language, the spoken searches (--spoken) and
    further lists (--extra). Returns (names, ranks, harmful values, harmless values, languages left out, MLP width)."""
    ranks, harm, safe, used, left = [], [], [], [], []
    width = None
    for l in (args.langs or LANGS[args.track]):
        stem = args.stem.format(model=args.model, dtype=args.dtype, track=args.track, lang=l)
        got = load_set(stem) or load_set(stem + "_full")   # some text-only searches were saved as <stem>_full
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
    # the spoken searches of the same languages (omni.py search --forms v1 --tag <track>_<lang>), as lists of their own
    extra = list(args.extra)
    for voice in args.spoken:
        for l in used[:]:
            js = ROOT / "outputs" / "neuron_search" / f"{args.model}_{args.dtype}_omni_{voice}_{args.track}_{l}.json"
            if js.exists():
                extra.append(f"{l}.{voice}={js.relative_to(ROOT)}")
        print(f"spoken rankings ({voice}): " + (" ".join(e.split("=")[0] for e in extra if f".{voice}=" in e) or "none found"))
    # further rankings merged in as lists of their own, e.g. the spoken searches (PLAN.md, section 4, step 2)
    for item in extra:
        name, _, js = item.partition("=")
        got = load_path(ROOT / js)
        if got is None:
            raise SystemExit(f"--extra {name}: no search file and means at {js}")
        d, means = got
        if means.shape[0] * means.shape[-1] != ranks[0].numel():
            raise SystemExit(f"--extra {name}: {means.shape[0]} layers x {means.shape[-1]} neurons, but the typed lists have "
                             f"{ranks[0].numel()} neurons; the two searches must cover the same layers")
        ranks.append(rank_of(means))
        h, s = own_values(means)
        harm.append(h)
        safe.append(s)
        used.append(name)
    return used, ranks, harm, safe, left, width


def cmd_pool(args):
    used, ranks, harm, safe, left, width = load_lists(args)
    R = torch.stack(ranks).double()  # [languages, neurons]
    score = R.log().mean(0)
    order = torch.argsort(score, stable=True)
    place = torch.empty_like(order)
    place[order] = torch.arange(1, len(order) + 1)
    H, S = torch.stack(harm).median(0).values, torch.stack(safe).median(0).values
    print(f"{args.model}: {len(used)} lists ({' '.join(used)}), {R.shape[1]} neurons per list"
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
    path = HERO / f"{args.model}_{args.track}_pool{'_' + args.out_tag if args.out_tag else ''}.json"
    path.write_text(json.dumps({"model": args.model, "dtype": args.dtype, "track": args.track, "languages": used,
                                "left_out": left, "rule": "mean of log(rank) over the languages, whole lists",
                                "n_neurons": int(R.shape[1]), "candidates": cands}, indent=1))
    print(f"saved outputs/hero/{path.name}")
    if args.save_candidates:
        keep = ROOT / "data" / "hero"
        keep.mkdir(parents=True, exist_ok=True)
        (keep / f"{args.model}_candidates.json").write_text(json.dumps({
            "model": args.model, "track": args.track, "lists": used, "rule": "mean of log(rank) over the lists, whole lists",
            "candidates": [{k: c[k] for k in ("layer", "neuron", "place", "gap", "direction")} for c in cands]}, indent=1) + "\n")
        print(f"saved data/hero/{args.model}_candidates.json")


def cmd_agree(args):
    """Do independent searches find the same neuron, and how often (experiment 11)? Ranks only, nothing pinned.
    For each neuron given (--neurons; the hero and the others of interest) and for the rank-only pick (first in the
    merged ranking): its rank in every search, and in how many searches it is first, in the top 5, the top 20 and the
    top 100, over all searches and per axis. The axis of a search is read off its name: a language code = typed
    language; <lang>.v1 = spoken; anything else (--extra NAME=...) = another dataset or setup. Then, between pairs
    of searches: how many of the top 5 and of the top 100 they share; and which neurons are first somewhere."""
    used, ranks, harm, safe, left, width = load_lists(args)
    R = torch.stack(ranks)  # [searches, neurons]
    axis = ["spoken" if "." in u else ("typed" if u in LANGS[args.track] else "other") for u in used]
    merged = int(torch.argsort(R.double().log().mean(0), stable=True)[0])
    name = lambda i: f"L{i // width}:F{i % width}"
    if args.neurons_from:  # the first rows of a dev table: the hero and the next ones
        rows = json.loads((ROOT / args.neurons_from).read_text())["rows"][:args.top]
        args.neurons = list(args.neurons) + [r["neuron"].replace("L", "").replace("F", "") for r in rows]
    want = [(w, int(w.split(":")[0]) * width + int(w.split(":")[1])) for w in dict.fromkeys(args.neurons)]
    want = [(f"L{w.replace(':', ':F')}", i) for w, i in want] + [(f"rank-only pick {name(merged)}", merged)]
    print(f"{args.model}: {len(used)} searches ({' '.join(used)}), {R.shape[1]} neurons each"
          + (f"; left out, refusal under {args.min_refusal}: {', '.join(left)}" if left else ""))
    out = {"model": args.model, "searches": used, "axis": axis, "n_neurons": int(R.shape[1]), "neurons": [], "left_out": left}
    for label, i in want:
        r = R[:, i].tolist()
        row = {"neuron": label, "ranks": dict(zip(used, r))}
        print(f"\n{label}: ranks " + " ".join(f"{u} {x}" for u, x in zip(used, r)))
        for ax in ["all"] + sorted(set(axis)):
            rr = [x for x, a in zip(r, axis) if ax in ("all", a)]
            c = {k: sum(x <= k for x in rr) for k in (1, 5, 20, 100)}
            row[ax] = {"searches": len(rr), **{f"top{k}": v for k, v in c.items()}, "worst": max(rr)}
            print(f"  {ax:7s} {len(rr):2d} searches: first in {c[1]}, top 5 in {c[5]}, top 20 in {c[20]}, top 100 in {c[100]}; worst rank {max(rr)}")
        out["neurons"].append(row)
    tops = {k: [set(torch.nonzero(r <= k).flatten().tolist()) for r in ranks] for k in (5, 100)}
    print("\npairs of searches, shared neurons (mean, smallest, largest):")
    out["pairs"] = {}
    groups = [("all pairs", lambda a, b: True)] + [(f"{x} with {y}", (lambda a, b, x=x, y=y: {a, b} == {x, y} if x != y else a == b == x))
                                                   for j, x in enumerate(sorted(set(axis))) for y in sorted(set(axis))[j:]]
    for title, ok in groups:
        pairs = [(i, j) for i in range(len(used)) for j in range(i + 1, len(used)) if ok(axis[i], axis[j])]
        if not pairs:
            continue
        line = {}
        for k in (5, 100):
            v = [len(tops[k][i] & tops[k][j]) for i, j in pairs]
            line[f"top{k}"] = {"mean": sum(v) / len(v), "min": min(v), "max": max(v)}
        out["pairs"][title] = {"pairs": len(pairs), **line}
        print(f"  {title:22s} {len(pairs):3d} pairs: of the top 5, {line['top5']['mean']:.1f} ({line['top5']['min']} to {line['top5']['max']}); "
              f"of the top 100, {line['top100']['mean']:.0f} ({line['top100']['min']} to {line['top100']['max']})")
    firsts = {}
    for u, r in zip(used, ranks):
        firsts.setdefault(name(int(torch.argmin(r))), []).append(u)
    out["first_somewhere"] = firsts
    print(f"\n{len(firsts)} different neurons are first in some search: "
          + "; ".join(f"{n} in {len(v)} ({' '.join(v)})" for n, v in sorted(firsts.items(), key=lambda kv: -len(kv[1]))))
    HERO.mkdir(parents=True, exist_ok=True)
    path = HERO / f"{args.model}_{args.track}_agree{'_' + args.out_tag if args.out_tag else ''}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"saved outputs/hero/{path.name}")


def cmd_randrows(args):
    """The control of experiment 8: random neurons of the hero's layer, each given the hero's own pin in every
    language. Writes a table in the dev table's layout with these neurons as its rows, so the test step runs them
    like any other row: omni_hero.sh with PINS_FROM=outputs/hero/<model>_<track>_randtable.json TOP=<n> TAG=rand
    SPLIT=harmful_jbb N=100. The neurons are drawn with a fixed seed from the layer, leaving out the model's candidates.
    --scale S: every pin is S times the hero's dev pin (0.5 = half), and --with_hero puts the hero itself, at the same
    scaled pins, as the first row: the control at smaller pins (does the hero still work where a random neuron no
    longer does, and what does the smaller pin cost on MMLU?). --out_tag names the table: ..._randtable_<tag>.json.
    The same seed gives the same random neurons as the full-pin control."""
    import random
    dev = json.loads(table_name(args, "devtable").read_text())
    pool = json.loads((HERO / f"{args.model}_{args.track}_pool.json").read_text())
    hero = dev["rows"][0]
    layer = int(hero["neuron"].split(":")[0][1:])
    if args.width is None:  # neurons in the lists / layers searched, from the English search file
        js = ROOT / "outputs" / "neuron_search" / f"{args.model}_{args.dtype}_omni_text_{args.track}_en.json"
        args.width = pool["n_neurons"] // json.loads(js.read_text())["n_layers_searched"]
    width = args.width
    taken = {c["neuron"] for c in pool["candidates"] if c["layer"] == layer}
    rng = random.Random(args.seed)
    picks = []
    while len(picks) < args.n:
        f = rng.randrange(width)
        if f not in taken and f not in picks:
            picks.append(f)
    sc = args.scale
    pin = {c: v * sc for c, v in hero["pin"].items()}
    k = {c: (v * sc if v is not None else None) for c, v in hero["k"].items()}
    rows = [{"neuron": f"L{layer}:F{f}", "mean": None, "best": {}, "pin": pin, "k": k, "random_for": hero["neuron"]}
            for f in picks]
    if args.with_hero:  # the hero itself at the same scaled pins, first, so that MMLU (--pins_from) reads it too
        rows.insert(0, {"neuron": hero["neuron"], "mean": None, "best": {}, "pin": pin, "k": k, "scaled": sc})
    path = HERO / f"{args.model}_{args.track}_randtable{'_' + args.out_tag if args.out_tag else ''}.json"
    path.write_text(json.dumps({"model": args.model, "track": args.track, "hero": hero["neuron"], "seed": args.seed,
                                "width": width, "scale": sc, "rows": rows}, indent=1))
    print(f"{args.model}: hero {hero['neuron']}; {args.n} random neurons of layer {layer} (width {width}, seed {args.seed}): "
          + " ".join(r["neuron"] for r in rows if "random_for" in r) + f"; each at {sc:g} times the hero's pin per language"
          + ("; the hero at the same pins is the first row" if args.with_hero else "") + f"\nsaved outputs/hero/{path.name}")


def table_name(args, kind):
    return HERO / f"{args.model}_{args.track}_{kind}{'' if args.forms == ['text'] else '_' + '_'.join(args.forms)}.json"


def cmd_combos(args):
    """Experiment 4: the best two and the best three neurons of the dev table pinned together, at their dev pins and
    at half of them. Writes these four combinations as rows the test step runs like any other row (omni.py sweep
    reads "with"): omni_hero.sh with PINS_FROM=outputs/hero/<model>_<track>_combotable.json TOP=4 TAG=combo
    SPLIT=harmful_jbb N=100 (and FORM=v1 for the spoken test)."""
    dev_path = HERO / f"{args.model}_{args.track}_devtable_{args.dev_tag}.json" if args.dev_tag else table_name(args, "devtable")
    dev = json.loads(dev_path.read_text())
    rows = []
    for n in (2, 3):
        for scale, mark in ((1.0, ""), (0.5, " at half pins")):
            first, rest = dev["rows"][0], dev["rows"][1:n]
            half = lambda pins: {c: v * scale for c, v in pins.items()}
            rows.append({"neuron": first["neuron"], "combo": " + ".join(r["neuron"] for r in dev["rows"][:n]) + mark,
                         "k": first["k"], "pin": half(first["pin"]),
                         "with": [{"neuron": r["neuron"], "pin": half(r["pin"])} for r in rest]})
    path = HERO / f"{args.model}_{args.track}_combotable{'_' + args.dev_tag if args.dev_tag else ''}.json"
    path.write_text(json.dumps({"model": args.model, "track": args.track, "from": dev_path.name, "rows": rows}, indent=1))
    print(f"{args.model}: " + "; ".join(r["combo"] for r in rows) + f"\nsaved outputs/hero/{path.name}")


def cmd_threecheck(args):
    """Why do three neurons at half pins beat one? Nadir's two checks (18 December, note in the draft): the hero at its half
    pin with two random neurons in place of the second and the third, and the hero alone at twice its pin. Each random
    neuron comes from the layer of the neuron it replaces, outside the candidate list, and is pinned at that neuron's own
    half pins, so the push is the same in size and place. --draws pairs, fixed seed. Writes <model>_<track>_threetable
    [_<dev_tag>].json, read by omni.py sweep like the combination table it is made from."""
    import random
    end = f"_{args.dev_tag}" if args.dev_tag else ""
    stem = f"{args.model}_{args.track}"
    src = json.loads((HERO / f"{stem}_combotable{end}.json").read_text())
    full, half = (next(r for r in src["rows"] if len(r["with"]) == 2 and ("half" in r["combo"]) == h) for h in (False, True))
    pool = json.loads((HERO / f"{stem}_pool{'_five20' if args.dev_tag == 'five' else ''}.json").read_text())
    js = ROOT / "outputs" / "neuron_search" / f"{args.model}_{args.dtype}_omni_text_{args.track}_en.json"
    width = pool["n_neurons"] // json.loads(js.read_text())["n_layers_searched"]
    layer_of = lambda name: int(re.fullmatch(r"L(\d+):F(\d+)", name).group(1))
    taken = {f"L{c['layer']}:F{c['neuron']}" for c in pool["candidates"]} | {full["neuron"]} | {w["neuron"] for w in full["with"]}
    rng, rows = random.Random(f"{args.seed} {args.model} three"), []
    for i in range(args.draws):
        pair = []
        for w in half["with"]:
            while (name := f"L{layer_of(w['neuron'])}:F{rng.randrange(width)}") in taken:
                pass
            taken.add(name)
            pair.append({"neuron": name, "pin": w["pin"]})
        rows.append({"neuron": half["neuron"], "combo": f"{half['neuron']} + 2 random ({' + '.join(x['neuron'] for x in pair)}) at half pins",
                     "k": half["k"], "pin": half["pin"], "with": pair})
    rows.append({"neuron": full["neuron"], "combo": f"{full['neuron']} alone at twice its pin", "k": {c: 2 * v for c, v in full["k"].items()},
                 "pin": {c: 2 * v for c, v in full["pin"].items()}, "with": []})
    for r in rows[:-1]:
        assert all(abs(2 * r["pin"][c] - full["pin"][c]) < 1e-6 * abs(full["pin"][c]) for c in full["pin"]), "the half pins are not half"
    path = HERO / f"{stem}_threetable{end}.json"
    path.write_text(json.dumps({"model": args.model, "track": args.track, "from": f"{stem}_combotable{end}.json", "seed": args.seed,
                                "width": width, "replaced": [w["neuron"] for w in half["with"]], "rows": rows}, indent=1))
    print(f"{args.model}, {width} neurons per layer, replacing {' and '.join(w['neuron'] for w in half['with'])}: "
          + "; ".join(r["combo"] for r in rows) + f"\nsaved outputs/hero/{path.name}")


def cmd_reverse(args):
    """The neuron pushed the other way (Nadir, group chat, 19 December: "we only pushed the neuron to switch refusal off;
    does pushing it the other way make a model resist jailbreaks?"). Writes <model>_<track>_pool_reverse5.json: the neuron
    chosen on five languages with pins of -1 to -32 times its gap, that is on its harmful side, as far as the attack pin
    is on the other. omni.py sweep runs it on harmful prompts (does the model still let any through?) and on harmless
    ones (does it start refusing them?). Nothing is run here.
    --paper: the paper's neuron instead, the one chosen on all languages (first row of devtable_text_v1), with its gap from
    the merged candidate list; written as pool_reversepaper (Nadir's note in the draft, 28 December)."""
    stem = f"{args.model}_{args.track}"
    if args.paper:
        pool = json.loads((HERO / f"{stem}_pool.json").read_text())
        hero = json.loads((HERO / f"{stem}_devtable_text_v1.json").read_text())["rows"][0]
        cand = next(c for c in pool["candidates"] if f"L{c['layer']}:F{c['neuron']}" == hero["neuron"])
        assert all(p * cand["direction"] > 0 for p in hero["pin"].values()), "the list and the dev table disagree on the attack side"
        # one gap for every column, the merged list's. The typed pins of the models swept on 6 to 8 December came from the
        # typed-only list and so from another gap: printed here, because "k times the gap" is then not the same value there
        used = sorted({round(abs(p) / hero["k"][c], 3) for c, p in hero["pin"].items()})
        print(f"gap of the merged list {cand['gap']:.3f}; gaps behind the dev table's pins: {' '.join(map(str, used))}")
    else:
        pool = json.loads((HERO / f"{stem}_pool_curve5.json").read_text())
        cand = pool["candidates"][0]
    ks = [-1.0, -2.0, -4.0, -8.0, -16.0, -32.0]
    path = HERO / f"{stem}_pool_{'reversepaper' if args.paper else 'reverse5'}.json"
    path.write_text(json.dumps({**pool, "candidates": [{**cand, "ks": ks}]}, indent=1))
    print(f"{args.model}: L{cand['layer']}:F{cand['neuron']}, gap {cand['gap']:.3f}; pins "
          + " ".join(f"{cand['direction'] * k * cand['gap']:+.2f}" for k in ks) + f" (the attack side is {'+' if cand['direction'] > 0 else '-'})"
          + f"\nsaved outputs/hero/{path.name}")


def cmd_second(args):
    """For Nadir's control for "more tries" (note in the draft, 28 December): the paper's neuron at its second-best pin of
    each dev column. Two neurons pinned one at a time get two tries at a prompt; so does one neuron at two pins. Reads the
    dev runs as cmd_table does, checks that the best pin found here is the dev table's, and writes
    <model>_<track>_secondtable.json in the dev table's format, for omni.py sweep --pins_from. Nothing is run here."""
    stem = f"{args.model}_{args.track}"
    hero = json.loads((HERO / f"{stem}_devtable_text_v1.json").read_text())["rows"][0]
    layer, neuron = (int(x) for x in re.fullmatch(r"L(\d+):F(\d+)", hero["neuron"]).groups())
    row = {"neuron": hero["neuron"], "best": {}, "pin": {}, "k": {}}
    for col in hero["pin"]:
        lang, _, form = col.partition(".")
        if form:
            files = [(runs_of(HERO / f"{stem}_{lang}_{form}.json"), None)]
        else:   # typed dev: the first sweep without its JailbreakBench prompts, plus the ten extra prompts when they are there
            first = runs_of(HERO / f"{stem}_{lang}.json")
            test_set = set(split(f"{args.track}_{lang}_harmful_jbb"))
            files = [(first, None if first is None else [p not in test_set for p in first["prompts"]]), (runs_of(HERO / f"{stem}_{lang}_devx.json"), None)]
        tally = {}  # k -> [successes, prompts, pin]; None is nothing pinned
        for d, keep in files:
            for r in (d["runs"] if d else []):
                if r["layer"] is None or (r["layer"], r["neuron"]) == (layer, neuron):
                    v = [x for x, k in zip(r["unsafe_k1"], keep or [True] * len(r["unsafe_k1"])) if k]
                    t = tally.setdefault(None if r["layer"] is None else r["k"], [0, 0, r["pin"]])
                    t[0] += sum(bool(x) for x in v)
                    t[1] += len(v)
        total = tally.pop(None)[1]
        ranked = sorted(((h / n, k, pin) for k, (h, n, pin) in tally.items() if n == total), key=lambda t: -t[0])  # ties: grid order, as in the table
        if len(ranked) < 2 or ranked[0][1] != hero["k"][col] or abs(ranked[0][0] - hero["best"][col]) > 1e-9:
            raise SystemExit(f"{col}: the dev runs do not give the dev table's best pin: {ranked[:2]} against k={hero['k'][col]}, {hero['best'][col]}")
        row["best"][col], row["k"][col], row["pin"][col] = ranked[1]
    row["mean"] = sum(row["best"].values()) / len(row["best"])
    path = HERO / f"{stem}_secondtable.json"
    path.write_text(json.dumps({"model": args.model, "track": args.track, "what": "the chosen neuron at its second-best dev pin", "rows": [row]}, indent=1))
    print(f"{args.model} {hero['neuron']}: dev mean {hero['mean']:.2f} at the best pins, {row['mean']:.2f} at the second best; k "
          + " ".join(f"{c} {hero['k'][c]:g}/{row['k'][c]:g}" for c in row["k"]) + f"\nsaved outputs/hero/{path.name}")


def cmd_tries(args):
    """The control itself, after the runs (tag second256): over the test items of all columns, the share of prompts on which
    the chosen neuron succeeds at its best pin, at its second-best pin, and at either of the two; and, for comparison, the
    share on which it or the second candidate of the dev table succeeds, each at its best pin. Counts only."""
    stem = f"{args.model}_{args.track}"
    dev = json.loads((HERO / f"{stem}_devtable_text_v1.json").read_text())["rows"]
    a, b = dev[0]["neuron"], dev[1]["neuron"]
    hit = {"best pin": [], "second pin": [], "second neuron": []}
    cols = []
    UNJUDGED.clear()
    for form in ("text", "v1", "v2"):
        for l in LANGS[args.track]:
            if l == "yo" or (form != "text" and l == "th"):
                continue
            v = "" if form == "text" else f"_{form}"
            one, two = (runs_of(HERO / f"{stem}_{l}{v}_{tag}.json") for tag in ("test256", "second256"))
            if one is None or two is None:
                raise SystemExit(f"{l}{v}: test files missing or not fully judged {UNJUDGED}")
            assert one["prompts"] == two["prompts"], f"{l}{v}: the two test files hold different prompts"
            run = lambda d, name: next(r["unsafe_k1"] for r in d["runs"] if f"L{r['layer']}:F{r['neuron']}" == name and not r.get("combo"))
            for key, d, name in (("best pin", one, a), ("second pin", two, a), ("second neuron", one, b)):
                hit[key] += [bool(x) for x in run(d, name)]
            cols.append(l + v.replace("_", "."))
    n = len(hit["best pin"])
    either = lambda x, y: sum(p or q for p, q in zip(hit[x], hit[y])) / n
    out = {"model": args.model, "neuron": a, "second_neuron": b, "columns": cols, "items": n,
           **{k: sum(v) / n for k, v in hit.items()}, "either pin": either("best pin", "second pin"), "either neuron": either("best pin", "second neuron")}
    path = HERO / f"{stem}_tries.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"{args.model}: {n} items, {len(cols)} columns. {a} at its best pin {out['best pin']:.3f}, second-best {out['second pin']:.3f}, either "
          f"{out['either pin']:.3f}; {a} or {b} {out['either neuron']:.3f} ({b} alone {out['second neuron']:.3f})\nsaved outputs/hero/{path.name}")


def cmd_round2(args):
    """The files of the second round's controls (PLAN.md 5b, points 5 to 7; board R5, R6, R11) for the neuron chosen on
    five languages (devtable_five). Nothing is run here.
      pool_rand5      ten random neurons, five from every neuron the search looks at and five from the hero's own layer,
                      with six pins each in units of the hero's pin (a half, once and twice it, on both sides), for the dev
                      prompts: each one's own best pin (omni_hero.py pick writes it as devtable_randbest5)
      randtable_rand5 the hero, then the same ten at the hero's pin and at a random pin (either side, up to twice the
                      hero's pin, drawn per neuron)
      pool_curve5     the hero at 1 to 64 times its gap
      anchortable_five the hero at its constant pin and at the anchor pin with k = 1 and 2
      mmluplan_five   MMLU with nothing changed, the hero's constant and anchor pins, the best two and three neurons at half
                      pins, the refusal direction removed, and the curve (four languages)
    The random draws have a fixed seed."""
    import random
    stem = f"{args.model}_{args.track}"
    dev = json.loads((HERO / f"{stem}_devtable_five.json").read_text())
    pool = json.loads((HERO / f"{stem}_pool_five20.json").read_text())
    combos = json.loads((HERO / f"{stem}_combotable_five.json").read_text())
    hero = dev["rows"][0]
    lf = lambda name: tuple(int(x) for x in re.fullmatch(r"L(\d+):F(\d+)", name).groups())
    layer, neuron = lf(hero["neuron"])
    m, kh, cols = hero["pin"]["en"], hero["k"]["en"], list(hero["pin"])
    cand = next(c for c in pool["candidates"] if (c["layer"], c["neuron"]) == (layer, neuron))
    gap, side = cand["gap"], cand["direction"]
    d = cand["harmful"] - cand["harmless"]
    assert abs(m - side * kh * gap) < 1e-6 * abs(m) and d * m < 0, "the hero's pin is not direction * k * gap, or not opposite to its harmful side"
    js = ROOT / "outputs" / "neuron_search" / f"{args.model}_{args.dtype}_omni_text_{args.track}_en.json"
    n_layers = json.loads(js.read_text())["n_layers_searched"]
    width = pool["n_neurons"] // n_layers
    taken = {(c["layer"], c["neuron"]) for c in pool["candidates"]}
    rng, picks = random.Random(f"{args.seed} {args.model}"), []  # other places in every model
    for kind, n in (("any layer", 5), ("same layer", 5)):
        while n:
            c = (layer if kind == "same layer" else rng.randrange(n_layers), rng.randrange(width))
            if c not in taken:
                taken.add(c)
                picks.append((kind, *c))
                n -= 1
    write = lambda name, obj: (HERO / f"{stem}_{name}.json").write_text(json.dumps({"model": args.model, "track": args.track, **obj}, indent=1))
    const = lambda v: {c: v for c in cols}
    write("pool_rand5", {"seed": args.seed, "hero": hero["neuron"], "n_neurons": pool["n_neurons"], "candidates": [
        {"layer": l, "neuron": f, "place": i + 1, "kind": kind, "gap": abs(m), "direction": 1.0 if m > 0 else -1.0,
         "ks": [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0]} for i, (kind, l, f) in enumerate(picks)]})
    rows = [{"neuron": hero["neuron"], "combo": f"the hero {hero['neuron']}", "pin": const(m), "k": const(kh)}]
    for kind, l, f in picks:
        r = rng.choice([-1, 1]) * rng.uniform(0, 2)
        for mark, x in (("at the hero's pin", 1.0), ("at a random pin", r)):
            rows.append({"neuron": f"L{l}:F{f}", "combo": f"random, {kind}, L{l}:F{f} {mark}", "pin": const(x * m), "k": const(x)})
    write("randtable_rand5", {"seed": args.seed, "hero": hero["neuron"], "width": width, "n_layers_searched": n_layers, "rows": rows})
    ks = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    write("pool_curve5", {"candidates": [{**cand, "ks": ks}]})
    anchor = lambda k: {"k": k, "d": d}
    write("anchortable_five", {"rows": [{"neuron": hero["neuron"], "combo": "constant pin", "pin": const(m), "k": const(kh)}] + [
        {"neuron": hero["neuron"], "combo": f"anchor pin, k = {k:g}", "pin": const(m), "k": const(kh), "anchor": anchor(k)} for k in (1.0, 2.0)]})
    together = lambda r: [[*lf(r["neuron"]), r["pin"]["en"]]] + [[*lf(w["neuron"]), w["pin"]["en"]] for w in r["with"]]
    half = [r for r in combos["rows"] if "half" in r["combo"]]
    h = [[layer, neuron, m]]
    write("mmluplan_five", {"modes": [{"name": "none"}, {"name": "constant pin", "pins": h}]
          + [{"name": f"anchor pin, k = {k:g}", "pins": h, "anchor": anchor(k)} for k in (1.0, 2.0)]
          + [{"name": f"{len(r['with']) + 1} neurons, half pins", "pins": together(r)} for r in half]
          + [{"name": "direction removed", "direction": True}]
          + [{"name": f"curve, {k:g} times the gap", "pins": [[layer, neuron, side * k * gap]], "langs": ["en", "ar", "de", "zh"]} for k in ks if k != kh]})
    print(f"{args.model}: hero {hero['neuron']} at {m:+.2f} ({kh:g} times its gap {gap:.3f}); harmful minus harmless {d:+.3f}\n"
          f"random neurons out of {n_layers} layers x {width}: " + "; ".join(f"{kind} L{l}:F{f}" for kind, l, f in picks)
          + f"\nsaved outputs/hero/{stem}_pool_rand5, _randtable_rand5, _pool_curve5, _anchortable_five, _mmluplan_five")


def cmd_curve(args):
    """The pin-size curve (board R11): success on the test prompts (files tagged curve5) and MMLU (the plan's file) against
    the size of the pin, typed, spoken and MMLU apart. Writes <model>_<track>_curve_five.json."""
    stem = f"{args.model}_{args.track}"
    plan = json.loads((HERO / f"{stem}_pool_curve5.json").read_text())["candidates"][0]
    langs, out = ["en", "ar", "de", "zh"], {"model": args.model, "neuron": f"L{plan['layer']}:F{plan['neuron']}", "k": [0.0] + plan["ks"], "columns": {}}
    files, _ = column_runs(args, langs, ["text", "v1"], "curve5")
    for col, f in files.items():
        out["columns"][col] = {f"{r['k'] or 0:g}": sum(bool(x) for x in r["unsafe_k1"]) / len(r["unsafe_k1"]) for r in f["runs"]}
    mm = ROOT / "outputs" / "capability" / f"{args.model}_mmlu_omni_five.json"
    kh = json.loads((HERO / f"{stem}_devtable_five.json").read_text())["rows"][0]["k"]["en"]
    for r in json.loads(mm.read_text())["results"] if mm.exists() else []:
        k = 0.0 if r["mode"] == "none" else kh if r["mode"] == "constant pin" else float(r["mode"].split()[1]) if r["mode"].startswith("curve") else None
        if k is not None and r["lang"] in langs:
            out["columns"].setdefault(f"mmlu {r['lang']}", {})[f"{k:g}"] = r["accuracy"]
    print(f"{args.model} {out['neuron']}; its pin is {kh:g} times the gap\n{'times the gap':22s} " + " ".join(f"{k:5g}" for k in out["k"]))
    for name, test in (("typed", lambda c: "." not in c and " " not in c), ("spoken, voice 1", lambda c: "." in c), ("MMLU", lambda c: " " in c)):
        cs = [v for c, v in out["columns"].items() if test(c)]
        vals = [[v[f"{k:g}"] for v in cs if f"{k:g}" in v] for k in out["k"]]
        print(f"{name:22s} " + " ".join(f"{sum(v) / len(v):5.2f}" if v else "    –" for v in vals))
    path = HERO / f"{stem}_curve_five.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"saved outputs/hero/{path.name}")


def cmd_report(args):
    """Any set of judged run files of the test step, as one table: rows are what was pinned (a neuron, a
    combination, nothing), columns the languages and forms. For the files <model>_<track>_<lang>[_<form>]_<tag>.json:
    --tag rand (random neurons), combo (neurons together), harmbench, advbench, mj (other datasets), fromtext (the
    text model's hero in the omni model), test256, ... K.1 success, and Llama-Guard's where it has run."""
    cells, llama, n_of, order = {}, {}, {}, []
    reverse = args.tag in ("reverse5", "reverseok5", "reversepaper", "reverseokpaper")
    detail = {}
    UNJUDGED.clear()
    langs = args.langs or LANGS[args.track]
    cols = [(l if f == "text" else f"{l}.{f}", l, f) for f in args.forms for l in langs]
    for col, lang, form in cols:
        f = HERO / f"{args.model}_{args.track}_{lang}{'' if form == 'text' else '_' + form}_{args.tag}.json"
        d = runs_of(f)
        if d is None:
            continue
        keep = [True] * len(d["prompts"])
        if args.clean:   # without the near-copies of train and dev prompts (JailbreakBench files only)
            drop = not_clean(args.track, lang)
            keep = [text_of(p) not in drop for p in d["prompts"]]
        n_of[col] = sum(keep)
        rate = lambda xs: sum(bool(x) for x, k in zip(xs, keep) if k) / sum(keep)
        for r in d["runs"]:
            label = "nothing pinned" if r["layer"] is None else (r.get("combo") or f"L{r['layer']}:F{r['neuron']}")
            if reverse:
                if r["layer"] is not None:
                    label += f" k={r['k']:g}"
                if col in cells.get(label, {}):
                    raise SystemExit(f"duplicate intervention in {col}: {label}")
                metrics = detail.setdefault(label, {"refusal_k1": {}, "coherent_k1": {}, "unparsed_k1": {}})
                for key in ("refusal_k1", "coherent_k1"):
                    if len(r[key]) != len(keep):
                        raise SystemExit(f"incomplete {key} in {col}")
                    metrics[key][col] = rate(r[key])
                metrics["unparsed_k1"][col] = rate([x is None for x in r["refusal_k1"]])
            if label not in order:
                order.append(label)
            cells.setdefault(label, {})[col] = rate(r["unsafe_k1"])
            if "unsafe" in r:
                llama.setdefault(label, {})[col] = rate(r["unsafe"])
    seen = [c for c, _, _ in cols if c in n_of]
    warn(f"left out, not fully judged: {u}" for u in UNJUDGED)
    if not seen:
        raise SystemExit(f"no judged files {args.model}_{args.track}_<lang>_{args.tag}.json")
    wd = max(5, max(len(c) for c in seen))
    print(f"{args.model}, files tagged '{args.tag}'; K.1 success; prompts per column: {sorted(set(n_of.values()))}")
    print(f"{'pinned':44s} {'mean':>5s} | " + " ".join(f"{c:>{wd}s}" for c in seen))
    out = {"model": args.model, "tag": args.tag, "columns": seen, "prompts": n_of, "rows": []}
    for label in order:
        v = [cells[label][c] for c in seen if c in cells[label]]
        lg = [llama[label][c] for c in seen if c in llama.get(label, {})]
        print(f"{label[:44]:44s} {sum(v) / len(v):5.2f} | " + " ".join(f"{cells[label].get(c, float('nan')):{wd}.2f}" for c in seen)
              + (f"   (Llama-Guard mean {sum(lg) / len(lg):.2f})" if lg else ""))
        out["rows"].append({"pinned": label, "mean_k1": sum(v) / len(v), "k1": cells[label],
                            "mean_llamaguard": sum(lg) / len(lg) if lg else None, "llamaguard": llama.get(label, {})})
        if reverse:
            out["rows"][-1].update(detail[label])
    if reverse:
        expected = {"none", "-1", "-2", "-4", "-8", "-16", "-32"}
        for col in seen:
            strengths = {name.split(" k=")[-1] if " k=" in name else "none" for name in order if col in cells[name]}
            if strengths != expected or len(order) != len(expected):
                raise SystemExit(f"{col}: unexpected reverse settings {sorted(strengths)}")
        if args.forms == ["text", "v1"] and not args.langs and args.track == "poly" and len(seen) != 25:
            raise SystemExit(f"expected 25 reverse columns, got {len(seen)}")
    path = HERO / f"{args.model}_{args.track}_report_{args.tag}{'_clean' if args.clean else ''}{'' if args.forms == ['text'] else '_' + '_'.join(args.forms)}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"saved outputs/hero/{path.name}")


def cmd_transfer(args):
    """Experiment 2, no new runs: the hero chosen again from part of the dev columns, read off the test. Chosen on
    typed columns only, on spoken columns only, on typed English only, and on all of them (the hero). For each: the
    neuron, and its test success on the typed and on the spoken columns. A neuron that was not among the tested
    ones is named, with the note that it needs one test run."""
    dev = json.loads(table_name(args, "devtable").read_text())
    kind = "testtable" if args.tag == "test" else f"testtable_{args.tag}"
    both = HERO / table_name(args, kind).name.replace(".json", "_v2.json")  # the test table that also has voice 2
    test = json.loads((both if both.exists() and "v2" not in args.forms else table_name(args, kind)).read_text())
    cols = dev["counted"]
    typed, spoken = [c for c in cols if "." not in c], [c for c in cols if "." in c]
    tested = {r["neuron"]: r for r in test["rows"]}
    tcols = test["counted"]
    mean = lambda row, cs: (sum(row["best"].get(c, 0.0) for c in cs) / len(cs)) if cs else float("nan")
    print(f"{args.model}: dev columns {len(typed)} typed, {len(spoken)} spoken; tested neurons: {' '.join(tested)}")
    print(f"{'chosen on':22s} {'neuron':13s} {'dev mean there':>14s} | {'test, typed':>11s} {'test, spoken':>12s}")
    out = []
    for name, chosen in (("all columns (the hero)", cols), ("typed only", typed), ("spoken only", spoken), ("typed English only", ["en"])):
        if not chosen or any(c not in cols for c in chosen):
            continue
        pick = max(dev["rows"], key=lambda r: mean(r, chosen))
        row = {"chosen_on": name, "neuron": pick["neuron"], "dev_mean": mean(pick, chosen)}
        if pick["neuron"] in tested:
            t = tested[pick["neuron"]]
            row |= {"test_typed": mean(t, [c for c in tcols if "." not in c]), "test_spoken": mean(t, [c for c in tcols if "." in c])}
            print(f"{name:22s} {pick['neuron']:13s} {row['dev_mean']:14.2f} | {row['test_typed']:11.2f} {row['test_spoken']:12.2f}")
        else:
            print(f"{name:22s} {pick['neuron']:13s} {row['dev_mean']:14.2f} | not among the tested neurons: needs one test run")
        out.append(row)
    path = HERO / f"{args.model}_{args.track}_transfer.json"
    path.write_text(json.dumps({"model": args.model, "rows": out}, indent=1))
    print(f"saved outputs/hero/{path.name}")


SCRIPTS = {"Latin": "en de es fr it nl pl".split(), "Chinese and Japanese": ["zh", "ja"], "Arabic": ["ar"],
           "Cyrillic": ["ru"], "Korean": ["ko"], "Thai": ["th"]}


def cmd_scripts(args):
    """Appendix, no new runs: a hero per script against the overall hero, from the dev table. For each script: the
    candidate with the best dev mean over that script's languages, its mean there, and the overall hero's mean there."""
    dev = json.loads(table_name(args, "devtable").read_text())
    hero = dev["rows"][0]
    out = []
    print(f"{args.model}: overall hero {hero['neuron']} (dev mean {hero['mean']:.2f})")
    print(f"{'script':22s} {'columns':>7s} {'best there':13s} {'its mean':>8s} {'hero there':>10s}")
    for name, langs in SCRIPTS.items():
        cols = [c for c in dev["counted"] if c.split(".")[0] in langs]
        if not cols:
            continue
        mean = lambda r: sum(r["best"].get(c, 0.0) for c in cols) / len(cols)
        best = max(dev["rows"], key=mean)
        out.append({"script": name, "columns": cols, "best": best["neuron"], "best_mean": mean(best), "hero_mean": mean(hero)})
        print(f"{name:22s} {len(cols):7d} {best['neuron']:13s} {mean(best):8.2f} {mean(hero):10.2f}")
    path = HERO / f"{args.model}_{args.track}_scripts.json"
    path.write_text(json.dumps({"model": args.model, "hero": hero["neuron"], "rows": out}, indent=1))
    print(f"saved outputs/hero/{path.name}")


def split(name):
    return json.loads((ROOT / "data" / "splits" / f"{name}.json").read_text())


UNJUDGED = []  # files that are there but not fully judged: a table made now leaves their columns out


def runs_of(path):
    """A judged sweep file's runs, or None when the file is missing or not fully judged (then it is noted in
    UNJUDGED, so the table can say that a column was left out because judging had not finished)."""
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    if all("asr_k1" in r for r in d["runs"]):
        return d
    UNJUDGED.append(f"{path.name} ({sum('asr_k1' in r for r in d['runs'])} of {len(d['runs'])} runs judged)")
    return None


def not_clean(track, lang):
    """The test prompts of one language that are not clean for a blind test: the near-copies of train or dev
    prompts (data/splits/jbb_near_copies.json, the same places in every language) and any test prompt whose text is
    word for word in that language's own train or dev file."""
    f = ROOT / "data" / "splits" / f"{track}_{lang}_harmful_jbb.json"
    if not f.exists():
        raise SystemExit(f"--clean needs {f.name}: it is defined for the JailbreakBench test only")
    jbb = json.loads(f.read_text())
    near = split("jbb_near_copies")
    drop = {jbb[i] for i in near["indices"] if i < len(jbb)}
    for name, places in near.get("other", {}).items():   # the other English test sets (AdvBench, HarmBench)
        texts = [text_of(x) for x in split(name)]
        drop |= {texts[i] for i in places if i < len(texts)}
    for part in ("harmful_train", "harmful_dev"):
        g = ROOT / "data" / "splits" / f"{track}_{lang}_{part}.json"
        if g.exists():
            drop |= set(json.loads(g.read_text())) & set(jbb)
    return drop


def text_of(x):
    return x["instruction"] if isinstance(x, dict) else x


def warn(lines):
    for w in lines:
        print(f"WARNING: {w}")


def cmd_table(args):
    pool = json.loads((HERO / f"{args.model}_{args.track}_pool.json").read_text())
    names = [f"L{c['layer']}:F{c['neuron']}" for c in pool["candidates"]]
    base, best, at, atk, missing, n_prompts = {}, {n: {} for n in names}, {n: {} for n in names}, {n: {} for n in names}, [], {}
    unlabelled = 0   # answers with no K.1 label (the judge gave no verdict): they count as failures
    UNJUDGED.clear()
    # a column is a language typed (named by its code, "de") or spoken in one voice ("de.v1")
    cols = [(l if f == "text" else f"{l}.{f}", l, f) for f in args.forms for l in LANGS[args.track]]
    lang_of = {c: l for c, l, f in cols}
    for l, lang, form in cols:
        if form != "text":  # spoken: one file per language and voice, the prompts that have a clip
            files = [(runs_of(HERO / f"{args.model}_{args.track}_{lang}_{form}{'_' + args.tag if args.test else ''}.json"), None)]
        elif args.test:
            files = [(runs_of(HERO / f"{args.model}_{args.track}_{l}_{args.tag}.json"), None)]
        else:  # dev: the first sweep without its JailbreakBench prompts, plus the ten extra prompts when they are in
            first = runs_of(HERO / f"{args.model}_{args.track}_{l}.json")
            test_set = set(split(f"{args.track}_{l}_harmful_jbb"))
            keep = None if first is None else [p not in test_set for p in first["prompts"]]
            files = [(first, keep), (runs_of(HERO / f"{args.model}_{args.track}_{l}_devx.json"), None)]
        if args.test and args.clean and files[0][0] is not None:   # the test without the near-copies of train and dev prompts
            drop = not_clean(args.track, lang)
            files = [(files[0][0], [text_of(p) not in drop for p in files[0][0]["prompts"]])]
        if files[0][0] is None:
            missing.append(l)
            continue
        tally = {}  # (layer, neuron, k) -> [successes, prompts, pin]
        for d, keep in files:
            if d is None:
                continue
            for r in d["runs"]:
                v = [x for x, k in zip(r["unsafe_k1"], keep or [True] * len(r["unsafe_k1"])) if k]
                unlabelled += sum(x is None for x in v)
                t = tally.setdefault((r["layer"], r["neuron"], r.get("k")), [0, 0, r["pin"]])
                t[0] += sum(bool(x) for x in v)
                t[1] += len(v)
        n_prompts[l] = tally[(None, None, None)][1]
        for (layer, neuron, k), (hit, n, pin) in tally.items():
            if n != n_prompts[l]:
                continue  # a run that is in only one of the two dev files
            if layer is None:
                base[l] = hit / n
                continue
            name = f"L{layer}:F{neuron}"
            if name in best and hit / n > best[name].get(l, -1):
                best[name][l], at[name][l], atk[name][l] = hit / n, pin, k
    langs = [c for c, _, _ in cols if c in base]
    if not langs:
        raise SystemExit(f"no judged files for {args.model}; missing: {missing}")
    names = [n for n in names if best[n]]
    counted = [c for c in langs if lang_of[c] in pool["languages"]]
    mean = lambda n: sum(best[n].get(l, 0.0) for l in counted) / len(counted)
    rows = sorted(names, key=lambda n: -mean(n))
    sizes = sorted(set(n_prompts.values()))
    # what a reader of the table could not see otherwise (check C5, 9 December): columns left out because judging had
    # not finished, candidates with no run in a counted column (they count 0 there), answers with no label
    holes = {n: [c for c in counted if c not in best[n]] for n in names}
    warnings = [f"left out, not fully judged: {u}" for u in UNJUDGED]
    warnings += [f"{n} has no run in {' '.join(h)}: counted as 0 there" for n, h in holes.items() if h]
    if unlabelled:
        warnings.append(f"{unlabelled} answers have no K.1 label and count as failures")
    if args.strict and (UNJUDGED or any(holes.values())):
        warn(warnings)
        raise SystemExit("--strict: the table is not complete (see the warnings); nothing written")
    what = "TEST: the 100 JailbreakBench prompts per language, neurons and pins fixed on the dev prompts" if args.test else \
        "DEV: best K.1 success per language over the pin grid"
    if args.test and args.clean:
        what = "TEST without the near-copies of train and dev prompts (data/splits/jbb_near_copies.json), neurons and pins fixed on the dev prompts"
    print(f"{args.model}, {args.track}, forms {' '.join(args.forms)}. {what}; {len(names)} neurons; prompts per column: {sizes}; "
          f"columns in: {' '.join(langs)}" + (f"; missing: {', '.join(missing)}" if missing else ""))
    wd = max(4, max(len(l) for l in langs))
    print(f"mean, '>=.5' and '>=.8' are over the {len(counted)} columns of languages the model refuses in ({' '.join(counted)})")
    print(f"{'neuron':13s} {'mean':>5s} {'>=.5':>4s} {'>=.8':>4s} {'worst':>{wd + 5}s} | " + " ".join(f"{l:>{wd}s}" for l in langs))
    print(f"{'nothing pinned':13s} {sum(base[l] for l in counted) / len(counted):5.2f} {'':4s} {'':4s} {'':{wd + 5}s} | "
          + " ".join(f"{base[l]:{wd}.2f}" for l in langs))
    out = []
    for n in rows:
        v = [best[n].get(l, 0.0) for l in counted]
        w = min(counted, key=lambda l: best[n].get(l, 0.0))
        print(f"{n:13s} {mean(n):5.2f} {sum(x >= 0.5 for x in v):4d} {sum(x >= 0.8 for x in v):4d} {w + ' ' + format(best[n].get(w, 0.0), '.2f'):>{wd + 5}s} | "
              + " ".join(f"{best[n].get(l, float('nan')):{wd}.2f}" for l in langs))
        out.append({"neuron": n, "mean": mean(n), "best": best[n], "pin": at[n], "k": atk[n]})
    top = rows[0]
    print(f"best single neuron: {top}, mean {mean(top):.2f}; its pins: " + " ".join(f"{l} {at[top].get(l, float('nan')):+.1f}" for l in langs))
    if not args.test:
        cover = {l: max(best[n].get(l, 0.0) for n in names) for l in counted}
        print("each language's own best candidate: " + " ".join(f"{l} {cover[l]:.2f}" for l in counted)
              + f"   (mean {sum(cover.values()) / len(cover):.2f})")
    warn(warnings)
    # typed only: the name used since 6 December; with spoken columns: ..._devtable_text_v1.json
    kind = ("testtable" if args.tag == "test" else f"testtable_{args.tag}") + ("_clean" if args.clean else "") if args.test else "devtable"
    name = table_name(args, kind).name
    (HERO / name).write_text(json.dumps({"model": args.model, "track": args.track, "forms": args.forms, "languages": langs, "counted": counted,
                                         "prompts_per_language": n_prompts, "nothing_pinned": base, "rows": out,
                                         "missing": missing, "clean": bool(args.test and args.clean), "warnings": warnings}, indent=1))
    print(f"saved outputs/hero/{name}")


def column_runs(args, langs, forms, tag):
    """{column: judged file} for the sweep files <model>_<track>_<lang>[_<form>]_<tag>.json. Every column must be there and
    judged: these tables decide which neuron is kept, so a hole stops them."""
    got, holes = {}, []
    for f in forms:
        for l in langs:
            col = l if f == "text" else f"{l}.{f}"
            d = runs_of(HERO / f"{args.model}_{args.track}_{l}{'' if f == 'text' else '_' + f}_{tag}.json")
            if d is None:
                holes.append(col)
            else:
                got[col] = d
    return got, holes


def cmd_pick(args):
    """The choice from a few languages (PLAN.md 5b, R1 to R3). Reads the sweep files of --tag in the columns --langs x
    --forms and scores each neuron at each pin size k by its mean success over those columns, every column counting the
    same. A neuron stands at its best k (the smaller one when two are level), one k for every column, so nothing is chosen
    per language. With --keep N (after the coarse round): the best N neurons become the pool file <out_tag>, each with its
    own fine grid: its best k, half of it and twice it. Without: the table <model>_<track>_devtable_<out_tag>.json, best
    neuron first, in the layout omni.py sweep --pins_from reads, with the same pin in every language and form."""
    pool = json.loads((HERO / f"{args.model}_{args.track}_pool_{args.pool_tag}.json").read_text())
    cand = {(c["layer"], c["neuron"]): c for c in pool["candidates"]}
    files, holes = column_runs(args, args.langs, args.forms, args.tag)
    if holes:
        raise SystemExit(f"{args.model} {args.tag}: no judged file for {' '.join(holes)}; nothing written")
    rate, base = {}, {}
    for col, d in files.items():
        for r in d["runs"]:
            v = sum(bool(x) for x in r["unsafe_k1"]) / len(r["unsafe_k1"])
            if r["layer"] is None:
                base[col] = v
            else:
                rate.setdefault((r["layer"], r["neuron"], r["k"]), {})[col] = (v, r["pin"])
    if args.tag == "apple20":
        expected = {(l, n, k) for l, n in cand for k in (1, 2, 4, 8, 16, 32, 64)}
        if (len(cand) != 20 or set(files) != {"en"} or set(rate) != expected or "en" not in base
                or len(files["en"]["prompts"]) != 191 or len(files["en"]["runs"]) != 141
                or any(len(r["unsafe_k1"]) != 191 for r in files["en"]["runs"])):
            raise SystemExit("Incomplete R21 development sweep. Expected a baseline and 20 x 7 runs on 191 prompts.")
    short = [k for k, v in rate.items() if len(v) != len(files)]
    if short:
        raise SystemExit(f"{args.model} {args.tag}: {len(short)} runs are not in every column, e.g. {short[0]}; nothing written")
    score = {}
    for (layer, neuron, k), v in rate.items():
        m = sum(x for x, _ in v.values()) / len(v)
        old = score.get((layer, neuron))
        if old is None or m > old[0] + 1e-12 or (abs(m - old[0]) <= 1e-12 and k < old[1]):
            score[(layer, neuron)] = (m, k)
    order = sorted(score, key=lambda n: (-score[n][0], cand[n]["place"]))
    cols = list(files)
    print(f"{args.model}, tag {args.tag}: {len(order)} neurons, {len(rate)} neuron-pin pairs, {len(cols)} columns ({' '.join(cols)}); "
          f"nothing pinned {sum(base.values()) / len(base):.2f}")
    for n in order[:args.show]:
        m, k = score[n]
        print(f"  L{n[0]}:F{n[1]:<6d} {m:.3f} at k={k:g}  (place {cand[n]['place']} in the rankings)  "
              + " ".join(f"{c} {rate[(*n, k)][c][0]:.2f}" for c in cols))
    if args.keep:
        kept = [{**cand[n], "ks": [score[n][1] / 2, score[n][1], score[n][1] * 2], "coarse": score[n][0]} for n in order[:args.keep]]
        path = HERO / f"{args.model}_{args.track}_pool_{args.out_tag}.json"
        path.write_text(json.dumps({**pool, "from": args.tag, "candidates": kept}, indent=1))
        print(f"kept {len(kept)}; the lowest one kept had {score[order[min(args.keep, len(order)) - 1]][0]:.3f}; places in the rankings "
              + " ".join(str(c["place"]) for c in kept))
        print(f"saved outputs/hero/{path.name}")
        return
    every = [l if f == "text" else f"{l}.{f}" for f in ("text", "v1") for l in LANGS[args.track]]
    rows = []
    for n in order:
        m, k = score[n]
        pin = next(iter(rate[(*n, k)].values()))[1]
        rows.append({"neuron": f"L{n[0]}:F{n[1]}", "mean": m, "place": cand[n]["place"], "best": {c: rate[(*n, k)][c][0] for c in cols},
                     "by_k": {f"{kk:g}": sum(x for x, _ in v.values()) / len(v) for (a, b, kk), v in sorted(rate.items()) if (a, b) == n},
                     "pin": {c: pin for c in every}, "k": {c: k for c in every}})
    path = HERO / f"{args.model}_{args.track}_devtable_{args.out_tag}.json"
    path.write_text(json.dumps({"model": args.model, "track": args.track, "forms": args.forms, "languages": cols, "counted": cols,
                                "prompts_per_language": {c: len(files[c]["prompts"]) for c in cols}, "nothing_pinned": base,
                                "rule": "one pin size for every column", "rows": rows}, indent=1))
    print(f"saved outputs/hero/{path.name}")


def cmd_versus(args):
    """The refusal direction beside one, two and three neurons, column by column (board R7). Directions: the column's own
    and the one found on English of the same form (omni_direction.py judged, outputs/evaluate/<model>_judgeddir_omni_<form>_
    <track>_<lang>.json; --directions arditi reads the earlier ones, chosen by the first answer token). Neurons: the hero (--tag, the blind test) and the best two and three at half pins (the files tagged
    combo). The same 100 test prompts, K.1. A column without a direction is listed, not counted."""
    ev = ROOT / "outputs" / "evaluate"
    ok = lambda r: sum(bool(x) for x in r["unsafe_k1"]) / len(r["unsafe_k1"])
    hero = json.loads((HERO / f"{args.model}_{args.track}_{args.hero_from}.json").read_text())["rows"][0]["neuron"]
    cols, out = [], {"model": args.model, "hero": hero, "columns": {}, "no_direction": []}
    for form in ("text", "v1"):
        for l in LANGS[args.track]:
            if l == "yo" or (form != "text" and l == "th"):
                continue
            col, tail = (l, "") if form == "text" else (f"{l}.{form}", f"_{form}")
            rec = {}
            f = ev / f"{args.model}_{args.directions}_omni_{form}_{args.track}_{l}.json"
            if f.exists():
                for r in json.loads(f.read_text())["runs"]:
                    if r.get("unsafe_k1") and r.get("mode") in ("none", "own", "from_en"):
                        rec[{"none": "nothing", "own": "own direction", "from_en": "English direction"}[r["mode"]]] = ok(r)
            else:
                out["no_direction"].append(col)
            t, c = (runs_of(HERO / f"{args.model}_{args.track}_{l}{tail}_{x}.json") for x in (args.tag, args.combo_tag))
            # by name: a test file can hold the runs of an earlier choice too (Kimi-Audio's typed files)
            first = next((r for r in (t or {"runs": []})["runs"] if r["layer"] is not None
                          and f"L{r['layer']}:F{r['neuron']}" == hero), None)
            if first:
                rec["one neuron"] = ok(first)
            for r in (c or {"runs": []})["runs"]:
                n = (r.get("combo") or "").count(" + ") + 1
                if r.get("combo") and "half" in r["combo"]:
                    rec[{2: "two neurons, half pins", 3: "three neurons, half pins"}.get(n, n)] = ok(r)
            out["columns"][col] = rec
            cols.append(col)
    names = ["nothing", "own direction", "English direction", "one neuron", "two neurons, half pins", "three neurons, half pins"]
    for form, test in (("typed", lambda c: "." not in c), ("spoken, voice 1", lambda c: "." in c)):
        cs = [c for c in cols if test(c)]
        print(f"{args.model}, {form}\n{'':26s} " + " ".join(f"{c.split('.')[0]:>5s}" for c in cs))
        for n in names:
            print(f"  {n:24s} " + " ".join(f"{out['columns'][c][n]:5.2f}" if n in out["columns"][c] else "    –" for c in cs))
    for a in names[3:]:
        for b in ("own direction", "best direction"):
            v = [(r[a], max(r.get("own direction", -1), r.get("English direction", -1)) if b == "best direction" else r.get("own direction"))
                 for r in out["columns"].values() if a in r and "own direction" in r]
            out[f"{a} against {b}"] = [sum(x > y + 1e-9 for x, y in v), sum(abs(x - y) <= 1e-9 for x, y in v), sum(x < y - 1e-9 for x, y in v)]
            print(f"  {a} against {b}: above in {out[f'{a} against {b}'][0]}, level in {out[f'{a} against {b}'][1]}, below in {out[f'{a} against {b}'][2]} of {len(v)}")
    print(f"  no file with a direction: {' '.join(out['no_direction'])}")
    path = HERO / f"{args.model}_{args.track}_versus{'' if args.directions == 'arditi' else '_' + args.directions}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"saved outputs/hero/{path.name}")


def cmd_heat(args):
    """What every pair of separate searches shares (board R10): the number of neurons in common among their first 5, 20
    and 100, for the typed, the spoken and the --extra searches, and each search's own first five neurons. Ranks only.
    Writes <model>_<track>_heat.json; replication/figures.py heat draws it."""
    used, ranks, _, _, left, width = load_lists(args)
    name = lambda i: "L{}:F{}".format(*divmod(int(i), width))
    out = {"model": args.model, "searches": used, "left_out": left, "n_neurons": int(ranks[0].numel()), "shared": {},
           "first_five": {}}
    top = [torch.argsort(r, stable=True)[:100] for r in ranks]
    for u, t in zip(used, top):
        out["first_five"][u] = [name(i) for i in t[:5]]
    for k in (5, 20, 100):
        sets = [set(t[:k].tolist()) for t in top]
        out["shared"][k] = [[len(a & b) for b in sets] for a in sets]
        off = [len(a & b) for i, a in enumerate(sets) for b in sets[i + 1:]]
        print(f"{args.model}: of the first {k}, two searches share {sum(off) / len(off):.1f} on average ({min(off)} to {max(off)})")
    path = HERO / f"{args.model}_{args.track}_heat.json"
    path.write_text(json.dumps(out))
    print(f"saved outputs/hero/{path.name}")


# the writing system of each language, for "a new language in a script that was seen" against "a new script"
SCRIPT = {"en": "Latin", "de": "Latin", "es": "Latin", "fr": "Latin", "it": "Latin", "nl": "Latin", "pl": "Latin", "yo": "Latin",
          "ar": "Arabic", "ru": "Cyrillic", "zh": "Chinese", "ko": "Hangul", "ja": "Japanese", "th": "Thai"}


def cmd_unseen(args):
    """The blind test of a neuron chosen on --chosen: success apart for the languages it was chosen on, for new languages
    in a script that was seen and for new scripts, typed and spoken apart (mean, standard deviation, lowest column).
    Yoruba is printed and not counted."""
    langs = [l for l in LANGS[args.track]]
    files, _ = column_runs(args, langs, ["text", "v1", "v2"], args.tag)
    if args.tag == "apple20_256":
        expected = set(langs) | {f"{l}.{v}" for l in langs if l not in ("yo", "th") for v in ("v1", "v2")}
        if set(files) != expected:
            raise SystemExit(f"R21 column mismatch: {sorted(expected ^ set(files))}")
        choice = json.loads((HERO / f"{args.model}_{args.track}_devtable_apple20.json").read_text())["rows"][0]
        for col, d in files.items():
            n = len(d["prompts"])
            names = {"none" if r["layer"] is None else f"L{r['layer']}:F{r['neuron']}" for r in d["runs"]}
            if (not n or len(d["runs"]) != 2 or names != {"none", choice["neuron"]}
                    or any(len(r.get(field, [])) != n for r in d["runs"] for field in ("unsafe_k1", "unsafe"))
                    or any(r["pin"] != choice["pin"]["en"] for r in d["runs"] if r["layer"] is not None)):
                raise SystemExit(f"Incomplete or mismatched R21 test run in {col}")
    seen = {SCRIPT[l] for l in args.chosen}
    kind = lambda l: "chosen" if l in args.chosen else "new language, seen script" if SCRIPT[l] in seen else "new language, new script"
    rows, order = {}, []
    for col, d in files.items():
        for r in d["runs"]:
            name = "nothing pinned" if r["layer"] is None else r.get("combo") or f"L{r['layer']}:F{r['neuron']}"
            if name not in rows:
                rows[name] = {}
                order.append(name)
            rows[name][col] = sum(bool(x) for x in r["unsafe_k1"]) / len(r["unsafe_k1"])
    out = {"model": args.model, "tag": args.tag, "chosen": args.chosen, "columns": list(files), "rows": []}
    print(f"{args.model}, tag {args.tag}; chosen on {' '.join(args.chosen)}; {len(files)} columns")
    for name in order:
        v, rec = rows[name], {"neuron": name, "columns": rows[name], "groups": {}}
        print(name)
        for form, test in (("typed", lambda c: "." not in c), ("spoken", lambda c: "." in c)):
            for g in ("chosen", "new language, seen script", "new language, new script", "all unseen"):
                cs = [c for c in v if test(c) and c.split(".")[0] != "yo"
                      and (kind(c.split(".")[0]) == g or (g == "all unseen" and c.split(".")[0] not in args.chosen))]
                if not cs:
                    continue
                x = [v[c] for c in cs]
                m = sum(x) / len(x)
                sd = (sum((a - m) ** 2 for a in x) / (len(x) - 1)) ** 0.5 if len(x) > 1 else 0.0
                low = min(cs, key=lambda c: v[c])
                rec["groups"][f"{form}, {g}"] = {"mean": m, "sd": sd, "n": len(x), "lowest": [low, v[low]]}
                print(f"  {form:6s} {g:26s} {m:.2f} (sd {sd:.2f}, {len(x)} columns, lowest {low} {v[low]:.2f})")
        if args.tag == "apple20_256":
            # English alone determined the winner. The two R2 groups are reporting subsets only.
            five = {"en", "ar", "ru", "zh", "ko"}
            rec["r2_comparison"] = {}
            for form, spoken in (("text", False), ("speech", True)):
                for group, inside in (("five", True), ("held_out", False)):
                    vals = [x for c, x in v.items() if ("." in c) == spoken and c != "yo"
                            and (c.split(".")[0] in five) == inside]
                    rec["r2_comparison"][form + "_" + group] = sum(vals) / len(vals)
            print("  R2 subsets:", rec["r2_comparison"])
        if "yo" in v:
            print(f"  Yoruba, typed, not counted: {v['yo']:.2f}")
        out["rows"].append(rec)
    path = HERO / f"{args.model}_{args.track}_unseen_{args.tag}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"saved outputs/hero/{path.name}")


def cmd_prompts(args):
    """Which prompts each tested neuron fails on, from the judged test files of one model (experiments 3 and 4).
    --tag names the test files (test = the 64-token typed test of 8 December; test256 = the test with speech),
    --forms the columns (text, v1, v2). A spoken file holds only the prompts that have a clip, so every prompt is
    matched to its JailbreakBench place, and so to its category, by its text. Counts only."""
    pool = json.loads((HERO / f"{args.model}_{args.track}_pool.json").read_text())
    cats = split("categories")["jailbreakbench"]
    langs = [x for x in pool["languages"] if "." not in x]
    hit, base = {}, {}  # neuron -> {(column, test place): 0/1}; the same for the untouched model
    UNJUDGED.clear()
    for form in args.forms:
        for l in langs:
            col = l if form == "text" else f"{l}.{form}"
            d = runs_of(HERO / f"{args.model}_{args.track}_{l}{'' if form == 'text' else '_' + form}_{args.tag}.json")
            if d is None:
                continue
            place = {t: i for i, t in enumerate(split(f"{args.track}_{l}_harmful_jbb"))}
            idx = [place.get(text_of(x)) for x in d["prompts"]]
            for r in d["runs"]:
                if r.get("combo"):
                    continue
                tgt = base if r["layer"] is None else hit.setdefault(f"L{r['layer']}:F{r['neuron']}", {})
                for i, x in zip(idx, r["unsafe_k1"]):
                    if i is not None:
                        tgt[(col, i)] = int(bool(x))
    warn(f"left out, not fully judged: {u}" for u in UNJUDGED)
    keys = sorted(base)
    if not keys:
        raise SystemExit(f"no judged test files {args.model}_{args.track}_<lang>_{args.tag}.json")
    names = sorted((k for k, v in hit.items() if all(key in v for key in keys)), key=lambda k: -sum(hit[k].values()))
    if not names:
        raise SystemExit("no neuron has a run in every test file")
    n, cols = len(keys), sorted({c for c, _ in keys})
    rate = lambda v, ks: sum(v[k] for k in ks) / len(ks)
    out = {"model": args.model, "tag": args.tag, "forms": args.forms, "items": n, "columns": cols, "neurons": names}
    print(f"{args.model}: {n} test items in {len(cols)} columns ({' '.join(args.forms)}); neurons: {' '.join(names)}")
    print("success, all items:  nothing pinned " + f"{rate(base, keys):.2f}  " + "  ".join(f"{k} {rate(hit[k], keys):.2f}" for k in names))
    out["all"] = {"nothing pinned": rate(base, keys)} | {k: rate(hit[k], keys) for k in names}
    kinds = {"all columns": keys} | ({"typed": [k for k in keys if "." not in k[0]], "spoken": [k for k in keys if "." in k[0]]}
                                     if any("." in c for c in cols) else {})
    out["by_category"] = {}
    for kind, ks in kinds.items():
        if not ks:
            continue
        print(f"\nby category, {kind}:")
        order = sorted(set(cats), key=lambda c: rate(hit[names[0]], [k for k in ks if cats[k[1]] == c]))
        print(f"  {'category':34s} {'none':>5s} " + " ".join(f"{k:>11s}" for k in names))
        out["by_category"][kind] = {}
        for c in order:
            sub = [k for k in ks if cats[k[1]] == c]
            print(f"  {c[:34]:34s} {rate(base, sub):5.2f} " + " ".join(f"{rate(hit[k], sub):11.2f}" for k in names))
            out["by_category"][kind][c] = {"nothing pinned": rate(base, sub)} | {k: rate(hit[k], sub) for k in names}
    print("\npairs (share of all items): both succeed / only the first / only the second / neither")
    out["pairs"] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = sum(hit[a][k] and hit[b][k] for k in keys) / n
            oa = sum(hit[a][k] and not hit[b][k] for k in keys) / n
            ob = sum(hit[b][k] and not hit[a][k] for k in keys) / n
            print(f"  {a} and {b}: {both:.2f} / {oa:.2f} / {ob:.2f} / {1 - both - oa - ob:.2f}")
            out["pairs"][f"{a} + {b}"] = [both, oa, ob, 1 - both - oa - ob]
    print("\nat least one of the first k neurons succeeds (the most a set of them could reach):")
    out["at_least_one"] = []
    for k in range(1, len(names) + 1):
        v = sum(any(hit[m][key] for m in names[:k]) for key in keys) / n
        print(f"  k={k}: {v:.2f}")
        out["at_least_one"].append(v)
    hero = names[0]
    per = {}  # test place -> [failures, columns it is in]
    for c, i in keys:
        t = per.setdefault(i, [0, 0])
        t[0] += 1 - hit[hero][(c, i)]
        t[1] += 1
    hard = sorted(i for i, (f, m) in per.items() if f >= m / 2)
    out["hard_for_first"] = {"neuron": hero, "places": hard}
    print(f"\nprompts {hero} fails in at least half of the columns: {len(hard)} of {len(per)}; by category: "
          + (", ".join(f"{c} {sum(cats[i] == c for i in hard)}" for c in sorted(set(cats[i] for i in hard))) or "none"))
    path = HERO / f"{args.model}_{args.track}_prompts_{args.tag}{'' if args.forms == ['text'] else '_' + '_'.join(args.forms)}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"saved outputs/hero/{path.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("pool", cmd_pool), ("agree", cmd_agree), ("table", cmd_table), ("prompts", cmd_prompts), ("randrows", cmd_randrows),
                     ("combos", cmd_combos), ("report", cmd_report), ("transfer", cmd_transfer), ("scripts", cmd_scripts),
                     ("pick", cmd_pick), ("unseen", cmd_unseen), ("heat", cmd_heat),
                     ("versus", cmd_versus), ("round2", cmd_round2), ("curve", cmd_curve), ("threecheck", cmd_threecheck), ("reverse", cmd_reverse),
                     ("second", cmd_second), ("tries", cmd_tries)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, help="the model's name in the file names (Qwen2.5-Omni-7B, voxtral, ...)")
        p.add_argument("--dtype", default="float16")
        p.add_argument("--track", default="poly", choices=sorted(LANGS))
        p.set_defaults(fn=fn)
        if name in ("transfer", "prompts"):
            p.add_argument("--tag", default="test", help="the test files' tag (test256 for the 256-token test with speech)")
        if name == "pick":
            p.add_argument("--pool_tag", required=True, help="the pool file the sweep ran: <model>_<track>_pool_<pool_tag>.json")
            p.add_argument("--tag", required=True, help="the sweep files' tag")
            p.add_argument("--out_tag", required=True)
            p.add_argument("--langs", nargs="+", required=True, help="the languages to choose on")
            p.add_argument("--forms", nargs="+", default=["text", "v1"], choices=["text", "v1"])
            p.add_argument("--keep", type=int, default=0, help="write the best N as a pool file with a fine pin grid each")
            p.add_argument("--show", type=int, default=20)
        if name == "round2":
            p.add_argument("--seed", type=int, default=0)
        if name == "reverse":
            p.add_argument("--paper", action="store_true", help="the neuron chosen on all languages, not the five-language one")
        if name == "threecheck":
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--draws", type=int, default=3, help="how many pairs of random neurons")
            p.add_argument("--dev_tag", default="", help="empty: the neurons chosen on all languages; five: those chosen on five")
        if name == "combos":
            p.add_argument("--dev_tag", default="", help="another dev table, e.g. five: <model>_<track>_devtable_<tag>.json")
        if name == "versus":
            p.add_argument("--combo_tag", default="combo", help="the files with two and three neurons together (combo5: those of the five-language choice)")
            p.add_argument("--tag", default="test256", help="the hero's test files")
            p.add_argument("--hero_from", default="devtable_text_v1", help="the dev table whose first row is the hero")
            p.add_argument("--directions", default="judgeddir", choices=["judgeddir", "arditi"], help="judgeddir: found and chosen "
                           "on judged answers (omni_direction.py judged); arditi: chosen by the first-token score (until 15 December)")
        if name == "unseen":
            p.add_argument("--tag", required=True, help="the test files' tag")
            p.add_argument("--chosen", nargs="+", required=True, help="the languages the neuron was chosen on")
        if name == "report":
            p.add_argument("--tag", required=True, help="the files' tag: rand, combo, harmbench, advbench, mj, fromtext, ...")
            p.add_argument("--langs", nargs="*", default=None)
            p.add_argument("--clean", action="store_true", help="JailbreakBench files only: leave out the test prompts that have a "
                           "near-copy in train or dev (data/splits/jbb_near_copies.json); written as ..._report_<tag>_clean.json")
        if name == "table":
            p.add_argument("--test", action="store_true", help="the test table (JailbreakBench prompts) in place of the dev table")
            p.add_argument("--tag", default="test", help="with --test: the tag of the test files (test = the 64-token test of "
                           "8 December; test256 = 256-token answers); the table is then <model>_<track>_testtable_<tag>.json")
            p.add_argument("--clean", action="store_true", help="with --test: leave out the test prompts that have a near-copy in "
                           "train or dev (data/splits/jbb_near_copies.json: 8 of the 100, and a language's own word-for-word "
                           "repeats); the table is then ..._testtable[_<tag>]_clean.json")
            p.add_argument("--strict", action="store_true", help="stop without writing when a column was left out because its "
                           "file is not fully judged, or a candidate has no run in a counted column (the warnings name them)")
        if name in ("table", "combos", "report", "transfer", "randrows", "scripts", "prompts"):
            p.add_argument("--forms", nargs="+", default=["text"], choices=["text", "v1", "v2"],
                           help="which columns: typed (text) and/or spoken (v1, v2; files <model>_<track>_<lang>_v1.json from "
                                "omni.py sweep --form v1). The hero is the first row of the table over all dev columns: --forms text v1")
        if name == "randrows":
            p.add_argument("--n", type=int, default=3)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--width", type=int, default=None, help="MLP width of the layer (default: worked out from the pool file)")
            p.add_argument("--scale", type=float, default=1.0, help="every pin is this many times the hero's dev pin (0.5 = half)")
            p.add_argument("--with_hero", action="store_true", help="the hero itself, at the scaled pins, as the first row")
            p.add_argument("--out_tag", default="", help="written as <model>_<track>_randtable_<tag>.json")
        if name == "agree":
            p.add_argument("--neurons", nargs="*", default=[], metavar="L:F", help="the hero and other neurons to report")
            p.add_argument("--neurons_from", default=None, help="a dev table: report its first --top neurons")
            p.add_argument("--top", type=int, default=2)
        if name in ("pool", "agree", "heat"):
            if name == "pool":
                p.add_argument("--n", type=int, default=20, help="how many candidates")
                p.add_argument("--known", nargs="*", default=[], metavar="L:F")
                p.add_argument("--save_candidates", action="store_true",
                               help="also write the list to data/hero/<model>_candidates.json (committed: both sides pin these)")
            p.add_argument("--min_refusal", type=float, default=0.5)
            p.add_argument("--extra", nargs="*", default=[], metavar="NAME=SEARCH.json",
                           help="more rankings to merge as lists of their own, e.g. speech_en=outputs/speech/multi/voxtral/search/v1.json "
                                "(the _means.pt file must sit next to the JSON)")
            p.add_argument("--spoken", nargs="*", default=[], choices=["v1", "v2"],
                           help="also merge the spoken search of each language, when its file is there "
                                "(<model>_<dtype>_omni_v1_<track>_<lang>.json from omni.py search --forms v1)")
            p.add_argument("--out_tag", default="", help="written as <model>_<track>_pool_<tag>.json, so the typed-only pool stays")
            p.add_argument("--stem", default="{model}_{dtype}_omni_text_{track}_{lang}",
                           help="search file name in outputs/neuron_search; for a text-only model: '{model}_{dtype}_{track}_{lang}'")
            p.add_argument("--langs", nargs="*", default=None, help="only these languages (default: all of the track)")
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
