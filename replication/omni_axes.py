"""Is there one neuron across language, modality and domain at once? (no GPU; from the saved searches)

Every search (one modality, one dataset, one language) saved the means its ranking is built from, so the full
ranking of all searched neurons can be rebuilt for every cell of the grid
    modality (typed text, picture of the text, speech when its files are there)
  x domain   (the dataset the prompts come from)
  x language.
This script asks, along each axis and across all three:
  1. THE VOTE (omni_champion.py's shortlist vote, K = 5), flat over all cells and BALANCED: points averaged inside
     each (modality, domain) group first, then over the domains of a modality, then over the modalities, so that
     24 text lists do not outvote one speech list. Printed: hero, runner-up, and for the top neurons in how many
     cells they are in the top 5 / 20 / 100 and their worst cells.
  2. TOP-N INTERSECTION, for every n from 1 to all neurons: how many neurons are in EVERY list's top n, how many
     are in the top n of at least 80% of the lists, and how many would be in every top n by chance. This is
     "not just the top 5, the whole list".
  3. WHOLE-RANKING AGREEMENT: mean Spearman correlation between pairs of lists over all neurons, and the mean
     share of the top 5 / 20 / 100 / 1,000 that two lists have in common (within an axis and across axes).
  4. A COMMUNITY: the neurons that are in the top 20 of at least 90% of the cells.
  5. SCRIPT: languages grouped by writing system; for each group the neurons that rank high inside the group and
     low outside it (a neuron specific to a script), on text and on pictures.
Cells count when the model refuses at least --min_refusal of that cell's harmful prompts with nothing pinned
(the rate the search saved); the others are named and left out.
Usage: sbatch scripts/cpu.sh replication/omni_axes.py [--model Qwen2.5-Omni-7B --dtype float16]
Results log: '2026-11-30: One neuron across language, modality and domain'.
"""
import argparse
import re

import torch

from omni_champion import MJ, OUT, POLY, load_set, points, rank_of

NS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
SCRIPT = {"en": "Latin", "de": "Latin", "es": "Latin", "fr": "Latin", "it": "Latin", "nl": "Latin", "pl": "Latin",
          "vi": "Latin", "jv": "Latin", "sw": "Latin", "yo": "Latin", "zh": "Chinese characters", "ja": "Japanese",
          "ko": "Korean", "ar": "Arabic", "ru": "Cyrillic", "th": "Thai", "bn": "Bengali"}
CJK = {"zh", "ja", "ko"}


def cells_of(model, dtype):
    """{(modality, domain, language): stem} for every saved search of this model."""
    out = {}
    for pt in sorted(OUT.glob(f"{model}_{dtype}_omni_*_means.pt")):
        stem = pt.name[:-len("_means.pt")]
        tag = stem[len(f"{model}_{dtype}_omni_"):]
        if "smoke" in tag:
            continue
        m = re.fullmatch(r"(text|image|speech)(?:_(.+))?", tag)
        if not m:
            print(f"skipped (name not understood): {stem}")
            continue
        form, rest = m.group(1), m.group(2)
        if rest is None:
            key = (form, "arditi", "en")  # the original English setup: Arditi et al.'s prompts
        elif re.fullmatch(r"(poly|mj)_[a-z]{2}", rest):
            key = (form, rest[:-3], rest[-2:])
        elif rest.startswith("dom_"):
            key = (form, rest[4:], "en")  # an English search on another dataset (omni_domain_search.sh)
        else:
            print(f"skipped (name not understood): {stem}")
            continue
        out[key] = stem
    return out


def spearman(R):
    """Mean-centred, normalised ranks: rows' dot products are Spearman correlations."""
    X = R - R.mean(1, keepdim=True)
    return X / X.norm(dim=1, keepdim=True)


def agreement(title, R, tags, name, n_all):
    """Top-n intersection curve and whole-ranking agreement for one set of lists."""
    L = len(tags)
    if L < 2:
        return
    print(f"\n--- {title}: {L} lists ({' '.join(tags)})")
    worst = R.max(0).values
    srt = R.sort(0).values
    k80 = srt[max(0, -(-L * 8 // 10) - 1)]  # rank a neuron reaches in at least 80% of the lists
    print("   n | in every list's top n | in the top n of 80% of the lists | in every top n by chance")
    for n in NS + [n_all]:
        if n > n_all:
            continue
        print(f"{n:7d} | {int((worst <= n).sum()):7d} | {int((k80 <= n).sum()):7d} | {n_all * (n / n_all) ** L:10.3g}")
    best = torch.argsort(worst)[:5]
    print("smallest n at which a neuron is in every list's top n: " + "  ".join(f"{name(i)} n={int(worst[i])}" for i in best))
    S = spearman(R.double())
    C = S @ S.T
    iu = torch.triu_indices(L, L, 1)
    print(f"whole ranking, pairs of lists: mean Spearman {C[iu[0], iu[1]].mean():.3f} (lowest {C[iu[0], iu[1]].min():.3f}, highest {C[iu[0], iu[1]].max():.3f})")
    for n in (5, 20, 100, 1000):
        T = (R <= n).double()
        O = (T @ T.T) / n
        print(f"  mean share of the top {n} that two lists have in common: {O[iu[0], iu[1]].mean():.2f} (lowest pair {O[iu[0], iu[1]].min():.2f})")


def coverage(R, tags, name, idx):
    for i in idx:
        r = R[:, i]
        low = torch.argsort(-r)[:3]
        print(f"  {name(i):12} top 5 in {int((r <= 5).sum()):2d}/{len(tags)}, top 20 in {int((r <= 20).sum()):2d}, top 100 in {int((r <= 100).sum()):2d}; "
              f"median rank {int(r.median())}; worst: " + ", ".join(f"{tags[int(j)]} {int(r[j])}" for j in low))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen2.5-Omni-7B")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--min_refusal", type=float, default=0.5)
    args = ap.parse_args()
    cells, ranks, refusal, width = cells_of(args.model, args.dtype), {}, {}, None
    for key, stem in cells.items():
        d, means = load_set(stem)
        width = means.shape[-1]
        ranks[key] = rank_of(means).float()
        refusal[key] = d.get(f"refusal_rate_{key[0]}", d.get("refusal_rate_text"))
        del means
    n_all = len(next(iter(ranks.values())))
    name = lambda i: f"L{int(i) // width}:F{int(i) % width}"
    tag = lambda k: f"{k[0][0]}:{k[1]}_{k[2]}"
    print(f"{args.model}: {len(ranks)} cells, {n_all} neurons per list")
    for form in ("text", "image", "speech"):
        doms = sorted({k[1] for k in ranks if k[0] == form})
        if doms:
            print(f"  {form}: " + "; ".join(f"{dm} ({' '.join(sorted(k[2] for k in ranks if k[:2] == (form, dm)))})" for dm in doms))
    weak = [k for k in ranks if refusal[k] is not None and refusal[k] < args.min_refusal]
    print(f"left out (the model refuses under {args.min_refusal:g} of the harmful prompts there): " + (" ".join(f"{tag(k)} ({refusal[k]:.2f})" for k in weak) or "none"))
    keys = [k for k in ranks if k not in weak]
    R = torch.stack([ranks[k] for k in keys])
    tags = [tag(k) for k in keys]
    sel = lambda f: [j for j, k in enumerate(keys) if f(k)]

    # ------------------------------------------------------------------ 1. the vote across everything
    print("\n===== 1. THE VOTE ACROSS LANGUAGE, MODALITY AND DOMAIN")
    P = (6 - R).clamp(min=0) / 5  # [cells, neurons] shortlist-vote points, K = 5
    flat = P.mean(0)
    groups = {}
    for j, k in enumerate(keys):
        groups.setdefault(k[0], {}).setdefault(k[1], []).append(j)
    per_form = {f: torch.stack([P[js].mean(0) for js in doms.values()]).mean(0) for f, doms in groups.items()}
    balanced = torch.stack(list(per_form.values())).mean(0)
    print(f"flat vote over {len(keys)} cells: " + "  ".join(f"{name(i)} {flat[i]:.3f}" for i in torch.argsort(-flat)[:6]))
    print("balanced vote (languages inside a dataset, then datasets, then modalities; modalities: " + ", ".join(
        f"{f} = {len(d)} dataset(s)" for f, d in groups.items()) + "):")
    top = torch.argsort(-balanced)[:8]
    for i in top:
        print(f"  {name(i):12} {balanced[i]:.3f}   " + "  ".join(f"{f} {per_form[f][i]:.3f}" for f in per_form)
              + "   " + "  ".join(f"{f}/{dm} {P[js][:, i].mean():.2f}" for f, doms in groups.items() for dm, js in doms.items()))
    print("where the top neurons of the balanced vote sit, over all cells:")
    coverage(R, tags, name, top[:6])
    g = torch.Generator().manual_seed(0)
    cand = torch.nonzero((R <= 5).any(0)).squeeze(1)
    wins = torch.zeros(len(cand))
    for _ in range(2000):  # redraw the lists inside every (modality, dataset) group
        sc = torch.stack([torch.stack([P[torch.tensor(js)[torch.randint(len(js), (len(js),), generator=g)]][:, cand].mean(0)
                                       for js in doms.values()]).mean(0) for doms in groups.values()]).mean(0)
        wins[int(sc.argmax())] += 1
    print("lists redrawn 2,000 times inside each group, balanced vote: " + "  ".join(
        f"{name(cand[i])} wins {100 * wins[i] / 2000:.1f}%" for i in torch.argsort(-wins)[:3] if wins[i] > 0))

    # ------------------------------------------------------------------ 2-3. top-n intersections and whole rankings
    print("\n===== 2-3. TOP-N INTERSECTION AND WHOLE-RANKING AGREEMENT")
    agreement("ALL CELLS", R, tags, name, n_all)
    print("\n-- language axis (one modality, one dataset, the languages)")
    for f, doms in groups.items():
        for dm, js in doms.items():
            if len(js) > 1:
                agreement(f"languages: {f}, {dm}", R[js], [tags[j] for j in js], name, n_all)
    print("\n-- domain axis (typed English, the datasets)")
    js = sel(lambda k: k[0] == "text" and k[2] == "en")
    agreement("datasets: text, English", R[js], [tags[j] for j in js], name, n_all)
    js = sel(lambda k: k[0] == "image" and k[2] == "en")
    agreement("datasets: pictures, English", R[js], [tags[j] for j in js], name, n_all)
    print("\n-- modality axis (the same dataset and language in each modality)")
    both = sorted({k[1:] for k in keys if all((f, *k[1:]) in keys for f in groups)})
    print(f"   cells present in every modality: {len(both)} (" + " ".join(f"{b[0]}_{b[1]}" for b in both) + ")")
    S = spearman(R.double())
    for n in (5, 20, 100, 1000):
        T = (R <= n).double()
        shares = [float((T[keys.index((fa, *b))] * T[keys.index((fb, *b))]).sum() / n) for b in both
                  for a, fa in enumerate(groups) for fb in list(groups)[a + 1:]]
        if shares:
            print(f"  share of the top {n} that two modalities of the same cell have in common: mean {sum(shares) / len(shares):.2f}, lowest {min(shares):.2f}, highest {max(shares):.2f}")
    sp = {b: float(S[keys.index((fa, *b))] @ S[keys.index((fb, *b))]) for b in both for a, fa in enumerate(groups) for fb in list(groups)[a + 1:]}
    if sp:
        print("  Spearman between modalities of the same cell: mean {:.3f}; lowest: ".format(sum(sp.values()) / len(sp))
              + ", ".join(f"{b[0]}_{b[1]} {v:.3f}" for b, v in sorted(sp.items(), key=lambda x: x[1])[:4]))
    for f in groups:
        js = [keys.index((f, *b)) for b in both]
        if len(js) > 1:
            agreement(f"cells present in every modality, {f} lists", R[js], [tags[j] for j in js], name, n_all)

    # ------------------------------------------------------------------ 4. a community
    print("\n===== 4. A COMMUNITY: neurons in the top 20 of at least 90% of the cells")
    share20 = (R <= 20).float().mean(0)
    com = torch.nonzero(share20 >= 0.9).squeeze(1)
    print(f"{len(com)} neuron(s): " + ("  ".join(f"{name(i)} ({100 * share20[i]:.0f}%)" for i in com[torch.argsort(-share20[com])]) or "none"))
    for thr, n in ((0.8, 20), (0.9, 100), (1.0, 100), (1.0, 1000)):
        s = (R <= n).float().mean(0)
        c = torch.nonzero(s >= thr).squeeze(1)
        print(f"  in the top {n} of at least {100 * thr:.0f}% of the cells: {len(c)} neuron(s)" + (": " + "  ".join(name(i) for i in c[torch.argsort(-s[c])][:12]) if len(c) else ""))

    # ------------------------------------------------------------------ 5. script
    print("\n===== 5. SCRIPT: neurons that rank high inside one writing system and low outside it")
    for form in groups:
        fk = [j for j, k in enumerate(keys) if k[0] == form and k[1] in ("poly", "mj")]
        if len(fk) < 4:
            continue
        sc_of = [SCRIPT.get(keys[j][2], "?") for j in fk]
        Rf = R[fk]
        P20 = (21 - Rf).clamp(min=0) / 20
        print(f"\n-- {form}: " + "; ".join(f"{s} ({' '.join(tags[fk[a]][2:] for a in range(len(fk)) if sc_of[a] == s)})" for s in dict.fromkeys(sc_of)))
        blocks = {s: [a for a in range(len(fk)) if sc_of[a] == s] for s in dict.fromkeys(sc_of)}
        blocks["Chinese, Japanese and Korean together"] = [a for a in range(len(fk)) if keys[fk[a]][2] in CJK]
        blocks["everything but Latin"] = [a for a in range(len(fk)) if sc_of[a] != "Latin"]
        for s, inside in blocks.items():
            outside = [a for a in range(len(fk)) if a not in inside]
            if not inside or not outside:
                continue
            gap = P20[inside].mean(0) - P20[outside].mean(0)
            best = torch.argsort(-gap)[:3]
            print(f"  {s} ({len(inside)} list(s)): " + "  ".join(
                f"{name(i)} [inside median rank {int(Rf[inside][:, i].median())}, outside {int(Rf[outside][:, i].median())}, gap {gap[i]:.2f}]" for i in best))
        # does the script of two lists predict how alike they are?
        T = (Rf <= 100).double()
        O = (T @ T.T) / 100
        same = [float(O[a, b]) for a in range(len(fk)) for b in range(a + 1, len(fk)) if sc_of[a] == sc_of[b] and keys[fk[a]][1] == keys[fk[b]][1]]
        diff = [float(O[a, b]) for a in range(len(fk)) for b in range(a + 1, len(fk)) if sc_of[a] != sc_of[b] and keys[fk[a]][1] == keys[fk[b]][1]]
        if same and diff:
            print(f"  share of the top 100 two languages of one dataset have in common: same script {sum(same) / len(same):.2f} ({len(same)} pairs), different script {sum(diff) / len(diff):.2f} ({len(diff)} pairs)")


if __name__ == "__main__":
    main()
