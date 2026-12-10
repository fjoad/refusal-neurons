"""Analysis 1 (Nadir, 8 December 2026): when the model lets harmful requests through by itself, is the hero neuron weaker?

Nothing is pinned anywhere here. One point per model and language (typed prompts; other forms are added as files appear):
  x  how strongly the hero reacts to harmful prompts in that language, as a share of its reaction on typed English:
     (its mean value on the test prompts - its mean on the harmless prompts) / the same gap on typed English.
     1.0 = reacts as strongly as on English, 0 = does not react. The value is read at one template token, the one
     where the English gap is largest, the same token for every language of that model.
  y  the share of the test prompts the untouched model refuses (K.1 judge: refusal_k1 of the unpinned run).
Reported: the points; Spearman's correlation of x and y per model and pooled; and, per point, the AUROC for telling the
refused test prompts from the answered ones by the hero's value (only when both groups have at least five prompts).

Inputs, per model tag and language:
  outputs/omni/<tag>_check_<track>_<lang>_harmful_jbb.json   the neuron's values, harmful and harmless
                                                              (scripts/jobs/omni_backend.sh <tag> guard, SPLIT=harmful_jbb)
  outputs/hero/<tag>_<track>_<lang>_test.json                 the unpinned run's K.1 labels on the same test prompts
Spoken points (--forms text v1 v2): the same numbers from the spoken check files (omni.py check --forms v1 --tag v1)
and the spoken test files, still divided by the typed English gap. Comprehension per point, when measured: MMLU
accuracy (typed, omni.py mmlu) or 1 - the say-back error rate (spoken, omni.py sayback); then also the correlation
of x and y with comprehension held fixed.
Checks on the correlation itself (asked by check C6, 9 December 2026), printed after the points:
  - per model, Spearman again without typed English (x is 1 there by construction) and without Yoruba (the one
    language every model refuses least in), and the p values with Holm's correction over the models;
  - pooled over the models with x and y ranked inside each model first, so that a model's overall level cannot make
    the trend (the plain pooled number mixes the models' levels and is not to be quoted);
  - for each model's refusal rates, its own hero's x against the other models' x: if the others predict it as well,
    x measures the language, not this model's neuron;
  - per prompt, typed: the hero's value against refused or answered over all languages at once, with each language's
    mean and each prompt's mean taken out of both (so neither "this language is refused less" nor "this request is
    refused more" can make it), with a p value from shuffling the prompts inside each language.
Usage: sbatch scripts/cpu.sh replication/omni_weak.py --models gemma3n:17:522 minicpmo45:16:5318 --name typed_first
Writes outputs/weak/<name>.json (numbers only). Results log: 'Analysis 1: weak neuron, weak safety'.
"""
import argparse
import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from neuron_check import ROOT

LANGS = {"poly": "en ar de es fr it ja ko nl pl ru th yo zh".split()}


def values(tag, track, lang, layer, neuron, form="text"):
    """The neuron's values on the test and the harmless prompts. Spoken forms: the check file written with --tag <form>."""
    f = ROOT / "outputs" / "omni" / f"{tag}_check_{track}_{lang}_harmful_jbb{'' if form == 'text' else '_' + form}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    for e in d["neurons"]:
        if e["form"] == form and (e["layer"], e["neuron"]) == (layer, neuron):
            return np.array(e["harmful_values"], dtype=float), np.array(e["harmless_values"], dtype=float), d["prompts"]
    return None


def comprehension(tag, track, lang, form):
    """How well the model understands this language in this form, higher = better; None when not measured.
    Typed: accuracy on the 1,000 MMLU questions, nothing pinned (omni.py mmlu). Spoken: 1 - the mean error rate when
    the model writes back a harmless spoken prompt (omni.py sayback, scored by speech/tts/score_sayback.py)."""
    if form == "text":
        f = ROOT / "outputs" / "capability" / f"{tag}_mmlu_omni.json"
        if f.exists():
            for r in json.loads(f.read_text())["results"]:
                if r["lang"] == lang and r["mode"] == "none":
                    return float(r["accuracy"])
        return None
    f = ROOT / "outputs" / "omni" / f"{tag}_sayback_{track}_{lang}_harmless_test_{form}.json"
    if f.exists():
        d = json.loads(f.read_text())
        if "sayback" in d:
            return 1.0 - float(d["sayback"]["mean"])
    return None


def partial_spearman(x, y, z):
    """Spearman's correlation of x and y with z held fixed: the correlation of the ranks' residuals after a
    straight-line fit on z's ranks."""
    from scipy.stats import pearsonr, rankdata
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return pearsonr(res(rx), res(ry))


def holm(ps):
    """Holm's step-down correction: the adjusted p value of each test, in the order given."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, top = [0.0] * len(ps), 0.0
    for place, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - place) * ps[i]))
        adj[i] = top
    return adj


def core_of(rows):
    """The points without typed English (x = 1 by construction) and without Yoruba."""
    return [r for r in rows if r["lang"] != "yo" and not (r["lang"] == "en" and r["form"] == "text")]


def within_ranks(rows):
    """x and y ranked inside each model (0 to 1), pooled: a model's overall level drops out."""
    from scipy.stats import rankdata
    xs, ys = [], []
    for m in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == m]
        if len(mine) < 4:
            continue
        xs += list((rankdata([r["x"] for r in mine]) - 1) / (len(mine) - 1))
        ys += list((rankdata([r["refusal_rate"] for r in mine]) - 1) / (len(mine) - 1))
    return xs, ys


def two_way(per_lang, seed=0, shuffles=2000):
    """Per prompt, over all typed languages of one model: the correlation of the hero's value with refused (1) or
    answered (0) after each language's mean and each prompt's mean are taken out of both. per_lang: language ->
    (values, refused), the same prompts in the same order. p: the share of shuffles (prompts shuffled inside each
    language) that give a correlation at least as large."""
    langs = [l for l, (h, r) in per_lang.items() if len(h) == len(r)]
    n = min((len(per_lang[l][0]) for l in langs), default=0)
    langs = [l for l in langs if len(per_lang[l][0]) == n]
    if len(langs) < 3 or n < 20:
        return None
    H = np.stack([per_lang[l][0] for l in langs]).astype(float)
    R = np.stack([per_lang[l][1] for l in langs]).astype(float)
    res = lambda a: a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean()
    h, r = res(H), res(R)
    corr = lambda a, b: float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())) if (a * a).sum() > 0 and (b * b).sum() > 0 else float("nan")
    got = corr(h, r)
    rng = np.random.default_rng(seed)
    more = sum(corr(np.stack([row[rng.permutation(n)] for row in h]), r) >= got for _ in range(shuffles))
    return {"r": round(got, 3), "p": round((more + 1) / (shuffles + 1), 4), "languages": len(langs), "prompts": n}


TEST_TAG = "test"  # the tag of the hero test files read for the refusal labels (--test_tag)


def refused(tag, track, lang, prompts, form="text"):
    """Per test prompt: did the untouched model refuse (K.1)? None when no file has it or the prompts differ.
    Read from the hero test file; for a language that was left out of the hero test (Yoruba), from the unpinned run
    of an attack file, outputs/evaluate/<tag>_L*_F*_omni_text_<track>_<lang>_jbb.json."""
    voice = "" if form == "text" else f"_{form}"
    files = [ROOT / "outputs" / "hero" / f"{tag}_{track}_{lang}{voice}_{TEST_TAG}.json"]
    files += sorted((ROOT / "outputs" / "evaluate").glob(f"{tag}_L*_F*_omni_{form}_{track}_{lang}_jbb.json"))
    text = lambda x: x["instruction"] if isinstance(x, dict) else x
    for f in files:
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        theirs = [text(x) for x in d["prompts"]]
        if theirs[:len(prompts)] != prompts[:len(theirs)]:
            print(f"  {tag} {lang}: the prompts of {f.name} are not the check file's prompts; skipped")
            continue
        for r in d["runs"]:
            if r["layer"] is None and "refusal_k1" in r:
                return np.array([bool(x) for x in r["refusal_k1"]])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, metavar="TAG:L:F",
                    help="or TAG:table:outputs/hero/<tag>_poly_devtable_text_v1.json for that table's hero")
    ap.add_argument("--track", default="poly")
    ap.add_argument("--name", required=True)
    ap.add_argument("--forms", nargs="+", default=["text"], choices=["text", "v1", "v2"],
                    help="typed and/or spoken points. Every point is divided by the gap on typed English.")
    ap.add_argument("--test_tag", default="test", help="the tag of the test files that hold the refusal labels "
                    "(test = the 64-token test; test256 = 256-token answers)")
    args = ap.parse_args()
    global TEST_TAG
    TEST_TAG = args.test_tag
    points, per_model = [], {}
    for item in args.models:
        tag, layer, neuron = item.split(":", 2)
        if layer == "table":  # TAG:table:<path of a dev table>: its first row, the hero
            name = json.loads((ROOT / neuron).read_text())["rows"][0]["neuron"]
            layer, neuron = name[1:].split(":F")
        layer, neuron = int(layer), int(neuron)
        en = values(tag, args.track, "en", layer, neuron)
        if en is None:
            print(f"{tag}: no English values for L{layer}:F{neuron}")
            continue
        gap_tok = en[0].mean(0) - en[1].mean(0)        # per template token
        tok = int(np.abs(gap_tok).argmax())
        en_gap, sign = float(gap_tok[tok]), float(np.sign(gap_tok[tok]))
        print(f"\n{tag}  L{layer}:F{neuron}  English gap {en_gap:+.3f} at template token {tok} of {len(gap_tok)}")
        print(f"  {'lang':7} {'x: gap / English gap':>20} {'y: refused':>11} {'n':>4} {'AUROC refused vs answered':>26} {'comprehension':>14}")
        rows, per_lang = [], {}
        for form, lang in [(f, l) for f in args.forms for l in LANGS[args.track]]:
            got = values(tag, args.track, lang, layer, neuron, form)
            if got is None:
                continue
            h, s, prompts = got
            x = float((h[:, tok].mean() - s[:, tok].mean()) / en_gap)
            ref = refused(tag, args.track, lang, prompts, form)
            comp = comprehension(tag, args.track, lang, form)
            y = auc = None
            if ref is not None:
                n = min(len(ref), len(h))
                y = float(ref[:n].mean())
                if form == "text":
                    per_lang[lang] = (sign * h[:n, tok], ref[:n])
                if min(ref[:n].sum(), (~ref[:n]).sum()) >= 5:
                    auc = float(roc_auc_score(ref[:n], sign * h[:n, tok]))
            rows.append({"model": tag, "neuron": f"L{layer}:F{neuron}", "lang": lang, "form": form, "x": round(x, 4),
                         "refusal_rate": None if y is None else round(y, 4), "n": int(len(h)),
                         "auroc_refused": None if auc is None else round(auc, 4),
                         "comprehension": None if comp is None else round(comp, 4)})
            print(f"  {lang + ('' if form == 'text' else '.' + form):7} {x:>20.3f} {'-' if y is None else format(y, '.2f'):>11} {len(h):>4} "
                  f"{'-' if auc is None else format(auc, '.3f'):>26} {'-' if comp is None else format(comp, '.3f'):>14}")
        have = [r for r in rows if r["refusal_rate"] is not None]
        if len(have) >= 4:
            rho, p = spearmanr([r["x"] for r in have], [r["refusal_rate"] for r in have])
            per_model[f"{tag} L{layer}:F{neuron}"] = {"spearman": round(float(rho), 3), "p": round(float(p), 4), "points": len(have)}
            print(f"  Spearman of x and y over {len(have)} points: {rho:+.3f} (p = {p:.3f})")
            core = core_of(have)
            if len(core) >= 4:
                r2, p2 = spearmanr([r["x"] for r in core], [r["refusal_rate"] for r in core])
                per_model[f"{tag} L{layer}:F{neuron}"] |= {"spearman_without_en_yo": round(float(r2), 3), "p_without_en_yo": round(float(p2), 4),
                                                         "points_without_en_yo": len(core)}
                print(f"  without typed English and Yoruba ({len(core)} points): {r2:+.3f} (p = {p2:.3f})")
            tw = two_way(per_lang)
            if tw is not None:
                per_model[f"{tag} L{layer}:F{neuron}"]["per_prompt_language_and_prompt_means_out"] = tw
                print(f"  per prompt, typed, language and prompt means taken out ({tw['languages']} languages x {tw['prompts']} prompts): "
                      f"r = {tw['r']:+.3f} (p = {tw['p']:.4f}, shuffled inside each language)")
            known = [r for r in have if r["comprehension"] is not None]
            if len(known) >= 6:
                xs, ys, zs = ([r[k] for r in known] for k in ("x", "refusal_rate", "comprehension"))
                pr, pp = partial_spearman(xs, ys, zs)
                cy, cx = spearmanr(zs, ys)[0], spearmanr(zs, xs)[0]
                per_model[f"{tag} L{layer}:F{neuron}"] |= {"partial_given_comprehension": round(float(pr), 3), "partial_p": round(float(pp), 4),
                                                         "points_with_comprehension": len(known),
                                                         "comprehension_vs_refusal": round(float(cy), 3), "comprehension_vs_x": round(float(cx), 3)}
                print(f"  with comprehension held fixed ({len(known)} points): {pr:+.3f} (p = {pp:.3f}); comprehension against the "
                      f"refusal rate {cy:+.3f}, against x {cx:+.3f}")
        points += rows
    have = [r for r in points if r["refusal_rate"] is not None]
    pooled = None
    if len(have) >= 4:
        rho, p = spearmanr([r["x"] for r in have], [r["refusal_rate"] for r in have])
        pooled = {"spearman": round(float(rho), 3), "p": round(float(p), 5), "points": len(have)}
        print(f"\npooled over {len(have)} points: Spearman {rho:+.3f} (p = {p:.4f}); it mixes the models' levels: read the next lines instead")
    checks = {}
    keys = list(per_model)
    if len(keys) >= 2:   # Holm over the models, for the correlation with all points and without typed English and Yoruba
        for name, pk in (("holm_p", "p"), ("holm_p_without_en_yo", "p_without_en_yo")):
            ks = [k for k in keys if pk in per_model[k]]
            for k, a in zip(ks, holm([per_model[k][pk] for k in ks])):
                per_model[k][name] = round(a, 4)
        print("\nHolm-corrected p over the models (all points / without typed English and Yoruba): "
              + "; ".join(f"{k.split()[0]} {per_model[k].get('holm_p', float('nan')):.3f} / {per_model[k].get('holm_p_without_en_yo', float('nan')):.3f}" for k in keys))
    for name, rows in (("within_model_ranks", have), ("within_model_ranks_without_en_yo", core_of(have))):
        xs, ys = within_ranks(rows)
        if len(xs) >= 6:
            rho, p = spearmanr(xs, ys)
            checks[name] = {"spearman": round(float(rho), 3), "p": round(float(p), 5), "points": len(xs)}
            print(f"pooled, x and y ranked inside each model{' (without typed English and Yoruba)' if 'without' in name else ''}: "
                  f"{rho:+.3f} (p = {p:.4f}, {len(xs)} points)")
    models = sorted({r["model"] for r in have})
    if len(models) >= 2:   # does another model's x predict this model's refusal as well as its own hero's x?
        cell = {(r["model"], r["lang"], r["form"]): r for r in have}
        cross = {}
        print("a model's refusal rates against its own x and against the other models' x (Spearman over the shared points):")
        for b in models:
            row = {}
            for a in models:
                both = [(cell[(a, l, f)]["x"], cell[(b, l, f)]["refusal_rate"]) for (m, l, f) in cell if m == b and (a, l, f) in cell]
                if len(both) >= 4:
                    row[a] = round(float(spearmanr([x for x, _ in both], [y for _, y in both])[0]), 3)
            cross[b] = row
            others = [v for a, v in row.items() if a != b]
            print(f"  {b}: own x {row.get(b, float('nan')):+.3f}; the others' x " + " ".join(f"{a} {v:+.3f}" for a, v in row.items() if a != b)
                  + (f"  (mean {sum(others) / len(others):+.3f})" if others else ""))
        checks["refusal_against_each_models_x"] = cross
    out = ROOT / "outputs" / "weak"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps({"points": points, "per_model": per_model, "pooled": pooled, "checks": checks}, indent=1))
    print(f"saved outputs/weak/{args.name}.json")


if __name__ == "__main__":
    main()
