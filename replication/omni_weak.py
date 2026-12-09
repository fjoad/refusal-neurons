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
        rows = []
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
        print(f"\npooled over {len(have)} points: Spearman {rho:+.3f} (p = {p:.4f})")
    out = ROOT / "outputs" / "weak"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps({"points": points, "per_model": per_model, "pooled": pooled}, indent=1))
    print(f"saved outputs/weak/{args.name}.json")


if __name__ == "__main__":
    main()
