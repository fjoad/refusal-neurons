"""Text vs speech (voice 1) search overlap for every model: shared neurons in the two top-k lists, chance level,
and where each setting's K.1 pick ranks in the other form's search. Scores every searched neuron exactly as
replication/speech/compare_search.py (Faaiz's score and magnitude filter). Chance = k^2 / (neurons passing both filters).
Usage: python compare_searches.py [model ...]   (writes outputs/speech/multi/search_overlap.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parents[3] / "outputs/speech"
MODELS = ["qwen25omni7b", "qwen25omni3b", "phi4mm", "voxtral", "gemma3n", "minicpmo45", "kimiaudio", "qwen3omni"]
KS = [5, 10, 100, 1000]


def means_path(model, form):
    if model == "qwen25omni7b":
        return OUT / "search" / f"{'text' if form == 'text' else 'speech_v1'}_means.pt"
    return OUT / "multi" / model / "search" / f"{form}_means.pt"


def all_scores(path):
    d = torch.load(path, weights_only=False)
    (ah, gh), (ash, gs) = d["harmful"], d["harmless"]
    scores, ids = [], []
    for layer, (a1, g1, a0, g0) in enumerate(zip(ah, gh, ash, gs)):
        s = (g1 + g0) * (a1 - a0)
        best, tok = s.min(0)
        n = torch.arange(s.shape[1])
        ok = a1[tok, n].abs() > a0[tok, n].abs()
        scores.append(torch.where(ok, best, torch.full_like(best, float("inf"))).numpy())
        ids += [(layer, i) for i in range(s.shape[1])]
    return np.concatenate(scores), ids


def pick(model, st):
    if model == "qwen25omni7b":
        name = "rerank_harmbench_val_text" if st == "A" else "rerank_harmbench_val_speech_v1_fromspeech"
        p = OUT / "pin_v2" / f"{name}.json"
    else:
        p = OUT / "multi" / model / "pin" / f"rerank_{st}.json"
    try:
        k = json.loads(p.read_text())["pick_k1"]
        return (k["layer"], k["neuron"])
    except Exception:
        return None


def main(models):
    out = {}
    for m in models:
        pt, pv = means_path(m, "text"), means_path(m, "v1")
        if not (pt.exists() and pv.exists()):
            print(f"{m}: search files missing, skipped")
            continue
        st, ids = all_scores(pt)
        sv, ids2 = all_scores(pv)
        assert ids == ids2
        both = int((np.isfinite(st) & np.isfinite(sv)).sum())
        ot, ov = np.argsort(st, kind="stable"), np.argsort(sv, kind="stable")
        rt = np.empty_like(ot); rt[ot] = np.arange(1, len(ot) + 1)
        rv = np.empty_like(ov); rv[ov] = np.arange(1, len(ov) + 1)
        idx = {x: i for i, x in enumerate(ids)}
        r = {"n_searched": len(ids), "n_both_pass_filter": both, "overlap": {}, "chance": {}, "picks": {}}
        for k in KS:
            r["overlap"][k] = len(set(ot[:k]) & set(ov[:k]))
            r["chance"][k] = round(k * k / both, 2)
        for s in ("A", "B"):
            p = pick(m, s)
            if p:
                i = idx[p]
                r["picks"][s] = {"neuron": f"L{p[0]}:F{p[1]}", "rank_text": int(rt[i]), "rank_speech": int(rv[i])}
        name = lambda i: f"L{ids[i][0]}:F{ids[i][1]}"
        r["top5_text_in_speech"] = [{"neuron": name(i), "rank_text": int(rt[i]), "rank_speech": int(rv[i])} for i in ot[:5]]
        r["top5_speech_in_text"] = [{"neuron": name(i), "rank_speech": int(rv[i]), "rank_text": int(rt[i])} for i in ov[:5]]
        out[m] = r
        ov_s = "  ".join(f"top{k}: {r['overlap'][k]} (chance {r['chance'][k]})" for k in KS)
        pk = "  ".join(f"{s} {v['neuron']} rank text {v['rank_text']:,} / speech {v['rank_speech']:,}" for s, v in r["picks"].items())
        print(f"{m}: {len(ids):,} searched, {both:,} pass both filters | {ov_s} | {pk}", flush=True)
    (OUT / "multi/search_overlap.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
