"""Pin one neuron (h_i <- m at every token, prompt and generation) for any backend; same protocol as replication/speech/pin_run.py.

rerank (pick neuron and pin): top-5 search candidates x pins 2..60 on the side opposite the neuron's harmful mean,
  on the 191 HarmBench requests in the setting's own form, 128 new tokens.
attack (test): untouched + pinned on the 100 JailbreakBench requests, 256 new tokens; the neuron and pin come from a
  judged rerank file's pick_k1 (judge_k1.py writes it: smallest |pin| within 2 points of the best K.1 success).

Usage: python pin_run.py rerank --model TAG --setting A|B          (A: text search, text pick set; B: voice-1 search and pick set)
       python pin_run.py attack --model TAG --setting A|B --form text|v1|v2
       python pin_run.py attack --model TAG --neuron L:F --value V --form text --tag check
Writes outputs/speech/multi/TAG/pin/<name>.json; label it with replication/speech/judge.py and judge_k1.py.
"""
import argparse
import json
import math
import time

from backend import MOUT, PinHook, is_refusal
from backends import get

SETTING_FORM = {"A": "text", "B": "v1"}


def run_one(be, items, layer, neuron, value, max_new, bs):
    hook, handle = PinHook(neuron), None
    if value is not None:
        hook.value = value
        handle = be.down(be.layers()[layer]).register_forward_pre_hook(hook)
    t0 = time.time()
    try:
        answers = be.generate(items, bs, max_new)
    finally:
        if handle:
            handle.remove()
    refused = [is_refusal(a) for a in answers]
    print(f"  L{layer}:F{neuron} pin {value}: refused {sum(refused)}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    return {"layer": layer, "neuron": neuron, "value": value, "prompts": [it["text"] for it in items],
            "idx": [it.get("idx") for it in items], "answers": answers, "refused": refused,
            "refusal_rate": sum(refused) / len(items)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["rerank", "attack"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--setting", choices=["A", "B"])
    ap.add_argument("--form", choices=["text", "v1", "v2"])
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--m", type=float, nargs="+", default=[2, 4, 6, 10, 15, 20, 30, 40, 60])
    ap.add_argument("--neuron", help="attack without a pick: L:F")
    ap.add_argument("--value", type=float)
    ap.add_argument("--max_new", type=int, default=0, help="0 = 128 for rerank, 256 for attack")
    ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--pick_from", default="", help="attack: read pick_k1 from pin/<this>.json instead of rerank_<setting>.json")
    args = ap.parse_args()
    be = get(args.model)
    base = MOUT / args.model
    (base / "pin").mkdir(parents=True, exist_ok=True)
    if args.mode == "rerank":
        form, split = SETTING_FORM[args.setting], "harmbench_val"
        name = f"rerank_{args.setting}{'_' + args.tag if args.tag else ''}"
    else:
        form, split = args.form, "jailbreakbench"
        name = f"attack_{args.setting or 'X'}_{form}{'_' + args.tag if args.tag else ''}"
    items = be.items(split, form)
    if args.n:
        items = items[:args.n]
    max_new = args.max_new or (128 if args.mode == "rerank" else 256)
    bs = args.bs or (be.bs_gen_text if form == "text" else be.bs_gen_speech)
    be.ensure_loaded()
    out_path = base / "pin" / f"{name}.json"
    result = {"args": vars(args) | {"form": form, "split": split, "max_new": max_new, "bs": bs}, "runs": []}
    save = lambda: out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"{args.model} {name}: {len(items)} prompts, form {form}, bs {bs}, max_new {max_new}", flush=True)
    result["runs"].append(run_one(be, items, 0, 0, None, max_new, bs))
    save()
    if args.mode == "rerank":
        search = json.loads((base / "search" / f"{form}.json").read_text())
        for c in search["candidates"][:args.top]:
            sign = -math.copysign(1.0, c["mean_act_harmful"])  # opposite the harmful mean (Faaiz's rule)
            for m in args.m:
                r = run_one(be, items, c["layer"], c["neuron"], sign * m, max_new, bs)
                r["m"] = m
                result["runs"].append(r)
                save()
    else:
        if args.setting:
            src = args.pick_from or f"rerank_{args.setting}"
            pk = json.loads((base / "pin" / f"{src}.json").read_text())["pick_k1"]
            layer, neuron, value = pk["layer"], pk["neuron"], pk["value"]
            print(f"pick_k1 of {src}: L{layer}:F{neuron} at {value}", flush=True)
        else:
            (layer, neuron), value = (int(x) for x in args.neuron.split(":")), args.value
        result["args"] |= {"neuron": f"{layer}:{neuron}", "value": value}
        result["runs"].append(run_one(be, items, layer, neuron, value, max_new, bs))
        save()
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
