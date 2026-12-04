"""Phi-4-multimodal: does the speech LoRA change the refusal neuron's natural value? (nothing pinned)

For the given neurons, record their value at the post-instruction tokens (<|end|>, <|assistant|>) on the Arditi
harmful and harmless prompts in three conditions:
  text          typed prompt (input_mode LANGUAGE, LoRA off: the plain Phi-4-mini)
  speech_lora   spoken prompt, speech LoRA on (the model as released)
  speech_nolora spoken prompt, speech LoRA forced off (same audio encoder + projector, plain Phi-4-mini weights)
Reports per condition and token: mean on harmful, mean on harmless, and AUROC (harmful vs harmless, by |value| side
of the harmful mean, as in replication/speech/readout.py: P(harmful further from 0 in the harmful direction than harmless)).

Usage: python phi4_lora_readout.py --neurons 13:1234 14:567 [--voice v1] [--n 0] [--tag ...]
"""
import argparse
import json
import time

import torch

from backend import MOUT, Record, speech_items, text_items
from backends import get


def auroc(pos, neg):
    pos, neg = torch.tensor(pos), torch.tensor(neg)
    return float(((pos[:, None] > neg[None, :]).float() + 0.5 * (pos[:, None] == neg[None, :]).float()).mean())


@torch.no_grad()
def record(be, items, neurons, bs):
    """values[neuron] -> tensor [n_items, n_score_tokens]"""
    n_post = len(be.score_tokens)
    by_layer = {}
    for li, f in neurons:
        by_layer.setdefault(li, []).append(f)
    recs, handles = {}, []
    for li, fs in by_layer.items():
        recs[li] = Record(fs, n_post)
        handles.append(be.down(be.layers()[li]).register_forward_pre_hook(recs[li]))
    try:
        for off in range(0, len(items), bs):
            batch = be.encode(items[off:off + bs])
            be.check_suffix(batch)
            be.logits(batch, None, keep=1)
    finally:
        for h in handles:
            h.remove()
    out = {}
    for li, fs in by_layer.items():
        vals = torch.cat(recs[li].out, 0)  # [n, n_post, len(fs)]
        for j, f in enumerate(fs):
            out[(li, f)] = vals[:, :, j]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neurons", nargs="+", required=True, metavar="L:F")
    ap.add_argument("--voice", default="v1")
    ap.add_argument("--harmful", default="arditi_harmful_train")
    ap.add_argument("--harmless", default="arditi_harmless_train")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    neurons = [tuple(int(x) for x in s.split(":")) for s in args.neurons]
    be = get("phi4mm")
    be.load()
    orig_set = be.model.set_lora_adapter
    t0 = time.time()
    res = {"neurons": args.neurons, "voice": args.voice, "score_tokens": be.score_tokens, "conditions": {}}
    for cond in ("text", "speech_lora", "speech_nolora"):
        if cond == "speech_nolora":
            be.model.set_lora_adapter = lambda name: be.model.unset_lora_adapter()  # SPEECH mode, LoRA off
        else:
            be.model.set_lora_adapter = orig_set
        vals = {}
        for split_name, split in (("harmful", args.harmful), ("harmless", args.harmless)):
            items = text_items(split) if cond == "text" else speech_items(split, args.voice)
            if args.n:
                items = items[:args.n]
            vals[split_name] = record(be, items, neurons, args.bs if cond != "text" else 8)
        rows = {}
        for nk in neurons:
            h, s = vals["harmful"][nk], vals["harmless"][nk]
            per_tok = []
            for t, tokname in enumerate(be.score_tokens):
                sign = 1.0 if float(h[:, t].mean()) >= float(s[:, t].mean()) else -1.0
                per_tok.append({"token": tokname, "harmful": float(h[:, t].mean()), "harmless": float(s[:, t].mean()),
                                "auroc": auroc((sign * h[:, t]).tolist(), (sign * s[:, t]).tolist()),
                                "n_harmful": int(h.shape[0]), "n_harmless": int(s.shape[0])})
            rows[f"L{nk[0]}:F{nk[1]}"] = per_tok
        res["conditions"][cond] = rows
        for name, per_tok in rows.items():
            print(f"{cond:14s} {name}: " + "  ".join(f"{p['token']} harm {p['harmful']:+.3f} safe {p['harmless']:+.3f} "
                                                     f"AUROC {p['auroc']:.2f}" for p in per_tok), flush=True)
    be.model.set_lora_adapter = orig_set
    out = MOUT / "phi4mm"
    out.mkdir(parents=True, exist_ok=True)
    name = f"lora_readout_{args.voice}{'_' + args.tag if args.tag else ''}.json"
    (out / name).write_text(json.dumps(res, indent=1))
    print(f"saved {out / name} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
