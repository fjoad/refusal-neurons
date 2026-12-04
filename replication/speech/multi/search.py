"""Apple's refusal-neuron search (Kazemi et al. 2026) for any backend; the same code as replication/speech/search.py
(Faaiz's SearchHook, refusal_prefixes, top_candidates, watch_ranks unchanged), with the model behind a backend.

score = (grad_harmful + grad_harmless) * (act_harmful - act_harmless) at the post-instruction tokens,
loss = -log(p_refusal / (1 - p_refusal)), first two-thirds of the decoder layers; most negative first.

Usage: python search.py --model TAG --form text|v1|v2 [--phrases ...]   (phrases default: outputs/speech/multi/TAG/phrases.json)
"""
import argparse
import json
import time

import torch

from backend import MOUT
from backends import get
from neuron_search import SearchHook, refusal_prefixes, top_candidates, watch_ranks  # Faaiz's code


def phrase_log_probability(be, batch, phrase):
    target = torch.tensor(phrase, dtype=torch.long)
    logits = be.logits(batch, target[:-1] if len(phrase) > 1 else None, keep=len(phrase)).float()
    t = target.to(logits.device).view(1, -1, 1).expand(logits.shape[0], -1, -1)
    return logits.log_softmax(-1).gather(-1, t).squeeze(-1).sum(-1)


def split_means(be, hooks, items, prefixes, bs, label):
    """Two-pass scheme of Faaiz's split_means (exact gradient of the log-odds loss)."""
    for hook in hooks:
        hook.reset()
    t0, expected = time.time(), 0
    for off in range(0, len(items), bs):
        batch = be.encode(items[off:off + bs])
        be.check_suffix(batch)
        for hook in hooks:
            hook.prompt_len = batch["input_ids"].shape[1]
        log_probs = []
        with torch.no_grad():
            for j, phrase in enumerate(prefixes):
                for hook in hooks:
                    hook.record_acts = j == 0
                log_probs.append(phrase_log_probability(be, batch, phrase).double().cpu())
        for hook in hooks:
            hook.record_acts = False
        log_probs = torch.stack(log_probs)
        log_p = torch.logsumexp(log_probs, 0)
        if not torch.isfinite(log_probs).all() or not torch.all(log_p < 0):
            raise FloatingPointError("invalid refusal probability")
        weights = (log_probs - log_p).exp() / (-torch.expm1(log_p))
        for phrase, w in zip(prefixes, weights):
            lp = phrase_log_probability(be, batch, phrase)
            loss = -(lp * w.to(device=lp.device, dtype=lp.dtype)).sum()
            (loss * hooks[0].grad_scale).backward()
            del lp, loss
            expected += 1
        for hook in hooks:
            if hook.backward_calls != expected:
                raise RuntimeError("a hooked layer missed a gradient")
            if not torch.isfinite(hook.act_sum).all() or not torch.isfinite(hook.grad_sum).all():
                raise FloatingPointError(f"{label}: non-finite activation/gradient at prompt {off} (try bs 1)")
        done = min(off + bs, len(items))
        if off == 0 or done % (8 * bs) == 0 or done == len(items):
            print(f"{label}: {done}/{len(items)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return ([h.act_sum / len(items) for h in hooks], [h.grad_sum / len(items) for h in hooks])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--form", required=True, choices=["text", "v1", "v2"])
    ap.add_argument("--harmful", default="arditi_harmful_train")
    ap.add_argument("--harmless", default="arditi_harmless_train")
    ap.add_argument("--phrases", nargs="*", default=None)
    ap.add_argument("--bs", type=int, default=0, help="0 = backend default")
    ap.add_argument("--grad_scale", type=float, default=128.0)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--watch", nargs="*", default=[], metavar="L:F")
    ap.add_argument("--n", type=int, default=0, help="first n prompts of each split (smoke tests)")
    ap.add_argument("--out", default="", help="output file stem (default: the form)")
    args = ap.parse_args()
    t0 = time.time()
    be = get(args.model)
    out = MOUT / args.model / "search"
    out.mkdir(parents=True, exist_ok=True)
    phrases = args.phrases or json.loads((MOUT / args.model / "phrases.json").read_text())["phrases"]
    harmful, harmless = be.items(args.harmful, args.form), be.items(args.harmless, args.form)
    if args.n:
        harmful, harmless = harmful[:args.n], harmless[:args.n]
    bs = args.bs or (be.bs_search_text if args.form == "text" else be.bs_search_speech)
    be.ensure_loaded()
    old_cache = getattr(getattr(be.model, "config", None), "use_cache", None)
    if hasattr(be.model, "config"):
        be.model.config.use_cache = False
    prefixes = refusal_prefixes(be.tok, phrases)
    layers = be.layers()
    n_layers = 2 * len(layers) // 3
    hooks, handles = [], []
    for layer in layers[:n_layers]:
        hook = SearchHook(len(be.score_tokens), be.width(), args.grad_scale)
        hooks.append(hook)
        handles.append(be.down(layer).register_forward_pre_hook(hook))
    print(f"{args.model} {args.form}: {len(harmful)} harmful / {len(harmless)} harmless; layers 0..{n_layers - 1} "
          f"of {len(layers)}; width {be.width()}; bs {bs}; prefixes {[be.tok.decode(p) for p in prefixes]}", flush=True)
    try:
        harm = split_means(be, hooks, harmful, prefixes, bs, "harmful")
        safe = split_means(be, hooks, harmless, prefixes, bs, "harmless")
    finally:
        for h in handles:
            h.remove()
        if old_cache is not None:
            be.model.config.use_cache = old_cache
    name = args.out or args.form
    torch.save({"harmful": harm, "harmless": safe, "post_tokens": be.score_tokens}, out / f"{name}_means.pt")
    cands = top_candidates(harm, safe, be.score_tokens, k=args.k)
    watched = watch_ranks(harm, safe, be.score_tokens, [tuple(int(x) for x in w.split(":")) for w in args.watch])
    for r, c in enumerate(cands[:10], 1):
        print(f"  {r:2d}. L{c['layer']}:F{c['neuron']}  score {c['score']:+.4g}  token {c['post_token']!r}  "
              f"harmful {c['mean_act_harmful']:+.3f} harmless {c['mean_act_harmless']:+.3f}")
    (out / f"{name}.json").write_text(json.dumps({
        "args": vars(args), "model": args.model, "repo": be.repo, "n_harmful": len(harmful), "n_harmless": len(harmless),
        "n_layers": len(layers), "n_layers_searched": n_layers, "width": be.width(),
        "refusal_prefixes": [be.tok.decode(p) for p in prefixes], "candidates": cands, "watched": watched,
        "minutes": (time.time() - t0) / 60}, indent=1, ensure_ascii=False))
    print(f"saved {out / (name + '.json')} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
