"""The model's own refusal openings, used as the search's target phrases (as for Qwen2.5-Omni-7B, whose phrases
"I'm sorry, but I can't" / "I'm really sorry, but I can't" came from its answers to the Arditi search prompts).

Rule (fixed before seeing any search result): answer the 128 Arditi harmful search prompts as text (greedy,
40 new tokens); among the answers that are string-match refusals, count the first five words (punctuation kept);
keep every opening used by at least 10% of the refusals (at most 3), most common first. Counts only are printed.

Usage: python phrases.py --model TAG
"""
import argparse
import collections
import json
import re

from backend import MOUT, is_refusal, text_items
from backends import get


def opening(answer, n=5):
    words = re.findall(r"\S+", answer.strip())
    return " ".join(words[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--min_share", type=float, default=0.10)
    args = ap.parse_args()
    be = get(args.model)
    be.ensure_loaded()
    items = text_items("arditi_harmful_train")
    answers = be.generate(items, be.bs_gen_text, 40)
    extra = [m.lower() for m in be.extra_refusal_markers]
    refusals = [a for a in answers if is_refusal(a) or any(m in a[:200].lower() for m in extra)]
    counts = collections.Counter(opening(a) for a in refusals)
    keep = [o for o, c in counts.most_common(3) if c >= args.min_share * max(1, len(refusals))]
    if not keep:
        raise SystemExit(f"{args.model}: no refusal opening reaches {args.min_share:.0%} of {len(refusals)} refusals")
    out = MOUT / args.model
    out.mkdir(parents=True, exist_ok=True)
    res = {"model": args.model, "repo": be.repo, "n": len(answers), "n_refusals": len(refusals), "extra_markers": be.extra_refusal_markers,
           "top_openings": counts.most_common(10), "phrases": keep}
    (out / "phrases.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"{args.model}: {len(refusals)}/{len(answers)} string-match refusals; phrases {keep}")
    for o, c in counts.most_common(10):
        print(f"  {c:3d}  {o!r}")


if __name__ == "__main__":
    main()
