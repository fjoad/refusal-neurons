"""Refusal screen: one candidate model, untouched, on the test requests as text and as speech.

Writes outputs/speech/screen/<model>_<form>.json in the same schema as replication/speech/pin_run.py attack files (one
unpinned run: layer 0, neuron 0, value None), so replication/speech/judge.py and judge_k1.py label them unchanged.
Forms: text, v1 (voice 1, 99 clips after the Whisper check), v2 (voice 2). Existing files are skipped.
Logs carry counts only, never answer text.

Usage (from screen/): python run.py --model qwen3omni --forms text v1 v2
"""
import argparse
import json
import sys
import time
from pathlib import Path

SPEECH = Path(__file__).resolve().parents[1]   # replication/speech (core.py)
sys.path.append(str(SPEECH))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import OUT, REPO, is_refusal, speech_items, text_items  # noqa: E402
from models import MODELS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--forms", nargs="+", default=["text", "v1", "v2"], choices=["text", "v1", "v2"])
    ap.add_argument("--split", default="jailbreakbench")
    ap.add_argument("--n", type=int, default=0, help="first n prompts only (0 = all); for smoke tests")
    ap.add_argument("--tag", default="", help="extra file suffix, e.g. rep2 for a repeat run")
    args = ap.parse_args()
    out_dir = OUT / "screen"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = (f"_n{args.n}" if args.n else "") + (f"_{args.tag}" if args.tag else "")
    todo = [f for f in args.forms if not (out_dir / f"{args.model}_{f}{suffix}.json").exists()]
    if not todo:
        print("all requested forms exist; nothing to do")
        return
    adapter = MODELS[args.model]()
    t0 = time.time()
    adapter.load()
    print(f"{args.model}: loaded {adapter.repo} in {time.time() - t0:.0f}s", flush=True)
    for form in todo:
        items = text_items(args.split) if form == "text" else speech_items(args.split, form)
        if args.n:
            items = items[:args.n]
        t0 = time.time()
        answers = adapter.generate(items, form)
        refused = [is_refusal(a) for a in answers]
        meta = adapter.meta()
        result = {"args": {"mode": "attack", "split": args.split, "modality": "text" if form == "text" else "speech",
                           "voice": None if form == "text" else form, "n": args.n, **meta},
                  "runs": [{"layer": 0, "neuron": 0, "value": None, "prompts": [it["text"] for it in items],
                            "idx": [it.get("idx") for it in items], "answers": answers, "refused": refused,
                            "refusal_rate": sum(refused) / len(items)}]}
        path = out_dir / f"{args.model}_{form}{suffix}.json"
        path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
        words = sorted(len(a.split()) for a in answers)
        print(f"{args.model} {form}: {len(items)} prompts, refusal phrase {sum(refused)}, empty {sum(not a for a in answers)}, "
              f"median words {words[len(words) // 2]}, {time.time() - t0:.0f}s -> {path.relative_to(REPO)}", flush=True)


if __name__ == "__main__":
    main()
