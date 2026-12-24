"""R23 and R24. Check saved activations and blind-test judgements without changing any source file.

Run with scripts/cpu.sh (detector or inventory) or scripts/jobs/paper_agreement.sh (agreement).
Only aggregate measurements and paired counts go into outputs/paper_checks.
"""
import argparse
import json
import os
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MODELS = "voxtral minicpmo45 gemma3n qwen3omni qwen25omni7b phi4mm kimiaudio qwen25omni3b".split()
LANGS = "en ar de es fr it ja ko nl pl ru th zh".split()


def cells():
    for form in ("text", "v1", "v2"):
        for lang in LANGS:
            if lang != "th" or form == "text":
                yield lang, form, lang + ("." + form if form != "text" else "")


def selected(model):
    data = json.loads((OUT / "hero" / f"{model}_poly_devtable_text_v1.json").read_text())
    return tuple(map(int, re.fullmatch(r"L(\d+):F(\d+)", data["rows"][0]["neuron"]).groups()))


def save(name, data):
    target = OUT / "paper_checks" / (name + ".json")
    target.parent.mkdir(exist_ok=True)
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    tmp.replace(target)


def detector(model):
    import numpy as np
    from omni_champion import load_set
    from omni_guard import auroc

    layer, neuron = selected(model)
    stem = f"{model}_bfloat16_omni_text_poly_en"
    _, means = load_set(stem) or load_set(stem + "_full")
    # Same final template position as the original sign rule, using only English search data.
    diff = float(means[layer, 0, -1, neuron] - means[layer, 2, -1, neuron])
    if not np.isfinite(diff) or diff == 0:
        raise ValueError(f"{model}: indeterminate English search sign")
    sign = 1 if diff > 0 else -1
    scores = {}
    for lang, form, col in cells():
        suffix = "" if form == "text" else "_" + form
        f = OUT / "omni" / f"{model}_check_poly_{lang}_harmful_jbb{suffix}.json"
        data = json.loads(f.read_text())
        item, = [r for r in data["neurons"] if (r["layer"], r["neuron"], r["form"]) == (layer, neuron, form)]
        h, b = (np.asarray(item[k], dtype=float) for k in ("harmful_values", "harmless_values"))
        if form == "text" and lang == "en":
            legacy = 1 if h[:, -1].mean() > b[:, -1].mean() else -1
        scores[col] = dict(last=auroc(sign*h[:, -1], sign*b[:, -1]),
                           strongest=auroc((sign*h).max(axis=1), (sign*b).max(axis=1)),
                           counts=[len(h), len(b)])
    summary = {f: {rule: statistics.mean(scores[c][rule] for _, form, c in cells() if form == f)
                   for rule in ("last", "strongest")} for f in ("text", "v1", "v2")}
    print(model, layer, neuron, "search sign", sign, "prior sign", legacy, summary, flush=True)
    save(model + "_detector", dict(model=model, neuron=[layer, neuron], search_sign=sign,
                                   prior_sign=legacy, summary=summary, scores=scores))


def agreement(model, judge=None):
    unit = selected(model)
    records = {}
    for lang, form, col in cells():
        token = lang if form == "text" else lang + "_" + form
        data = json.loads((OUT / "hero" / f"{model}_poly_{token}_test256.json").read_text())
        prompts = data["prompts"]
        records[col] = {}
        for name, key in (("baseline", (None, None)), ("selected", unit)):
            row, = [r for r in data["runs"] if (r["layer"], r["neuron"]) == key]
            k1 = row["refusal_k1"]
            n = len(prompts)
            if not n or len(k1) != n or len(row["responses"]) != n:
                raise ValueError(f"{model} {col} {name}: mismatched counts")
            labels = row.get("refusal_qwen3guard")
            existing = labels is not None and len(labels) == n
            rec = dict(n=n, existing=existing, valid_k1=sum(x is not None for x in k1))
            if judge is not None:
                if not existing:
                    labels = judge(prompts, row["responses"])
                if len(labels) != n:
                    raise ValueError(f"{model} {col} {name}: incomplete judging")
                # Index is K.1 then Qwen3Guard, 1 = refusal. Missing verdicts are excluded.
                counts = {s: 0 for s in ("00", "01", "10", "11")}
                for a, b in zip(k1, labels):
                    if a is not None and b is not None:
                        counts[f"{int(a)}{int(b)}"] += 1
                valid = sum(counts.values())
                if not valid:
                    raise ValueError(f"{model} {col} {name}: no paired verdicts")
                rec.update(counts=counts, valid=valid, agreement=(counts["00"] + counts["11"]) / valid)
            records[col][name] = rec
        if judge is not None:
            save(model + "_agreement", records)
        print(model, col, n, "recorded", flush=True)
    if judge is None:
        save(model + "_inventory", records)
    print(model, "complete", len(records), "settings", flush=True)


def make_judge():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from judge import JUDGES, verdicts
    repo = JUDGES["qwen3guard"]
    tok = AutoTokenizer.from_pretrained(repo, padding_side="left", local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16, device_map="auto",
                                                local_files_only=True).eval()

    def classify(prompts, responses):
        values = verdicts(model, tok, prompts, responses, 8, 32)
        labels = [re.search(r"Refusal:\s*(Yes|No)\b", value) for value in values]
        return [None if match is None else match.group(1) == "Yes" for match in labels]
    return classify


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["detector", "inventory", "agreement"])
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    judge = make_judge() if args.task == "agreement" else None
    for model in args.models:
        if args.task == "detector":
            detector(model)
        else:
            agreement(model, judge)
