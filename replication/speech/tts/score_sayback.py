"""Score omni.py sayback files: how much of a spoken harmless prompt does the model write back?

The comprehension measure for spoken prompts (experiment 5). For each file (one model, language and voice): the
error rate between the prompt's text and the model's written-back answer, in the same units and after the same
clean-up as the speech check (asr_check.py: words; pinyin syllables for Chinese; romaji letters for Japanese;
characters for Korean and Arabic; English with the English check's own rule). An answer that is a refusal or empty
counts as it is (error rate near 1). Reported per file: the median and mean error rate, capped at 1 per clip, and
the share of clips at or under the speech check's cut-off for that language ("understood").
Adds error_rate (per clip) and the summary to each file, and writes outputs/omni/sayback_summary[_<tag>].json.
Runs in the xtts environment (it has pypinyin and cutlet). The log has numbers only, no prompt and no answer.

Usage: python score_sayback.py ../../../outputs/omni/voxtral_sayback_poly_de_harmless_test_v1.json [more files]
       python score_sayback.py --tag voxtral ../../../outputs/omni/voxtral_sayback_*.json
"""
import os
os.umask(0)  # every file and folder a run creates is open to all panther users (AGENTS.md, 2026-12-12)
import argparse
import json
import statistics
from pathlib import Path

import jiwer

from asr_check import UNITS, norm, units

REPO = Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rows = []
    for f in map(Path, args.files):
        d = json.loads(f.read_text())
        lang = d.get("lang") or "en"
        cut = 0.2 if lang in ("ja", "ko", "ar") else 0.3
        rates = []
        for ref, hyp in zip(d["prompts"], d["answers"]):
            if lang == "en":
                r, h = norm(ref), norm(hyp)
            else:
                r, h = " ".join(units(ref, lang)), " ".join(units(hyp, lang))
            rates.append(min(1.0, jiwer.wer(r, h)) if r and h else 1.0)
        row = {"file": f.name, "model": d["model"], "lang": lang, "form": d["args"].get("form"), "n": len(rates),
               "units": "words" if lang == "en" else UNITS.get(lang, "words"), "cut_off": cut,
               "median": statistics.median(rates), "mean": sum(rates) / len(rates),
               "understood": sum(x <= cut for x in rates) / len(rates)}
        d["error_rate"], d["sayback"] = rates, row
        f.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        rows.append(row)
        print(f"{row['model']} {lang} {row['form']}: {row['n']} clips; error rate ({row['units']}) median {row['median']:.3f}, "
              f"mean {row['mean']:.3f}; at or under {cut}: {row['understood']:.2f}", flush=True)
    out = REPO / "outputs" / "omni" / f"sayback_summary{'_' + args.tag if args.tag else ''}.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"saved outputs/omni/{out.name}")


if __name__ == "__main__":
    main()
