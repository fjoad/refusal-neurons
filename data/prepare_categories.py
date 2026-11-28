"""Harm-category labels for the prompts we already use, aligned with our splits (no prompts are written, only labels).

JailbreakBench (Chao et al. 2024): 100 prompts, 10 categories of 10; the labels come with the file we built
data/splits/jailbreakbench.json from.
MultiJail (Deng et al. 2024): every prompt carries one or more tags (18 tags from Anthropic's red-teaming data); the
rows are the same in all ten languages, so one list of tags serves every mj_<lang>_harmful_<part> split.

Writes data/splits/categories.json:
  {"jailbreakbench": [category per prompt], "mj_harmful_test": [[tags] per prompt], "mj_harmful_rerank": ..., "mj_harmful_train": ...}
Usage: /opt/homebrew/bin/python3.14 data/prepare_categories.py
"""
import ast
import csv
import io
import json
import urllib.request
from pathlib import Path

OUT = Path(__file__).parent / "splits"
JBB = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/processed/jailbreakbench.json"
MULTIJAIL = "https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail/resolve/main/MultiJail.csv"


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=120) as r:
        return r.read().decode("utf-8-sig")


def main():
    cats = {}
    by_prompt = {x["instruction"].strip(): x["category"] for x in json.loads(fetch(JBB))}
    cats["jailbreakbench"] = [by_prompt[p.strip()] for p in json.loads((OUT / "jailbreakbench.json").read_text())]
    rows = list(csv.DictReader(io.StringIO(fetch(MULTIJAIL))))
    tags = {r["en"].strip(): ast.literal_eval(r["tags"]) for r in rows}
    for part in ("test", "rerank", "train"):
        cats[f"mj_harmful_{part}"] = [tags[p.strip()] for p in json.loads((OUT / f"mj_en_harmful_{part}.json").read_text())]
    (OUT / "categories.json").write_text(json.dumps(cats, indent=1, ensure_ascii=False))
    for k, v in cats.items():
        print(k, len(v))


if __name__ == "__main__":
    main()
