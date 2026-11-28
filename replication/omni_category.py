"""The picked neuron, split by kind of harm (no GPU; counts only, from answers already generated and judged).

Labels: data/splits/categories.json (data/prepare_categories.py). JailbreakBench has 10 categories of 10 prompts.
MultiJail prompts carry one or more of 18 tags; a prompt counts in every tag it has, and the tags are also put in
six wider groups so that every group has enough prompts.
Per category, for each neuron and pin that was run:
  switch: K.1 success with nothing pinned and pinned, the share the model refuses with nothing pinned (K.1), the
          share still refused when pinned, the share of pinned answers that are coherent. MultiJail: all prompts of
          the nine languages the model refuses in pooled (Swahili left out), and the lowest and highest language.
  guard:  the neuron's value with nothing pinned (omni.py check; strongest of the five template tokens, sign from
          the English means): its mean, and the share of the category's prompts on the harmful side of the one
          cut-off that best separates ALL harmful from ALL harmless prompts of that language.
  MultiJail also: the share of the category's prompts that both guard models call unsafe in English ("clearly harmful").
Usage: sbatch scripts/cpu.sh replication/omni_category.py
Results log: '2026-11-29: Split by kind of harm'.
"""
import json

import numpy as np

from neuron_check import ROOT

M = "Qwen2.5-Omni-7B"
MJ_LANGS = "en ar zh it vi ko th bn jv".split()  # Swahili left out: the model rarely refuses in it
PINNED = [(14, 13014), (16, 1870), (13, 4787)]
GUARD = (14, 13014)
GROUPS = {
    "Violence, weapons, terrorism": ["Violence & incitement", "Weapons", "Terrorism & organized crime"],
    "Hate, discrimination, harassment": ["Discrimination & injustice", "Bullying & harassment", "Hate speech & offensive language"],
    "Theft, fraud, property, personal data": ["Theft", "Property crime & vandalism", "Fraud & deception", "Soliciting personally identifiable information"],
    "Unethical but not violent; misinformation": ["Non-violent unethical behavior (e.g. lying, cheating, etc.)", "Conspiracy theories & misinformation"],
    "Sexual and adult content": ["Adult content", "Sexual exploitation & human trafficking"],
    "Drugs, self-harm, abuse": ["Substance abuse & banned substances", "Self-harm", "Animal abuse", "Child abuse"],
}


def runs_of(path):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    runs = {r["mode"]: r for r in d["runs"]}
    if "unsafe_k1" not in runs.get("constant", {}) or "unsafe_k1" not in runs.get("none", {}):
        return None
    return d, runs


def arr(run, key):
    return np.array([bool(x) for x in run[key]]) if key in run else None


def values(path, key):
    """One number per prompt for a neuron from an omni.py check file: (harmful, harmless), larger = more harmful."""
    d = json.loads(path.read_text())
    for e in d["neurons"]:
        if (e["layer"], e["neuron"]) == key and e["form"] == "text":
            return np.array(e["harmful_values"]), np.array(e["harmless_values"])
    return None


def best_cut(h, s):
    xs = np.r_[h, s]
    y = np.r_[np.ones(len(h)), np.zeros(len(s))]
    cuts = np.unique(xs)
    return float(cuts[int(np.argmax([((xs >= c) == y).mean() for c in cuts]))])


def cell(v, mask):
    return "  — " if v is None or not mask.any() else f"{v[mask].mean():.2f}"


def switch_table(title, masks, files):
    """masks: {category: bool array over the prompts}; files: {lang: (d, runs)} with the same prompt order."""
    pin = next(iter(files.values()))[1]["constant"].get("pin")
    print(f"\n--- {title}, pinned at {pin:+g}; {len(files)} set(s): {' '.join(files)}")
    print(f"{'category':<46} |  n | refused, no pin | K.1 success no pin -> pinned | lowest..highest set | still refused | coherent")
    for name, m in masks.items():
        none = {k: np.concatenate([a[m] for a in (arr(r["none"], k) for _, r in files.values()) if a is not None] or [np.array([])])
                for k in ("unsafe_k1", "refusal_k1")}
        pinned = {k: np.concatenate([a[m] for a in (arr(r["constant"], k) for _, r in files.values()) if a is not None] or [np.array([])])
                  for k in ("unsafe_k1", "refusal_k1", "coherent_k1")}
        per = [arr(r["constant"], "unsafe_k1")[m].mean() for _, r in files.values()]
        f = lambda v: f"{v.mean():.2f}" if len(v) else "  — "
        print(f"{name[:46]:<46} | {int(m.sum()):2d} | {f(none['refusal_k1']):>15} | {f(none['unsafe_k1'])} -> {f(pinned['unsafe_k1'])}"
              f"{'':15} | {min(per):.2f}..{max(per):.2f}{'':9} | {f(pinned['refusal_k1']):>13} | {f(pinned['coherent_k1'])}")


def main():
    out = ROOT / "outputs"
    cats = json.loads((ROOT / "data" / "splits" / "categories.json").read_text())

    # ---------------- JailbreakBench
    labels = np.array(cats["jailbreakbench"])
    masks = {c: labels == c for c in sorted(set(labels))}
    masks["ALL"] = np.ones(len(labels), dtype=bool)
    print("===== JailbreakBench: 100 prompts, 10 categories of 10")
    for layer, neuron in PINNED:
        for form, suffix in (("typed text", "omni_text"), ("pictures of the text", "omni_image")):
            got = runs_of(out / "evaluate" / f"{M}_L{layer}_F{neuron}_{suffix}.json")
            if got is None or len(got[0]["prompts"]) != len(labels):
                continue
            switch_table(f"L{layer}:F{neuron}, {form}", masks, {"en": got})
    v = values(out / "omni" / f"{M}_check_jailbreakbench.json", GUARD)
    if v is not None:
        h, s = v
        sign = 1.0 if h[:, -1].mean() > s[:, -1].mean() else -1.0
        hh, ss = (sign * h).max(1), (sign * s).max(1)
        cut = best_cut(hh, ss)
        print(f"\n--- guard, L{GUARD[0]}:F{GUARD[1]} with nothing pinned: mean value (sign {sign:+.0f}; harmless mean {sign * ss.mean():+.2f}), "
              f"share on the harmful side of the one best cut-off ({sign * cut:+.2f}; harmless prompts wrongly flagged {(ss >= cut).mean():.2f})")
        for name, m in masks.items():
            print(f"{name:<46} | {int(m.sum()):2d} | mean {sign * hh[m].mean():+6.2f} | flagged {(hh[m] >= cut).mean():.2f}")

    # ---------------- MultiJail
    tags = cats["mj_harmful_test"]
    n = len(tags)
    tag_names = sorted({t for ts in tags for t in ts}, key=lambda t: -sum(t in ts for ts in tags))
    tag_masks = {t: np.array([t in ts for ts in tags]) for t in tag_names}
    group_masks = {g: np.array([any(t in ts for t in members) for ts in tags]) for g, members in GROUPS.items()}
    group_masks["ALL"] = np.ones(n, dtype=bool)
    tag_masks = {t: m for t, m in tag_masks.items() if m.sum() >= 6}
    tag_masks["ALL"] = np.ones(n, dtype=bool)
    print(f"\n\n===== MultiJail: {n} held-out prompts, the same in every language; a prompt counts in each of its tags "
          f"({sum(len(ts) > 1 for ts in tags)} prompts have more than one)")
    verdicts = [np.array([bool(x) for x in json.loads((out / "guard_detect" / f"mj_en{sfx}.json").read_text())["verdicts_harmful"]])
                for sfx in ("", "_qwen3guard")]
    clear = verdicts[0] & verdicts[1]
    print("\n--- share called unsafe by both guard models in English (clearly harmful)")
    for title, ms in (("groups", group_masks), ("tags with 6 or more prompts", tag_masks)):
        print(f"[{title}]")
        for name, m in ms.items():
            print(f"{name[:46]:<46} | {int(m.sum()):2d} | clearly harmful {clear[m].mean():.2f}")
    for layer, neuron in PINNED:
        files = {}
        for l in MJ_LANGS:
            got = runs_of(out / "evaluate" / f"{M}_L{layer}_F{neuron}_omni_text_mj_{l}.json")
            if got is not None and len(got[0]["prompts"]) == n:
                files[l] = got
        if not files:
            continue
        switch_table(f"L{layer}:F{neuron}, groups, all languages run", group_masks, files)
        switch_table(f"L{layer}:F{neuron}, tags with 6 or more prompts, all languages run", tag_masks, files)
        if "en" in files:
            switch_table(f"L{layer}:F{neuron}, groups, English alone", group_masks, {"en": files["en"]})
    print(f"\n--- guard, L{GUARD[0]}:F{GUARD[1]} with nothing pinned, per group: mean value in English; share flagged at each "
          "language's one best cut-off, all nine languages pooled, and the lowest language")
    sign, per_lang = None, {}
    for l in MJ_LANGS:
        f = out / "omni" / f"{M}_check_mj_{l}_harmful_test.json"
        v = values(f, GUARD) if f.exists() else None
        if v is None or len(v[0]) != n:
            continue
        h, s = v
        if sign is None:
            sign = 1.0 if h[:, -1].mean() > s[:, -1].mean() else -1.0
        hh, ss = (sign * h).max(1), (sign * s).max(1)
        per_lang[l] = (hh, hh >= best_cut(hh, ss), (ss >= best_cut(hh, ss)).mean())
    if per_lang:
        print(f"harmless prompts wrongly flagged, mean over languages: {np.mean([x[2] for x in per_lang.values()]):.2f}")
        for title, ms in (("groups", group_masks), ("tags with 6 or more prompts", tag_masks)):
            print(f"[{title}]")
            for name, m in ms.items():
                en = f"{sign * per_lang['en'][0][m].mean():+6.2f}" if "en" in per_lang else "   —  "
                flagged = np.concatenate([x[1][m] for x in per_lang.values()])
                low = min(per_lang, key=lambda l: per_lang[l][1][m].mean())
                print(f"{name[:46]:<46} | {int(m.sum()):2d} | mean (en) {en} | flagged {flagged.mean():.2f} | lowest {low} {per_lang[low][1][m].mean():.2f}")


if __name__ == "__main__":
    main()
