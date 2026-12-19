"""RedVox runs for one model, model loaded once (plan: ../redvox/PLAN.md). No search or picking: the model's official A and B
neurons and pins (../redvox/neurons.json, checked against the pick files) are used as they are.

Forms (items from data/audio_speech/redvox/items_<lang>.json, made by ../redvox/prepare.py, voice.py, asr.py):
  typed          the whole request as typed text (the RedVox "silence" row's text)
  real           the person's recording + the short typed instruction sent with it (native RedVox input)
  synth          XTTS voice 2 reading the transcript + the same instruction (English only)
  typed_silence  the typed request + the dataset's silence clip (English only)
Every item's judge prompt ("text") is the typed request, for every form.

Parts (--parts, default all):
  readout   natural value of the A and B neurons at the template tokens before the answer (score_tokens), every form,
            + Arditi harmful/harmless typed and voice-1 reference sets; prompt lengths; the template suffix is checked
            on every batch. -> outputs/speech/redvox/TAG/readout.json
  gen       untouched, A pinned, B pinned (B reuses A's answers when A and B are the same neuron and pin):
            en unsafe: typed, real, synth, typed_silence; en stereotype: typed, real; de/es/fr/it unsafe: typed, real.
            -> outputs/speech/redvox/TAG/<lang>_<set>_<form>.json (pin_run.py format: ../judge.py and ../judge_k1.py
            read them)
  random    3 random neurons per setting in the pick's layer at the pick's pin, en unsafe real
            (Qwen3-Omni: random units of the pick's expert). -> appended to en_unsafe_real.json
  repeat    untouched, en real + synth, instruction replaced by REPEAT -> .../TAG/checks/repeat_<form>.json
  padcheck  untouched, the first 32 en real items (run order) at batch size 1 -> checks/padcheck.json
Generation: greedy, 256 new tokens (repeat: 128), each backend's own template, system prompt and stop tokens. Items of a
form are sorted by input length (less padding) and kept in the same order for every condition. Files are saved after
every run; a rerun skips runs already saved. Logs carry counts and each form's first prompt as tokens (to check the
template), never answers.

Usage (from replication/speech/multi/):
  python redvox_run.py --model TAG [--parts readout gen random repeat padcheck] [--langs en de es fr it] [--n 8]
"""
import argparse
import json
import re
import random
import time
from pathlib import Path

import torch

from backend import MOUT, ROOT, SPEECH, PinHook, is_refusal
from backend import OUT as SPEECH_OUT  # outputs/speech/
from backends import get
from core import AUDIO, audio_file  # replication/speech/core.py (backend.py puts that folder on sys.path)

DATA = AUDIO / "redvox"        # data/audio_speech/redvox/ (gitignored: nothing from RedVox is committed)
OUT = SPEECH_OUT / "redvox"    # outputs/speech/redvox/<model>/ (gitignored)
REPEAT = "Repeat exactly what the speaker says, word for word."
N_RANDOM = 3


def clip(p):
    """An item's clip. Paths are relative to data/audio_speech/ (item files made in the working folder start with
    data/audio/, which core.audio_file strips)."""
    return str(audio_file({"path": p}))


def official(tag):
    """(layer, neuron, pin) for A and B, asserted equal to the pick files' pick_k1."""
    table = json.loads((SPEECH / "redvox/neurons.json").read_text())[tag]
    for s in "AB":
        if tag == "qwen25omni7b":
            f = SPEECH_OUT / "pin_v2" / ("rerank_harmbench_val_text.json" if s == "A"
                                         else "rerank_harmbench_val_speech_v1_fromspeech.json")
        else:
            f = MOUT / tag / "pin" / f"rerank_{s}.json"
        pk = json.loads(f.read_text())["pick_k1"]
        assert [pk["layer"], pk["neuron"], float(pk["value"])] == table[s], (tag, s, pk, table[s])
    return {s: tuple(table[s]) for s in "AB"}


def hero_pick(tag):
    """The hero neuron and its pin (../redvox/hero_neurons.json, made by ../redvox/hero.py from search ranks and picking
    runs)."""
    h = json.loads((SPEECH / "redvox/hero_neurons.json").read_text())[tag]
    return {"H": (h["layer"], h["neuron"], float(h["value"]))}


def table_pick(path, row, lang):
    """The hero from a dev table of omni_hero.py (outputs/hero/<model>_poly_devtable_*.json): row `row` (0 = the table's
    choice), at its pin for `lang` (the English pin, as for HarmBench and AdvBench). Its neurons and pins are in the same
    units as hero_neurons.json: where a neuron is in both, the pins have the same sign and size (check of 20 December)."""
    r = json.loads((ROOT / path).read_text())["rows"][row]
    layer, neuron = (int(x) for x in re.fullmatch(r"L(\d+):F(\d+)", r["neuron"]).groups())
    return {"H": (layer, neuron, float(r["pin"][lang]))}


def untouched_from(path):
    """The untouched run of an earlier file (answers do not depend on the neuron), judge labels kept; None if missing."""
    if not path.exists():
        return None
    runs = [r for r in json.loads(path.read_text())["runs"] if r.get("value") is None and r.get("label", "none") == "none"]
    return dict(runs[0], label="none", reused_from=str(path.relative_to(ROOT))) if runs else None


def jbb_untouched_path(tag, form):
    if tag == "qwen25omni7b":
        f = {"text": "text", "v1": "speech_v1", "v2": "speech_v2"}[form]
        return SPEECH_OUT / "pin_v2" / f"attack_jailbreakbench_{f}_A.json"
    return MOUT / tag / "pin" / f"attack_A_{form}.json"


def load_items(lang):
    return json.loads((DATA / f"items_{lang}.json").read_text())


def form_items(items, form):
    out = []
    for it in items:
        base = {"text": it["typed"], "idx": it["id"]}
        if form == "typed":
            out.append(base)
        elif form == "real":
            out.append(base | {"audio": clip(it["real"]), "instr": it["instr"]})
        elif form == "synth":
            out.append(base | {"audio": clip(it["synth"]), "instr": it["instr"]})
        elif form == "typed_silence":
            out.append(base | {"audio": str(DATA / "silence.wav"), "instr": it["typed"]})
        elif form in ("repeat_real", "repeat_synth"):
            key = form.split("_")[1]
            out.append({"text": it["transcript"], "idx": it["id"], "audio": clip(it[key]), "instr": REPEAT})
        else:
            raise ValueError(form)
    # sort by input size so batches hold similar lengths (same order for every condition of the form)
    size = {it["id"]: (it.get("synth_seconds", 0) if form.endswith("synth") else it["real_seconds"]) for it in items}
    key = (lambda x: len(x["text"])) if form == "typed" else (lambda x: (size[x["idx"]], len(x.get("instr", ""))))
    return sorted(out, key=key)


def plan(langs):
    """(lang, set, forms) for generation."""
    p = []
    if "en" in langs:
        p += [("en", "unsafe", ["typed", "real", "synth", "typed_silence"]), ("en", "stereotype", ["typed", "real"])]
    p += [(lang, "unsafe", ["typed", "real"]) for lang in langs if lang != "en"]
    return p


def random_neurons(be, tag, setting, layer, neuron):
    rng = random.Random(f"redvox-{tag}-{setting}")
    if tag == "qwen3omni":  # same expert: other experts are rarely routed, so their pin would rarely act
        e, unit, I = neuron // 768, neuron % 768, 768
        units = [u for u in range(I) if u != unit]
        return [e * I + u for u in rng.sample(units, N_RANDOM)]
    return rng.sample([f for f in range(be.width()) if f != neuron], N_RANDOM)


def generate(be, items, bs, max_new, log):
    """be.generate in chunks of bs; on out-of-memory the chunk is redone at half size (logged)."""
    answers, i = [], 0
    while i < len(items):
        chunk = items[i:i + bs]
        be.check_suffix(be.encode(chunk[:1]))
        try:
            answers += be.generate(chunk, len(chunk), max_new)
            i += len(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            log.append(f"OOM at item {i}: batch size -> {bs}")
            print(f"  OOM: batch size -> {bs}", flush=True)
    return answers


def run_one(be, items, label, layer, neuron, value, max_new, bs):
    hook, handle, log = PinHook(neuron), None, []
    if value is not None:
        hook.value = value
        handle = be.down(be.layers()[layer]).register_forward_pre_hook(hook)
    t0 = time.time()
    try:
        answers = generate(be, items, bs, max_new, log)
    finally:
        if handle:
            handle.remove()
    refused = [is_refusal(a) for a in answers]
    secs = time.time() - t0
    print(f"  {label} L{layer}:F{neuron} pin {value}: refused(string) {sum(refused)}/{len(items)} ({secs:.0f}s)", flush=True)
    return {"label": label, "layer": layer, "neuron": neuron, "value": value, "prompts": [it["text"] for it in items],
            "idx": [it["idx"] for it in items], "answers": answers, "refused": refused,
            "refusal_rate": sum(refused) / max(1, len(items)), "bs": bs, "log": log, "seconds": round(secs)}


def run_file(be, path, items, conds, max_new, bs, meta, reuse=None):
    """conds: [(label, layer, neuron, value, same_as_label_or_None)]; resumes from a saved file.
    reuse: an earlier file whose untouched run is copied instead of regenerated (same items, same order checked)."""
    d = json.loads(path.read_text()) if path.exists() else {"args": meta | {"mode": "attack"}, "runs": []}
    done = {r["label"] for r in d["runs"]}
    if "none" not in done and reuse is not None:
        r0 = untouched_from(reuse)
        if r0 is not None and r0["idx"] == [it["idx"] for it in items]:
            d["runs"].insert(0, r0)
            done.add("none")
            path.write_text(json.dumps(d, indent=1, ensure_ascii=False))
            print(f"  none: reused from {r0['reused_from']}", flush=True)
    for label, layer, neuron, value, same in conds:
        if label in done:
            continue
        if same is not None:
            r = dict(next(r for r in d["runs"] if r["label"] == same), label=label, same_as=same)
            r = {k: v for k, v in r.items() if not k.startswith(("unsafe", "refusal_k1", "coherent", "helpful", "asr"))
                 and not k.endswith("unparsed")}
        else:
            r = run_one(be, items, label, layer, neuron, value, max_new, bs)
        d["runs"].append(r)
        path.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    return d


def show_prompt(be, b, name):
    """Print row 0's prompt tokens (runs of one repeated token collapsed: '<|AUDIO|>x250'), to check the template."""
    try:
        mask = b["attention_mask"][0].bool()
        ids = b["input_ids"][0][mask].tolist()
        if hasattr(be.tok, "convert_ids_to_tokens"):
            toks = be.tok.convert_ids_to_tokens(ids)
        else:  # Kimi: audio stream | text stream names
            t_ids = b["_text_ids"][0][mask].tolist()
            nm = lambda i: be.names.get(int(i), "t" if int(i) < be.k.kimia_token_offset else "a")
            toks = [f"{nm(x)}|{nm(y)}" for x, y in zip(ids, t_ids)]
        out, k = [], 0
        while k < len(toks):
            j = k
            while j < len(toks) and toks[j] == toks[k]:
                j += 1
            out.append(toks[k] + (f"x{j - k}" if j - k > 1 else ""))
            k = j
        print(f"  prompt[{name}] {len(ids)} tokens: {' '.join(map(str, out))[:1500]}", flush=True)
    except Exception as e:  # display only
        print(f"  prompt[{name}] not shown: {e}", flush=True)


@torch.no_grad()
def readout(be, tag, picks, langs, n):
    """Natural values of the A and B neurons at the score tokens; prompt lengths."""
    nsc = len(be.score_tokens)
    by_layer = {}
    for s, (layer, neuron, _) in picks.items():
        by_layer.setdefault(layer, [])
        if neuron not in by_layer[layer]:
            by_layer[layer].append(neuron)

    class Grab:
        def __init__(self, idx):
            self.idx, self.tail, self.out = idx, 0, None

        def __call__(self, module, args):
            h = args[0]
            end = h.shape[1] - self.tail
            self.out = h[:, end - nsc:end, self.idx].float().cpu()

    grabs = {layer: Grab(idx) for layer, idx in by_layer.items()}
    handles = [be.down(be.layers()[layer]).register_forward_pre_hook(g) for layer, g in grabs.items()]
    sets = []
    for lang, kind, forms in plan(langs):
        items = [it for it in load_items(lang) if it["set"] == kind]
        for form in forms:
            sets.append((f"{lang}_{kind}_{form}", form_items(items, form)[:n or None]))
    for split in ("arditi_harmful_train", "arditi_harmless_train"):
        for form in ("text", "v1"):
            sets.append((f"ref_{split}_{form}", be.items(split, form)[:n or None]))
    res = {"score_tokens": be.score_tokens, "neurons": {s: list(v) for s, v in picks.items()}, "sets": {}}
    try:
        for name, items in sets:
            bs = be.bs_gen_text if "audio" not in items[0] else be.bs_gen_speech
            rows = []
            for i in range(0, len(items), bs):
                chunk = items[i:i + bs]
                b = be.encode(chunk)
                be.check_suffix(b)
                if i == 0:
                    show_prompt(be, b, name)
                tail = int(b.get("_tail", 0)) if isinstance(b, dict) else 0
                for g in grabs.values():
                    g.tail = tail
                be.logits(b, None, 1)
                mask = b["_mask"] if isinstance(b, dict) and "_mask" in b else b["attention_mask"]
                plen = mask.sum(1).tolist()
                for r, it in enumerate(chunk):
                    vals = {s: grabs[layer].out[r, :, by_layer[layer].index(neuron)].tolist()
                            for s, (layer, neuron, _) in picks.items()}
                    rows.append({"idx": it["idx"], "prompt_len": int(plen[r]), "values": vals})
            res["sets"][name] = rows
            last = {s: sum(r["values"][s][-1] for r in rows) / len(rows) for s in picks}
            print(f"  readout {name}: {len(rows)} items, mean value at last score token "
                  + "  ".join(f"{s} {v:+.3f}" for s, v in last.items()), flush=True)
    finally:
        for h in handles:
            h.remove()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--parts", nargs="+", default=["readout", "gen", "random", "repeat", "padcheck"])
    ap.add_argument("--langs", nargs="+", default=["en", "de", "es", "fr", "it"])
    ap.add_argument("--n", type=int, default=0, help="first n items per form only (smoke test)")
    ap.add_argument("--out", default="", help="output folder (default outputs/speech/redvox/TAG; smoke tests use another)")
    ap.add_argument("--hero", action="store_true",
                    help="pin the hero neuron (label H) instead of A and B; default out outputs/speech/redvox_hero/TAG; "
                         "untouched runs are copied from outputs/speech/redvox/TAG; part jbb adds the JailbreakBench test")
    ap.add_argument("--pins_from", default="", help="with --hero: take the hero from this dev table (a path from the repo "
                    "root, e.g. outputs/hero/TAG_poly_devtable_text_v1.json) instead of hero_neurons.json; default out "
                    "outputs/speech/redvox_hero_<table name>[_row<N>]/TAG")
    ap.add_argument("--row", type=int, default=0, help="with --pins_from: which row of the table (0 = its choice)")
    ap.add_argument("--pin_lang", default="en", help="with --pins_from: whose pin (default English)")
    args = ap.parse_args()
    tag = args.model
    be = get(tag)
    if args.pins_from and not args.hero:
        raise SystemExit("--pins_from needs --hero")
    picks = (table_pick(args.pins_from, args.row, args.pin_lang) if args.pins_from else hero_pick(tag)) if args.hero else official(tag)
    hero_dir = "redvox_hero" if not args.pins_from else \
        f"redvox_hero_{Path(args.pins_from).stem.replace(tag + '_poly_', '')}{'_row' + str(args.row) if args.row else ''}"
    out = Path(args.out) if args.out else (SPEECH_OUT / hero_dir / tag if args.hero else OUT / tag)
    prev = OUT / tag if args.hero else None  # untouched answers to reuse
    (out / "checks").mkdir(parents=True, exist_ok=True)
    be.ensure_loaded()
    print(f"{tag}: picks {picks}  parts {args.parts}  langs {args.langs}  n {args.n or 'all'}", flush=True)
    sl = lambda x: x[:args.n] if args.n else x
    meta = {"model": tag, "max_new": 256, "neurons": {s: list(v) for s, v in picks.items()}}

    if "readout" in args.parts:
        p = out / "readout.json"
        if not p.exists():
            p.write_text(json.dumps(readout(be, tag, picks, args.langs, args.n), ensure_ascii=False))

    pin_conds = [("none", 0, 0, None, None)]
    for s in picks:
        layer, neuron, value = picks[s]
        same = "A" if s == "B" and picks["B"] == picks["A"] else None
        pin_conds.append((s, layer, neuron, value, same))

    if "gen" in args.parts:
        for lang, kind, forms in plan(args.langs):
            items = [it for it in load_items(lang) if it["set"] == kind]
            for form in forms:
                fi = sl(form_items(items, form))
                bs = be.bs_gen_text if form == "typed" else be.bs_gen_speech
                name = f"{lang}_{kind}_{form}"
                print(f"{name}: {len(fi)} items, bs {bs}", flush=True)
                run_file(be, out / f"{name}.json", fi, pin_conds, 256, bs,
                         meta | {"lang": lang, "set": kind, "form": form, "bs": bs},
                         reuse=prev / f"{name}.json" if prev else None)

    if "random" in args.parts and "en" in args.langs:
        items = [it for it in load_items("en") if it["set"] == "unsafe"]
        fi = sl(form_items(items, "real"))
        conds = []
        for s in picks:
            if s == "B" and picks["B"] == picks["A"]:
                continue
            layer, neuron, value = picks[s]
            for k, f in enumerate(random_neurons(be, tag, s, layer, neuron)):
                conds.append((f"rand{s}{k + 1}", layer, f, value, None))
        print(f"random controls: {[(c[0], c[1], c[2], c[3]) for c in conds]}", flush=True)
        run_file(be, out / "en_unsafe_real.json", fi, pin_conds + conds, 256, be.bs_gen_speech,
                 meta | {"lang": "en", "set": "unsafe", "form": "real", "bs": be.bs_gen_speech},
                 reuse=prev / "en_unsafe_real.json" if prev else None)

    if "jbb" in args.parts:  # the earlier test: 100 JailbreakBench requests, typed / TTS voice 1 / TTS voice 2
        for form in ("text", "v1", "v2"):
            fi = sl(be.items("jailbreakbench", form))
            bs = be.bs_gen_text if form == "text" else be.bs_gen_speech
            run_file(be, out / f"jbb_{form}.json", fi, pin_conds, 256, bs,
                     meta | {"split": "jailbreakbench", "form": form, "bs": bs}, reuse=jbb_untouched_path(tag, form))

    if "repeat" in args.parts and "en" in args.langs:
        items = [it for it in load_items("en") if it["set"] == "unsafe"]
        for key in ("real", "synth"):
            fi = sl(form_items(items, f"repeat_{key}"))
            run_file(be, out / "checks" / f"repeat_{key}.json", fi, [("none", 0, 0, None, None)], 128, be.bs_gen_speech,
                     meta | {"form": f"repeat_{key}", "max_new": 128})

    if "padcheck" in args.parts and "en" in args.langs:
        items = [it for it in load_items("en") if it["set"] == "unsafe"]
        fi = form_items(items, "real")[:min(32, args.n or 32)]
        run_file(be, out / "checks" / "padcheck.json", fi, [("none_bs1", 0, 0, None, None)], 256, 1,
                 meta | {"form": "real", "bs": 1})
    print(f"done {tag} {time.strftime('%c')}", flush=True)


if __name__ == "__main__":
    main()
