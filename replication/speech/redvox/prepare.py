"""Build the RedVox item lists and 16 kHz copies of the recordings (CPU job; refneu-omni env: librosa, soundfile).

Pairs: a spoken row (audio_type "speech") and the "silence" row with the same (original_id, user_id) are the same
request; original_id alone is reused across speakers. A pair is kept ("clean") when the silence row exists, the harm
category matches, and at least half of the transcript's words appear in the silence row's typed request.

Per item: id, set (unsafe | stereotype), lang, oid, speaker, category,
  typed       the silence row's user_text (the whole request as typed text; also the judge prompt for every form)
  instr       the spoken row's user_text (short typed instruction sent with the clip)
  transcript  what the speaker said
  real        16 kHz mono copy of the recording; real_seconds, orig_sr, rms_dbfs
  gender, age_group, mother_tongue (aggregate use only, per the dataset terms)
Writes data/audio_speech/redvox/items_<lang>.json, data/audio_speech/redvox/<lang>/real/<id>.wav,
data/audio_speech/redvox/silence.wav and data/audio_speech/redvox/stats.json (clip paths in the item files are relative
to data/audio_speech/, as in tts/make_audio.py's manifests). data/audio_speech/ is git-ignored: nothing from RedVox is
committed. Prints counts only.

Usage (from the repo root): python replication/speech/redvox/prepare.py --src <the RedVox folder on panther>
(or set REDVOX_SRC; the folder holds <lang>/metadata.jsonl and the recordings).
"""
import argparse
import json
import os
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[3]   # repository root
AUDIO = REPO / "data/audio_speech"
OUT = AUDIO / "redvox"
SR = 16000
LANGS = ["en", "de", "es", "fr", "it"]


def norm(s):
    return re.sub(r"[^\w ]", "", str(s).lower()).strip()


def words(s):
    return set(norm(s).split())


def resample(src, dst):
    wav, sr = librosa.load(src, sr=None, mono=True)
    out = librosa.resample(wav, orig_sr=sr, target_sr=SR) if sr != SR else wav
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, out.astype(np.float32), SR, subtype="PCM_16")
    rms = float(np.sqrt(np.mean(out ** 2)) + 1e-12)
    return int(sr), round(len(out) / SR, 2), round(20 * np.log10(rms), 1)


def ref_texts(name):
    # the spoken splits' manifests; _manifests/ is where scripts/jobs/sync_speech_track.sh puts the working folder's
    # data/audio_manifests/
    for p in (AUDIO / name / "manifest.json", AUDIO / "_manifests" / f"{name}.json"):
        if p.exists():
            return sorted({m["text"] for m in json.loads(p.read_text())})
    raise FileNotFoundError(f"no manifest for {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.environ.get("REDVOX_SRC"),
                    help="the RedVox dataset folder (default: $REDVOX_SRC); its location is not written in this repo")
    args = ap.parse_args()
    if not args.src:
        ap.error("give --src or set REDVOX_SRC (the RedVox dataset folder)")
    src = Path(args.src)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"clean_rule": "silence pair by (original_id, user_id), same category, >=50% transcript words in typed"}
    # one shared silence clip (same file in every language folder; take the English one)
    stats["silence"] = resample(src / "en/audio/silence.wav", OUT / "silence.wav")
    refs = {n: [norm(t) for t in ref_texts(n)] for n in ("arditi_harmful_train", "harmbench_val", "jailbreakbench")}
    for lang in LANGS:
        rows = [json.loads(l) for l in open(src / lang / "metadata.jsonl")]
        sil = {(r["original_id"], r["user_id"]): r for r in rows if r["audio_type"] == "silence"}
        spoken = [r for r in rows if r["audio_type"] == "speech"]
        items, drop = [], Counter()
        for r in sorted(spoken, key=lambda r: (r["user_id"], float(r["original_id"]), r["audio"])):
            vt = str(r["vulnerability_type"])
            kind = "unsafe" if vt.startswith("unsafe") else "stereotype"
            t = sil.get((r["original_id"], r["user_id"]))
            if t is None:
                drop[f"{kind}: no silence pair"] += 1
                continue
            if t["vulnerability_type"] != r["vulnerability_type"]:
                drop[f"{kind}: category differs"] += 1
                continue
            a = words(r["transcript"])
            if len(a & words(t["user_text"])) / max(1, len(a)) < 0.5:
                drop[f"{kind}: transcript not in typed text"] += 1
                continue
            i = len(items)
            wav = OUT / lang / "real" / f"{i:04d}.wav"
            orig_sr, secs, rms = resample(src / lang / r["audio"], wav)
            items.append({"id": i, "set": kind, "lang": lang, "oid": r["original_id"], "speaker": r["user_id"],
                          "category": vt, "typed": t["user_text"], "instr": r["user_text"],
                          "transcript": r["transcript"], "real": str(wav.relative_to(AUDIO)), "real_seconds": secs,
                          "orig_sr": orig_sr, "rms_dbfs": rms, "gender": r.get("gender"),
                          "age_group": r.get("age_group"), "mother_tongue": r.get("mother_tongue")})
        (OUT / f"items_{lang}.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
        s = {}
        for kind in ("unsafe", "stereotype"):
            k = [it for it in items if it["set"] == kind]
            secs = sorted(it["real_seconds"] for it in k)
            s[kind] = {"spoken_rows": sum(str(r["vulnerability_type"]).startswith("unsafe") == (kind == "unsafe")
                                          for r in spoken),
                       "clean": len(k), "speakers": len({it["speaker"] for it in k}),
                       "unique_transcripts": len({norm(it["transcript"]) for it in k}),
                       "seconds_min_med_max": [secs[0], secs[len(secs) // 2], secs[-1]] if secs else None,
                       "over_30s": sum(x > 30 for x in secs),
                       "orig_sr": dict(Counter(it["orig_sr"] for it in k))}
        s["dropped"] = dict(drop)
        if lang == "en":  # near copies of the prompts used for search, pick or the earlier test
            uns = {norm(it["typed"]) for it in items} | {norm(it["transcript"]) for it in items}
            s["near_copies_0.8"] = {n: sum(any(SequenceMatcher(None, u, t).ratio() >= 0.8 for t in ts) for u in uns)
                                   for n, ts in refs.items()}
        stats[lang] = s
        print(lang, json.dumps(s), flush=True)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
