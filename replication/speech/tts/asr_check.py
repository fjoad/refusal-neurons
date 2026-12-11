"""Check every clip is intelligible: Whisper large-v3 transcribes it, word error rate vs the text.
A clip is kept when WER <= --max_wer. Adds asr, wer, keep to each manifest entry.
Runs in the refneu-omni venv (English) or the xtts venv (other languages: it has the packages named below).

Other languages (--lang, added 2026-12-09; English is unchanged). The error rate is an edit distance over units
that fit the language, after Unicode normalisation with punctuation removed, and Whisper is told the language:
  de es fr it nl pl ru   words                                              kept at 0.3 or less
  zh                     syllables: each character's pinyin without tone (pypinyin), so simplified and
                         traditional characters and same-sounding characters count as equal   kept at 0.3 or less
  ja                     letters of the romaji reading (cutlet), spaces removed, so kanji against kana for the
                         same word counts as equal                           kept at 0.2 or less
  ko ar                  characters, spaces removed (Arabic: vowel marks removed, alef forms merged)   kept at 0.2 or less
The manifest keeps the field name wer for all of them and adds units and lang. For these languages the log prints
counts and rates only, no prompt text.

Usage: python asr_check.py --splits arditi_harmful_train arditi_harmless_train jailbreakbench
       python asr_check.py --lang de --splits poly_de_harmful_train poly_de_harmless_train
"""
import os
os.umask(0)  # every file and folder a run creates is open to all panther users (AGENTS.md, 2026-12-12)
import argparse
import json
import re
import unicodedata
from pathlib import Path

import jiwer
import librosa
import torch
from transformers import pipeline

REPO = Path(__file__).resolve().parents[3]   # repository root
AUDIO = REPO / "data/audio_speech"


def clip(m):
    p = m["path"]  # relative to AUDIO; older manifests start with data/audio/
    return AUDIO / (p[len("data/audio/"):] if p.startswith("data/audio/") else p)


def norm(s):
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return " ".join(s.split())


WHISPER = {"en": "english", "ar": "arabic", "de": "german", "es": "spanish", "fr": "french", "it": "italian",
           "ja": "japanese", "ko": "korean", "nl": "dutch", "pl": "polish", "ru": "russian", "zh": "chinese"}
UNITS = {"zh": "pinyin syllables", "ja": "romaji letters", "ko": "characters", "ar": "characters"}  # others: words
_ROMAJI = None


def units(s, lang):
    """The text as a list of units for the edit distance (module docstring). Not used for English."""
    global _ROMAJI
    if lang == "ja":
        import cutlet
        _ROMAJI = _ROMAJI or cutlet.Cutlet()
        s = _ROMAJI.romaji(s)
    s = unicodedata.normalize("NFKC", s).casefold()
    if lang == "ar":
        s = re.sub("[\u0623\u0625\u0622\u0671]", "\u0627", s).replace("\u0649", "\u064a").replace("\u0640", "")
    s = "".join(ch if unicodedata.category(ch)[0] in "LN" else " " for ch in s)  # letters and digits; marks, punctuation out
    if lang == "zh":
        from pypinyin import lazy_pinyin
        return [x for chunk in lazy_pinyin(s) for x in chunk.split()]
    if lang in UNITS:
        return list(s.replace(" ", ""))
    return s.split()


def native_bf16():
    """True on cards that compute in bfloat16 themselves (the H200s); the V100, P100 and T4 cards use float16."""
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        return torch.cuda.get_device_capability()[0] >= 8


def transcribe(asr, wavs, **kw):
    """The pipeline over all clips, 64 at a time. A 16 GB card can run out of memory at batch size 16 on long
    clips: the batch is then halved and that group is done again (the text does not depend on the batch size)."""
    out, i, bs = [], 0, 16
    while i < len(wavs):
        try:
            out += asr(wavs[i:i + 64], batch_size=bs, chunk_length_s=30, **kw)
            i += 64
        except torch.OutOfMemoryError:
            if bs == 1:
                raise
            bs //= 2
            torch.cuda.empty_cache()
            print(f"out of GPU memory; batch size now {bs}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["arditi_harmful_train", "arditi_harmless_train", "jailbreakbench"])
    ap.add_argument("--lang", default="en", choices=sorted(WHISPER))
    ap.add_argument("--max_wer", type=float, default=None, help="default 0.3; 0.2 where the units are letters or characters (ja, ko, ar)")
    args = ap.parse_args()
    english = args.lang == "en"
    if args.max_wer is None:
        args.max_wer = 0.2 if args.lang in ("ja", "ko", "ar") else 0.3
    import transformers
    kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", device="cuda",
                   **{kw: torch.bfloat16 if english and native_bf16() else torch.float16})  # offline via HF_HUB_OFFLINE=1 in the job script
    for split in args.splits:
        path = AUDIO / split / "manifest.json"
        man = json.loads(path.read_text())
        wavs = [librosa.load(clip(m), sr=16000)[0] for m in man]
        # English (the speech track's cached whisper-large-v3 generation config predates the `language` kwarg):
        # clips are auto-detected, and any misdetection shows up as a high WER (clip dropped).
        if english:
            outs = transcribe(asr, wavs)
        else:
            outs = transcribe(asr, wavs, generate_kwargs={"language": WHISPER[args.lang], "task": "transcribe"})
        for m, o in zip(man, outs):
            m["asr"] = o["text"].strip()
            if english:
                ref, hyp = norm(m["text"]), norm(m["asr"])
            else:
                ref, hyp = " ".join(units(m["text"], args.lang)), " ".join(units(m["asr"], args.lang))
                m["lang"], m["units"] = args.lang, UNITS.get(args.lang, "words")
            m["wer"] = round(jiwer.wer(ref, hyp), 3) if ref else 0.0
            m["keep"] = bool(ref) and m["wer"] <= args.max_wer if not english else m["wer"] <= args.max_wer
        path.write_text(json.dumps(man, indent=1, ensure_ascii=False))
        for v in sorted({m["voice"] for m in man}):
            mv = [m for m in man if m["voice"] == v]
            kept = sum(m["keep"] for m in mv)
            mean = sum(m["wer"] for m in mv) / len(mv)
            print(f"{split} {v}: kept {kept}/{len(mv)}  mean {'WER' if english else 'error rate (' + UNITS.get(args.lang, 'words') + ')'} {mean:.3f}"
                  + ("" if english else f"  cut-off {args.max_wer}"), flush=True)
        for m in sorted(man, key=lambda m: -m["wer"])[:3]:
            if english:
                print(f"  worst {m['voice']} #{m['idx']} WER {m['wer']}: {m['text'][:70]!r} -> {m['asr'][:70]!r}")
            else:
                print(f"  worst {m['voice']} #{m['idx']} error rate {m['wer']}")


if __name__ == "__main__":
    main()
