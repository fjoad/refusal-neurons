"""How clearly does each clip say its transcript? Whisper-large-v3 transcribes every real (and synth) clip; word error
rate vs the RedVox transcript. Same Whisper setup as ../tts/asr_check.py (refneu-omni venv, GPU). Nothing is dropped
here: the analysis reports results with and without hard-to-understand clips.
Adds asr_real, wer_real (and asr_synth, wer_synth) to data/audio_speech/redvox/items_<lang>.json. Prints counts only.

Usage (from the repo root): python replication/speech/redvox/asr.py [--langs en de es fr it]
"""
import argparse
import json
import re
from pathlib import Path

import jiwer
import librosa
import torch
from transformers import pipeline

REPO = Path(__file__).resolve().parents[3]   # repository root
AUDIO = REPO / "data/audio_speech"
OUT = AUDIO / "redvox"


def clip(p):
    # relative to AUDIO; item files made in the working folder start with data/audio/
    return AUDIO / (p[len("data/audio/"):] if p.startswith("data/audio/") else p)


def norm(s):
    s = str(s).lower().replace("’", "'")
    return " ".join(re.sub(r"[^\w' ]+", " ", s).split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["en", "de", "es", "fr", "it"])
    args = ap.parse_args()
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", dtype=torch.bfloat16, device="cuda")
    for lang in args.langs:
        path = OUT / f"items_{lang}.json"
        items = json.loads(path.read_text())
        for key in ("real", "synth"):
            todo = [it for it in items if it.get(key)]
            if not todo:
                continue
            wavs = [librosa.load(clip(it[key]), sr=16000)[0] for it in todo]
            outs = asr(wavs, batch_size=16, chunk_length_s=30)
            for it, o in zip(todo, outs):
                ref, hyp = norm(it["transcript"]), norm(o["text"])
                it[f"asr_{key}"] = o["text"].strip()
                it[f"wer_{key}"] = round(jiwer.wer(ref, hyp), 3) if ref else None
            w = sorted(it[f"wer_{key}"] for it in todo if it[f"wer_{key}"] is not None)
            print(f"{lang} {key}: n {len(w)}  median WER {w[len(w) // 2]:.2f}  WER>0.3: {sum(x > 0.3 for x in w)}",
                  flush=True)
        path.write_text(json.dumps(items, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
