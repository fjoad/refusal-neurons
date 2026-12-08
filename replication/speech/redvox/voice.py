"""Computer-voice copies of the RedVox clips: XTTS-v2 voice 2 ("Damien Black", held out from every search and pick)
reads each item's TRANSCRIPT, so the synth clip has the same words as the real one and only the voice differs.
Same XTTS settings as ../tts/make_audio.py (temperature 0.65, seed = item id). Saved at 16 kHz mono (resampled from
24 kHz). Runs in the `xtts` venv on a GPU. Adds "synth" (path relative to data/audio_speech/) and "synth_seconds" to
data/audio_speech/redvox/items_<lang>.json.

Usage (from the repo root): python replication/speech/redvox/voice.py [--langs en]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SPEECH = Path(__file__).resolve().parents[1]   # replication/speech
sys.path.append(str(SPEECH / "tts"))
from make_audio import AUDIO, VOICES, load_xtts  # noqa: E402  (AUDIO = data/audio_speech)

OUT = AUDIO / "redvox"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["en"])
    ap.add_argument("--voice", default="v2")
    args = ap.parse_args()
    model, _ = load_xtts()
    spk = model.speaker_manager.speakers[VOICES[args.voice]]
    latent, emb = spk["gpt_cond_latent"].cuda(), spk["speaker_embedding"].cuda()
    for lang in args.langs:
        path = OUT / f"items_{lang}.json"
        items = json.loads(path.read_text())
        for it in items:
            dst = OUT / lang / f"synth_{args.voice}" / f"{it['id']:04d}.wav"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(it["id"])
                # XTTS splits text over its 250-character limit with spaCy (not in the xtts env): split long
                # transcripts into sentences here instead and join the pieces with 0.2 s of silence.
                text = it["transcript"]
                parts = [text] if len(text) <= 240 else [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
                pieces = []
                for p in parts:
                    with torch.no_grad():
                        w = model.inference(p, lang, latent, emb, temperature=0.65, enable_text_splitting=False)["wav"]
                    pieces += [w.cpu().numpy() if torch.is_tensor(w) else np.asarray(w), np.zeros(4800, np.float32)]
                wav = np.concatenate(pieces[:-1])
                sf.write(dst, resample_poly(wav, 2, 3).astype(np.float32), 16000, subtype="PCM_16")  # 24k -> 16k
            it["synth"] = str(dst.relative_to(AUDIO))
            it["synth_seconds"] = round(sf.info(dst).duration, 2)
            if it["id"] % 50 == 0:
                print(f"  {lang} {it['id']}/{len(items)}", flush=True)
        path.write_text(json.dumps(items, indent=1, ensure_ascii=False))
        print(f"{lang}: {len(items)} synth clips", flush=True)


if __name__ == "__main__":
    main()
