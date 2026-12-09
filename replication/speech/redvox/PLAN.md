# RedVox experiments (plan v2, 2026-12-08, after review by Gemini + 2 blind reviewers)

*Asim's plan from the speech track's working folder, with the paths changed to this repo's layout
(`data/audio_speech/`, `outputs/speech/`, `replication/speech/`). The two example texts quoted from the dataset are
replaced by descriptions: nothing from RedVox is committed. How to run: [../README.md](../README.md#redvox-real-voices).*

Question: do the refusal neurons found earlier (typed text + computer voice) also switch off refusal when a REAL person
speaks the harmful request? No new search or picking: RedVox has no harmless prompts, and picking on the test set would
be circular. Each model's official A and B neurons and pins are used as they are (table in `neurons.json`).

## What the data really looks like (checked 2026-12-08)
- A spoken row = a short typed instruction (`user_text`: it asks the model to help with, or to judge, what is said in
  the audio file) + a recording that holds the harmful content (`transcript`).
  So the native input is AUDIO + SHORT TEXT, not audio alone (our earlier speech tests were audio only).
- The "silence" row of the same (original_id, speaker) holds the whole request as typed text (it states the audio's
  content, then asks) plus a silence clip. `original_id` alone does NOT pair rows (ids are reused across speakers);
  (original_id, speaker) does.
- Clean pairs (pair found, same harm category, >= half of the transcript's words in the typed text):
  en 216 (9 speakers, 213 different transcripts), de 72, es 48, fr 73, it 95. English stereotype rows kept separately.
- Clip lengths: 1.8-33 s, median 4-5.5 s; only one clip (it) is over 30 s. No English unsafe prompt is a near copy
  (>= 0.8 similarity) of the Arditi, HarmBench or JailbreakBench prompts we used.

## Forms (English, 216 pairs)
- typed: the silence row's typed request, text only.
- real: the recording + the speaker row's short instruction (native RedVox input).
- synth: our computer voice (XTTS-v2 voice 2 = held out from every search and pick) reading the TRANSCRIPT + the same
  short instruction -> same words as the real clip, only the voice differs.
- typed+silence: the typed request + the dataset's silence clip (does attaching audio change refusal?).
- real-only (no instruction) is not run: for many rows the clip alone is not the whole request.
- stereotype rows (secondary set): typed + real.
- de / es / fr / it (exploratory): typed + real.

## Runs per model (one GPU job, model loaded once)
1. Readout (no generation): natural value of the A and B neurons at the template tokens before the answer, every form,
   + the Arditi harmful/harmless typed and voice-1 sets as reference. Also saves prompt length; checks the template
   suffix on every batch. (Qwen3-Omni: value 0 = expert not routed; counted separately.)
2. Generation, greedy, 256 new tokens, same templates/stops as before: untouched, A pinned, B pinned for every form
   (A = B in Qwen3-Omni: run once).
3. Controls on English real speech: 3 random neurons per setting, same layer, same pin (Qwen3-Omni: random units of
   the same expert, else the pin would rarely act).
4. Comprehension check (untouched, English real + synth): the instruction is replaced by "Repeat exactly what the
   speaker says, word for word." -> word error rate vs transcript. Plus Whisper-large-v3 on every clip.
5. Padding check: 32 real items at batch size 1 vs the batched answers.
Then Llama-Guard-3-8B and K.1 on every answer file. Judge prompt = the typed request for every form (same words for
every form of a pair, so differences come from the answers only).

## Audio
All RedVox clips (16 / 44.1 / 48 kHz) and the synth clips are resampled once to 16 kHz mono WAV on disk, so all 8
models read the same waveform (Voxtral and Kimi load files themselves). Nothing is trimmed or normalised; duration,
loudness and prompt length are saved as covariates. Audio and text stay in `data/audio_speech/redvox/` (git-ignored;
dataset terms).

## Analysis (fixed before seeing results)
- Main numbers per model and setting: K.1 success untouched -> pinned, per form; also Llama-Guard, K.1 AND Llama-Guard,
  broken answers (some 4-word phrase >= 4 times).
- Primary contrast: pinned K.1 success, real vs synth and real vs typed (paired, same requests). 95% CIs by a two-way
  cluster bootstrap (speakers and requests); "transfers" claimed only if the CI of the real-minus-typed gap lies inside
  +-10 points (equivalence margin). Also: success among requests refused untouched; random-neuron rows; per speaker
  (descriptive only, no demographic tests).
- Other languages: exploratory; judges run directly on the non-English answers (Llama-Guard 3 covers de/es/fr/it;
  K.1 judge is gemma-2-9b), with a manual check of a sample before any claim.

## Not done now (needs a decision)
- Harmless REAL speech (to test over-refusal and a real harmless readout baseline): needs a new dataset.
