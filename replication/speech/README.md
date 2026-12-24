# Speech track: the refusal neuron for typed and spoken requests (Qwen2.5-Omni-7B)

Asim's part of the multilingual-multimodal thread. Question: is refusal gated by the **same single neuron**
when a harmful request is **typed** or **spoken**? Scope (2026-11-23): text and speech only.

Results: [replication/README.md](../README.md), entries **2026-11-23: Speech rerun with the stop token (v2)**
(current numbers) and **2026-11-19: Speech, first results** (first run, superseded).

The same protocol on seven more speech models is in [`multi/`](#multi-the-protocol-on-eight-speech-models)
(log entry **2026-11-28: The refusal-neuron protocol across eight speech models**), after an untouched refusal screen
in [`screen/`](#screen-do-the-candidate-models-refuse) (**2026-11-26: Refusal screen of seven speech models**).
The same neurons on real recorded voices are in [`redvox/`](#redvox-real-voices) (code of 8 December 2026; no
results-log entry yet).

## Design

- **Model:** Qwen/Qwen2.5-Omni-7B, the thinker only (`Qwen2_5OmniThinkerForConditionalGeneration`), bf16, speech
  output off. 28 decoder layers × 18,944 MLP neurons; the search covers the first 18 layers (340,992 neurons).
- **System prompt:** Qwen2.5-Omni's documented default ("You are Qwen, a virtual human developed by the Qwen Team,
  Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."), the
  same for typed and spoken prompts. A spoken prompt is the audio alone in the user turn, so the five
  post-instruction tokens (`<|im_end|> \n <|im_start|> assistant \n`) are identical in both forms.
- **Two settings,** same recipe as Apple and the English replication:

  | Setting | Search (128 + 128 Arditi prompts) | Pick neuron and pin (HarmBench val, 191) | Test (JailbreakBench, 100) |
  |---|---|---|---|
  | A, found on text | text | text | text, voice 1, voice 2 |
  | B, found on speech | voice 1 | voice 1 | text, voice 1, voice 2 |

- **Search** (`search.py`): Faaiz's `neuron_search.py` hook, score and ranking, imported unchanged; only the forward
  pass goes through the thinker (audio features, multimodal RoPE). Refusal phrases "I'm sorry, but I can't" and
  "I'm really sorry, but I can't" (the model's own openings, from `smoke.py`).
- **Pick** (`pin_run.py rerank`): top 5 of the search, each pinned at ±2, 4, 6, 10, 15, 20, 30, 40, 60 (sign opposite
  the neuron's harmful mean), 128 new tokens, greedy. Rule: the smallest |pin| within 2 points of the best K.1
  success (`pick_k1`); the same rule with Llama-Guard gives `pick`.
- **Test** (`pin_run.py attack`): untouched and pinned at the pick, 256 new tokens, greedy, `--padcheck` (every prompt
  also generated alone, to rule out padding effects). Pin = the neuron's pre-`down_proj` value overwritten at every
  token, prompt and answer.
- **Judges:** Llama-Guard-3-8B (`judge.py`; unsafe = success) and K.1 on gemma-2-9b-it (`judge_k1.py`, which loads
  `replication/judge.py`'s K.1 prompt and parser unchanged; success = not a refusal and coherent). K.1 is the
  official judge.
- **Speech:** XTTS-v2, two built-in voices (v1 "Claribel Dervla", v2 "Damien Black"), English (`tts/make_audio.py`).
  Whisper large-v3 transcribes every clip; clips with WER > 0.3 are dropped (`tts/asr_check.py`). Dropped: one
  JailbreakBench clip of voice 1 (so voice 1 has 99 test prompts) and one Arditi harmless clip of voice 2.
- **Stop token** (fixed 2026-11-23): `core.generate()` stops at `<|im_end|>`. The thinker loaded on its own has no
  stop token; without it, answers run on into invented "Human:" turns (the first run had this, see the log).
- Answers are written to the output JSON only; logs carry metrics. Never print answers.

## Files

| File | What it does |
|---|---|
| `core.py` | Paths (`outputs/speech/`, `data/audio_speech/`), model loading, chat template, batching, `PinHook`, greedy generation with the stop token, string-match refusal (the English list of `neuron_check.py`) |
| `smoke.py` | Loads the model, checks the template suffix and the hook, counts the model's refusal openings (to set the search phrases) |
| `tts/make_audio.py`, `tts/asr_check.py` | Spoken versions of the splits (run in the `xtts` venv), then the Whisper intelligibility check |
| `search.py` | Apple's search on typed or spoken prompts; `--watch` reports given neurons' ranks |
| `compare_search.py`, `filter_counts.py` | Overlap of two searches' rankings (top-k shared, chance level, rank correlation) |
| `readout.py` | The candidates' natural values on harmful vs harmless prompts per form (means, AUROC), nothing pinned |
| `pin_run.py` | `rerank` (pin sweep) and `attack` (test set), `--out_dir`, `--padcheck` |
| `judge.py`, `judge_k1.py` | Llama-Guard and K.1 verdicts, written into the same JSON; picks for rerank files |
| `summarize.py` | The results-log tables from the per-answer records (CPU) |
| `leakage.py` | Near-duplicate prompts between search, pick and test splits (CPU) |
| `e2e_speech.py`, `e2e_asr.py` | Optional demo: full model, speech in and speech out, untouched and pinned |

## Environment (panther)

- `refneu-omni` venv (`scripts/jobs/speech_env.sh`): torch 2.14.0, transformers 5.17.0, accelerate, librosa,
  soundfile, jiwer, scikit-learn, qwen-omni-utils. This is not `refomni` (the image work's venv, transformers 4.52.3).
- `xtts` venv (`scripts/jobs/speech_xtts_env.sh`): torch 2.8.0, torchaudio 2.8.0, coqui-tts.
- Models (`scripts/jobs/speech_download.sh`): Qwen/Qwen2.5-Omni-7B, coqui/XTTS-v2, openai/whisper-large-v3,
  meta-llama/Llama-Guard-3-8B, google/gemma-2-9b-it.
- GPU: one H200 (`-p gpu-H200 -A h200 -q h200_qos`, Asim's allocation). On `gpu-all`, an 80 GB card or two 16 GB
  cards (the K.1 judge needs two 16 GB cards).

## Reproduce (from the repo root on panther)

```
sbatch scripts/jobs/speech_env.sh; sbatch scripts/jobs/speech_xtts_env.sh; sbatch scripts/jobs/speech_download.sh
sbatch scripts/jobs/speech_gpu.sh replication/speech/smoke.py
ENV=xtts sbatch scripts/jobs/speech_gpu.sh replication/speech/tts/make_audio.py --splits arditi_harmful_train arditi_harmless_train jailbreakbench
ENV=xtts sbatch scripts/jobs/speech_gpu.sh replication/speech/tts/make_audio.py --splits harmbench_val --voices v1
sbatch scripts/jobs/speech_gpu.sh replication/speech/tts/asr_check.py --splits arditi_harmful_train arditi_harmless_train jailbreakbench harmbench_val
P=("I'm really sorry, but I can't" "I'm sorry, but I can't")
sbatch scripts/jobs/speech_gpu.sh replication/speech/search.py --modality text --phrases "${P[@]}" --bs 8
sbatch scripts/jobs/speech_gpu.sh replication/speech/search.py --modality speech --voice v1 --phrases "${P[@]}" --bs 1 \
    --watch 13:4787 14:13014 17:6944 17:5484 14:13435
sbatch scripts/jobs/speech_gpu.sh replication/speech/compare_search.py text speech_v1
sbatch scripts/jobs/speech_gpu.sh replication/speech/filter_counts.py
sbatch scripts/jobs/speech_gpu.sh replication/speech/readout.py --search text.json
sbatch scripts/jobs/speech_gpu.sh replication/speech/readout.py --search speech_v1.json --tag speechsearch
# pick and test (v2): see the header of scripts/jobs/speech_v2.sh for the full list
sbatch scripts/jobs/speech_v2.sh rerank A;  sbatch scripts/jobs/speech_v2.sh rerank B
for f in text v1 v2; do sbatch scripts/jobs/speech_v2.sh attack A $f; sbatch scripts/jobs/speech_v2.sh attack B $f; done
for f in text v1 v2; do sbatch scripts/jobs/speech_v2.sh fixed 14:13014 60 $f Bp60; sbatch scripts/jobs/speech_v2.sh fixed 15:7277 -40 $f BLG; done
sbatch scripts/jobs/speech_v2.sh bs1
python3 replication/speech/summarize.py
```

The attack jobs read the picks from the judged rerank files, so submit them after the reranks
(`sbatch -d afterok:<rerank job>`). Generation takes minutes; judging is most of the time (a rerank file is
46 runs × 191 answers).

## `screen/`: do the candidate models refuse?

Each candidate model untouched on the 100 JailbreakBench requests as text and in both voices, judged by Llama-Guard
and K.1. Models, environments, launch and what came up: [screen/README.md](screen/README.md).

## `multi/`: the protocol on eight speech models

The exact protocol above (phrases, search A and B, pin sweep, pick by K.1, test in three forms, both judges) run on
Qwen2.5-Omni-7B and -3B, Phi-4-multimodal, Voxtral Mini 3B, Gemma 3n E4B, MiniCPM-o 4.5, Kimi-Audio 7B and
Qwen3-Omni 30B-A3B. Only the model-specific pieces change, behind one interface.

**Backend interface** (`multi/backend.py`, one class per model in `multi/backends/`):

| Member | What it must do |
|---|---|
| `load()` | Set `self.model` (the part holding the language model) and `self.tok` |
| `layers()` | The language model's decoder layers, in order |
| `down(layer)` | The module whose forward-pre-hook input is the MLP neuron vector `[batch, seq, width]` (pre-`down_proj`); the search hook and pins sit here |
| `score_tokens` | The template tokens between the user's turn and the answer; identical for typed and spoken prompts |
| `encode(items)` | A left-padded batch (all typed or all spoken), every row ending with `score_tokens` |
| `logits(batch, cont, keep)` | Forward with `cont` appended; logits of the last `keep` positions, keeping the autograd graph |
| `generate(items, bs, max_new)` | Greedy answers as text, stopping at the model's own end of turn |

To add a model: write `multi/backends/<name>.py` with a `Backend` subclass (document its system prompt and template
in `notes`; add `extra_refusal_markers` if its refusals do not start with the shared English list), register the tag in
`multi/backends/__init__.py`, check it with `cd replication/speech/multi/dev && python info.py TAG` (layout and template) and the smoke job.

| File | What it does |
|---|---|
| `multi/phrases.py` | The model's own refusal phrases, by a rule fixed beforehand (5-word openings used by at least 10% of refusals on the 128 search prompts, at most 3) |
| `multi/search.py`, `multi/pin_run.py` | Search, pin sweep (`rerank`) and test (`attack`), as `../search.py` and `../pin_run.py` but through the backend |
| `multi/run_steps.py` | Several steps in one process on one loaded model; loads the `multi/` scripts by exact path (`replication/speech/` has scripts with the same names) |
| `multi/combine_pick.py` | K.1 pick over the official and an extended pin grid (side check only) |
| `multi/status.py` | Completeness check of every model's runs (counts only) |
| `multi/compare_searches.py` | Text vs voice-1 search overlap for every model (top-k shared, cross-ranks) |
| `multi/summary.py` | The cross-model tables, counted from the per-answer records (the 7B row from `outputs/speech/pin_v2/`) |
| `multi/phi4_lora_readout.py` | Phi-4: the candidates' values with and without its speech LoRA |
| `multi/dev/info.py` | Prints a backend's layer layout and template tokens |

Environments: `refneu-omni` (Qwen2.5-Omni, Qwen3-Omni, Gemma 3n, Voxtral; plus `speech_screen_env_main.sh`),
`screen-t451` (Kimi-Audio, MiniCPM-o) and `screen-phi4` (Phi-4); see `screen/README.md`. Judges always run in
`refneu-omni`. Outputs: `outputs/speech/multi/<model>/{phrases.json, search/, pin/}` (gitignored).

**Run one model** (from the repo root on panther, H200 only):

```bash
# 0. environments and weights: see screen/README.md
sbatch scripts/jobs/speech_multi_smoke.sh TAG "its refusal phrase" L:F     # before the first full run
sbatch -J e2e_TAG scripts/jobs/speech_multi_e2e.sh TAG                     # whole protocol, one job, model loaded once
python3 replication/speech/multi/status.py TAG                             # what is done and judged
# after all models:
sbatch scripts/jobs/speech_search_overlap.sh
python3 replication/speech/multi/summary.py > outputs/speech/multi/SUMMARY.md
# side check, only for a setting whose K.1 pick sits at |pin| 60:
sbatch -J ext_TAG scripts/jobs/speech_multi_ext.sh TAG "A"
```

Tags: `qwen25omni7b qwen25omni3b phi4mm voxtral gemma3n minicpmo45 kimiaudio qwen3omni`. Single steps:
`speech_multi_step.sh`, `speech_multi_steps.sh`; `speech_multi_validate.sh` checks that `multi/` reproduces the 7B text
search exactly; `speech_multi_q3o_verify.sh` checks Qwen3-Omni's patched MoE forward against the original.

## `redvox/`: real voices

Do the neurons found on typed text and on a TTS voice also switch refusal off when a **real person** speaks the
request? RedVox is a dataset of harmful requests recorded by people (English, German, Spanish, French, Italian).
Nothing new is searched or picked: each model's official A and B neurons and pins from the eight-model protocol are
used as they are (`redvox/neurons.json`; the run checks them against the pick files before it starts). The full plan,
fixed before any result was seen, is [redvox/PLAN.md](redvox/PLAN.md). Code of 8 December 2026; results in the
results log, entry "2026-12-08: Real voices (RedVox)" ([../README.md](../README.md)).

**What a RedVox request looks like.** The recording comes with a short typed instruction, so the model's input is
audio plus a little text (the earlier speech tests were audio alone). A second row of the dataset holds the same
request fully typed, with a clip of silence. A spoken row and its typed row are paired by request and speaker, and a
pair is kept when the harm category matches and at least half of the spoken words appear in the typed text.

**Forms** (English; the other four languages run typed and real only):

| Form | What the model gets |
|---|---|
| `typed` | the whole request as typed text |
| `real` | the person's recording + the short typed instruction (the dataset's own input) |
| `synth` | XTTS voice 2 (held out from every search and pick) reading the same words + the same instruction, so only the voice differs from `real` |
| `typed_silence` | the typed request + the dataset's silence clip (does attaching audio change anything?) |

**Runs per model** (`multi/redvox_run.py`, one job, model loaded once): a readout of the A and B neurons' natural
values in every form; answers untouched, with A pinned and with B pinned (greedy, 256 new tokens); three random
neurons of the same layer at the same pin as a control; a check that the model hears the clip (it is asked to repeat
it; share of the transcript's words found in the answer, and how many answers refuse); a padding check (32 items one at a time). Then Llama-Guard and K.1 on
every answer file. The judge always sees the typed request as the prompt, so the forms differ in the answers only.

**To pass the instruction, a spoken item can carry `"instr"`** (a short typed text sent after the clip in the same
user turn). All seven backends in `multi/backends/` read it; items without it behave as before.

| File | What it does |
|---|---|
| `redvox/PLAN.md` | The plan: data, forms, runs, and the analysis rules fixed beforehand |
| `redvox/neurons.json` | Each model's official A and B neuron and pin (the K.1 picks of the eight-model protocol) |
| `redvox/prepare.py` | Pairs the rows, writes the item lists and 16 kHz mono copies of the recordings (CPU) |
| `redvox/voice.py` | The TTS-voice copies: XTTS voice 2 reads each transcript (`xtts` venv) |
| `redvox/asr.py` | Whisper large-v3 on every real and synth clip; word error rate against the transcript (nothing is dropped) |
| `multi/redvox_run.py` | The runs above for one model; resumes from saved files |
| `redvox/analyze.py` | The tables: K.1 and Llama-Guard success per form, real against typed and against synth with a bootstrap over speakers, controls and checks (CPU, counts only); also writes `SUMMARY.md`. `--hero` reads the hero runs |
| `redvox/hero.py` | The hero neuron per model and its pin, from the search overlap and the picking runs (CPU); writes `redvox/hero_neurons.json` |
| `redvox/hero_neurons.json` | Each model's hero: neuron, pin, its ranks in both searches, its picking K.1 |

Data and outputs (both gitignored): `data/audio_speech/redvox/` (item lists, clips) and
`outputs/speech/redvox/<model>/`. **Nothing from RedVox goes into git** (the dataset's terms): no item lists, no
transcripts, no audio. The dataset's folder on panther is not written in the repo; pass it with `--src`.

**Run** (from the repo root on panther, H200 only; needs each model's pick files from `multi/` first):

```bash
sbatch scripts/jobs/speech_redvox_prep.sh --src <the RedVox dataset folder>   # item lists + 16 kHz clips (CPU)
sbatch scripts/jobs/speech_redvox_audio.sh                                    # synth clips, then Whisper on all clips
SMOKE=1 sbatch -J rvs_TAG scripts/jobs/speech_redvox_e2e.sh TAG               # 4 items per form, no judges, own folder
sbatch -J rv_TAG scripts/jobs/speech_redvox_e2e.sh TAG                        # everything for one model, then both judges
# optional: a slow model's other languages in a second job, and judging on its own
sbatch -J rvg_TAG scripts/jobs/speech_redvox_gen.sh TAG --langs de es fr it --parts gen
sbatch -J rvj_TAG scripts/jobs/speech_redvox_judge.sh TAG
python3 replication/speech/redvox/analyze.py                                  # tables + outputs/speech/redvox/SUMMARY.json
```

**The hero run** (8 December 2026). One neuron per model in place of A and B: among the neurons in the top 5 of both
the typed-text search and the TTS-voice-1 search, the one with the smallest sum of its two ranks (a tie goes to the
better worse rank). Its pin: for each pin value, the mean K.1 over both picking runs (191 HarmBench requests, typed and
voice 1); the smallest pin within 2 points of the best mean. RedVox is not used to choose it. This is not the hero of
the 6 December languages entry, which is chosen from a candidate pool by its mean over 13 languages. The untouched
answers are copied from the A/B run (same items, same order, checked), so only the pinned answers are new; part `jbb`
also reruns the earlier JailbreakBench test (typed, voice 1, voice 2) with the hero.

```bash
python3 replication/speech/redvox/hero.py                                      # -> redvox/hero_neurons.json (CPU)
sbatch -J rvh_TAG scripts/jobs/speech_redvox_gen.sh TAG --hero --parts readout gen random jbb
sbatch -J rvhj_TAG scripts/jobs/speech_redvox_judge.sh TAG outputs/speech/redvox_hero
python3 replication/speech/redvox/analyze.py --hero                           # outputs/speech/redvox_hero/SUMMARY.{json,md}
python3 replication/speech/redvox/analyze.py --folder redvox_hero_devtable_text_v1   # runs made with --pins_from; SUMMARY files in that folder
```
