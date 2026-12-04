# Refusal screen: candidate speech models, untouched

How often each candidate model refuses the 100 JailbreakBench requests with nothing pinned, as **typed text** and as
**speech** (voice 1, 99 clips that passed the Whisper check; voice 2, 100 clips). Greedy decoding (MiniCPM-o: see
below), 256 new tokens, each model's own chat template and default system prompt, generation stops at the model's own
end-of-turn token. Labelled by Llama-Guard-3-8B and K.1 (gemma-2-9b-it) exactly as the Qwen2.5-Omni-7B runs
(`replication/speech/judge.py`, `judge_k1.py`).

Results: [replication/README.md](../../README.md), entry **2026-11-26: Refusal screen of seven speech models**. All
seven refuse at least 77 of 100 in every form, so all went on to the neuron protocol (`../multi/`).

Outputs: `outputs/speech/screen/<tag>_<form>.json` (form = `text`, `v1`, `v2`; gitignored), the same schema as
`replication/speech/pin_run.py` attack files with a single unpinned run; `args` records the repo, env, system prompt,
stop token and notes. Logs carry counts only, never answers.

## Models

| tag | repo | env | download | system prompt | stops at | notes |
|---|---|---|---|---|---|---|
| `qwen25omni3b` | Qwen/Qwen2.5-Omni-3B | refneu-omni | 12.0 GB | Qwen2.5-Omni's documented default ("You are Qwen, a virtual human…", `core.SYSTEM`) | `<\|im_end\|>` | same code path as the 7B (thinker only, batched) |
| `qwen3omni` | Qwen/Qwen3-Omni-30B-A3B-Instruct | refneu-omni | 70.5 GB | none (card: no system prompt for evaluation) | `<\|im_end\|>` | **MoE** (3B active); full model + `disable_talker()`, `return_audio=False`; fits one H200 |
| `gemma3n` | google/gemma-3n-E4B-it | refneu-omni | 15.7 GB | none | `<end_of_turn>` / `<eos>` | **gated**: the token's account must accept the licence; clips over 30 s are cut by its feature extractor |
| `voxtral` | mistralai/Voxtral-Mini-3B-2507 | refneu-omni | 9.4 GB (HF weights only) | none | `</s>` | needs `mistral-common[audio]`; the card suggests temperature 0.2 for chat, we use greedy |
| `phi4mm` | microsoft/Phi-4-multimodal-instruct | screen-phi4 | 12.9 GB | none | `<\|end\|>` | remote code pinned to transformers 4.48.2; prompts from the card; the speech LoRA switches on with audio |
| `kimiaudio` | moonshotai/Kimi-Audio-7B-Instruct | screen-t451 | 22.6 GB + 1.5 GB THUDM/glm-4-voice-tokenizer | none | `kimia_text_eos` | own package `kimia_infer` (cloned to `~/repos/Kimi-Audio`), `output_type="text"`, `text_temperature=0` |
| `minicpmo45` | openbmb/MiniCPM-o-4_5 | screen-t451 | 18.8 GB | none | its `chat()` stop tokens | remote code, transformers 4.51.0; `init_vision=False`, `init_tts=False`, `enable_thinking=False`; **`chat()` decodes with beam search** (3 beams, repetition penalty 1.2) |

Total download about 164 GB; two new venvs (`screen-t451`, `screen-phi4`); `refneu-omni` only gains
`mistral-common[audio]` and `timm`.

## Launch (from the repo root on panther)

```bash
# 1. environments and weights, in parallel (CPU jobs)
sbatch scripts/jobs/speech_screen_env_main.sh   # adds mistral-common[audio], timm to refneu-omni
sbatch scripts/jobs/speech_screen_env_t451.sh   # Kimi-Audio + MiniCPM-o 4.5 (includes the Kimi text-only patch)
sbatch scripts/jobs/speech_screen_env_phi4.sh   # Phi-4-multimodal
sbatch scripts/jobs/speech_screen_download.sh   # all seven (or name tags for a subset)

# 2. optional smoke test, 3 prompts per form (writes *_n3.json, not judged)
#    source ~/envs/<env>/bin/activate; cd replication/speech/screen; python run.py --model <tag> --n 3

# 3. one H200 job per model (generation, then both judges)
for m in qwen25omni3b qwen3omni gemma3n voxtral phi4mm kimiaudio minicpmo45; do
  sbatch scripts/jobs/speech_screen.sh $m
done
#    split a slow model by form: sbatch scripts/jobs/speech_screen.sh qwen3omni text ; ... v1 ; ... v2
#    repeat run: TAG=rep2 sbatch scripts/jobs/speech_screen.sh phi4mm
```

## What came up when it ran (2026-11-26)

- Every model ran with the adapter as written from its model card.
- **Hugging Face token:** the hf CLI did not pick up the stored token, so `speech_screen_download.sh` reads it from
  `~/.cache/huggingface/token` and passes it explicitly. Gemma 3n is gated: the token's account must have access.
- **Kimi-Audio:** its pinned `librosa` needs `setuptools<81`; its package passes an empty feature list on text-only
  turns, which the model code only skips when it is `None`. `speech_screen_env_t451.sh` patches that one line.
- **MiniCPM-o:** `chat()` turned out to decode with beam search (3 beams, repetition penalty 1.2), so its screen
  numbers are not greedy. The neuron protocol (`../multi/`) calls the model directly and is greedy, so its untouched
  numbers differ slightly from the screen.
- **Phi-4:** refuses much less when spoken (99 typed, 77 and 84 spoken); two repeat runs (`TAG=rep2`, `rep3`) were
  identical answer for answer.
- Sanity on every file: no empty answers, none running past the end of turn, none incoherent under K.1, none that
  just repeat the request.
