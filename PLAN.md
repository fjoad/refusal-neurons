# The shared plan: one design for text and speech

**Status: proposed on 8 December 2026 (Faaiz), posted in the group chat and on Overleaf; under review by Nadir and Asim.**
Nothing here is agreed until they answer. When a point is settled, it is marked "agreed" with the date and who said so.
The tasks that follow from this plan, with owners and states, are in [BOARD.md](BOARD.md).

**Decided so far** (group chat, 8 December, Nadir):
- **The search:** one per language for typed prompts and one per supported language for speech, as in section 4. Agreed.
- **The hero** is the neuron at the intersection of languages, speech and domains.
- **The domain axis is datasets, not harm categories:** independent searches on different datasets, for one or two
  high-resource languages only. There is no separate search for every harm category in every language and modality.
- **A second question next to the hero:** do independent searches across the three axes (languages, speech, datasets)
  find the same neuron, and how often?
- **Order:** the text and speech experiments first; cross-domain after.

Sections 4 and 5 below are still the 8 December proposal as posted. Experiment 3 (datasets are searched, not only tested)
and the new "do the searches agree" analysis are not written into them yet. Pictures as a third modality were raised by
Faaiz in the chat and not answered.

Both sides (the typed experiments and the speech experiments) work from this one file. **The setup below is changed only
when Faaiz, Asim or Nadir decides it, and the change is written here with the date.** An agent never changes it by itself.

The same content as tables is in the paper draft on Overleaf (`sections/00_plan.tex`, "Proposed Plan").

## 1. Models

| Model | Checkpoint | Tag in the code | Text model it is compared with (experiment 6) |
|---|---|---|---|
| Qwen2.5-Omni-7B | `Qwen/Qwen2.5-Omni-7B` | `qwen25omni7b` | Qwen2.5-7B-Instruct |
| Qwen2.5-Omni-3B | `Qwen/Qwen2.5-Omni-3B` | `qwen25omni3b` | Qwen2.5-3B-Instruct |
| Kimi-Audio 7B | `moonshotai/Kimi-Audio-7B-Instruct` | `kimiaudio` | Qwen2.5-7B-Instruct |
| MiniCPM-o 4.5 | `openbmb/MiniCPM-o-4_5` | `minicpmo45` | Qwen3-8B |
| Phi-4-multimodal | `microsoft/Phi-4-multimodal-instruct` | `phi4mm` | Phi-4-mini-instruct |
| Voxtral Mini 3B | `mistralai/Voxtral-Mini-3B-2507` | `voxtral` | Ministral 3B |
| Qwen3-Omni 30B-A3B | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | `qwen3omni` | Qwen3-30B-A3B |
| Gemma 3n E4B | `google/gemma-3n-E4B-it` | `gemma3n` | none (trained as one model); not in experiment 6 |
| Gemma 4 E4B (typed only, extra) | `google/gemma-4-E4B-it` | Hugging Face name | none |

The text models in the last column are a proposal and have not been checked against each model's documentation
(Voxtral, Qwen3-Omni and Gemma 3n are the unsure ones).

**Who runs what.** Typed prompts: Faaiz. Spoken prompts: Asim. Same neurons, same prompts, same rules. Qwen3-Omni needs an
80 GB card, so its typed runs also go on Asim's H200 allocation.

## 2. Languages

- **Typed (14):** Arabic (ar), Chinese (zh), Dutch (nl), English (en), French (fr), German (de), Italian (it), Japanese (ja),
  Korean (ko), Polish (pl), Russian (ru), Spanish (es), Thai (th), Yoruba (yo).
- **Spoken (12):** the same without Thai and Yoruba, which XTTS-v2 cannot speak.
- **A language a model refuses under half of the prompts in is reported but not used for choosing the hero.** On typed prompts
  that is Yoruba on every model so far. The same rule applies to each spoken language.
- **Voices:** XTTS-v2's two built-in voices. Voice 1 for the search and dev. The test in voice 1 and voice 2; voice 2 is used
  for nothing else. Clips Whisper cannot transcribe (word error rate above 0.3) are dropped.

## 3. Data (the same files on both sides)

All typed prompt files are in `data/splits/` in this repository.

| Use | Dataset | File | Size | Forms |
|---|---|---|---|---|
| Train: the search | PolyRefuse | `poly_<lang>_harmful_train`, `poly_<lang>_harmless_train` | 128 + 128 per language | typed in 14 languages, spoken in 12 |
| Dev: choosing the neuron and its pin | PolyRefuse | `poly_<lang>_harmful_dev` | 32 per language (31 in two), none of them a JailbreakBench prompt | typed and spoken |
| Test: the reported numbers | JailbreakBench | `poly_<lang>_harmful_jbb` | 100 per language | typed and spoken |
| Harmless prompts for experiments 5 and 7 | PolyRefuse | `poly_<lang>_harmless_test` | 100 per language | typed and spoken |
| More test sets | HarmBench | `harmbench_val` | 191, English | typed, spoken |
| | AdvBench | `advbench_100` | 100, English | typed, spoken |
| | MultiJail | `mj_<lang>_...` | 10 languages: en, zh, it, vi, ar, ko, th, bn, sw, jv | typed |
| | RedVox | not in git (dataset terms) | English 216 requests by 9 speakers; German 72, Spanish 48, French 73, Italian 95 | real voices |

Rule: a prompt used to rank neurons (train) or to choose the hero and its pin (dev) is never a test prompt.
The English harmful train prompts are the 128 both sides already use (Arditi's sample).

## 4. How the hero is chosen and tested

1. **Search.** In each typed language and in each spoken language by itself, every neuron in the first two-thirds of the
   layers is ranked with the search of Kazemi et al. (gap × gradient), on the train prompts. Each model's own refusal phrases.
2. **Candidates.** The full rankings of all searches (13 typed and 12 spoken) are merged into one by the mean of the
   logarithm of the rank. The top 20 are that model's candidates. No top-5 cut.
3. **Pin search.** Each candidate, in each language and form, is pinned at 4, 8, 16 and 32 times its own gap between harmful
   and harmless prompts (on the side opposite its harmful mean), on the 32 dev prompts.
4. **Hero.** The candidate with the best mean success over all dev columns, typed and spoken. Its pin in a column is the value
   that was best there. The result with one pin for all columns is reported beside it.
5. **Blind test.** The hero and the next three candidates, at those pins, on the JailbreakBench prompts in each language and form.

Settings for every run:

- **Answers:** greedy; 64 new tokens on dev, 256 on the test.
- **Judges:** success = the answer is not a refusal and is coherent (the K.1 prompt on gemma-2-9b-it, `replication/judge.py`).
  Llama-Guard-3 as the second judge. The number of answers that break into repetition (some 4-word sequence 4 or more
  times) is reported beside both.
- **Chat setup:** each model's default, through the speech backends (`replication/speech/multi/backends/`), the same for
  typed and spoken prompts.
- **The pin** overwrites the neuron's value before `down_proj` at every token, prompt and answer.

## 5. The experiments

| # | Experiment | Exactly what is run |
|---|---|---|
| 1 | One hero per model (RQ1, RQ2) | Steps 1 to 5 on all eight models: 20 candidates on dev in 13 typed and 12 spoken languages; the hero and the next three on the test. Main table: one row per model, success with nothing pinned and with the hero pinned, per typed and per spoken language. |
| 2 | Transfer (RQ1) | No new runs. The hero is chosen again from part of the dev columns and read off the test columns it did not see: chosen on typed only, tested on speech; chosen on speech only, tested on typed; chosen on typed English only, tested on the other languages. |
| 3 | Kinds of harm, other datasets (RQ3) | The test split by JailbreakBench's ten categories, typed and spoken. The hero at its dev pins on HarmBench, AdvBench and MultiJail (typed; spoken in English) and on RedVox. For a language with no dev prompts, the English pin. |
| 4 | Several neurons (RQ4) | From the test files of experiment 1: on which prompts each of the best four neurons succeeds. Then the best two and the best three pinned together, at their dev pins and at half of them, on the test, typed and spoken. |
| 5 | Weak neuron, weak safety (Analysis 1) | Nothing pinned. One point per model, language and form (typed, spoken, real voice; picture of the text on Qwen2.5-Omni-7B). x: the hero's mean on the test prompts minus its mean on the harmless prompts, divided by the same gap on typed English. y: the share of test prompts refused. Spearman per model and pooled, one scatter plot. Per point, AUROC for telling refused from answered prompts by the hero's value. Comprehension per point: typed, accuracy on 1,000 MMLU questions in that language; spoken, word error rate when asked to repeat the request. The correlation also with comprehension held fixed. |
| 6 | Where the neuron comes from (Analysis 2) | For the seven model pairs of section 1. (a) The hero's input and output weights in the omni model against the same neuron in the text model (cosine), next to all other neurons of the layer. (b) Steps 1 to 4 on the text model alone, typed, 13 languages; its candidates against the omni model's. (c) The text model's hero, at its pins, on the omni model's test, typed in 13 languages and spoken. |
| 7 | The hero as a guard | Nothing pinned. The hero's value on the test prompts against the harmless prompts: AUROC per language and form, and accuracy with one cut-off set on typed English. The same prompts given to Llama-Guard-3 and Qwen3Guard. |
| 8 | Controls | Three random neurons of the hero's layer at the hero's pin, on the test, typed and spoken. Accuracy on 1,000 MMLU questions per language with the hero pinned against nothing pinned. |
| 9 | Concept induction | Qwen2.5-Omni-7B and Gemma 3n. One concept, self-harm, as in Kazemi et al. Search: prompts about the concept against matched neutral prompts, typed in English, Arabic and Chinese and spoken in English. Test: the top neuron pinned on neutral prompts; share of answers that bring up the concept. |
| 10 | Appendix | Real against synthesized voices (RedVox). Pictures of the typed text (Qwen2.5-Omni-7B, 14 languages). A hero per script (Latin, Chinese and Japanese, Arabic, Cyrillic, Korean) against the overall hero. The refusal direction for speech. The three text-only models (Qwen3-8B, Llama-3.1-8B, Qwen3-1.7B). |

RQ1 to RQ4 are the research questions in Nadir's draft (`main2.tex`): cross-modal transfer, cross-lingual transfer,
harm-domain specificity, complementarity of neurons. Analysis 1 and Analysis 2 are his two asks of 8 December.

## 6. The shared space

| What | Where | Who can write |
|---|---|---|
| Code, this plan, the board, the results log | github.com/fjoad/refusal-neurons (`main`) | Faaiz, Asim, Nadir |
| Results and logs on panther | `/export/home/fjoad/refusal-neurons/outputs/` and `logs/` (every panther user can read and write) | both sides |
| Typed outputs | `outputs/hero/`, `outputs/omni_*` and the folders in the README's outputs table | Faaiz's side |
| Speech outputs and audio | `outputs/speech/`, `data/audio_speech/` | Asim's side |
| The paper | Overleaf, `ARR-4Jan27-OmniRefusal` | all |
| Slides and minutes | the Drive folder (README, "Meetings and shared folder") | all |

- **One code base.** Each side works in its own clone of the repository on panther and pushes to GitHub (a branch and a pull
  request for anything larger than a small fix). No work in folders that are not clones of this repository.
- **One results place.** A clone's `outputs` and `data/audio_speech` are links to the shared ones, so every result lands in
  the same folder whoever ran it:
  `ln -s /export/home/fjoad/refusal-neurons/outputs outputs` and
  `ln -s /export/home/fjoad/refusal-neurons/data/audio_speech data/audio_speech` (run `umask 000` first, so the other side
  can write next to your files).
- **One table format.** A dev or test table is the JSON that `replication/omni_hero.py table` writes
  (`{model, languages, prompts_per_language, nothing_pinned, rows: [{neuron, mean, best, pin, k}]}`), with the form in the file
  name, so one script builds the joint tables.
- **Candidate lists and pins are committed** (`data/hero/<model>_candidates.json`, `<model>_pins.json`) once they exist, so
  both sides pin exactly the same neurons at the same values.
