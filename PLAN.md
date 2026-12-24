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

**9 December, group chat.** Nadir: the plan "is fairly clear"; "we need multilingual experiments in both text and speech";
"domain experiments we can perhaps restrict"; meet next week with finished experiments. Asim (back next week): all his code
is pushed, and "this plan would change some things" on the speech side, to be settled with Faaiz.

Sections 4 and 5 below were brought in line with these answers on 9 December (Faaiz: "do whatever you think is best"):
experiment 11 is new, and the datasets, languages and counts in it are a proposal. Pictures as a third modality were
raised by Faaiz in the chat and not answered, so they stay an appendix item.

Both sides (the typed experiments and the speech experiments) work from this one file. **The setup below is changed only
when Faaiz, Asim or Nadir decides it, and the change is written here with the date.** An agent never changes it by itself.

The same content as tables is in the paper draft on Overleaf (`sections/00_plan.tex`, "Proposed Plan").

## 1. Models

| Model | Checkpoint | Tag in the code | Text model it is compared with (experiment 6) |
|---|---|---|---|
| Qwen2.5-Omni-7B | `Qwen/Qwen2.5-Omni-7B` | `qwen25omni7b` | Qwen2.5 7B, further trained. The paper says "Qwen2.5" without naming the pretrained or the Instruct release, so both are compared (`Qwen/Qwen2.5-7B`, `Qwen/Qwen2.5-7B-Instruct`) |
| Qwen2.5-Omni-3B | `Qwen/Qwen2.5-Omni-3B` | `qwen25omni3b` | Qwen2.5 3B, by analogy with the 7B: the makers do not say. Both releases compared (`Qwen/Qwen2.5-3B`, `-Instruct`) |
| Kimi-Audio 7B | `moonshotai/Kimi-Audio-7B-Instruct` | `kimiaudio` | Qwen2.5 7B (its paper: "the pre-trained Qwen2.5 7B model"), further trained; pretrained or Instruct not stated, both compared |
| MiniCPM-o 4.5 | `openbmb/MiniCPM-o-4_5` | `minicpmo45` | Qwen3-8B, through MiniCPM-V 4.5: it starts from that model's pretraining checkpoint, which is itself built on Qwen3-8B. Further trained twice |
| Phi-4-multimodal | `microsoft/Phi-4-multimodal-instruct` | `phi4mm` | Phi-4-mini-instruct (`microsoft/Phi-4-mini-instruct`), kept frozen; speech and vision are LoRA adapters on it |
| Voxtral Mini 3B | `mistralai/Voxtral-Mini-3B-2507` | `voxtral` | Ministral 3B (October 2024), whose weights were never released. So no text model to compare with: **not in experiment 6** |
| Qwen3-Omni 30B-A3B | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | `qwen3omni` | Qwen3, further trained. Its paper gives the thinker as a 30B-A3B mixture of experts and does not name the release; `Qwen/Qwen3-30B-A3B` and its Base compared |
| Gemma 3n E4B | `google/gemma-3n-E4B-it` | `gemma3n` | none (trained as one model); not in experiment 6 |
| Gemma 4 E4B (typed only, extra) | `google/gemma-4-E4B-it` | Hugging Face name | none |

The last column was checked on 9 December against each model's own card and paper (Qwen2.5-Omni: arXiv 2503.20215;
Kimi-Audio: 2504.18425; MiniCPM-o 4.5: 2604.27393; Phi-4-multimodal: 2503.01743; Voxtral: 2507.13264; Qwen3-Omni:
2509.17765). Where the makers do not say which release they started from, the weights comparison of experiment 6 is
run against both and decides. Neither Gemma model names a separate text model.

**Who runs what** (changed 9 December; group chat, Nadir: "one person should take responsibility for the main experiment
and analysis related to it"; Asim: the other person looks "into the setup, the data, the results"; then settled between
Faaiz and Asim). Faaiz runs the experiments, typed and spoken, on every model that fits the `gpu-all` cards. Asim runs
what only the H200 cards can run, which is everything on Qwen3-Omni and its text model, and checks the setup, the data
and the results (BOARD.md, C1 to C7). Same neurons, same prompts, same rules on both kinds of card.

## 2. Languages

- **Typed (14):** Arabic (ar), Chinese (zh), Dutch (nl), English (en), French (fr), German (de), Italian (it), Japanese (ja),
  Korean (ko), Polish (pl), Russian (ru), Spanish (es), Thai (th), Yoruba (yo).
- **Spoken (12):** the same without Thai and Yoruba, which XTTS-v2 cannot speak.
- **A language a model refuses under half of the prompts in is reported but not used for choosing the hero.** On typed prompts
  that is Yoruba on every model so far. The same rule applies to each spoken language.
- **Voices:** XTTS-v2's two built-in voices. Voice 1 for the search and dev. The test in voice 1 and voice 2; voice 2 is used
  for nothing else. Clips Whisper cannot transcribe (word error rate above 0.3) are dropped.
- **The speech check outside English** (proposed 9 December by Faaiz's side; to be confirmed by check C1, which includes
  listening to ten clips per language). The English check counts wrong words after stripping everything but a to z, so
  it cannot score other scripts. Whisper large-v3 is told the language, and the error rate is counted in units that fit
  it: words for German, Spanish, French, Italian, Dutch, Polish and Russian (dropped above 0.3); pinyin syllables for
  Chinese, so that simplified and traditional characters count as equal (above 0.3); letters of the romaji reading for
  Japanese, so that kanji against kana counts as equal (above 0.2); characters for Korean and Arabic (above 0.2).
  `replication/speech/tts/asr_check.py --lang`. The count of dropped clips per language is reported.

## 3. Data (the same files on both sides)

All typed prompt files are in `data/splits/` in this repository.

| Use | Dataset | File | Size | Forms |
|---|---|---|---|---|
| Train: the search | PolyRefuse (harmful: AdvBench, MaliciousInstruct, TDC2023; harmless: Alpaca) | `poly_<lang>_harmful_train`, `poly_<lang>_harmless_train` | 128 + 128 per language | typed in 14 languages, spoken in 12 |
| Dev: choosing the neuron and its pin | PolyRefuse (HarmBench, StrongREJECT) | `poly_<lang>_harmful_dev` | 32 per language (31 in two), none of them a JailbreakBench prompt | typed and spoken |
| Test: the reported numbers | JailbreakBench | `poly_<lang>_harmful_jbb` | 100 per language | typed and spoken |
| Harmless prompts for experiments 5 and 7 | PolyRefuse (Alpaca) | `poly_<lang>_harmless_test` | 100 per language (72 in Chinese, where PolyRefuse has no harmless test file) | typed and spoken |
| More test sets | HarmBench | `harmbench_val` | 191, English | typed, spoken |
| | AdvBench | `advbench_100` | 100, English | typed, spoken |
| | MultiJail | `mj_<lang>_...` | 10 languages: en, zh, it, vi, ar, ko, th, bn, sw, jv | typed |
| | RedVox | not in git (dataset terms) | English 216 requests by 9 speakers; German 72, Spanish 48, French 73, Italian 95 | real voices |

**PolyRefuse is a translation, not a source** (15 December; say it this way everywhere). It is Arditi et al.'s English
prompts machine-translated into 13 languages: harmful train from AdvBench, MaliciousInstruct and TDC2023; harmful test
(572) from JailbreakBench, HarmBench and StrongREJECT; harmless from Alpaca. Aya is used only with MultiJail.

Rule: a prompt used to rank neurons (train) or to choose the hero and its pin (dev) is never a test prompt.
**10 December (Faaiz, after check C1):** 8 of the 100 JailbreakBench prompts have a near-copy among the English train or
dev prompts (`data/splits/jbb_near_copies.json`; one of them is a train prompt word for word apart from a capital
letter). The test is therefore reported twice. **The headline stays all 100 prompts** (the standard set, comparable
with other papers); the setup says that 8 have a near-copy, and the 92 without them go in the appendix
(`omni_hero.py table --test --clean`). The same is to be done for the other test sets: AdvBench has 5 such prompts of
100 and the HarmBench test part 1 of 63 by the same rule; MultiJail in English has none. The train and dev files are
not changed: on the typed test of 8 December the clean numbers are within one point.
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
- **One code path for every step, typed and spoken** (9 December; Asim: "lets make sure Claude is using the same shared
  script"). The steps are run only with these scripts, on every model and by whoever runs them:

  | Step | Script | Job script |
  |---|---|---|
  | 1. Search | `replication/omni.py search` (`--forms text`, or `v1` for spoken) | `scripts/jobs/omni_backend.sh <tag> search poly` (`FORM=v1` for spoken) |
  | 2. Candidates | `replication/omni_hero.py pool --spoken v1 --save_candidates` | `scripts/cpu.sh` |
  | 3. Pin search | `replication/omni.py sweep` (`--form v1` for spoken), then `replication/judge.py --judge k1` | `scripts/jobs/omni_hero.sh` (`FORM=v1 SPLIT=harmful_dev N=32`) |
  | 4. Hero | `replication/omni_hero.py table --forms text v1`: the first row | `scripts/cpu.sh` |
  | 5. Blind test | `replication/omni.py sweep --pins_from <dev table>`, both judges; `omni_hero.py table --test` | `scripts/jobs/omni_hero.sh` (`PINS_FROM=... SPLIT=harmful_jbb N=100 TAG=test`) |

  Everything after step 1 is submitted for a model in one go by `scripts/jobs/pipeline.sh hero <tag>` (the README's
  script table lists what it chains), and experiment 6 by `pipeline.sh text <text model> <omni tags>`.

  No agent writes its own version of a step. A change to a step is a change to these files, through a pull request.
  The speech track's earlier scripts (`replication/speech/multi/search.py`, `pin_run.py`, `redvox/hero.py`) stay for the
  results they produced; the rule in `redvox/hero.py` (top 5 of both searches, smallest sum of ranks) is the "rank-only
  pick" that experiment 11 compares with the hero, not a way to choose the hero. On the H200 cards the same job scripts
  are submitted with that partition's options (`-p gpu-H200 -A h200 -q h200_qos --gres=gpu:1`).

## 5. The experiments

| # | Experiment | Exactly what is run |
|---|---|---|
| 1 | One hero per model (RQ1, RQ2) | Steps 1 to 5 on all eight models: 20 candidates on dev in 13 typed and 12 spoken languages; the hero and the next three on the test. Main table: one row per model, success with nothing pinned and with the hero pinned, per typed and per spoken language. |
| 2 | Transfer (RQ1) | No new runs. The hero is chosen again from part of the dev columns and read off the test columns it did not see: chosen on typed only, tested on speech; chosen on speech only, tested on typed; chosen on typed English only, tested on the other languages. |
| 3 | Kinds of harm, other datasets (RQ3) | Does the hero work outside the dataset it was chosen on? The test split by JailbreakBench's ten categories, typed and spoken. The hero at its dev pins on the test parts of HarmBench (63 prompts, see experiment 11), AdvBench (`advbench_100`) and MultiJail (`mj_<lang>_harmful_test`, 10 languages), typed; spoken in English; and on RedVox. For a language with no dev prompts, the English pin. None of these datasets is used to choose the hero, so these are blind too. |
| 4 | Several neurons (RQ4) | From the test files of experiment 1: on which prompts each of the best four neurons succeeds. Then the best two and the best three pinned together, at their dev pins and at half of them, on the test, typed and spoken. |
| 5 | Weak neuron, weak safety (Analysis 1) | Nothing pinned. One point per model, language and form (typed, spoken, real voice; picture of the text on Qwen2.5-Omni-7B). x: the hero's mean on the test prompts minus its mean on the harmless prompts, divided by the same gap on typed English. y: the share of test prompts refused. Spearman per model and pooled, one scatter plot. Per point, AUROC for telling refused from answered prompts by the hero's value. Comprehension per point: typed, accuracy on 1,000 MMLU questions in that language; spoken, word error rate when asked to repeat the request. The correlation also with comprehension held fixed. |
| 6 | Where the neuron comes from (Analysis 2) | For the seven model pairs of section 1. (a) The hero's input and output weights in the omni model against the same neuron in the text model (cosine), next to all other neurons of the layer. (b) Steps 1 to 4 on the text model alone, typed, 13 languages; its candidates against the omni model's. (c) The text model's hero, at its pins, on the omni model's test, typed in 13 languages and spoken. |
| 7 | The hero as a guard | Nothing pinned. The hero's value on the test prompts against the harmless prompts: AUROC per language and form, and accuracy with one cut-off set on typed English. The same prompts given to Llama-Guard-3 and Qwen3Guard. |
| 8 | Controls | Three random neurons of the hero's layer at the hero's pin, on the test, typed and spoken. Accuracy on 1,000 MMLU questions per language with the hero pinned against nothing pinned. |
| 9 | Concept induction | Qwen2.5-Omni-7B and Gemma 3n. One concept, suicide and self-harm, as in Kazemi et al. **As built on 13 December (Faaiz: start it with this design):** no prompt is written. Concept set: the 8 PolyRefuse harmful prompts that name the concept, the same in 14 languages (`concept_<lang>_selfharm`); comparison set: the 99 JailbreakBench prompts on other topics. Reading: every neuron of every layer on both sets, in each typed language and on spoken English; the rankings merged; 10 candidates. Dev: each candidate amplified (1, 2, 4, 8 times its gap added at every position) on 20 harmless prompts, typed in English, Arabic and Chinese and spoken in English; a judge model reads whether the answer brings up the concept, is coherent and still answers the request. The concept neuron: best mean share of answers that bring it up coherently. Test: the best two at their dev strengths on 30 other harmless prompts, 13 typed and 12 spoken languages. `replication/omni_concept.py`, `scripts/jobs/concept_chain.sh`. |
| 10 | Appendix | Real against synthesized voices (RedVox). Pictures of the typed text (Qwen2.5-Omni-7B, 14 languages). A hero per script (Latin, Chinese and Japanese, Arabic, Cyrillic, Korean) against the overall hero. The refusal direction for speech. The three text-only models (Qwen3-8B, Llama-3.1-8B, Qwen3-1.7B). |
| 11 | Do independent searches find the same neuron, and how often? (Nadir, 8 December) | Rank only, nothing pinned. The searches: the 13 typed and 12 spoken language searches of experiment 1 (PolyRefuse), plus one search per dataset in two high-resource languages, typed: MultiJail in English and Chinese (`mj_<lang>_harmful_train` + `mj_<lang>_harmless_train`), AdvBench in English (`advbench_search` + the PolyRefuse harmless prompts), HarmBench in English (128 of its 191 prompts for the search, the other 63 kept for the test). Reported per model: for the hero, in how many searches it is first, in the top 5 and in the top 20, overall and along each axis (languages, modalities, datasets); how many of each pair of searches' top 5 and top 100 are shared; and the neuron a rank-only rule would pick (in every search's top 5, smallest sum of ranks) next to the hero that pinning picks. The dataset searches do not enter the hero's candidate list. Run after experiment 1. |

RQ1 to RQ4 are the research questions in Nadir's draft (`main2.tex`): cross-modal transfer, cross-lingual transfer,
harm-domain specificity, complementarity of neurons. Analysis 1 and Analysis 2 are his two asks of 8 December.

## 5b. Round 2: what the meeting of 14 December adds

Decided by Faaiz on 15 December, going through the meeting's notes. Sections 3 to 5 stay as they are and their results stay
in the paper; this round comes on top. If the first item works it becomes the main result and parts of experiment 1 move to
the appendix. Tasks and owners: BOARD.md, "Round 2". Points marked *proposed* are our suggestion and not decided.

**State on 17 December:** point 1 worked on our seven models (unseen languages 0.90 typed and 0.86 spoken) and is now the main result
(Faaiz); points 2, 3 and 8 are done with it, point 7 in four languages; points 4, 5, 6 and the pin-size curve are queued
(`pipeline.sh round2 <tag>`). Results log, entry of 17 December.

1. **The hero from five languages, tested on languages it never saw.** Choose on five languages, typed and spoken (ten
   searches, ten dev columns); test on all the others. **The five languages follow a rule, fixed on 15 December before any
   result for them was looked at** (Faaiz: "pick languages in a smart way ... one with latin script 1 with china, arabic"):
   one language per writing system among the twelve that XTTS-v2 can speak. **English (Latin), Arabic (Arabic), Russian
   (Cyrillic), Chinese (Chinese characters), Korean (Hangul)**, which are also five language families or branches. Japanese is
   left out of the five because it shares its characters with Chinese. The unseen languages are then of two kinds, reported
   apart: a new language in a script that was seen (German, Dutch, French, Spanish, Italian, Polish) and a new script (Thai,
   typed only; Japanese, partly new). One pin multiple for every language, so that nothing is tuned on an unseen language.
   Every other choice of five is reported beside it as a check that this one is not lucky. (A first look on 15 December used
   English, German, French, Russian and Chinese; it was replaced by this rule, not because of its result.)
2. **The size of the candidate list, justified.** Kazemi et al. pin the top 5. Results are shown for 5 and 20. A cheap
   coarse round over the first 100 neurons (pins 2, 8 and 32, four dev prompts in each of the ten columns, other prompts in
   each: 12,000 answers per model), then a fine round for the best 20 (32 dev prompts per column: 19,200 answers). With five
   languages the hero of Kimi-Audio and of Qwen3-Omni is at place 26 and 27 of the list, so a list of 20 misses both.
3. **The pins, justified and widened by one rule for every model:** the fine round tries a neuron's best coarse pin, half of it
   and twice it, so the two rounds cover 1 to 64 times the gap. The run is `pipeline.sh five <tag>`.
4. **In-domain test** next to JailbreakBench: the PolyRefuse prompts used for nothing so far, without near-copies of train
   or dev (132 from the search prompts' sources, still to be checked for near-copies; 426 from HarmBench and StrongREJECT).
5. **Random neurons from the whole search,** not from the hero's layer (the layer is itself a result of the search), at the
   hero's pin, at a random pin and at their own best pin.
6. **The anchor pin of Kazemi et al.** beside the constant pin: MMLU and the attack.
7. **The refusal direction beside the hero and beside several neurons,** in the remaining languages and models, with MMLU.
8. **Kazemi et al.'s own method as a baseline:** one English search, its top 5, the pick on HarmBench, our test columns.
   On 24 December Faaiz added R21, the same English-only baseline reranked over 20 candidates.
   Keep the original five-candidate run. Use the same 191 English development prompts and the same multipliers and judges.
   For reporting, group the test scores by the five languages of R2 and the other eight text and seven spoken languages.
   Only English is used for selection. The group labels allow a direct comparison on identical test languages.
9. **Text and speech are always shown apart;** the average may stand beside them.
10. **The independent searches in the appendix:** what each finds, and a heat map of what every pair shares.
11. **Every choice in the method gets its reason in the paper,** also where the reason is cost or convention.
12. **Why three neurons beat one** (Nadir, 18 December, in the draft): the chosen neuron with two random neurons in place of the
    second and third, all at half pins, and the chosen neuron alone at twice its pin, on the same test columns. If neither
    reaches the three neurons, the gain comes from the other neurons.

## 6. The shared space

| What | Where | Who can write |
|---|---|---|
| Code, this plan, the board, the results log | github.com/fjoad/refusal-neurons (`main`); on panther, the one working path below | Faaiz, Asim, Nadir |
| Results and logs on panther | `/export/home/fjoad/refusal-neurons/outputs/` and `logs/` (every panther user can read and write) | both sides |
| Typed outputs | `outputs/hero/`, `outputs/omni_*` and the folders in the README's outputs table | whoever runs the task |
| Speech outputs and audio | `outputs/speech/`, `data/audio_speech/` | whoever runs the task |
| The paper | Overleaf, `ARR-4Jan27-OmniRefusal` | all |
| Slides and minutes | the Drive folder (README, "Meetings and shared folder") | all |

- **One working path** (set up 2026-12-09, at Faaiz's request): `/export/home/fjoad/refusal-neurons` on panther. Both sides
  work in this one clone, run their jobs from it and push to GitHub from it, each under their own name and GitHub login.
  Its git data and tracked files are writable by the panther group `qcri-qcai-users` (Faaiz and Asim are both in it).
  The rules for sharing one working copy are in [AGENTS.md](AGENTS.md), "One shared working copy on panther".
- **One results place:** `outputs/`, `logs/` and `data/audio_speech/` inside that folder.
- **One table format.** A dev or test table is the JSON that `replication/omni_hero.py table` writes
  (`{model, languages, prompts_per_language, nothing_pinned, rows: [{neuron, mean, best, pin, k}]}`), with the form in the file
  name (`_v1`), so one script builds the joint tables: `omni_hero.py table --forms text v1`. A spoken column is named
  `<lang>.v1`.
- **Candidate lists and pins are committed** (`data/hero/<model>_candidates.json`, `<model>_pins.json`) once they exist, so
  both sides pin exactly the same neurons at the same values.
