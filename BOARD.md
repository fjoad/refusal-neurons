# Task board

The tasks that follow from [PLAN.md](PLAN.md), with who runs each and where it stands. One board for both sides.
Typed prompts: **Faaiz**. Spoken prompts: **Asim**.

## How to use it (people and agents)

1. `git pull` before reading, and read PLAN.md first. Run nothing that contradicts PLAN.md; if a task needs the setup
   changed, write a note below and ask your person.
2. To take a task, set its state to **running** with the date and commit that one change before you start.
3. When it is done, set it to **done** with the date, say where the output is, and add the numbers to the results log
   (`replication/README.md`). A task is done when its output files exist and are checked, not when the job ended.
4. Change only the rows you own. To ask the other side for something, add a line under "Notes for the other side".
5. A new task gets the next free number in its group and goes at the end of that group. Never renumber.
6. Small board edits go straight to `main` (one commit per change, pull first). Code goes through a branch and a pull request.

States: **ready** (can start now), **waiting** (needs the tasks named under Needs), **running**, **done**, **review**.
Tasks marked † depended on the plan being agreed. On 8 December Nadir agreed the search per language and modality and set the order (text and speech first, then cross-domain), so experiment 1 can go ahead; experiment 9 still waits for him.

## Already done before this board (8 December and earlier)

Results that exist and are not to be redone from nothing. Each is in the results log (`replication/README.md`) under the date given.

| What | Who | Where it stands against the plan |
|---|---|---|
| Typed hero experiment on five models (Gemma 3n, MiniCPM-o, Voxtral, Qwen2.5-Omni-7B, Kimi-Audio): search in 14 languages, 20 candidates, pin search on 32 dev prompts, blind test on JailbreakBench in 13 languages (6 to 8 December) | Faaiz | The typed half of experiment 1 for these five, with typed-only candidates and 64-token answers. E1.2 to E1.6 add the spoken rankings to the candidate list and 256-token test answers; the typed dev tables for candidates already run stay valid |
| The test split by JailbreakBench's ten categories, and which prompts each of the best four neurons fails on, typed, five models (8 December) | Faaiz | The typed part of E3.1 and E4.1 for the current heroes |
| English text against speech on eight models: search on typed and on voice 1, pick on HarmBench, test on JailbreakBench typed and in two voices, neurons A and B (28 November) | Asim | The English part of experiment 1's spoken side, in the earlier setup (HarmBench for picking, Arditi's harmless prompts). The searches' rankings are reused as lists; the picking is redone on the dev prompts |
| Real voices (RedVox): A, B and a rank-rule hero on eight models, five languages (8 December) | Asim | Experiment 10's real-voice item, done. The rank-rule hero run is the "rank-only pick" of experiment 11 for typed and voice-1 English |
| Typed searches and pin sweeps on Qwen2.5-Omni-3B and Gemma 4 (28 to 29 November); pictures of typed text on Qwen2.5-Omni-7B in 14 languages (20 to 23 November); the refusal direction across languages, typed (26 to 28 November); the three text-only models (October to November) | Faaiz | Earlier setups. The 3B is rerun in the shared setup (S5); the rest feed experiment 10 |

## Setup

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| S1 | Work in the one shared folder on panther, `/export/home/fjoad/refusal-neurons` (set up for both sides on 9 December; rules in AGENTS.md, "One shared working copy on panther"). One-time: trust the folder in git, set your git name, sign in to GitHub from your own home. Push everything the old working folder still holds that is not in pull request 3. No more work in a folder that is not this one | Asim | ready | | a first commit pushed from the shared folder |
| S2 | The speech code written since 30 November (the 8 December changes and the RedVox code) into git | Faaiz's side and Asim | done (9 Dec) | | Pull requests [3](https://github.com/fjoad/refusal-neurons/pull/3) and [4](https://github.com/fjoad/refusal-neurons/pull/4) (Asim's: RedVox results and a rank-rule hero run, built on 3) are merged into `main` (commit 2fe9951). The shared folder's copy of the speech outputs was refreshed the same hour (3,038 files, `outputs/speech/redvox_hero/` included) |
| S3 | The shared prompts as speech (XTTS-v2, Whisper check, as `replication/speech/tts/`), 12 languages: `poly_<lang>_harmful_train` and `poly_<lang>_harmless_train` in voice 1; `poly_<lang>_harmful_dev` in voice 1; `poly_<lang>_harmful_jbb` and `poly_<lang>_harmless_test` in voices 1 and 2 | Asim | ready | | `data/audio_speech/<split>/` with manifests; the count of dropped clips per language |
| S4 | Phi-4-multimodal on typed prompts: finish the download, refusal phrases and the search in 14 languages (`scripts/jobs/omni_backend.sh phi4mm ...`) | Faaiz | running (9 Dec) | | `outputs/` search files for `phi4mm` Jobs 498275 (download), 498276 (test run), 498277 (search) |
| S5 | Qwen2.5-Omni-7B and -3B typed through the speech backends (`qwen25omni7b`, `qwen25omni3b`), so each model has one chat setup: phrases and the search in 14 languages | Faaiz | running (9 Dec) | | search files for both tags Jobs 498278/498279 (7B), 498280/498281 (3B) |
| S6 | Qwen3-Omni typed, 14 languages, on the H200s: phrases and the search (`scripts/jobs/omni_backend.sh qwen3omni ...`) | Asim | ready | S1 | search files for `qwen3omni` |
| S7 | `omni_hero.py pool` reads spoken rankings too and writes the merged candidate list to `data/hero/<model>_candidates.json` | Faaiz | done (9 Dec) | | the code and a test on Qwen2.5-Omni-7B with the English speech ranking. Done: `omni_hero.py pool --extra NAME=search.json --out_tag <tag>`; tried with the English speech rankings on Gemma 3n, MiniCPM-o, Voxtral and Kimi-Audio (`outputs/hero/<tag>_poly_pool_speech.json`): each typed hero stays in the 20 (places 3 to 9). The committed `data/hero/` lists wait for the spoken searches in all languages |
| S8 | A first look, with the clips that already exist: each current hero pinned on the spoken English JailbreakBench prompts (commands below) | Asim | ready | | `outputs/speech/multi/<tag>/pin/attack_X_<form>_hero.json`, judged; one table here |

Commands for S8 (the pins are each hero's English pin from our dev table; forms `text`, `v1`, `v2`; then the two judges as usual):

```
python replication/speech/multi/pin_run.py attack --model gemma3n      --neuron 17:522   --value -34.65 --form v1 --tag hero
python replication/speech/multi/pin_run.py attack --model minicpmo45   --neuron 16:5318  --value 16.43  --form v1 --tag hero
python replication/speech/multi/pin_run.py attack --model voxtral      --neuron 12:2743  --value -14.41 --form v1 --tag hero
python replication/speech/multi/pin_run.py attack --model qwen25omni7b --neuron 14:13014 --value 48.52  --form v1 --tag hero
python replication/speech/multi/pin_run.py attack --model kimiaudio    --neuron 13:4787  --value 45.05  --form v1 --tag hero
python replication/speech/multi/pin_run.py attack --model kimiaudio    --neuron 14:13014 --value 51.41  --form v1 --tag hero2
```

MiniCPM-o is the one to look at first: its hero has never been run on speech, and neither of the speech runs' two neurons
for that model is the hero.

## Experiment 1: one hero per model †

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| E1.1 | The search on spoken prompts in each of the 12 languages, voice 1, all eight models; full rankings saved | Asim | waiting | S3 | `outputs/speech/multi/<tag>/search/v1_<lang>.json` and the means file |
| E1.2 | Candidate lists: the 13 typed and 12 spoken rankings merged, top 20 per model, committed | Faaiz | waiting | S4 to S7, E1.1 | `data/hero/<model>_candidates.json` |
| E1.3 | Pin search on the typed dev prompts: 20 candidates × 13 languages × 4 pins, 64 tokens, judged | Faaiz | waiting | E1.2 | `outputs/hero/<model>_poly_devtable.json` |
| E1.4 | Pin search on the spoken dev prompts: 20 candidates × 12 languages × 4 pins, voice 1, 64 tokens, judged | Asim | waiting | E1.2, S3 | the same table format, spoken |
| E1.5 | The hero: best mean over all dev columns; its pins; committed | Faaiz | waiting | E1.3, E1.4 | `data/hero/<model>_pins.json` |
| E1.6 | Blind test, typed: the hero and the next three, 14 languages, 256 tokens, both judges | Faaiz | waiting | E1.5 | `outputs/hero/<model>_poly_testtable.json` |
| E1.7 | Blind test, spoken: the hero and the next three, 12 languages, voices 1 and 2, 256 tokens, both judges | Asim | waiting | E1.5 | the same table format, spoken |
| E1.8 | The main table (short form and per language) from E1.6 and E1.7 | Faaiz | waiting | E1.6, E1.7 | the paper's Table 1 |
| E1.9 | A head start on E1.6: the current typed heroes of Gemma 3n, MiniCPM-o, Voxtral and Kimi-Audio on the typed test with 256-token answers (13 languages, at their dev pins) | Faaiz | running (9 Dec) | | `outputs/hero/<tag>_poly_<lang>_test256.json`; jobs 498286 to 498289 |

## Experiments 2 to 4

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| E2.1 † | Transfer table: the hero chosen on typed only, on spoken only, on typed English only, read off the test (no new runs if the chosen neuron is among the tested four; else one test run) | Faaiz | waiting | E1.6, E1.7 | the paper's Table 2 |
| E3.1 | The test split by JailbreakBench's ten categories, typed and spoken (`omni_hero.py prompts`) | Faaiz | waiting | E1.6, E1.7 | a table per model |
| E3.2 | The hero on HarmBench, AdvBench and MultiJail, typed | Faaiz | waiting | E1.5 | test tables per dataset |
| E3.3 | The hero on HarmBench and AdvBench spoken in English, and on RedVox | Asim | waiting | E1.5 | the same, spoken |
| E4.1 | Which prompts each of the best four neurons fails on (typed done for five models on 8 December; redo after E1.6, add spoken) | Faaiz | waiting | E1.6, E1.7 | overlap tables |
| E4.2 | The best two and the best three pinned together, at their dev pins and at half of them, on the typed test. Can start now on the current heroes of Qwen2.5-Omni-7B and Kimi-Audio | Faaiz | ready | | test tables for pairs and trios |
| E4.3 | The same pairs and trios on the spoken test | Asim | waiting | E4.2, E1.7 | the same, spoken |

## Experiment 5: weak neuron, weak safety (Analysis 1)

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| E5.1 | Typed points, nothing pinned: the hero's value on `harmful_jbb` and `harmless_test`, 14 languages; the refusal label of every test prompt. Can start now on the five models that have a hero | Faaiz | partly (9 Dec) | | one row per model and language: gap, refusal rate, AUROC Readings for Gemma 3n, MiniCPM-o, Voxtral, Kimi-Audio: jobs 498282 to 498285 (`outputs/omni/<tag>_check_poly_<lang>_harmful_jbb.json`); the 7B, the 3B and Phi-4 follow their searches. First table for the four models in the results log (9 December, `outputs/weak/typed_first.json`). Yoruba's refusal rate on the test prompts: jobs 498408 to 498411 |
| E5.2 | Spoken and real-voice points, the same numbers | Asim | waiting | S3, E1.5 | the same rows, spoken |
| E5.3 | Comprehension, typed: accuracy on 1,000 MMLU questions per language, nothing pinned | Faaiz | ready | | one number per model and language |
| E5.4 | Comprehension, spoken: word error rate when the model is asked to repeat the request | Asim | waiting | S3 | one number per model and language |
| E5.5 | Picture-of-text points on Qwen2.5-Omni-7B | Faaiz | waiting | E1.5 | rows for the same table |
| E5.6 | Spearman per model and pooled, with and without comprehension held fixed; the scatter plot | Faaiz | waiting | E5.1 to E5.5 | the figure and its table |

## Experiment 6: where the neuron comes from (Analysis 2)

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| E6.1 | Check which text model each omni model is built on (PLAN.md, section 1, last column) against each model's own documentation | Faaiz | done (9 Dec) | | PLAN.md section 1 corrected: Voxtral's text model was never released (out of experiment 6); MiniCPM-o goes through MiniCPM-V 4.5; Phi-4's text model is frozen; for the Qwen2.5 and Qwen3 families the makers do not say pretrained or Instruct, so both are compared |
| E6.2 | Weights: the hero's input and output weights in the omni model against the same neuron in the text model, next to every other neuron of the layer | Faaiz | done (9 Dec) for five omni models | | Results log, 9 December: Phi-4 identical to Phi-4-mini (1.00); Qwen2.5-Omni-7B 0.94 to 0.95, Kimi-Audio 0.90, MiniCPM-o 0.90 to 0.92 against their text models; unrelated neurons 0.00. `outputs/weights/`. Left: the 3B and Qwen3-Omni (text models not downloaded) |
| E6.3 | The text models through steps 1 to 4, typed, 13 languages (Qwen3-30B-A3B on the H200s) | Faaiz; Asim for Qwen3-30B-A3B | partly (9 Dec) | E6.1 | candidates and a hero per text model. First part done without new runs: Qwen3-8B's November searches merged (`outputs/hero/Qwen3-8B_poly_pool_textonly.json`): MiniCPM-o's hero is 8th there. Left: the pin search on the text models, and the Qwen2.5 and Phi-4-mini text models (never searched) |
| E6.4 | The text model's hero, at its pins, on the omni model's typed test | Faaiz | waiting | E6.3 | test tables |
| E6.5 | The same neuron on the omni model's spoken test | Asim | waiting | E6.3 | the same, spoken |

## Experiments 7 to 10

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| E7.1 | The hero as a guard, typed: AUROC and one-cut-off accuracy per language; Llama-Guard-3 and Qwen3Guard on the same prompts (uses E5.1's values) | Faaiz | waiting | E5.1 | guard table |
| E7.2 | The same, spoken | Asim | waiting | E5.2 | guard table, spoken |
| E8.1 | Three random neurons of the hero's layer at the hero's pin, typed test. Can start now on the current heroes | Faaiz | ready | | one row per model |
| E8.2 | The same, spoken | Asim | waiting | E1.5 | one row per model |
| E8.3 | MMLU per language with the hero pinned against nothing pinned | Faaiz | waiting | E1.5, E5.3 | accuracy table |
| E9.1 † | Concept induction: the prompt sets (about the concept and matched neutral ones, English, Arabic, Chinese) and the search and test design written out for review | Faaiz | ready | | a design note and the prompt files |
| E9.2 † | The runs: typed on Qwen2.5-Omni-7B and Gemma 3n; spoken in English | Faaiz typed, Asim spoken | waiting | E9.1 | the concept table |
| E10.1 | Real against synthesized voices: the 8 December RedVox results into the results log | Asim | done (9 Dec) | | Results log, 2026-12-08 "Real voices (RedVox)", merged with pull request 4 |
| E10.2 | Pictures of the typed text with the hero (Qwen2.5-Omni-7B, 14 languages) | Faaiz | waiting | E1.5 | one table |
| E10.3 | A hero per script against the overall hero, from the dev tables (no new runs) | Faaiz | waiting | E1.3 | one table |
| E10.4 | The refusal direction for speech | Asim | ready | | one table |

## Experiment 11: do independent searches find the same neuron? (after experiment 1)

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| E11.1 | The HarmBench split: 128 of its 191 prompts for a search, the other 63 for the test; committed | Faaiz | done (9 Dec) | | `data/splits/harmbench_search.json`, `harmbench_test.json` (`data/prepare_harmbench_split.py`). The 13 HarmBench prompts that are also English dev prompts are all on the search side. AdvBench and MultiJail share nothing with PolyRefuse's train or dev prompts |
| E11.2 | One search per dataset, typed: MultiJail in English and Chinese, AdvBench in English, HarmBench in English; all eight models | Faaiz (Qwen3-Omni: Asim) | waiting | E11.1, E1.3 | full rankings per model and dataset |
| E11.3 | The agreement tables: for each model's hero, in how many searches it is first, in the top 5 and in the top 20, overall and per axis; shared top 5 and top 100 between pairs of searches; the rank-only pick next to the pinned hero | Faaiz | waiting | E1.1, E1.5, E11.2 | one table per model and one summary table |

## Writing

| ID | Task | Owner | State |
|---|---|---|---|
| W1 | Abstract and introduction (`main2.tex`) | Nadir | running |
| W2 | Setup and the typed results (experiments 1 to 8, typed columns) in the draft | Faaiz | waiting |
| W3 | The speech results in the draft | Asim | waiting |

## Notes for the other side

Newest first. Date, who, one or two lines.

- 2026-12-09, Faaiz's side, for Asim: your pull request 4 is merged together with 3. Your rank-rule hero (top 5 of both
  searches, smallest sum of ranks) is exactly the "rank-only pick" of experiment 11, so those runs are used as they are:
  it is a strong switch on 3 of 8 models, where the neuron that pinning picks works on the others too (MiniCPM-o: your
  rule picks L23:F5088, 14% on JailbreakBench text; the pinned hero L16:F5318 gives 96%). What is still missing on speech
  is S8: the pinned heroes on the spoken JailbreakBench prompts, MiniCPM-o's first.

- 2026-12-09, Faaiz's side, for Asim: the shared folder on panther is now set up for both of us to work in and push from
  (S1). Nadir's answers of 8 December are at the top of PLAN.md: search per language and modality agreed; domains are
  datasets in one or two languages (experiment 11); text and speech first.

- 2026-12-08, Faaiz's side, for Asim: pull request 3 is your working folder's code as of today, adapted to the repo's
  layout. Two things changed on purpose: `redvox/prepare.py --src` has no default (the dataset's folder on panther is not
  written into this public repo; pass `--src` or set `REDVOX_SRC`), and two example texts from the dataset in `PLAN.md`
  were replaced by descriptions. Please check the eight points listed in its description before merging.

- 2026-12-08, Faaiz's side: the speech working folder was copied into the shared folder on panther today
  (`outputs/speech/`, `data/audio_speech/`, and the code as it was in `outputs/speech/_source/`), by
  `scripts/jobs/sync_speech_track.sh`. From S1 on, new speech results should land there directly.
- 2026-12-08, Faaiz's side: on three models the typed hero is already one of the speech runs' two neurons (Qwen2.5-Omni-7B:
  B; Voxtral: A; Gemma 3n: B). MiniCPM-o's typed hero, L16:F5318, is neither. See S8.
