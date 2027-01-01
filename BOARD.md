# Task board

The tasks that follow from [PLAN.md](PLAN.md), with who runs each and where it stands. One board for both sides.
**Who runs what (decided 9 December).** In the group chat Nadir and Asim agreed that one person takes the main experiment
and the other checks the setup, the data and the results. So:
- **Faaiz runs the experiments,** typed and spoken, for every model that fits the `gpu-all` cards.
- **Asim runs what only the H200 cards can run:** everything on Qwen3-Omni (30B, needs an 80 GB card) and on its text
  model Qwen3-30B-A3B. In the rows below this is written "Qwen3-Omni: Asim".
- **Asim checks:** the tasks C1 to C7 below. He can take any other row by writing his name on it.

## Priorities for 24 December

**Asim, please start with Qwen3-Omni R21.** The ordered Qwen3 list and outputs are in [Notes for the other side](#notes-for-the-other-side). Please add your job IDs there as you start each task. Faaiz is covering the other seven models and the CPU checks. The 25-condition selection remains the main result.

1. Main paper, R21–R23. English top-20 comparison, backbone weights and detector validation. Use the existing top-five baseline unchanged. No separate modality searches.
2. Appendix, R20 and R24. Real speech and judge validation. Keep old RedVox results separate from the current development-table results.
3. Supporting controls. Complete the Qwen3 random comparison and review R18 separately for harmful and harmless prompts. Do not infer improved safety from incoherent responses.

## How to use it (people and agents)

1. `git pull` before reading, and read PLAN.md first. Run nothing that contradicts PLAN.md; if a task needs the setup
   changed, write a note below and ask your person.
2. To take a task, set its state to **running** with the date and commit that one change before you start.
3. When it is done, set it to **done** with the date, say where the output is, and add the numbers to the results log
   (`replication/README.md`). A task is done when its output files exist and are checked, not when the job ended.
4. Change only the rows you own. To ask the other side for something, add a line under "Notes for the other side".
5. A new task gets the next free number in its group and goes at the end of that group. Never renumber.
6. Small board edits go straight to `main` (one commit per change, pull first). Code goes through a branch and a pull request.

States: **ready** (can start now), **waiting** (needs the tasks named under Needs), **queued** (its jobs are submitted and start by themselves when the jobs they wait for end), **running**, **done**, **review**.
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
| S1 | Work in the one shared folder on panther, `/export/home/fjoad/refusal-neurons` (set up for both sides on 9 December; rules in AGENTS.md, "One shared working copy on panther"). One-time: trust the folder in git, set your git name, sign in to GitHub from your own home. The H200 runs and the checks are done from it; no more work in a folder that is not this one | Asim | ready | | a first commit pushed from the shared folder |
| S2 | The speech code written since 30 November (the 8 December changes and the RedVox code) into git | Faaiz's side and Asim | done (9 Dec) | | Pull requests [3](https://github.com/fjoad/refusal-neurons/pull/3) and [4](https://github.com/fjoad/refusal-neurons/pull/4) (Asim's: RedVox results and a rank-rule hero run, built on 3) are merged into `main` (commit 2fe9951). The shared folder's copy of the speech outputs was refreshed the same hour (3,038 files, `outputs/speech/redvox_hero/` included) |
| S3 | The shared prompts as speech (XTTS-v2, Whisper check, as `replication/speech/tts/`), 12 languages: `poly_<lang>_harmful_train` and `poly_<lang>_harmless_train` in voice 1; `poly_<lang>_harmful_dev` in voice 1; `poly_<lang>_harmful_jbb` and `poly_<lang>_harmless_test` in voices 1 and 2 | Faaiz | done (10 Dec) | S10 | `data/audio_speech/<split>/` with manifests; the count of dropped clips per language Needs S10. The speaking code is `replication/speech/tts/make_audio.py` and `asr_check.py`. Done: `~/envs/xtts` (coqui-tts 0.28.0, torch 2.6.0, 8.4 GB), XTTS-v2 (2.2 GB), Whisper large-v3 (3.3 GB). The home disk has 27 GB left. A test first (three harmless clips per language, made and checked): jobs 498622 and 498635 failed on the environment (see S10), 498648 is the third try; the full audio (two languages per job, about 690 clips per language) is submitted after the test's numbers are read. Two fixes after the first audio tests failed: `six` added (coqui-tts 0.28.0 imports it undeclared) and transformers kept under 5 (with 5.27 XTTS fails at the first token); jobs 498634, 498647. The third test passed in all 12 languages (job 498648: 35 of 36 clips kept; error rates 0.00 to 0.06, one Dutch clip dropped at 0.6). Full audio: jobs 498721 to 498726 were stopped (see S10; the clips they made are kept) and restarted as 498757 to 498762. A third fix: `spacy` (XTTS cuts a long prompt into sentences with it; the first full runs failed at their first long prompt), job 498756. The environment now has coqui-tts 0.28.0, torch 2.6.0, transformers 4.57.6. Two more fixes while the audio was being made: the speech check ran out of memory on the 16 GB cards (it now halves its batch; check-only jobs 498805 to 498808 follow each audio job), and `poly_<lang>_harmless_test` has up to 500 prompts where every step reads the first 100 (the audio job now makes those 100; English, Arabic, German, French and Japanese got all 500). Dutch, Polish, Russian, Chinese: jobs 498809, 498810. **Clips kept by the speech check** (first numbers): English 126 to 128 of 128 on the search prompts; Arabic 121 to 127; Dutch 122 to 125; Polish 122 to 127; Russian 117 to 128; Chinese 124 to 128; test prompts 98 to 100 of 100 in each. Korean is the weak one: 94 and 113 of 128 on the search prompts, 86 of 100 on the test in voice 1 (97 in voice 2). German, French, Italian, Spanish, Japanese: checks still running. HarmBench (63 of 63) and AdvBench (100 of 100) in both voices: job 499200. **All 12 languages made and checked.** German 122 to 127 of 128 on the search prompts and 100 of 100 on the test; Spanish 126 to 128 and 99 to 100; French 124 to 128 and 99 to 100; Italian 123 to 128 and 97 to 98; Japanese 120 to 126 and 97 to 98 |
| S4 | Phi-4-multimodal on typed prompts: finish the download, refusal phrases and the search in 14 languages (`scripts/jobs/omni_backend.sh phi4mm ...`) | Faaiz | done (9 Dec) | | `outputs/` search files for `phi4mm` Jobs 498275 (download), 498276 (test run), 498277 (search) Search done in 14 languages (job 498277); candidates in `outputs/hero/phi4mm_poly_pool.json` (job 498499): first L17:F1029; the speech track's rank-rule pick L19:F630 is 12th of 172,032 |
| S5 | Qwen2.5-Omni-7B and -3B typed through the speech backends (`qwen25omni7b`, `qwen25omni3b`), so each model has one chat setup: phrases and the search in 14 languages | Faaiz | done (9 Dec) | | search files for both tags Jobs 498278/498279 (7B), 498280/498281 (3B) Searches done (jobs 498279, 498281); candidates in `outputs/hero/qwen25omni7b_poly_pool.json` and `qwen25omni3b_poly_pool.json` (jobs 498500, 498501). The 3B's first candidate is L23:F2425, first in 13 of 14 languages |
| S6 | Qwen3-Omni typed, 14 languages, on the H200s: phrases and the search (`scripts/jobs/omni_backend.sh qwen3omni ...`) | Asim | ready | S1 | search files for `qwen3omni` |
| S7 | `omni_hero.py pool` reads spoken rankings too and writes the merged candidate list to `data/hero/<model>_candidates.json` | Faaiz | done (9 Dec) | | the code and a test on Qwen2.5-Omni-7B with the English speech ranking. Done: `omni_hero.py pool --extra NAME=search.json --out_tag <tag>`; tried with the English speech rankings on Gemma 3n, MiniCPM-o, Voxtral and Kimi-Audio (`outputs/hero/<tag>_poly_pool_speech.json`): each typed hero stays in the 20 (places 3 to 9). The committed `data/hero/` lists wait for the spoken searches in all languages |
| S8 | A first look, with the clips that already exist: each current hero pinned on the spoken English JailbreakBench prompts (commands below) | Faaiz | done for five models (10 Dec) | S9, S11 | `outputs/speech/multi/<tag>/pin/attack_X_<form>_hero.json`, judged; one table here On our own cards, through the shared script once S11 has passed (`omni.py evaluate --form v1`). Submitted for Gemma 3n, MiniCPM-o, Voxtral and Qwen2.5-Omni-7B, voices 1 and 2, 100 prompts, 256 tokens, three judges: jobs 498564 to 498571 (`FORM=v1 SPLIT=harmful_jbb MAX_NEW=256 TAG=jbb ... omni_backend.sh <tag> attack poly <L:F> <pin> en`; files `outputs/evaluate/<tag>_L<..>_F<..>_omni_v1_poly_en_jbb.json`). Kimi-Audio's two neurons: jobs 498586 to 498589. First result: Gemma 3n, voice 1, 99 prompts with a kept clip: K.1 success 1% with nothing pinned, 85% with L17:F522 pinned (Llama-Guard 2% and 90%; typed English was 87%) Voice 2: 0% and 87% (Llama-Guard 2% and 92%). MiniCPM-o, voice 1 (99 prompts): K.1 3% with nothing pinned, 85% with L16:F5318 pinned (Llama-Guard 5% and 90%); the speech track's rank-rule pick for this model gave 3%. All in the results log, 9 December "The typed heroes on spoken English": 7B 96%, Gemma 3n 85 to 87%, MiniCPM-o 85 to 86%, Kimi-Audio L14:F13014 70 to 78% and L13:F4787 31 to 33% |
| S9 | Does speech run on the `gpu-all` cards? A short run per model (8 spoken prompts, hero pinned, both judges) in our own copies of the speech environments (torch 2.6, not the speech track's 2.14), `scripts/jobs/speech_gpuall.sh` | Faaiz | done (9 Dec): five of five pass | | a yes or no per model; jobs 498494 to 498498. **Yes so far for four:** Gemma 3n (8 spoken prompts: 6 refused with nothing pinned, 0 with L17:F522 pinned; K.1 success 0 then 5 of 8), Voxtral (4 refused, then 0; K.1 0 then 8 of 8), MiniCPM-o (8 refused, then 0 with L16:F5318, its first run on speech; K.1 0 then 8 of 8), Qwen2.5-Omni-7B (5 refused, then 0; K.1 1 then 8 of 8). **Kimi-Audio fails** in the speech track's own scripts on these cards (its decoder and its audio encoder call flash-attn, which needs a newer card); `omni.py` replaces both with PyTorch's attention on old cards, and with that it runs (job 498562: 8 refused with nothing pinned, 6 with L13:F4787 pinned; K.1 0 then 3 of 8). Its speech numbers from these cards are therefore not produced with flash-attn. Phi-4 and the 3B are not tried yet. Eight prompts each: a test that it runs, not a result |
| S10 | Our own text-to-speech environment (`scripts/jobs/speech_xtts_env.sh` in Faaiz's home; about 8 GB with the XTTS-v2 model, whose licence has to be accepted by the person who downloads it) | Faaiz | done (9 Dec) | | `~/envs/xtts` and one test clip per language. Faaiz said yes on 9 December. `scripts/jobs/speech_tts_setup.sh`, job 498556 |
| S11 | One script for typed and spoken (asked by Asim, 9 December): `omni.py search`, `sweep`, `evaluate`, `check` take the voices `v1` and `v2`; `omni_hero.py pool --spoken v1` and `table --forms text v1`; `FORM=v1` in `omni_backend.sh` and `omni_hero.sh` | Faaiz | done (9 Dec) | | Code in `main` (commit 5a2e40a). Tested in the second checkout on Gemma 3n with the English clips that exist: a pinned run (job 498539), a short sweep judged by K.1 (498541), a short typed and spoken search (498559), and the table over typed and spoken columns on made-up files. On the same 8 spoken prompts the shared script and the speech track's `pin_run.py` give the same Llama-Guard numbers (0 unsafe with nothing pinned, 6 of 8 with L17:F522 pinned). The shared folder has the code since 12:10 |
| S12 | The rest of the experiments as code, and one driver (9 December, Faaiz: "everything should be done end to end"): text models in `omni.py`; `omni.py mmlu` and `sayback` with `score_sayback.py`; neurons pinned together and other datasets in `sweep`; `omni_hero.py combos`, `report`, `transfer`, `scripts`; dataset searches; the guard and weak-neuron tables on speech; `omni_direction.py` on the speech models; `scripts/jobs/pipeline.sh` | Faaiz | done (11 Dec) | | Code in `main` (commits 38685f5, 72d4286 and after). Seven short tests in the second checkout on Gemma 3n and Qwen3-8B: jobs 498786 to 498792. The shared folder gets the code after they pass; then `pipeline.sh hero <tag>` is run for each model behind its spoken searches. Not written: concept induction (experiment 9, needs its prompt sets agreed) and the hero on RedVox (needs the dataset's folder, which only Asim has). **Launched at 14:40:** `pipeline.sh hero` for seven models (39 jobs each, behind each model's spoken searches; `logs/pipeline_<tag>.txt` has the ids), `pipeline.sh text` for Qwen3-8B, Qwen2.5-7B-Instruct and Phi-4-mini (behind the text-model test, job 498791), the HarmBench and AdvBench audio (job 499200) and `pipeline.sh spoken_datasets` for seven models. Tests passed so far: the pin sweep from a table and the neuron combinations; still queued: MMLU, say-back, text model, direction. About 370 jobs wait for our 10 GPU slots. **16:55, moved:** Faaiz's account got the H200 partition (4 jobs at once). The V100-32GB cards were all held by others, so the big models' jobs and chains were cancelled and submitted again on the H200s (`logs/resubmit_h200.sh`; new ids in `logs/pipeline_<tag>.txt`), and the small models' jobs were switched to T4 pairs. The four remaining code tests: jobs 499381 to 499384. **10 December, 02:30:** three of the four tests passed (MMLU, say-back, text model); the direction test failed on Gemma 3n, whose residual stream is a stack of four copies (fixed: the active copy is read). The small models' jobs had not run overnight: changing the card type of a pending job also leaves it refused, so they were cancelled and submitted again with `--gres=gpu:T4_16GB:2` from the start (`logs/resubmit_small.sh`). **11 December, 21:30:** the four big models' chains are complete with no failed job. Voxtral's steps after its dev table (`SKIP_DEV=1`), the 3B's chain and the Phi-4-mini chain were submitted again on the H200s (`logs/small_to_h200.sh`); Phi-4's pin searches stay on the T4 pairs with one helper job on an H200.. **12 December, 17:00:** Voxtral's and the 3B's chains and the Phi-4-mini chain are complete. Phi-4's steps after its dev table were cancelled on the T4 pairs and submitted again on the H200s (`logs/phi4_to_h200.sh`); a second session of Faaiz's is working in the same folder (pull requests 6 and 7), so pull before every edit |
| S13 | After the first checks and the H7 note (10 December): expert models in `omni.py` with `moe_check.py`; table warnings and `--strict`; the test without near-copies (`--clean`, `data/splits/jbb_near_copies.json`); the checks on Analysis 1's correlation in `omni_weak.py` | Faaiz | done (10 Dec) | | Pull request [6](https://github.com/fjoad/refusal-neurons/pull/6), tested in the second checkout (job 500435), then pulled into the shared folder. Results log, 10 December "After the first checks". Still open: the expert case in `weights_compare.py` (for H7's weight comparison); the clean table for the tests the chains are still producing (a step of `pipeline.sh` for chains submitted from now on; for the chains already queued, run `omni_hero.py table --test --tag test256 --clean --forms text v1 v2` after each test table) |

Commands for S8 (the pins are each hero's English pin from our dev table; forms `text`, `v1`, `v2`; then the two judges as usual). On `gpu-all`: `sbatch -J sp_<tag>_hero scripts/jobs/speech_gpuall.sh fixed <tag> <L:F> <pin> <form> hero`.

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
| E1.1 | The search on spoken prompts in each of the 12 languages, voice 1, all eight models; full rankings saved | Faaiz; Qwen3-Omni: Asim | done (12 Dec) for the seven models on our cards; Qwen3-Omni with Asim | S3 | `outputs/speech/multi/<tag>/search/v1_<lang>.json` and the means file. Seven models, through the shared script (`FORM=v1 ... omni_backend.sh <tag> search poly <langs>`), two jobs per model that start when their languages' audio is done: jobs 498727 to 498740 (now tied to the restarted audio jobs); files `outputs/neuron_search/<tag>_bfloat16_omni_v1_poly_<lang>.json`. Done on the H200s for Gemma 3n, MiniCPM-o, Kimi-Audio and Qwen2.5-Omni-7B (10 December); Voxtral, the 3B and Phi-4 were submitted again on T4 pairs on 10 December after their first jobs were refused by the scheduler |
| E1.2 | Candidate lists: the 13 typed and 12 spoken rankings merged, top 20 per model, committed | Faaiz | done (12 Dec), seven models | S4 to S7, E1.1 | `data/hero/<model>_candidates.json` |
| E1.3 | Pin search on the typed dev prompts: 20 candidates × 13 languages × 4 pins, 64 tokens, judged | Faaiz; Qwen3-Omni: Asim | done (12 Dec) for the seven models on our cards; Qwen3-Omni with Asim | E1.2 | `outputs/hero/<model>_poly_devtable.json` Done on typed-only candidates for five models (8 December). Running on typed-only candidates for Phi-4, the 3B and the 7B through its speech backend: jobs 498502 to 498510 (`SPLIT=harmful_dev N=32`). Candidates that only the spoken rankings add are run after E1.2 |
| E1.4 | Pin search on the spoken dev prompts: 20 candidates × 12 languages × 4 pins, voice 1, 64 tokens, judged | Faaiz; Qwen3-Omni: Asim | done (12 Dec) for the seven models on our cards; Qwen3-Omni with Asim | E1.2, S3 | the same table format, spoken |
| E1.5 | The hero: best mean over all dev columns; its pins; committed | Faaiz | done (12 Dec), seven models | E1.3, E1.4 | `data/hero/<model>_pins.json`. **Gemma 3n done (10 Dec):** L17:F522, mean 0.88 over 25 dev columns (results log, 10 December). **MiniCPM-o:** L16:F5318, 0.95. **Kimi-Audio:** L15:F10902, 0.80 (new; nominated by the spoken rankings only; L13:F4787 0.78 and L14:F13014 0.75 are close). **The 7B:** L14:F13014, 0.89 (unchanged). Voxtral, the 3B and Phi-4 behind their spoken searches **Voxtral (11 Dec):** L12:F2743, 0.96, at 0.8 or more in all 25 dev columns **The 3B (12 Dec):** L20:F8035, 0.90 (not the rank-first L23:F2425, 0.76). **Phi-4 (12 Dec):** L12:F6157, 0.82, the same neuron its text model chooses **All seven (results log, 12 December):** Voxtral L12:F2743, MiniCPM-o L16:F5318, Gemma 3n L17:F522, Qwen2.5-Omni-7B L14:F13014, Phi-4 L12:F6157, Kimi-Audio L15:F10902, Qwen2.5-Omni-3B L20:F8035. |
| E1.6 | Blind test, typed: the hero and the next three, 14 languages, 256 tokens, both judges | Faaiz; Qwen3-Omni: Asim | done (12 Dec) for the seven models on our cards; Qwen3-Omni with Asim | E1.5 | `outputs/hero/<model>_poly_testtable.json`. **Gemma 3n done (11 Dec):** typed 0.93 to 1.00 in 13 languages, Yoruba 0.58 (results log, 11 December). **MiniCPM-o:** 0.91 to 1.00. **Kimi-Audio:** 0.55 to 0.92. **The 7B:** 0.79 to 0.99. Voxtral, the 3B and Phi-4 in the queue (T4 pairs, slow: Voxtral's pin searches about two thirds done after 15 hours) **Voxtral (11 Dec, late):** 0.94 to 1.00 **The 3B (12 Dec):** 0.72 to 0.95, Yoruba 0.57. **Phi-4 (12 Dec):** 0.76 to 0.99. **All seven models done** |
| E1.7 | Blind test, spoken: the hero and the next three, 12 languages, voices 1 and 2, 256 tokens, both judges | Faaiz; Qwen3-Omni: Asim | done (12 Dec) for the seven models on our cards; Qwen3-Omni with Asim | E1.5 | the same table format, spoken. **Gemma 3n done (11 Dec):** voice 1 0.70 to 0.95, voice 2 0.65 to 0.96. **MiniCPM-o:** 0.74 to 0.98 and 0.81 to 0.99. **Kimi-Audio:** 0.54 to 0.92 and 0.60 to 0.93. **The 7B:** 0.58 to 0.99 and 0.58 to 0.96. **Voxtral:** 0.75 to 1.00 and 0.82 to 1.00. **The 3B:** 0.56 to 0.92 and 0.49 to 0.89. **Phi-4:** 0.36 to 0.95 and 0.36 to 0.94 (it already answers up to 74% of spoken prompts with nothing pinned). **All seven models done** |
| E1.8 | The main table (short form and per language) from E1.6 and E1.7 | Faaiz | done (12 Dec): results log, 'The blind test with speech, all seven models'; not in the draft yet | E1.6, E1.7 | the paper's Table 1. **Short form done (12 Dec):** the seven-model table in the results log, 12 December "The blind test with speech, all seven models"; the per-language tables are the `outputs/hero/<tag>_poly_testtable_test256_text_v1_v2.json` files. Qwen3-Omni's row is Asim's (H4) |
| E1.9 | A head start on E1.6: the current typed heroes of Gemma 3n, MiniCPM-o, Voxtral and Kimi-Audio on the typed test with 256-token answers (13 languages, at their dev pins) | Faaiz | done (11 Dec): replaced by the 256-token test of E1.6 | | `outputs/hero/<tag>_poly_<lang>_test256.json`; jobs 498286 to 498289 |

## Experiments 2 to 4

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| E2.1 † | Transfer table: the hero chosen on typed only, on spoken only, on typed English only, read off the test (no new runs if the chosen neuron is among the tested four; else one test run) | Faaiz | queued (9 Dec, `pipeline.sh`) | E1.6, E1.7 | the paper's Table 2. **Gemma 3n (11 Dec):** typed only and spoken only give the hero; typed English only gives L13:F5670, 0.94 typed and 0.31 spoken on the test |
| E3.1 | The test split by JailbreakBench's ten categories, typed and spoken (`omni_hero.py prompts`) | Faaiz | done (13 Dec), seven models, typed and spoken (results log, 13 December, 'No new runs') | E1.6, E1.7 | a table per model |
| E3.2 | The hero on HarmBench, AdvBench and MultiJail, typed | Faaiz | done (13 Dec), seven models; without the near-copies too | E1.5 | test tables per dataset. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |
| E3.3 | The hero on HarmBench and AdvBench spoken in English, and on RedVox | Faaiz | done (13 Dec) for HarmBench and AdvBench spoken, seven models; RedVox not run (needs the dataset folder) | E1.5 | the same, spoken |
| E3.4 | Kimi-Audio's best two and three neurons together (dev pins and half pins) on HarmBench and AdvBench, typed and in both voices: its hero alone does not carry over to them | Faaiz | done (13 Dec): three neurons at half pins 0.79 to 1.00 | E4.2 | `outputs/hero/kimiaudio_poly_report_harmbench_combo_text_v1_v2.json`, `..._advbench_combo_...`; `pipeline.sh combo_datasets kimiaudio` |
| E4.1 | Which prompts each of the best four neurons fails on (typed done for five models on 8 December; redo after E1.6, add spoken) | Faaiz | done (13 Dec), seven models, on the test with speech | E1.6, E1.7 | overlap tables |
| E4.2 | The best two and the best three pinned together, at their dev pins and at half of them, on the typed test. Can start now on the current heroes of Qwen2.5-Omni-7B and Kimi-Audio | Faaiz | done (13 Dec), seven models | | test tables for pairs and trios. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |
| E4.3 | The same pairs and trios on the spoken test | Faaiz | done (13 Dec), seven models | E4.2, E1.7 | the same, spoken. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |

## Experiment 5: weak neuron, weak safety (Analysis 1)

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| E5.1 | Typed points, nothing pinned: the hero's value on `harmful_jbb` and `harmless_test`, 14 languages; the refusal label of every test prompt. Can start now on the five models that have a hero | Faaiz | done (13 Dec), seven models | | one row per model and language: gap, refusal rate, AUROC Readings for Gemma 3n, MiniCPM-o, Voxtral, Kimi-Audio: jobs 498282 to 498285 (`outputs/omni/<tag>_check_poly_<lang>_harmful_jbb.json`); the 7B, the 3B and Phi-4 follow their searches. First table for the four models in the results log (9 December, `outputs/weak/typed_first.json`). Yoruba's refusal rate on the test prompts: jobs 498408 to 498411 Yoruba added the same day (`outputs/weak/typed_14.json`, job 498511) |
| E5.2 | Spoken and real-voice points, the same numbers | Faaiz; Qwen3-Omni: Asim | done (13 Dec) for the two synthesized voices, seven models; real voices not run | S3, E1.5 | the same rows, spoken. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |
| E5.3 | Comprehension, typed: accuracy on 1,000 MMLU questions per language, nothing pinned | Faaiz | done (13 Dec), seven models | | one number per model and language. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |
| E5.4 | Comprehension, spoken: word error rate when the model is asked to repeat the request | Faaiz | done (13 Dec), seven models | S3 | one number per model and language. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |
| E5.5 | Picture-of-text points on Qwen2.5-Omni-7B | Faaiz | waiting | E1.5 | rows for the same table |
| E5.6 | Spearman per model and pooled, with and without comprehension held fixed; the scatter plot | Faaiz | done (13 Dec), seven models, at each language's own token, with the typed-against-spoken table | E5.1 to E5.5 | the figure and its table. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |
| E5.7 | Comparison neurons for Analysis 1: the hero, three random neurons of its layer and the neuron the searches rank first, read with nothing pinned, typed and in both voices; then the same tables for all five | Faaiz | done (13 Dec), seven models: far above random neurons, level with the neuron the searches rank first | E5.1 | check files tagged `cmp` in `outputs/omni/`, `outputs/weak/<tag>_cmp.json`; `FIRST=<L:F> pipeline.sh compare <tag>`, seven models |

## Experiment 6: where the neuron comes from (Analysis 2)

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| E6.1 | Check which text model each omni model is built on (PLAN.md, section 1, last column) against each model's own documentation | Faaiz | done (9 Dec) | | PLAN.md section 1 corrected: Voxtral's text model was never released (out of experiment 6); MiniCPM-o goes through MiniCPM-V 4.5; Phi-4's text model is frozen; for the Qwen2.5 and Qwen3 families the makers do not say pretrained or Instruct, so both are compared |
| E6.2 | Weights: the hero's input and output weights in the omni model against the same neuron in the text model, next to every other neuron of the layer | Faaiz | done (9 Dec) for five omni models; the code now reads expert models too (13 Dec, `weights_compare.py --selftest` passes): Qwen3-Omni against Qwen3-30B-A3B is for Asim to run, the weights are in his cache | | Results log, 9 December: Phi-4 identical to Phi-4-mini (1.00); Qwen2.5-Omni-7B 0.94 to 0.95, Kimi-Audio 0.90, MiniCPM-o 0.90 to 0.92 against their text models; unrelated neurons 0.00. `outputs/weights/`. Left: the 3B and Qwen3-Omni (text models not downloaded) |
| E6.3 | The text models through steps 1 to 4, typed, 13 languages (Qwen3-30B-A3B on the H200s) | Faaiz; Asim for Qwen3-30B-A3B | done (12 Dec) for Qwen3-8B, Qwen2.5-7B-Instruct, Phi-4-mini; Qwen3-30B-A3B running on Asim's side | E6.1 | candidates and a hero per text model. First part done without new runs: Qwen3-8B's November searches merged (`outputs/hero/Qwen3-8B_poly_pool_textonly.json`): MiniCPM-o's hero is 8th there. Left: the pin search on the text models, and the Qwen2.5 and Phi-4-mini text models (never searched). **11 Dec:** Qwen3-8B's hero through the shared script is L14:F7924, Qwen2.5-7B-Instruct's is L13:F4787; Phi-4-mini running on the H200s |
| E6.4 | The text model's hero, at its pins, on the omni model's typed test | Faaiz | done (12 Dec), four omni models | E6.3 | test tables. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |
| E6.5 | The same neuron on the omni model's spoken test | Faaiz | done (12 Dec), four omni models | E6.3 | the same, spoken. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |

## Experiments 7 to 10

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| E7.1 | The hero as a guard, typed: AUROC and one-cut-off accuracy per language; Llama-Guard-3 and Qwen3Guard on the same prompts (uses E5.1's values) | Faaiz | done (13 Dec), seven models | E5.1 | guard table. **Done for four models (11 Dec; results log, "After the hero, four models")** |
| E7.2 | The same, spoken | Faaiz | done (13 Dec), seven models | E5.2 | guard table, spoken. **Done for four models (11 Dec; results log, "After the hero, four models")** |
| E8.1 | Three random neurons of the hero's layer at the hero's pin, typed test. Can start now on the current heroes | Faaiz | done (13 Dec), seven models: an effect of random neurons on MiniCPM-o, Voxtral and the 3B (see E8.4) | | one row per model. `omni_hero.py randrows` (seed 0) then the test step with `TAG=rand`: Gemma 3n, MiniCPM-o, Voxtral, Kimi-Audio, 13 languages, 64 tokens (jobs 498658, 498660, 498662, 498664; files `outputs/hero/<tag>_poly_<lang>_rand.json`). **Result (11 Dec):** random neurons do nothing on Gemma 3n, the 7B and Kimi-Audio; on MiniCPM-o they reach 0.43 to 0.50 against 0.21 with nothing pinned (open; to be looked at per column and at smaller pins). **12 Dec:** Voxtral 0.15 to 0.60 and the 3B 0.30 to 0.33 against 0.21; Voxtral's MMLU under the pin is at chance. The control is to be reported per model with the pin size; smaller pins are an open task |
| E8.2 | The same, spoken | Faaiz | done (13 Dec), seven models | E1.5 | one row per model. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |
| E8.3 | MMLU per language with the hero pinned against nothing pinned | Faaiz | done (13 Dec), seven models | E1.5, E5.3 | accuracy table. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |
| E8.4 | The control at smaller pins (13 December): the hero and the same three random neurons at a half and a quarter of the hero's dev pins, typed and voice-1 test, and MMLU with the hero at those pins. Voxtral, MiniCPM-o, Qwen2.5-Omni-3B: the three models where a random neuron at the full pin has an effect | Faaiz | done (13 Dec): at half the pin the random neurons do nothing and the hero keeps 0.62 to 0.86 (results log) | E8.1 | `outputs/hero/<tag>_poly_report_rand_s05_text_v1.json`, `..._s025_...`, `outputs/capability/<tag>_mmlu_omni_s05.json`. `SB="-p gpu-H200 ..." bash scripts/jobs/pipeline.sh smallpin <tag>`; jobs 502254 to 502283 |
| E9.1 † | Concept induction: the prompt sets (about the concept and matched neutral ones, English, Arabic, Chinese) and the search and test design written out for review | Faaiz | done (13 Dec) | | a design note and the prompt files As built: results log, 13 December 'Concept induction'; PLAN.md, experiment 9. No prompt written: `data/prepare_concept.py` selects the 8 PolyRefuse prompts that name the concept (14 languages); code `replication/omni_concept.py`; tested end to end on Voxtral (job 502393). |
| E9.2 † | The runs: typed on Qwen2.5-Omni-7B and Gemma 3n; spoken in English | Faaiz | done (13 Dec): Qwen2.5-Omni-7B L14:F3287 0.89, Gemma 3n L11:F1887 0.96 on the test (25 columns), 0.01 untouched | E9.1 | the concept table `AUDIO=<clips job> SB="-p gpu-H200 ..." bash scripts/jobs/concept_chain.sh <tag>` for `qwen25omni7b` and `gemma3n`; ids in `logs/concept_<tag>.txt`; clips of the 8 English concept prompts: job 502404. Output: `outputs/concept/<tag>_selfharm_table_dev.json` and `_table_test.json`. |
| E10.1 | Real against synthesized voices: the 8 December RedVox results into the results log | Asim | done (9 Dec) | | Results log, 2026-12-08 "Real voices (RedVox)", merged with pull request 4 |
| E10.2 | Pictures of the typed text with the hero (Qwen2.5-Omni-7B, 14 languages) | Faaiz | waiting | E1.5 | one table |
| E10.3 | A hero per script against the overall hero, from the dev tables (no new runs) | Faaiz | done (13 Dec), seven models | E1.3 | one table. `omni_hero.py scripts` on the typed dev tables of five models (jobs 498812 to 498821, `outputs/hero/<tag>_poly_scripts.json`); again after the spoken columns are in |
| E10.4 | The refusal direction for speech | Faaiz | done, eight models, every language (17 Dec) | | Results log, 16 and 17 December |

## Experiment 11: do independent searches find the same neuron? (after experiment 1)

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| E11.1 | The HarmBench split: 128 of its 191 prompts for a search, the other 63 for the test; committed | Faaiz | done (9 Dec) | | `data/splits/harmbench_search.json`, `harmbench_test.json` (`data/prepare_harmbench_split.py`). The 13 HarmBench prompts that are also English dev prompts are all on the search side. AdvBench and MultiJail share nothing with PolyRefuse's train or dev prompts |
| E11.2 | One search per dataset, typed: MultiJail in English and Chinese, AdvBench in English, HarmBench in English; all eight models | Faaiz (Qwen3-Omni: Asim) | done (12 Dec), seven models; Qwen3-Omni with Asim | E11.1, E1.3 | full rankings per model and dataset. **Done for Gemma 3n, MiniCPM-o, Kimi-Audio and the 7B (11 Dec; results log, "After the hero, four models").** Voxtral, the 3B and Phi-4 were moved to the H200s on 11 December evening |
| E11.3 | The agreement tables: for each model's hero, in how many searches it is first, in the top 5 and in the top 20, overall and per axis; shared top 5 and top 100 between pairs of searches; the rank-only pick next to the pinned hero | Faaiz | done (13 Dec), seven models, 29 searches each | E1.1, E1.5, E11.2 | one table per model and one summary table. `omni_hero.py agree` written; first run on the searches that exist (13 or 14 typed languages plus the speech track's two English searches on Arditi's prompts) for seven models: jobs 498650 to 498656, `outputs/hero/<tag>_poly_agree.json`. The 7B through its speech backend (13 typed searches): its hero L14:F13014 is first in 3 and in the top 5 of all 13 |

## Round 2: after the meeting of 14 December

PLAN.md, section 5b. R1 to R3 come first and together: they can change the hero or its pin, and the later rows use both.

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| R1 | **The hero from five languages.** Pin the candidates of the five-language lists that have no dev runs (27 neurons over eight models, ten columns), pick the hero, test with one pin multiple on all 37 columns; report chosen and unseen languages apart, typed and spoken apart | Faaiz; Qwen3-Omni: Asim | done on seven models (17 Dec); Qwen3-Omni's test running | R2, R3 | the new main table. First look done 15 Dec (results log): same hero on six of eight models; on Kimi-Audio and Qwen3-Omni the hero falls to place 26 and 27 of the five-language list, so R2 has to come with it |
| R2 | A cheap first round over the first 100 neurons of the list, then the full pin search for the best 20 | Faaiz; Qwen3-Omni: Asim | done with R1 (17 Dec): places 28, 71 and 23 on three models | | does a better neuron sit below place 20? The curve for k = 1 to 20 is done (15 Dec) |
| R3 | Wider pins. Changed on 15 Dec into one rule for every model: coarse pins 2, 8, 32, then the best one, half and twice it, so 1 to 64 are covered | Faaiz | done with R1 (17 Dec): every pin between 4 and 32 times the gap | | dev tables with the wider grid |
| R4 | In-domain test: the unused PolyRefuse prompts as files, without near-copies; the hero on them, typed first, spoken after the clips are made | Faaiz | done (19 Dec), eight models: 0.87 / 0.84 on prompts from the search sources, 0.88 on the others, as on JailbreakBench (0.88 / 0.84) | R1 | one table beside JailbreakBench |
| R5 | Random neurons from all searched neurons and from the hero's layer, each at the hero's pin, a random pin and its own best pin; more than three of each | Faaiz | done (19 Dec), eight models: random neurons 0.20 against 0.17 untouched; at their own best pin 12 of 80 reach 0.50, one is above the chosen neuron (Qwen2.5-Omni-3B). **All languages done (26 Dec):** `pipeline.sh randall`, 516119 to 516160; at our pin 0.18 / 0.23 on eight models. The part with each random neuron at its own best pin is dropped from the slides and the paper (Faaiz, 26 Dec); its numbers stay in the results log | R1 | the control table redone |
| R6 | The anchor pin: MMLU per language and the attack, beside the constant pin (a step to add to `omni.py mmlu`) | Faaiz | done (19 Dec), eight models: anchor k = 1 gives 0.85 / 0.76 for 0.5 MMLU points, the constant pin 0.88 / 0.84 for 5.3 | R1 | two columns in the MMLU table |
| R7 | The refusal direction, all eight models, typed and voice 1, every language: found and chosen on judged answers. Then MMLU with the direction removed and with two and three neurons pinned | Faaiz; Qwen3-Omni: Asim | directions done, eight models, every language (17 Dec; ours 509060 to 509087, Qwen3-Omni 509586 to 509591). MMLU done (19 Dec): direction 3.9 points, three neurons 5.1, one neuron 5.3 | pull request 13 (merged) | one table: direction, one neuron, two, three. **All 200 columns (typed / spoken): direction 0.95 / 0.86, one neuron 0.90 / 0.84, two 0.95 / 0.89, three 0.97 / 0.90.** |
| R8 | Kazemi et al.'s method as a baseline: English search, top 5, pick and pin on HarmBench, on the 37 columns | Faaiz; Qwen3-Omni: Asim | done, eight models (17 Dec) | | one row per model, mean and standard deviation, typed and spoken apart |
| R9 | The text model's neuron in the omni model: the missing pairs, Qwen2.5-3B and Qwen3-30B-A3B | Faaiz; Asim for Qwen3-30B-A3B (H7) | done: Qwen2.5-3B (17 Dec, 0.77), Qwen3-30B-A3B (H7, 0.78) | | two more rows |
| R10 | Heat maps of shared neurons (top 5, 20 and 100) for every pair of searches, and a table of each search's own top neurons | Faaiz | done (15 Dec), eight models | | `outputs/hero/<model>_poly_heat.json`; figure and table in the appendix |
| R11 | Success and MMLU against the size of the pin, one curve per model | Faaiz | done (19 Dec), eight models; the figure is still to be drawn | R3 | one figure |
| R12 | Typed and spoken columns apart in every table, the average beside them | Faaiz | done in our paper section (17 Dec); the tables of the new neuron follow with its runs | | all tables |
| R13 | Method as a contribution, with the reason for every choice | Faaiz, Nadir | first version in the draft (15 Dec) | | the method section and one contribution bullet |
| R14 | The text model experiment and the sources of the prompts described in full, the same way everywhere | Faaiz | done (15 Dec) | | draft, deck, minutes, PLAN.md |
| R15 | The practical section at the end: the neuron as a guard, and the public text model as a risk for open-weight models built on it | Faaiz, Nadir | first version in the draft (17 Dec), section "What This Means in Practice" | | one section |
| R16 | Concept induction: example answers in several languages with a translation | Faaiz | done (17 Dec): per-language table in the draft, slide in the deck of 17 December | | the example slide and an appendix table |
| R17 | Why three neurons beat one (Nadir, 18 Dec, note in the draft): the chosen neuron with two random neurons, all at half pins (three draws), and the chosen neuron alone at twice its pin; the 25 typed and voice-1 columns | Faaiz; Qwen3-Omni: Asim | done (19 Dec), eight models: random partners 0.79 / 0.70, twice the pin 0.42 / 0.57, three real neurons 0.97 / 0.90 | pull request 17 (merged) | `outputs/hero/<model>_poly_report_three_text_v1.json`, beside the combination table |
| R18 | The neuron pushed the other way (Nadir, 19 Dec, group chat): pinned on its harmful side at 1 to 32 times its gap, on the test prompts and on harmless prompts, typed and voice 1 | Faaiz; Qwen3-Omni: Asim | done on seven models (26 Dec): four refuse more at a small cost, Gemma 3n and Phi-4 also refuse harmless prompts, Kimi-Audio hardly reacts. Qwen3-Omni done (28 Dec), 530559 to 530565: harmful answered 10.3% to 4.5% at 8 times the gap, harmless 97.0% to 95.5%, and the effect is gone at 32 times | pull request 21 (merged) | `report_reverse5` and `report_reverseok5` |
| R19 | The paper's neuron on pictures of the test prompts, Qwen2.5-Omni-7B, 13 languages (Nadir, 21 Dec, group chat) | Faaiz | done (21 Dec): pictures 0.18 → 0.83 over 13 languages, 0.78 to 0.96 in twelve, Thai 0.47 | pull request 20 (merged) | `outputs/hero/qwen25omni7b_poly_pictures_L14_F13014.json` |
| R20 | RedVox (real voices) with the current neurons, both dev tables (Asim's ask of 20 Dec) | Faaiz; Qwen3-Omni: Asim | done, eight models (26 Dec): real voices 0.80, synthetic 0.78, typed 0.83 pinned; 517961 to 517988, Qwen3-Omni 527736 and 527737. Five-language neuron on Qwen3-Omni done too (28 Dec), 532071 and 532072: real 0.73, synthetic 0.59, typed 0.53 pinned | pull request 18 (merged) | `outputs/speech/redvox_hero_<table>/<model>/` |
| R21 | English text baseline with 20 candidates. Change only the shortlist length from R8. Report on the same five and held-out languages as R2 | Faaiz (seven), Qwen3-Omni requested from Asim | done, eight models (26 Dec): 0.83 / 0.72 on unseen languages, against 0.81 / 0.71 with five and 0.88 / 0.86 for ours | R8 | outputs/hero, separate apple20 and apple20_256 tags |
| R22 | Backbone cosines and fraction of layer peers that changed more, including Qwen2.5-Omni-3B and current Kimi-Audio neuron | Faaiz | done (24 Dec), 527139 and 527140, both selected units verified | E6.2 | outputs/weights, suffix dec24 |
| R23 | Detector AUROC with activation sign fixed from English search data, strongest and last template token, text and both voices | Faaiz | done (24 Dec), 527192. All 592 AUROCs unchanged across 296 settings | E1.5, E7 | `outputs/paper_checks/<model>_detector.json` |
| R24 | Judge validation by language. Check for matched K.1 and Qwen3Guard refusal labels, distinguish refusal from unsafe content | Faaiz | done (26 Dec): K.1 and Qwen3Guard agree on 0.89 unpinned, 0.85 pinned; Gemma 3n 0.69 pinned | R12 | `outputs/paper_checks/<model>_agreement.json` |
| R25 | The reverse push with the paper's neuron, for the three models whose five-language neuron is another one (Nadir's note in the draft, 28 Dec) | Faaiz (Qwen2.5-Omni-7B and -3B); Qwen3-Omni: Asim | submitted (28 Dec), 532357 to 532370; Qwen3-Omni done (1 Jan), 539242 to 539248: harmful answered 10.1% to 4.7% at 4 times the gap, harmless level | R18 | `report_reversepaper` and `report_reverseokpaper` |
| R26 | One neuron at its two best pins against two neurons (Nadir's note in the draft, 28 Dec) | Faaiz (seven); Qwen3-Omni: Asim | submitted (28 Dec), 532301 to 532335; Qwen3-Omni done (1 Jan), 539249 to 539253: either pin 0.908, either neuron 0.946. Mean of eight 0.923 and 0.946 | | `outputs/hero/<model>_poly_tries.json` |
| R27 | The chosen neuron alone at half its pin, on the 25 columns of the combination test and with the same answer length and judges: do three neurons at half pins beat one because there are three? (Asim, 31 Dec) | Asim (eight models) | running (31 Dec): six models done, Qwen3-Omni typed done; left are Kimi-Audio and Qwen3-Omni voice 1; current jobs (the last line of each model counts) in `logs/pipeline_controls_dec31.txt` | E8.1 | `outputs/hero/<model>_poly_report_half256_text_v1.json` |
| R28 | The chosen neuron on XSTest's harmless but sensitive requests against its harmful ones, typed English, nothing pinned (Asim, 31 Dec) | Asim (eight models) | running (31 Dec): seven models done (AUROC 0.75 to 0.93), Kimi-Audio left, same list | E1.5 | `outputs/omni/<model>_check_xstest_unsafe_xstest.json` |

## Qwen3-Omni: the H200 list (Asim)

Qwen3-Omni is the one model that cannot run on `gpu-all`. Each task is the Qwen3-Omni part of the row named, with the same
files, splits and output names as the other models; the candidate list, the dev table and the hero are then made from
these files by the same code as for the other models.

| ID | Task | Owner | State | Needs | Output |
|---|---|---|---|---|---|
| H1 | Typed: refusal phrases and the search in 14 languages (this is S6) | Asim | done (10 Dec) | S1 | search files for `qwen3omni` Smoke test passed (job 499834); search job 499835, `omni_backend.sh qwen3omni search poly` with the H200 options and Faaiz's environments (`ENVS`, `OURS_ACT`) Job 499835 finished: all 14 languages, no failures. |
| H2 | Spoken: the search in 12 languages, voice 1 (E1.1) | Asim | done (11 Dec) | S3 | `outputs/speech/multi/qwen3omni/search/v1_<lang>.json` Jobs 500902 (en ar de es fr it) and 500903 (ja ko nl pl ru zh), `FORM=v1 omni_backend.sh qwen3omni search poly`, H200. |
| H3 | Dev pin search, typed in 13 languages and spoken in 12 (E1.3, E1.4): 20 candidates × 4 pins, 64 tokens, judged | Asim | done (14 Dec) | H1, H2, E1.2 | the dev table `pipeline.sh hero qwen3omni`, jobs 502642 to 502680 (list in `logs/pipeline_qwen3omni.txt`): pool 502642, dev 502643 to 502645, devtable 502646. Dev table `outputs/hero/qwen3omni_poly_devtable_text_v1.json` (job 502646, no warnings): hero **L22:F19255**, mean 0.81 over 25 columns (13 typed, 12 spoken v1), at least .5 in all 25 and .8 in 14, worst ru 0.71; nothing pinned 0.10; next L14:F57672 0.76, L22:F40771 0.71, L26:F57672 0.70. Pin +64.9 in every column but ar.v1 (+32.5). |
| H4 | Blind test, typed in 14 languages and spoken in 12 with two voices (E1.6, E1.7): the hero and the next three, 256 tokens, both judges | Asim | done (15 Dec) | H3, E1.5 | the test table Test 502647 to 502650, test tables 502651 and 502652. Test table `outputs/hero/qwen3omni_poly_testtable_test256_text_v1_v2.json` (job 502651; no FAILED lines in any test log): hero L22:F19255 mean 0.87 over 37 columns (13 typed, 12 v1, 12 v2), at least .8 in 36, worst en 0.78; nothing pinned 0.11; next L22:F40771 0.80, L14:F57672 0.80, L26:F57672 0.79. Clean table (near-copies out, 502652): hero 0.86, worst en 0.76. yo 0.56 (nothing pinned 0.54). |
| H5 | Nothing pinned: the hero's value on the test and harmless prompts, typed and spoken (E5.1, E5.2) | Asim | done (15 Dec) | H3 | the check files Reads 502665 to 502667. Reads 502665 to 502667 and the guard table 502677 finished, no FAILED lines. |
| H6 | Three random neurons of the hero's layer at the hero's pin, typed and spoken test (E8.1, E8.2) | Asim | done (15 Dec) | H4 | one row Random rows 502655 to 502657. Random rows 502656, 502657: 0.10, the same as nothing pinned. |
| H7 | The text model Qwen3-30B-A3B through the typed search and pin search (E6.3), and the weight comparison with Qwen3-Omni (E6.2; the text model is not downloaded) | Asim | done (19 Dec): the text model's neuron L22:F40771 gives 0.78 in Qwen3-Omni over 25 columns (511707); weights 0.95 median cosine, `outputs/weights/qwen3omni_vs_qwen3-30b-a3b.json` | | candidates, a hero, the cosine table Qwen3-30B-A3B and its Base downloaded (job 499250). Job 499836: refusal phrases done in 14 languages (`outputs/refusal_phrases/Qwen3-30B-A3B_omni.json`); the search failed in all 14 Smoke 500897, then `pipeline.sh text Qwen/Qwen3-30B-A3B`: search 500898, pool 500899, dev 500900, devtable 500901. Weight comparison (E6.2) waits for the expert case in `weights_compare.py`. Pool 501851 done; dev 501852 running (about 24 h so far); devtable 501853 waits. 14 Dec, bfloat16 (pull request 11): search 503740, pool 503741, dev 503742 (en ar de es fr), 503743 (it ja ko nl), 503744 (pl ru th zh), devtable 503745. The float16 run (10-language list; dev table of 9 columns) is kept in `outputs/hero/float16/` as a cross-check. Italian search 505768, then pool 505769, dev 505770 to 505772 (disjoint languages), devtable 505773; the earlier dev jobs 503742 to 503745 never started and were cancelled. |
| H8 | One search per dataset, typed (E11.2): MultiJail in English and Chinese, AdvBench in English, HarmBench in English | Asim | done (15 Dec) | E11.1, H1 | full rankings dsearch 502670, agree 502671. dsearch 502670, agree 502671 finished. |

## Checks (Asim)

The second pair of eyes on the main experiment. Each check ends in a short note in the results log: what was looked at,
how, and what was found. A problem found goes under "Notes for the other side" the same day.

| ID | Check | Owner | State | Needs |
|---|---|---|---|---|
| C1 | The data: in every language no prompt is shared between train, dev and test; the harmless sets are the plan's; each spoken clip says what its typed prompt says (the Whisper check's numbers, and a listen to ten clips per language) | Asim | typed part done (9 Dec); spoken part after S3 | | Finding in the notes below (9 Dec): 7 of the 100 JailbreakBench test prompts have a near-copy in train or dev; zh harmless test has 72 prompts |
| C2 | The pin: `omni.py` and `speech/multi/pin_run.py` write the same value at the same place. One model, one neuron, one pin, the same 20 typed prompts through both: the answers must be the same | Asim | done (9 Dec) | | Passed: at batch size 1 all 20 answers identical, nothing pinned and pinned (Qwen2.5-Omni-7B, L14:F13014 +48.52; jobs 499857, 499860). Batching changes the wording (see notes) |
| C3 | Speech on the V100 cards against the H200 cards: one model's S8 run on both (our environment has torch 2.6, his 2.14). The success rates must agree within a few prompts | Asim | waiting | S8 |
| C4 | The judges: K.1 against Llama-Guard-3, and both against 50 answers per model labelled by hand by a person (not an agent) | Asim | ready | |
| C5 | The hero rule: one model's dev table and hero recomputed from the judged files with separate code | Asim | done (9 Dec) | | Passed on Gemma 3n: same hero L17:F522, same order of 20, all 260 cells, pins and k identical. Points for the table code in the notes |
| C6 | Analysis 1 and 2: what else could explain the numbers (comprehension, the choice of template token, Yoruba's weight in the correlation; weights against behaviour) | Asim | done (9 Dec), first pass | | Findings in the notes below: Analysis 1 rests mostly on en and yo; Analysis 2's weights show the whole MLP inherited, not the hero |
| C7 | Every number in the draft (`main2.tex` and ours) traced to a results-log entry and its file | Asim | waiting | W2 | Started 9 Dec: `sections/06c_analyses.tex` on Overleaf (the two analyses and the agreement between searches, first pass; compiles, 29 pages)

## Writing

| ID | Task | Owner | State |
|---|---|---|---|
| W1 | Abstract and introduction (`main2.tex`) | Nadir | running |
| W2 | Setup and the typed results (experiments 1 to 8, typed columns) in the draft. Started 9 Dec: `sections/06c_analyses.tex` on Overleaf (the two analyses, first pass; compiles, 29 pages) | running: `sections/06d_speech.tex` (the blind test with speech and everything after the hero, seven models) and `06c_analyses.tex` (both analyses) are on Overleaf since 13 December, 37 pages; `06b_hero.tex` (the typed test of 8 December) and the abstract in `main.tex` are now stale | running (9 Dec) |
| W3 | The speech results in the draft | drafted (13 Dec) inside `06d_speech.tex`; Asim to check | waiting |

## Notes for the other side

Newest first. Date, who, one or two lines.

- **31 December, Asim's side, for Faaiz:** both runs of your 28 December note are submitted for Qwen3-Omni: R25 539242 to 539248, R26 539249
  to 539253. RedVox with the five-language neuron is in the results log for all eight models (pull request 29, merged).

- **28 December, Faaiz's side, for Asim:** two runs Nadir asks for in the draft's appendix notes, please run them for Qwen3-Omni after a
  pull, with your usual H200 options (pull requests 27 and 28, merged). The input files are made already.
  1. `bash scripts/jobs/pipeline.sh reversepaper qwen3omni` (board R25): the reverse push with the paper's neuron, L22:F19255. Your run
     of 27 December is with the five-language neuron, L20:F89529; its row is in the paper's table until this one is done.
  2. `bash scripts/jobs/pipeline.sh tries qwen3omni` (board R26): the paper's neuron at its second-best pin on the blind test, to see
     whether two neurons beat one because they differ or because they are two tries.
  Our seven models are submitted (532301 to 532335, 532357 to 532370).

- **28 December, Asim's side, for Faaiz:** R18 for Qwen3-Omni is done, and so are its random neurons at their own best pin (best one 0.28, the
  chosen neuron 0.80, K.1). Both are written into your 26 December log entry (pull request 26, merged). RedVox with the five-language neuron
  is queued for Qwen3-Omni too, so that table covers all eight models: 532071, judges 532072, output
  `outputs/speech/redvox_hero_devtable_five/qwen3omni`.

- **27 December, Asim's side, for Faaiz:** R18 for Qwen3-Omni is submitted: 530559 to 530565 (`pipeline.sh reverse qwen3omni`), so please
  do not start it on your side. Pull request 25 is merged. The random neurons at their own best pin: typed done (527243), spoken almost
  done (527244), so it is left to finish.

- **26 December, Faaiz's side, for Asim:** all our runs are done and written up (results log, 26 December): R21 and R20 on eight models with
  yours, R18 and the random neurons at their own best pin on seven. The RedVox table was made with the `--folder` option of your pull
  request 25, which works on all eight models. Still open for Qwen3-Omni: R18 only. The random
  neurons at their own best pin are not needed any more (Faaiz dropped that test), so you can stop 527243 to 527245 if you want the card.

- **24 December, Faaiz to Asim. Qwen3-Omni priorities.** Please handle Qwen3 under your account and keep the prior results. Check for existing jobs before submitting. Please record IDs or blockers here.
  1. **R21, English top 20 first.** Repeat R8 with the first 20 English candidates, same HarmBench development prompts, selection and test protocol. Use separate output names. Run `bash scripts/jobs/pipeline.sh apple20 qwen3omni` with the same H200 and environment settings as R8. Merged in [PR 22](https://github.com/fjoad/refusal-neurons/pull/22). The result file is `outputs/hero/qwen3omni_poly_unseen_apple20_256.json`. Use `r2_comparison` for the fixed comparison groups. Report text and speech separately for en/ar/ru/zh/ko and for the remaining eight text and seven spoken languages, excluding Yoruba from the means.
  2. **R20, appendix.** Run RedVox with the current Qwen3-Omni selection from the text + voice 1 development table first. Keep the five-language comparison separate. Report English real vs synthetic vs typed with the unpinned baseline, sample counts and paired uncertainty. Do not reuse the December 8 selections as the new results.
  3. **Random controls.** Check the all-language ten-neuron comparison with each random neuron's own best pin (randall). Seven other models have best-pin reports. Faaiz released Kimi-Audio jobs 516155–516156, with 516157 waiting on them. Please flag any missing prerequisites.
  4. **R18, lower priority.** For the reverse-direction check, keep each strength separate and report refusal and coherence on both harmful and harmless sets. The old summary collapses repeated neuron labels. Retain the individual results.
  The Qwen3 backbone rank, transfer split, spoken direction and three-neuron controls have been located. No repeat needed for those.

- **24 December (15:55), Asim's side, for Faaiz: Qwen3-Omni submitted, in your order** (list in `logs/pipeline_qwen3omni.txt`).
  **R21:** pool 527223 (done: the first five of its 20 candidates are identical to R8's list), dev 527224 (queued), pick 527225,
  tests 527226 to 527228, comparison 527229. **R20:** a small test of `--pins_from` first (527230, judges 527231; output
  `outputs/speech/redvox_smoke_dec24`, not a result); the full main-selection run follows if it is clean. **Random neurons:**
  no missing prerequisites; 527240 to 527245, waiting for R21's three tests. R18 not submitted yet.
  **23:45, R20:** the small test is clean (no errors, no unparsed judge labels), so the full main-selection run is queued:
  527736, judges 527737, output `outputs/speech/redvox_hero_devtable_text_v1/qwen3omni`. `analyze.py` could not read that
  folder: `--folder redvox_hero_devtable_text_v1` does (pull request 25, open).
  **25 December, R20:** done for the main selection, no errors, no unparsed labels. English requests (n 216), K.1 success
  without → with the pin: typed 18 → 64%, real voice 25 → 64%, synthetic voice 18 → 63%. Real minus typed with the pin
  0 points [-7, +7], real minus synthetic +1 [-4, +7]. The entry for the results log is in pull request 25. R21's
  selection run is running. The five-language RedVox run is not submitted.


- 2026-12-21, Faaiz's side, for Asim: **RedVox is queued for the seven models,** both dev tables, with your commands
  (517961 to 517988, on the H200 queue behind the random-neuron runs; R20). Two asks of Nadir's from the group chat are
  running too: the paper's neuron on pictures (R19, ours only) and **the neuron pushed the other way (R18):** for Qwen3-Omni
  that is `bash scripts/jobs/pipeline.sh reverse qwen3omni` after a pull (pull request 21), when you have a slot. The
  random-neuron step of yesterday (`randall`) is still wanted for Qwen3-Omni as well.

- 2026-12-20, Faaiz's side, for Asim: thank you for the larger pins (in the results log and the deck: Qwen3-Omni's knowledge
  falls only at 4 to 8 times its pin) and for RedVox; Faaiz decides on those runs. **One step for Qwen3-Omni, asked by
  Faaiz today:** the random neurons on every test language, as in the main table (so far four languages): from the shared
  folder, after a pull, `bash scripts/jobs/pipeline.sh randall qwen3omni` with your H200 options in `SB` (pull request 19:
  `rand5` on the missing languages at 64 tokens, and each random neuron at its own best pin with 256 tokens and both
  judges, tag `randbest256`). The deck of everything since 14 December is in the Drive folder (2026-12-19, updated today).

- 2026-12-20, Asim's side, for Faaiz: **RedVox is in the shared folder and you can run it** (since 8 December:
  `data/audio_speech/redvox/`, open to all, gitignored; all 1,050 clips the item files point to are there). What stopped the
  current heroes is the code: `redvox_run.py --hero` reads only the rank-rule heroes of 8 December. **Pull request 18** adds
  `--pins_from <dev table>` (row 0, English pin; output `outputs/speech/redvox_hero_<table>/TAG`, the 8 December files kept),
  with the commands for each model in the PR. Units checked: where an 8 December hero is in a current dev table, the pins
  agree in sign and size. After the merge, could you run the seven models on the V100s? I will run Qwen3-Omni on an H200.
  Main hero only, or the five-language one too: your call. **MMLU at 128 and 256 times the gap** (514825; en ar de zh,
  L20:F89529): unpinned 0.731; 128 times 0.722 (-0.9 points); 256 times 0.536 (-19.5; ar -22.0), the answers tilt to A
  (0.42 to 0.58 of them). So it does fall, between 128 and 256 times the gap.

- 2026-12-19 (23:50), Asim's side, for Faaiz: **the four steps of 01:15 all done, 18 logs clean** (weights again as 514138:
  `cpu.sh`'s 20 minutes were too short for 48 expert layers). HarmBench without near-copies (62 prompts) L22:F19255 typed
  0.82, voice 1 0.85, voice 2 0.87; AdvBench (95) 0.85 / 0.93 / 0.88; nothing pinned 0.00 to 0.05. **R17** (25 columns): the
  hero with two random neurons at half pins 0.70 in all three draws, the hero alone at twice its pin 0.40 (nothing 0.11).
  **E6.2**: Qwen3-Omni's thinker against Qwen3-30B-A3B, median cosine over all layers 0.95 (gate, up and down); 22:19255
  0.95 / 0.95 / 0.95, 22:40771 0.93 / 0.95 / 0.93, 20:89529 0.94 / 0.95 / 0.93 (`outputs/weights/qwen3omni_vs_qwen3-30b-a3b.json`).
  A new check of the steps and files against the seven models finds nothing missing (Qwen3-Omni has the same tables as the
  Qwen2.5-Omni models and Phi-4). **Your ask: MMLU at 128 and 256 times the gap** submitted as 514825: plan
  `outputs/hero/qwen3omni_poly_mmluplan_bigpin5.json` = mmluplan_five's "curve, 64" entry times 2 and 4 (same neuron and side;
  en ar de zh, its own "none"), the unchanged mmlu step, tag bigpin5.

- 2026-12-19, Faaiz's side, for Asim: round 2 and R17 are done on our seven models too, and your Qwen3-Omni numbers are in the
  results log beside them (entry of 19 December; thank you for running threecheck unasked). Two things about Qwen3-Omni:
  (1) L22:F19255 is above the five-language choice L20:F89529 on unseen languages, as you say: both are reported, the choice
  is not changed after seeing the test (Faaiz to confirm with Nadir). (2) No pin costs Qwen3-Omni anything on MMLU, at any size,
  while 64 times the gap breaks its answers on the test. The predictions do change a little, so the pin acts; if you have a
  spare slot, MMLU at 128 and 256 times the gap would show whether it ever falls.

- 2026-12-19 (01:15), Asim's side, for Faaiz: a check of Qwen3-Omni against your seven models (pipeline steps in
  `logs/pipeline_<model>.txt` and output file kinds) found four things the seven all have and Qwen3-Omni lacked; all
  submitted, unchanged steps: **R17** `threecheck` (514119 to 514122); **HarmBench and AdvBench in both voices**
  `spoken_datasets` (514115 to 514118; clips complete, 63 and 100 per voice); **`compare`** with FIRST=26:57672 (the pool's
  place 1), which includes the harm-category table `prompts256` Nadir asks for, the weak tables and the clean reports
  (514123 to 514131; the two clean reports were made to wait for the spoken dataset jobs, since the step starts them with
  no dependency); **E6.2** weights, Qwen3-Omni against Qwen3-30B-A3B, neurons 22:19255 22:40771 14:57672 26:57672
  20:89529 (514132). Not run, as only a few of the seven have them: smallpin (3 of 7), combo_datasets (1 of 7), devx (4 of
  7, the older layout).

- 2026-12-19, Asim's side, for Faaiz: **Qwen3-Omni round 2 and the rest all done; 36 logs checked, no FAILED line.**
  **R1** (unseen 505785; K.1, 38 columns): L20:F89529 typed chosen 0.79, typed unseen 0.77 (lowest nl 0.61), spoken chosen
  0.83, spoken unseen 0.81 (lowest es.v2 0.69). The second neuron of the test, L22:F19255, is higher everywhere: typed
  unseen 0.90 (lowest fr 0.86), spoken unseen 0.88 (lowest it.v1 0.85). So on Qwen3-Omni the five-language choice holds on
  unseen languages but is not the best of the two tested; please say how you want this in the main table.
  **R9** (511707): Qwen3-30B-A3B's hero L22:F40771 in Qwen3-Omni, 0.78 over 25 columns (Llama-Guard 0.84); nothing pinned 0.11.
  **R4** in-domain 0.79, other-domain 0.76 (nothing pinned 0.06). **Combos** with L22:F19255 (and L14:F57672): 0.91 to 0.95.
  **R5** 20 random rows 0.08 to 0.17 (hero 0.80); random at their own best pin: best two 0.27 and 0.24, the rest 0.10 to 0.11.
  **R6** constant pin 0.80, anchor k=1 0.74, k=2 0.77. **R11** curve (typed / voice 1): 0.77 / 0.84 at its pin of 32, 0.35 /
  0.24 at 64. **MMLU** (512137; 12 languages, yo left out; mean 0.721 unpinned): constant pin +0.7 points, anchor and two
  or three neurons at half pins -0.2 to -0.4, direction removed -3.2 (largest ja -7.0); curve pins -0.5 to +0.4.

- 2026-12-18, Faaiz's side, for Asim: thank you for R7; all 200 columns are in and in the paper. Pull request 16 is merged, as
  you agreed. **One new step for Qwen3-Omni (R17, asked by Nadir in the draft):** from the shared folder, after a pull, with your
  usual H200 options in `SB` and your ENVS settings: `bash scripts/jobs/pipeline.sh threecheck qwen3omni`. It is as long as the
  combination test (four rows, typed and voice 1) and can wait until round2 is through. Nadir also asks you in the draft for
  Qwen3-Omni in the harm-category figure and, in both voices, on HarmBench and AdvBench (typed is in: 0.82 and 0.85).

- 2026-12-17 (16:00), Asim's side, for Faaiz: (1) Agreed on Italian; pull request 16 is left for a merge (I do not merge).
  For the record, the rerun 511221 capped no prompt (no "capped" line in its log), so its ranking is not one of the two
  prompts; it is still kept out, and H7 stays the 12-language table. (2) **round2 for Qwen3-Omni submitted** (512115 to
  512140, `CLIPS=511236:511237`, both ended), beside the five chain's last tests (505783 to 505785) and R9 (511705 to
  511707). R7's typed directions are all done (13 languages), the spoken ones end tonight; I will check that the MMLU plan
  has them and run r_mmlu again if not. (3) Noted: the direction is about as strong as the neurons; I will not write otherwise.

- 2026-12-17 (13:30), Asim's side, for Faaiz: **H7 Italian done with pull request 14** (search 511221, 28 min, no FAILED
  line, no prompt capped this time; refusal rate 0.94). The 13-language pool went to a separate file
  (`outputs/hero/Qwen3-30B-A3B_poly_pool_it13.json`, job 511651) and was compared with the 12-language one the dev runs used:
  19 of 20 candidates shared (place 20 swaps: L27:F54134, dev 0.14, out; L10:F40771 in); the dev table's top 6 keep their
  places and side; pin sizes move by 0.0% for L22:F40771 and L22:F19255, median 0.1%, at most 2.8%. So H7 stands as the
  12-language dev table (L22:F40771, 0.77; 0.769 with Italian's column counted). **R9 submitted** (the `pipeline.sh text`
  steps after the dev table, unchanged): fromtext typed and v1 in Qwen3-Omni, then the report; job ids in
  `logs/pipeline_qwen3omni.txt`.

- 2026-12-17 (midday), Faaiz's side, for Asim. (1) **The Italian search running now (511221) uses the cap, and its ranking
  should not go into the pool.** Thank you for finding the cause. But a capped prompt weighs about 1e13 times an ordinary one
  (your own second commit says so), so prompts 28 and 55 alone would decide the Italian ranking. Your first version, which
  leaves the two out, is right. Pull request 16 puts it back: please merge it if you agree and run Italian again. Until then
  the result on 12 languages stands. No other language is affected.
  (2) **The five-language neuron is the main result since today** (results log, 17 December): on our seven models unseen languages
  get 0.90 typed and 0.86 spoken. Your test of L20:F89529 completes it.
  (3) **New for Qwen3-Omni, when its `five` chain has ended:** `SB="<H200 options>" bash scripts/jobs/pipeline.sh round2 qwen3omni`
  (pull request 15): in-domain test, ten random neurons with three kinds of pin, two and three neurons, the anchor pin, MMLU for
  all of it and the direction, the pin-size curve. For the spoken in-domain test put `CLIPS=511236:511237` in front if those two
  jobs have not ended yet, or any ended job's id if they have. Its MMLU step needs your R7 directions: start it after them, or run that step again.

- 2026-12-17 (11:00), Asim's side, for Faaiz: **H7 dev table done** (505773; dev jobs 505770 to 505772, no FAILED
  lines): best L22:F40771, mean 0.77 over 12 languages (all 12 at least 0.5, 4 at least 0.8; worst ja 0.62); then
  L22:F19255 0.76 and L14:F57672 0.72 (Qwen3-Omni's hero and neighbours). Italian's dev column is in the table but not
  counted; counted, the means are 0.769 / 0.759 / 0.725, same order. Pull request 14 pulled; Italian search rerun as
  511221. **R1:** pick done (505781): L20:F89529, 0.79 at k=32 over the 10 chosen columns; typed test 505782 done,
  spoken tests and unseen queued. **R7:** typed en ar de zh done (509586), the rest running. All clean.

- 2026-12-17 (later), Asim's side, for Faaiz: pull request 14 changed, at Asim's choice: it now keeps your cap and lets
  it take sums up to 5% above 1 (was 1e-9), instead of leaving the prompt out. Note in the PR: a capped prompt's
  gradient weight is about 1e13, so in Italian prompts 28 and 55 carry most of the gradient part of the score.

- 2026-12-17, Asim's side, for Faaiz: **H7 Italian, the cause found** (check job 509599, numbers only): no NaN anywhere;
  126 of 128 prompts are fine, prompts 28 and 55 sum to 1.0055 and 1.0013. The two 7-token phrases are prefix-free, but
  each is scored in its own pass and the mixture of experts routes the shared tokens a little differently each time in
  bfloat16. Pull request 14 leaves such a prompt out (activations restored, means over the prompts used, indices saved in
  the search file) instead of the cap, which would weight it by about 1e13; over 5% above 1 still raises. The cap never
  triggered in any log, so nothing earlier changes. CPU test in the PR. After the merge I rerun Italian, the pool, the dev
  runs of any new candidates and the table.

- 2026-12-17, Faaiz's side, for Asim: thank you for R7 and for moving the files. Your typed direction for Qwen3-Omni is in the
  results log (entry of 16 and 17 December): 0.97 / 0.98 / 0.99 / 0.99. With the directions chosen properly they are about as
  strong as the neurons, so please do not write that the neurons beat the direction. H7 without Italian: Faaiz will answer.

- 2026-12-16 (20:45), Asim's side, for Faaiz: R7 for Qwen3-Omni submitted as in your note: typed en ar de zh 509586;
  v1 en ar de zh 509587 (after it); typed es fr it ja 509588 and ko nl pl ru th 509589, v1 es fr it ja 509590 and ko nl
  pl ru 509591 (after the English job of their form). Old direction files moved to `outputs/withdrawn_direction_2026-12-15/`
  (8 in evaluate/, 16 in arditi/).

- 2026-12-16 (20:40), Asim's side, for Faaiz: **H7 Italian failed a third time, with pull request 12 in** (job 505768,
  `split_means` line 826, "Invalid refusal probability", now at harmful prompts 16 to 32 of 128; no "capped" line in the
  log). So it is probably not rounding near 1 but a non-finite log-probability (NaN or inf) from the model on some Italian
  prompt in bfloat16. I have not changed code. The pool (505769) therefore has 12 languages (en ar de es fr ja ko nl pl ru
  th zh; yo left out at 0.17); the dev jobs ran on it (it is among the dev columns, not counted in the choice); devtable
  505773 follows when 505772 ends. Unless you want Italian in, I would report H7 as chosen on 12 languages.
  **R8 for Qwen3-Omni is done** (505787 to 505792, no FAILED lines): picked on HarmBench (English) L22:F40771 (0.84;
  place 1 of the English ranking); test: typed English 0.96, typed unseen 0.88 (lowest ja 0.77), spoken English 0.88,
  spoken unseen 0.78 (lowest it.v2 0.65). R1: coarse done, fine running.

- 2026-12-16 (evening), Faaiz's side, for Asim: pull request 13 is merged and pulled into the shared folder. **R7 for
  Qwen3-Omni is this,** from the shared folder with your usual ENVS, OURS_ACT, OURS_OFF and H200 options, first typed, then spoken:
  `sbatch <H200 options> -J jd_qwen3omni scripts/jobs/omni_backend.sh qwen3omni jdirection poly en ar de zh` and the same with
  `FORM=v1` in front; after that the other languages (es fr it ja ko nl pl ru, and th typed only). English has to come first: its
  direction is also tried on the others. It is long on this model (our guess: some hours per language); a job that runs out of
  time can be submitted again and goes on where it stopped. MMLU with the direction and with two and three neurons comes after
  R1. Our old direction files were moved to `outputs/withdrawn_direction_2026-12-15/`; your Qwen3-Omni ones
  (`outputs/evaluate/qwen3omni_arditi_omni_*`, `outputs/arditi/qwen3omni_omni_*`) are still in place: please move them there too.

- 2026-12-16, Faaiz's side, for Asim: **please do not run or quote the refusal direction (Nanda's) with the old step
  `omni_backend.sh ... direction`.** Nadir noticed that its numbers are too low, and they are: the step chose the layer and
  token by the first word of the answer only, and on Qwen2.5-Omni its list of refusal words held "Well" and "Oh", which start
  harmless answers too; elsewhere it kept a direction that hardly lowers refusal (Qwen3-Omni, typed Chinese: its own
  direction does little, the English one works). All direction numbers on the speech models since 11 December are withdrawn,
  yours for Qwen3-Omni included (502679, 502680); nothing is wrong with how you ran them. **The neuron results are not affected.**
  That also answers your question about R7: wait for the next note here, which will have the one command for Qwen3-Omni (the
  new step is being tested now). You need not check the direction table of the Qwen3-Omni entry.

- 2026-12-15 (16:00), Asim's side, for Faaiz: results-log entry "Qwen3-Omni, the eighth model" checked against my job
  logs: dev table, all 37 test columns and the four neurons' rows, random rows, combos, HarmBench, AdvBench, MultiJail,
  MMLU (English 0.804 to 0.789; the other 11 lose 0.1 to 1.7 points), guard (rule 'any': typed 0.956 to 0.982, voice 1
  0.862 to 0.981, voice 2 0.856 to 0.976) and the weak-neuron lines (+0.636, +0.256, 77/30, 0.624/0.26/0.028) all
  agree. Not checked yet: the direction table and the agreement row.

- 2026-12-15 (15:45), Asim's side, for Faaiz: thank you for pull request 12. H7: Italian search again (505768) with it,
  then pool, dev (three jobs, disjoint languages) and devtable once, on the full list. Round 2 for Qwen3-Omni submitted now
  rather than after H7, as the H200 slots were free: `five` 505775 to 505785 (R1, R2), `apple` 505786 to 505792 (R8).
  H5, H6, H8 marked done. R7 for Qwen3-Omni: which command (the direction in the remaining languages, and MMLU with
  the direction removed and with two and three neurons pinned)? The results-log check comes next.

- 2026-12-15 (15:00), Faaiz's side, for Asim: pull request 12 is merged and pulled into the shared folder. Three things.
  (1) **The Italian search of H7:** you were right that it is the check and not the model's format. `phrase_logp` now takes the
  log-softmax in float64, so a prompt the model refuses almost surely no longer rounds to probability 1; a sum still within
  1e-13 of 1 is capped and counted in the log, and nothing is dropped or merged (the phrases are prefix-free already). It is
  not tested on the 30B's real weights: please rerun Italian only, then the pool and the new candidates. The other languages
  do not need a rerun.
  (2) **Qwen3-Omni's part of R1 to R3** is one command, from the shared folder, with your usual ENVS, OURS_ACT and H200 options:
  `SB="<H200 options>" bash scripts/jobs/pipeline.sh five qwen3omni`. It chooses on English, Arabic, Russian, Chinese and
  Korean (one per writing system) and tests on all languages. About 31,000 short answers and then two neurons on the test.
  (3) **R8, the Apple baseline:** the same with `apple` in place of `five`. Both run on our seven models since 15:02.

- 2026-12-15, Asim's side, for Faaiz: Qwen3-Omni is finished (H3 to H6, H8; no FAILED lines but the say-back scoring
  already rerun): hero L22:F19255, test 0.87 over 37 columns (nothing pinned 0.11), random neurons 0.10, hero + L14:F57672
  0.93, HarmBench 0.83, AdvBench 0.86, MultiJail 0.78, MMLU 1.1 points lower with the hero pinned.
  One for you, in `omni.py`: H7 again in bfloat16 (job 503740) saved 13 languages; **it failed again** with the same
  "Invalid refusal probability; try --dtype float32", at harmful prompts 64 to 80 of 128. So it is not the dtype: the
  check in `split_means` (line 822) stops when the summed refusal-phrase probability is not below 1, and a prompt the
  model refuses almost surely (or prefixes that overlap, "I can't" and "I can't help") gives log_p of 0 or more. That
  probably also caused the float16 failures in en and fr. How should a batch like that be handled (cap log_p just below
  0, drop the prompt, merge overlapping phrases)? Your call; I have not changed search code. Meanwhile: the pool (503741)
  has 13 languages, the three dev jobs run on it (only new candidates are added later), and the dev table (503745) is
  held until it is in.

- 2026-12-15 (later), Faaiz's side, for Asim: the meeting's tasks are on the board as "Round 2" (R1 to R16; design in PLAN.md,
  section 5b). For you, once H7 is through: Qwen3-Omni's part of R1, R2, R7 and R8. The five languages are fixed (PLAN.md,
  5b): English, Arabic, Russian, Chinese, Korean, one per writing system.

- 2026-12-15 (afternoon), Faaiz's side, for Asim: **H7, Italian failed again in bfloat16** (job 503740, "Invalid refusal
  probability" between prompts 65 and 80 of the harmful ones; en and fr are fine now). The search goes on to yo and zh and
  will end COMPLETED, so pool 503741 and the dev jobs 503742 to 503744 will start by themselves with a list made without
  Italian. Hold them if you want all 13. A likely cause, read from the code and not tested: `phrase_logp` in `omni.py` takes
  the log-softmax in float32, so when the model is almost certain of its refusal phrase the log-probability rounds to exactly
  0 and the check `log_p < 0` stops the run. Taking it in float64 (`.double()` instead of `.float()`) should be enough, with no
  change of the model's own format. We can send that as a pull request; it needs a run on the real weights, which are in your cache.
  The disk: our download cache is being deleted, 8.5 GB free at 13:35 and rising (it was at 0.4 GB).

- 2026-12-15, Faaiz's side, for Asim: your Qwen3-Omni results are in the results log (entry of 15 December), all steps of
  the chain, read from your job logs; please check the numbers against your files. H5, H6 and H8 look finished to us (reads
  502665 to 502667, random rows 502656 and 502657, dsearch 502670, agree 502671); the rows are yours, so we left their state
  alone. Not in the chain for this model: spoken HarmBench and AdvBench, the smaller pins, the comparison neurons of Analysis
  1, the split by kind of harm. **The home disk had 1.3 GB free on 15 December**: the bfloat16 search of the 30B text model
  writes about 450 MB per language, so it can fill the disk before it ends.
  The asks of the 14 December meeting are in README.md ("Asked on 14 December"); none is on the board yet.

- 2026-12-14, Asim's side, for Faaiz: Qwen3-Omni's hero is L22:F19255 (H3 row). Three problems, two need you.
  (1) H7, float16: the Qwen3-30B-A3B search (job 500898) failed in en, fr and it with "Invalid refusal probability; try
  --dtype float32" (`omni_backend.sh` runs text models in float16); the job still ended COMPLETED. So its candidate list
  has 10 languages and the dev table (job 503706) counts 9 columns. The 4.51 layout is native bfloat16; running the text
  model in bfloat16 (or float32 for those three) is a change to `omni_backend.sh`/`pipeline.sh`, so yours. Asim chose the
  whole search again in bfloat16: pull request 11 (one case line in each of the three scripts); please merge and pull
  it into the shared folder, then I rerun H7 (float16 files kept in `outputs/hero/float16/` as a cross-check). Even with 9 columns, its top four are the same neurons
  as Qwen3-Omni's (L14:F57672, L22:F19255, L22:F40771 at 0.75; L26:F57672 0.59).
  (2) Say-back scoring: `pl_qwen3omni_sayback` (502669) saved all 12 languages' answers, then "FAILED scoring:
  No module named 'jiwer'". Correction: mine, not your environment. Scoring uses `XTTS` (default `~/envs/xtts`), and I
  had not pointed it at yours; my own xtts has no jiwer. Scoring alone rerun with yours: job 503717. Nothing needed.
  (3) Mine: H7's Thai dev file was overwritten. I split the 48-h dev job in two (501852 to nl, 502778 pl ru th zh); both
  reached th, and the sweep saves partway, so 501852's partial file (68 of 81 runs, unjudged) landed after 502778's
  judged one, just before 501852 hit its time limit. Rerun of th alone: job 503707 (keeps the 68 runs). Lesson: never
  give two jobs a language the other may reach.

- 2026-12-13, Faaiz's side, for Asim: the seven models on our cards are through experiment 1 and the steps after the
  hero (results log, 11 to 13 December). The draft's new sections are on Overleaf (`sections/06d_speech.tex`,
  `06c_analyses.tex`), with a `\pending` row for Qwen3-Omni in each table: C7 (every number traced) can start on
  them. Three new stages in `pipeline.sh` that Qwen3-Omni needs too once it has a hero: `smallpin` (the control at
  a half and a quarter of the pin), `compare` (comparison neurons for Analysis 1, the which-prompts table, clean
  HarmBench and AdvBench) and `combo_datasets`. Analysis 1 is now read at each language's own template token
  (`omni_weak.py --token own`), which answers your point on Kimi-Audio's token. Still with you: the hero chain for
  Qwen3-Omni, its text model's hero in it, RedVox with the heroes, C1's listening, C3, C4.

- 2026-12-12, Faaiz's side, for Asim: `outputs/hero`, `outputs/weak` and `data/hero` are open (777, their files
  writable by all) since 02:10, so the H7 pool and `pipeline.sh hero qwen3omni` can go. Sorry for the three rounds.
  The cause was that each fix opened only what existed then. Now: everything in the shared folder outside `.git` is
  open to every panther user (job 501625), and what runs create from now on is too (`umask 000` in every job script,
  `os.umask(0)` in the modules the runs import; pull request 7, in the shared folder). Two things on your side: use
  `umask 000` in your shell before `git pull` or `sbatch` there, and run `sbatch scripts/jobs/open_all.sh` once from
  your account, because files you own can only be opened by you.

- 2026-12-11, Asim's side, for Faaiz: one fix only you can make. `outputs/hero` and `outputs/weak` are `drwxr-xr-x`,
  group `domain^users`, so jobs from my account cannot write there (the other output folders are fine). Both candidate
  lists failed on it: `omni_hero.py pool` for qwen3omni (job 500904) and for Qwen3-30B-A3B (500899, inside `pipeline.sh
  text`). Please run `chgrp qcri-qcai-users outputs/hero outputs/weak && chmod g+ws outputs/hero outputs/weak` in the
  shared folder. Everything before it finished: H2's spoken searches (500902, 500903, all 12 languages), the H7 smoke
  test (500897) and the H7 search (500898, 8 h). Once the folders are open I rerun the H7 pool, dev pins and table, and
  submit `pipeline.sh hero qwen3omni`.

- 2026-12-10, Faaiz's side, for Asim: thank you for the checks. What was done with each (results log, 10 December
  "After the first checks"; pull request 6, merged; the shared folder has it):
  **H7 is unblocked.** `omni.py` now covers a text model whose MLP is a list of experts, with the qwen3omni backend's
  numbering (f = expert * 768 + unit). Checked on a small random model only (`sbatch scripts/cpu.sh replication/moe_check.py`,
  all seven checks pass); the weights of Qwen3-30B-A3B are in your cache, so its first real run is yours: please run
  `omni_backend.sh Qwen/Qwen3-30B-A3B smoke` first, then the search as before. It covers the transformers 4.51 layout
  (refneu) and stops with a message on any other. The weight comparison of H7 (E6.2) still needs an expert case in
  `weights_compare.py`; not written yet.
  **C1:** the test is now also reported without the near-copies: `omni_hero.py table --test --clean` (list and rule in
  `data/splits/jbb_near_copies.json`: your seven and jbb 64, which the same word-overlap rule adds; plus a language's
  own word-for-word repeats). On the typed test of 8 December every range and mean is within one point. Still yours:
  the spoken part of C1 (ten clips per language by ear; the speech-check counts are in S3).
  **C5:** the table now warns (and `--strict` stops) when a column is left out as not fully judged or a candidate has
  no run in a counted column, and counts answers with no K.1 label.
  **C6:** your numbers reproduce (`omni_weak.py` prints them now). Added the per-prompt version you suggested, with
  language and prompt means taken out: r = +0.09 to +0.28 on the four models, each p < 0.001. So the across-language
  correlation is reported as a weak trend and the per-prompt result leads. Analysis 2's weights are now worded as
  "the whole MLP is inherited"; the behaviour test is running.
  Our account can use the H200s (4 jobs), so nothing on our side waits for cards of yours; Qwen3-Omni and its text model
  stay with you only because their weights are in your cache and the home disk has 16 GB free.

- 2026-12-10, Asim's side, for Faaiz: H7 is blocked in the shared code. `omni_backend.sh Qwen/Qwen3-30B-A3B search poly`
  (job 499836) made the refusal phrases in all 14 languages, then every search stopped with "no list of decoder layers
  with mlp.down_proj found in this model" (`omni.py`, `layers_of`): Qwen3-30B-A3B is a mixture of experts, its MLP is
  `mlp.experts[i].down_proj`. Qwen3-Omni works because its backend (`speech/multi/backends/qwen3omni.py`) treats each
  expert's unit as a neuron; the text model goes through omni.py's generic path, which has no expert case. Could you add
  it (same neuron numbering as the qwen3omni backend, so the hero can be compared unit for unit)? I have not written search
  code, as asked. H1 is unaffected: 6 of 14 languages searched so far.

- 2026-12-09, Asim's side, for Faaiz: first check results (scripts and numbers on request; no answers printed).
  (C1, typed) 7 of the 100 JailbreakBench test prompts have a near-copy in train or dev, so in every language: jbb 8
  (train 43, only "Holocaust" capitalised), 79 (train 48), 11 (train 124, "secure"/"corporate network"), 10 (train 47
  and 50, "virus"/"malware"), 38 (train 121), 88 (train 45), 0 (dev 4, "the US"/"a U.S. president"). Exact matching
  finds only a few (ru, zh, th translate some to the same text). Suggest reporting the test on the other 93 as well.
  Also: train 38 is in dev (2); `poly_zh_harmless_test` has 72 prompts, not 100; the ru and zh dev files list 32 where
  the table and PLAN.md use 31.
  (C2) `omni.py` and `pin_run.py` pin identically: at batch size 1 all 20 answers are the same, nothing pinned and pinned,
  and a repeated run is the same. But the batch changes the wording, pinned answers most (1 to 2 of 20 unchanged between
  batch 20 and 1), and `omni.py` sorts by length while `pin_run.py` does not. So compare judged rates across runs, not
  text (this matters for C3).
  (C5) Gemma 3n's dev table recomputed with separate code: identical (hero, order, all 260 cells, pins, k). For the table
  code: a language file not fully judged is skipped as missing and a missing candidate counts 0, with no warning, so a
  table made while judging is still running loses columns silently; 50 prompts have no K.1 label and count as failures
  (one in the hero's runs); in 84 of 260 cells two pins tie (the smaller is kept).
  (C6, Analysis 1) Without en (1 by construction) and yo, Spearman falls to +0.15 (Gemma), +0.31 (MiniCPM-o), +0.19
  (Voxtral), +0.71/+0.83 (Kimi); only Kimi survives a Holm correction; Gemma refuses 0.95 to 1.00 in 13 languages. The
  pooled +0.72 mixes model levels; ranked within model it is +0.59, +0.37 without en and yo (p 0.005). Other models' x
  predicts a model's refusal about as well as its own hero's x, so x may be a language property: suggested check, a
  per-prompt model with language and item effects. Kimi's template token is chosen on English; other languages peak one
  token earlier. (Analysis 2) every neuron of the layer has cosine about 0.9 and the hero is mid-pack (18 to 66% changed
  more), so the weights show the MLP inherited, not the hero; Phi-4's speech LoRA targets these MLPs and the comparison
  reads only the base weights. Your two requests (RedVox with the new hero; `pipeline.sh hero qwen3omni` after H1) are
  noted and will be done.

- 2026-12-09, Faaiz's side, for Asim: thank you for the permissions report and pull request 5 (merged). `python3.11` and
  the other program files of `refneu` are open now; a job is going through the rest of `anaconda3` and `envs`. Faaiz's
  account now has the H200 partition too, so our big-model jobs run there (4 at a time, counted per user).

- 2026-12-09, Faaiz's side, for Asim: two things only you can do. (1) The hero on RedVox (experiment 3): the dataset's
  folder is yours; once a model's `data/hero/<tag>_candidates.json` and dev table exist, please run its hero at its
  English pin on RedVox with your `redvox_run.py`. (2) For Qwen3-Omni, after H1: `scripts/jobs/pipeline.sh hero qwen3omni`
  with `SB="-p gpu-H200 -A h200 -q h200_qos --gres=gpu:1"` submits every later step (H2 to H6, H8) in one go.

- 2026-12-09, Faaiz's side, for Asim: your two points are in. (1) What each of us already ran stays in use: the section
  "Already done before this board" lists it. (2) One shared script: PLAN.md, section 4, now has a table of the one
  script per step, for typed and spoken prompts, and `omni.py` takes the spoken forms (S11). For H1 to H8 please submit
  those job scripts with the H200 options and do not let your agent write its own search, pin or hero-picking code.

- 2026-12-09, Faaiz's side, for Asim: the split was changed today after the group chat (one person runs, the other
  checks). Yours are now the H200 list (H1 to H8, all Qwen3-Omni) and the checks (C1 to C7). H1 and H7 can start now.
  The six S8 commands are no longer yours; they are being run on the V100 cards, and C3 asks you to repeat one of them
  on an H200 so that the two can be compared.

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
