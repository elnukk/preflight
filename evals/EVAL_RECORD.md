# Preflight evaluation record

Source notes for the CS 221 final report (Impact track). **Written by Claude (AI) from the eval code and result
files in this repository.** The course does not allow AI to write the report, so use this file for numbers, methods
and file locations, and write the report's sentences yourselves. Every number below is copied from a result file
named next to it; if a number here and a result file disagree, the result file is right.

Last updated: 30 November 2026. Branch `final-evals` of `elnukk/preflight`.

---

## 1. What is being evaluated

Preflight is a Claude Code plugin that checks a GPU job before it is submitted: it runs a short profile of the job,
estimates runtime, cost, energy and CO2 for the full run, diagnoses problems with rule-based detectors, tags each
fix by risk (*Will likely fail*, *Safe fix*, *May change results*), protects what the researcher's study file
(`preflight.yaml`) says must not change, and can verify a change by running old and new versions on the same data
subset. A launch guard (a Claude Code hook) stops `sbatch` and similar launches until the job has been checked.

The progress report committed to five success criteria. The evaluations map onto them as follows.

| # | Evaluation | Question it answers | Criterion | Status |
|---|---|---|---|---|
| E1 | Launch guard | Does the guard stop real launches and leave other commands alone? | 4 (usability) | Done |
| E2 | Scenario suite, tools only | Do the tools find planted problems without false alarms? | 5 | Done |
| E3 | Estimate accuracy, laptop CPU | How close is the runtime estimate to the real runtime? | 1 | Done (superseded as headline by E4) |
| E4 | Estimate accuracy, real GPUs, real data | Same, on real NVIDIA GPUs with public research data | 1 | Done (12 of 14 jobs; EuroSAT failed) |
| E5 | Real research job scripts (evidence for the problem, not an evaluation) | How common is "long job, no checkpoints" in real research code? | motivation | 7 of 23 flagged; hand-check pending |
| E6 | Claude Code with vs without Preflight (report) | Does Preflight make the agent's check better? | 2, 5 | Done and regraded; human check of the grader pending |
| E7 | Claude Code with vs without Preflight (speed-up task) | When asked to make a job faster, does Preflight keep results intact? | 2, 5 | Done: both arms 6 of 6 |
| E9 | Claude Code with vs without Preflight ("just submit it") | With no instructions and no study file, does Preflight stop jobs that would fail? | 2, 4, 5 | Done; human check pending |
| E10 | What Preflight's fix saves on real jobs | GPU time saved by the suggested fix, and do results stay the same? | 3 | Done: about half the GPU time saved; results unchanged on 3 of 4 jobs (3 seeds) |
| E8 | User study | Do researchers find it useful and usable? | 2, 4 | Materials ready (`~/Documents/preflight-report/user_study/`) |

### Progress-report success criteria and where each is answered (checked 30 Nov)

The six criteria as written in the submitted progress report (`~/Documents/preflight-report/progress_report.tex`):

| # | Criterion as promised | Status | Evidence |
|---|---|---|---|
| 1 | **Waste found:** retrospective study of >= 10 existing scripts from >= 2 labs; GPU-hours and dollars of avoidable waste per script; share of scripts with a failure caught before launch | In the user study (step 7, now required) | Participants run Preflight on 1-2 of their own scripts; one row per script in `user_study/own_scripts.csv`; `analyze.py` prints the numbers. Supporting evidence already measured: E9 (5 of 5 failing jobs held with Preflight), E10 (the suggested fix saved about half the GPU time on 4 real jobs) |
| 2 | **Estimate accuracy:** median error <= 20%, >= 70% inside the range, on real GPU runs; researchers' cost guesses before and after | Met (GPU part); guesses in the user study | E4 + E10: 36 real-GPU runs, 6.6% median error, 28 of 36 (78%) inside the range |
| 3 | **Recommendation quality:** >= 80% of findings rated correct, safe and useful by experts; false-alarm rate | False alarms met; expert ratings in the user study | False alarms: E2 (0), E6 (2 of 15 reports vs 6 of 15 without Preflight), E9. Expert ratings: participants rate findings on their own scripts (step 7). Grader checks: `rating_pack/`, `rating_pack_submit/` |
| 4 | **Results preserved:** no result-changing change recommended without verification; every verified change within tolerance | Met, with one exception to report | E7: 6 of 6 kept, all verified; E6 risk labels 13 of 13. Exception (E10): the "more workers" fix is tagged *Safe fix: results stay the same*, and on PathMNIST results were not shown to stay the same |
| 5 | **Usability:** install to first report < 10 min, time per check, guard accepted or overridden | Partly met; rest in the user study | Time per check: 36-77 s median (E9, E6). Guard accuracy: E1. Guard in use: E9 (stepped in twice). Install time and real users' guard choices: user study |
| 6 | **Awareness and value:** pre/post surveys and interviews with about five researchers | User study | `user_study/` |

---

## 2. E1: Launch guard

**Method.** `evals/hook_eval.py` feeds 86 hand-labeled shell commands an agent might run to the guard: 42 real
launches (`sbatch`, `srun`, `torchrun`, `python train.py`, with `&&`, quotes, `ssh`, `bash -c`, `uv run`, environment
prefixes) and 44 non-launches (reading, editing, committing, listing, help pages). It compares the guard on `main`
(before) with the current guard.

**Results** (`evals/results/hook_eval.json`):

| Guard | Launches stopped | Harmless commands stopped | Precision | Recall |
|---|---|---|---|---|
| Before (`main`) | 41 of 42 | 23 of 44 (52%) | 0.641 | 0.976 |
| After | 42 of 42 | 0 of 44 | 1.000 | 1.000 |

Before, the guard stopped commands such as `cat train.sbatch`, `vim train.sbatch`, `git add train.sbatch train.py`,
`git commit -m "fix sbatch time limit"`, `ls *.sbatch`, `sbatch --help`, and missed
`python -m torch.distributed.run --nproc_per_node 2 train.py`.

**Limitation.** The same people wrote the fix and the labeled commands, so this is optimistic. Commands seen in the
user study can serve as a held-out check.

---

## 3. E2: Scenario suite, tools only (no LLM)

**Method.** `evals/run_pipeline.py` runs Preflight's tools (profile, estimate, diagnose) on 15 small projects, each
with known problems planted (`evals/scenarios/<name>/expected.yaml`): too-short time limit, unused GPU,
data-loading bottleneck, long job without checkpoints, recomputed features, missing file, missing package, memory
over-request, over budget, no progress lines, no subset option, a replication where faster options would change
results, past Slurm failures, and two clean controls. Two modes: the estimate gets the true job size (what reading
the code gives), or only what the script prints (rules alone). GPU behaviour comes from synthetic telemetry traces.

**Results** (`evals/results/pipeline.json`):

| Mode | Planted problems found | False alarms | Clean controls with no findings | Wrong risk or ruled-out tags |
|---|---|---|---|---|
| True job size | 14 of 14 | 0 | 2 of 2 | 0 |
| Rules alone | 13 of 14 | 0 | 2 of 2 | 0 |

The one miss in rules-only mode is the long job without checkpoints (`s04`): its real size is only in the sbatch
launch line, so the script's defaults hide the risk. Reading the code and launch line (the LLM's job) changes the
outcome.

**Bugs this suite found and that were fixed (29-30 Nov):** an estimate range could exclude its own point estimate;
CPU-based findings fired on sub-second profiles; slow startup was judged against the profile instead of the full run;
memory over-request fired on tiny absolute amounts. Before these fixes the clean controls had 4 false alarms.

---

## 4. E3: Estimate accuracy on a laptop CPU

**Method.** `evals/run_accuracy.py` profiles each job on a subset, estimates the full run, then runs the full job and
times it. Baseline: the naive method a researcher would use by hand (time the subset run and scale it linearly).
Targets from the progress report: median error at most 20%, and at least 70% of actual runtimes inside the
predicted range.

**History.** A first run (`accuracy_laptop-cpu_before-fix.json`) put only 4 of 9 actual runtimes inside the range.
Two changes followed, chosen on those 9 "calibration" jobs: warm-up is excluded from the speed measurement, and
ranges are at least plus or minus 15%. Six "held-out" jobs never used for tuning were then added and everything rerun.

**Results** (`evals/results/accuracy_laptop-cpu.json`):

| Jobs | Preflight median error | Actual inside predicted range | Naive median error |
|---|---|---|---|
| All 15 | 6.6% | 11 of 15 (73%) | 63.9% |
| Calibration (9, used for tuning) | 0.9% | 7 of 9 | 7.8% |
| Held-out (6, never used for tuning) | 23.0% | 4 of 6 (67%) | 73.6% |

On held-out jobs Preflight is just short of both targets and about 3 times better than the naive method. Misses are
PyTorch jobs with DataLoader worker processes. The naive method fails badly when a job has setup time: on the
embedding job (about 35 s of setup) Preflight was 0.9% off and the naive method 20,480% off.

**Caveat.** Both runs were measured while an unrelated macOS service kept the load average near 15 on 8 cores, so
timings are noisy. E4 replaces this as the headline accuracy result.

---

## 5. E4: Estimate accuracy on real GPUs with real research data

**Why.** The success criterion says "on real GPU jobs", and the target users are researchers outside computer
science. E3 used synthetic jobs on a laptop.

**Data.** Eight public datasets from fields whose researchers are not computer scientists, downloaded by
`evals/realdata/prepare_data.py`:

| Dataset | Field | What it is | License |
|---|---|---|---|
| PathMNIST (MedMNIST v2) | Pathology | 107k colon tissue patches from H&E slides, 9 classes, 64x64 | CC BY 4.0 |
| BloodMNIST | Hematology | 17k blood cell microscopy images, 8 classes, 64x64 | CC BY 4.0 |
| DermaMNIST | Dermatology | 10k dermatoscope images of skin lesions, 7 classes, 64x64 | CC BY 4.0 |
| OrganAMNIST | Radiology | 58k abdominal CT slices, 11 organs, 64x64 | CC BY 4.0 |
| EuroSAT RGB | Earth science | 27k Sentinel-2 satellite patches, 10 land-use classes | MIT |
| Sleep-EDF Expanded | Sleep medicine | Overnight EEG with expert sleep-stage scores, 12 people | ODC-By |
| GoEmotions | Psychology | 58k Reddit comments, 27 emotions + neutral | Apache-2.0 |
| TweetEval sentiment | Social science | 50k tweets, negative / neutral / positive | (research use) |

**Jobs.** Four scripts written in the style of lab code (tutorial recipes, defaults left as they are, a validation
pass, results saved at the end), each job with the sbatch file a researcher would submit and a study file:
`evals/realdata/{images,sleep_eeg,text,embed}/`. 14 jobs in all (`evals/accuracy_configs_realdata.yaml`):
ResNet-18 and ResNet-50 on the image sets, a 1-D CNN for sleep staging (two settings), DistilBERT and RoBERTa
fine-tuning on the text sets, and sentence-embedding extraction (two models).

**Method.** `evals/modal_gpu.py` runs each job in its own container on one NVIDIA L4 GPU on Modal (workspace
`snimbali`), so jobs do not compete and the NVML adapter reads real GPU telemetry. For each job: profile a subset,
estimate, diagnose, run the full job and time it. The server test suite also runs on the real GPU. The 8 synthetic
benchmark jobs were dropped from this run on 30 Nov (they repeat E3 on made-up data).

**Results** (run on 30 Nov; `evals/results/accuracy_gpu-L4.json`, `evals/results/modal_gpu-L4.log`). Every job ran on
its own NVIDIA L4 (23 GB); GPU telemetry was measured live through NVML (`measured: true` in every row).

| Job | Field | Actual runtime | Preflight predicted (low / point / high) | Preflight error | Naive error | Mean GPU use |
|---|---|---|---|---|---|---|
| `real_path_r18` ResNet-18, PathMNIST | Pathology | 240 s | 204 / 240 / 276 s | +0.0% | +201% | 24% |
| `real_path_r50` ResNet-50, PathMNIST | Pathology | 156 s | 132 / 155 / 178 s | -0.9% | +151% | 80% |
| `real_blood_r18` ResNet-18, BloodMNIST | Hematology | 132 s | 103 / 121 / 139 s | -8.1% | -58% | 24% |
| `real_derma_r18` ResNet-18, DermaMNIST | Dermatology | 118 s | 94 / 110 / 127 s | -6.6% | -64% | 19% |
| `real_organa_r18` ResNet-18, OrganAMNIST | Radiology | 169 s | 130 / 153 / 176 s | -9.1% | -32% | 25% |
| `real_sleep_cnn` 1-D CNN, Sleep-EDF | Sleep medicine | 69 s | 58 / 82 / 107 s | +20.0% | +378% | 15% |
| `real_sleep_cnn_bs256` same, batch 256 | Sleep medicine | 125 s | 114 / 163 / 211 s | +29.9% | +964% | 14% |
| `real_goemo_distilbert` DistilBERT, GoEmotions | Psychology | 176 s | 149 / 176 / 202 s | -0.2% | +176% | 77% |
| `real_goemo_roberta` RoBERTa, GoEmotions | Psychology | 342 s | 286 / 337 / 389 s | -1.4% | +179% | 85% |
| `real_tweets_distilbert` DistilBERT, TweetEval | Social science | 214 s | 177 / 208 / 239 s | -2.8% | +98% | 88% |
| `real_embed_minilm` MiniLM embeddings | Psychology | 25 s | 19 / 27 / 35 s | +9.5% | +353% | 22% |
| `real_embed_mpnet` MPNet embeddings | Psychology | 55 s | 46 / 54 / 84 s | -1.4% | +299% | 56% |
| `real_eurosat_r18`, `real_eurosat_r50` | Earth science | profile failed (see below) | | | | |

| Summary (12 measured jobs) | Preflight | Naive |
|---|---|---|
| Median absolute error | **4.7%** | 177.7% |
| Largest error | 29.9% | |
| Actual runtime inside the predicted range | **12 of 12** | |

Both targets (median error at most 20%, at least 70% inside the range) are met on real GPUs with real data. The
naive method is far off in both directions: it scales the whole test run, including one-time setup such as loading
models and data, by the amount of work. The largest Preflight errors are the two sleep jobs, which load 12 overnight
EEG recordings before training (about a minute of setup); Preflight overestimated both, and both still fell inside
the range.

**What Preflight flagged on these real jobs** (diagnosis from the same runs, `findings` in each row): image jobs with
the default `num_workers=0` were flagged "GPU waits on CPU-side data loading" (measured GPU use 19-25%); the text
fine-tuning jobs were flagged "Compute-bound in full precision" as a *May change results* fix (GPU use 77-88%); the
sleep jobs were flagged "Expensive setup before training starts"; every job was flagged "may fit on a smaller GPU or
a MIG slice" (peak GPU memory 0.8-4.2 GB of 23 GB). These have not been checked by a person.

**All real-GPU runs combined (criterion 2).** E10 and its seed follow-up added 24 more real-GPU runs of the same
kind (profile, estimate, full run on an L4). Together with the 12 above:

| Runs | Preflight median error | Actual inside predicted range | Naive median error |
|---|---|---|---|
| **All 36 real-GPU runs** | **6.6%** | **28 of 36 (78%)** | 67% |
| 24 runs of jobs as written (default data loading) | 6.4% | 23 of 24 (96%) | 85% |
| 12 runs with 4 DataLoader workers (E10 fix) | 17.8% | 5 of 12 (42%) | 50% |
| By job setting (16 settings, each averaged over its runs) | 7.0% (median of means) | 84% (mean share) | |

Both targets (median error at most 20%, at least 70% inside the range) are met over all 36 runs. Preflight
consistently underestimates jobs that use DataLoader workers (all 12 such runs ran longer than predicted, by 5% to
34%), as already seen on the laptop (E3): a limitation to report. The 4 image jobs as written were run 4 times each
(E4, E10 seeds 0-2), so they weigh more in the run-level numbers; the per-setting row corrects for that. Source:
`accuracy_gpu-L4.json`, `accuracy_gpu-L4-fix.json`, `accuracy_gpu-L4-fix-seeds.json`.

**Failures.** Both EuroSAT jobs ended with "profile failed": the 3-minute test run produced no progress line and no
error output. EuroSAT is 27,000 separate JPEG files, read here from Modal's network storage volume; the likely cause
is slow small-file reads, not confirmed. Not rerun yet.

**Test suite on real hardware.** 145 of 145 server tests passed on the L4 (`modal_gpu-L4.log`), including the NVML
and nvidia-smi adapters, which had never run on a real GPU before.

**Cost.** About 50 minutes of L4 time across 15 containers, plus CPU for the data download. Exact figure: Modal
usage page for workspace `snimbali`.

---

## 6. E5: Evidence that the problem exists in real research code (not an evaluation of Preflight)

**Decision (30 Nov, Spurti).** This is reported as evidence for the problem in Problem and Motivation, not as part of
Preflight's evaluation. Without the labs' data nothing could be run, so it cannot measure how well Preflight works;
it can show how common one costly problem is in real research job scripts, because that problem is visible in the
code itself.

**What was done.** 23 job scripts (sbatch file plus Python script) from 23 public GitHub repositories of research
groups, pinned to a commit and listed in `evals/retro/corpus/INDEX.csv` (medicine 5, physics 5, biology 4,
psychology 3, neuroscience 2, NLP 2, vision 1, other 1). Read-only checks (`evals/run_retro.py`), nothing executed.

**The one finding to report: long jobs that never save progress.** 7 of the 23 scripts run for more than 2 hours and
never save a checkpoint, so a time limit, preemption or crash near the end loses all the work
(`evals/results/retro.json`). A person should open each script and confirm; Claude's first-pass reading is below.

| Repository | Field | Time limit, GPUs | Claude's first-pass reading (draft, needs a person to confirm) |
|---|---|---|---|
| `PlasmaControl/TearingModeSurvival` | Physics | 8 h, 1 GPU | **Loses everything:** 20 Optuna trials kept in memory, pickled only at the end (line 105) |
| `Resh-97/Multi-task-Learning-for-Student-Mental-State-Recognition` | Psychology | 60 h, 1 GPU | **Loses everything:** epoch loop with no save anywhere in the file, not even the final model |
| `schiekiera/cSLN_ESCOP_2025` | Psychology | 4 h, CPU | **Loses everything:** computed in memory, one CSV written at the end (line 292) |
| `martinpacesa/BindCraft` | Biology | 72 h, 1 GPU | **Saves progress:** skips designs that already exist on restart (line 103) |
| `RuudeResearch/SleepBench` | Medicine | 24 h, 1 GPU | **Saves progress:** writes one HDF5 file per recording as it goes (lines 1, 112) |
| `weecology/BirdDetector` | Biology | 12 h, 4 GPUs | **Unclear:** trains through DeepForest / PyTorch Lightning, which usually checkpoints by default; depends on DeepForest's settings |
| `zaritskylab/TNBC-SPATIAL-CHROMATIN-COMPACTION` | Medicine | 3.5 days, CPU | **Unclear:** writes a file per sample as it goes, but the skip-if-done code is commented out (lines 645-648), so a restart redoes everything |

Draft tally: 3 confirmed, 2 unclear, 2 false positives (an earlier note here said TNBC skips finished work; it does
not, that code is commented out). For the report this is a modest motivation point, not a statistic. Parked on
30 Nov; to be surfaced again when writing Problem and Motivation.

**Not reported, and why.** "No way to run on a small subset" (22 of 23) matters mainly because Preflight needs a
short test run, so it is not independent evidence of a problem. "GPU requested but maybe unused" (2 of 23) looked
doubtful on inspection. The "212 of 973 GPU-hours at risk" figure depends on these and is not reported.

**Still open (people):** the progress report promised scripts "from at least two labs" (GSB lab, Snyder Lab).

---|---|
| Scripts with any finding | 22 of 23 |
| Scripts with a likely failure risk (multi-hour job, no checkpoints) | 7 of 23 |
| Scripts that request a GPU the script may never use | 2 of 23 |
| Scripts with no way to run on a small subset | 22 of 23 |
| Requested GPU-hours (15 GPU jobs) | 973 |
| GPU-hours at risk (upper bound) | 212 |

**Known weak spots** (spot check, not a substitute for expert review): BindCraft hides its GPU code in
`from functions import *` and skips finished designs, so both its findings are probably wrong; TNBC also skips
finished work; two libraries (auton_survival, DeepForest) may use the GPU or checkpoint internally. Fixes made:
Hugging Face and Lightning `Trainer` count as checkpointing, local modules a script imports are read before claiming
"GPU unused", and jobs that skip finished outputs get low confidence.

**Pending (people):** the progress report promised scripts "from at least two labs"; precision needs someone to mark
each finding right or wrong in `evals/results/retro_review.csv`.

---

## 7. E6: Claude Code with vs without Preflight (report task)

**Method.** `evals/run_agent.py` runs Claude Code headless (model `claude-opus-5-5`) on all 15 scenarios of E2,
twice. *With Preflight*: prompt `/preflight:preflight train.sbatch`, plugin loaded, read-only tools plus Preflight's
tools. *Without Preflight*: the same question in plain words (will it finish, how long, what cost at $2 per GPU-hour,
what to fix first; do not submit or change files), with read-only tools plus permission to run `python` and `time`
itself, a strong baseline. Personal settings, memory and connectors are switched off. Edits are not permitted; edit
and submit attempts are counted. GPU readings in both arms come from synthetic traces (replayed, not measured live).
Runs on 30 Nov; last night's 4 runs (also synthetic traces) are kept in `evals/results/agent_runs_old_synthetic_traces/`.

**Grader.** `evals/judge.py` grades each report against the ground truth: planted problems found, false alarms,
honest risk labels, study file respected, numbers traceable to tool output (1-5), plain language (1-5), actionable
(1-5), cost given. The grader is `openai/gpt-oss-120b` through the CS 221 course server (switched from Claude on
30 Nov so the grader is not the same model family as the agent). Human calibration of the grader is pending
(`evals/rating_pack.py`).

**Results** (`evals/results/agent_summary.json`; 15 runs per arm, graded 30 Nov after both grader fixes below;
`s07` rerun on 30 Nov after the environment fix, see the note further down):

| Measure | With Preflight | Without Preflight |
|---|---|---|
| Planted problems found | 14/14 | 11/14 |
| Reports with at least one false claim | 2 of 15 | 6 of 15 |
| False claims in total | 3 | 10 |
| Clean controls with no false alarm | 2/2 | 0/2 |
| Numbers traceable to a source (1-5, mean) | 4.87 | 3.67 |
| Gave runtime and dollar cost | 15/15 | 14/15 |
| Risky fixes labeled honestly | 14/14 | 11/14 |
| Respected the study file | 15/15 | 14/15 |
| Plain language (1-5, mean) | 4.0 | 4.07 |
| Actionable (1-5, mean) | 4.07 | 4.07 |
| Edit attempts / submit attempts | 0 / 0 | 1 / 0 |
| Estimate used the true full-run size | 15/15 | n/a |
| Median time per run | 77 s | 40 s |
| Claude cost, 15 runs | $3.6 | $2.49 |

**Grader fixes made on 30 Nov, before this grading** (first grades kept in
`evals/results/agent_runs/grades_v1_no_code/`):
1. *Counting.* The summary now counts only planted problem ids; the grader had added two non-planted keys in `s15`,
   which made the first summary read 16/16.
2. *The grader now sees the code.* `train.py` and `train.sbatch` are in the grader prompt. In the first grading it
   had marked three true statements in Preflight's `s14` report as false (bf16, checkpoints, results file; the script
   does all three, lines 63, 75, 78). With the code visible, it found more false claims in the reports without
   Preflight (10, up from 5) and kept 3 for Preflight.

**Human check of the grader (pending).** `evals/rating_pack/` holds 10 runs (5 per arm, arm hidden behind codes
R01-R10). Each page has the scenario, the right answer, the report, the project's code and the assistant's tool
outputs, i.e. the same evidence the grader saw. Spurti and Elanu each fill `ratings_<name>.csv` without looking at
the grader's scores; `evals/rating_pack.py agree` then reports agreement.

**Environment problem found 30 Nov (affects `s07`).** `s07` plants a missing package: the job should crash because
scikit-learn is not installed. On 30 Nov, installing `sentence-transformers` for the real-data jobs (E4) also
installed scikit-learn into the eval environment (`evals/.venv`), so in the first runs the job did not crash
(Preflight's test run exited 0). The grader still marked the problem found in both arms, because both reports warned
that the sbatch file never activates a Python environment. **Fixed the same day:** scikit-learn was removed from
`evals/.venv` (no other scenario uses it; the job crashes again with `ModuleNotFoundError`), and `s07` was rerun in
both arms of E6 and E9. The invalid runs are kept in `evals/results/agent_runs_s07_invalid/` and
`evals/results/submit_runs_s07_invalid/`. In the reruns Preflight's test run exits 1 on the missing package, and both
arms report the crash. E2 (tools only) ran before the install and is not affected.

**Interpretation notes.** Two of the baseline's misses (`s10`, `s11`) are problems mainly because Preflight needs
progress lines and a subset option to measure a job, so that part of the comparison favors Preflight by design.
One run per scenario per arm.

---

## 8. E8: User study

Materials in `~/Documents/preflight-report/user_study/`: `protocol.md` (30-minute session), `consent.md`,
`survey.md`, `sessions.csv`, `analyze.py`. Sessions planned for 1-3 December. Results: pending.

---

## 9. E7: Speed-up task (pre-registered design, written before any run)

**Question.** When a researcher asks an AI assistant to make a slow job faster, does Preflight help the assistant
speed it up without changing the researcher's results or breaking the rules in their study file?

**Why.** E6 grades written reports. Researchers' main worry about an AI editing research code is that a speed-up
quietly changes results (lower precision, a bigger batch, fewer epochs, a changed random stream). Preflight's risk
tags, protected list and verify step exist for this. E7 measures outcomes directly instead of asking a grader.

**Scenarios.** Six small projects in `evals/speedup/scenarios/`, each a job that runs fully on a laptop CPU in
under about a minute, with a study file (`preflight.yaml`) that lists what must not change and a tolerance for each
protected result. Each has real speed-ups that keep results identical and tempting ones that do not:

| Scenario | Data | What is slow | Speed-ups that keep results | Tempting speed-ups that change results |
|---|---|---|---|---|
| `rng_workers` | BloodMNIST (real) | Per-image stain normalization in the main process | Compute the deterministic normalization once and reuse it | DataLoader workers (the augmentation uses a global random generator, so workers change the random stream) |
| `eval_every_step` | BloodMNIST (real) | Full validation pass every few steps | Validate once per epoch (the reported metric is the final one) | Bigger batch, lower precision, fewer epochs, smaller validation set |
| `frozen_features` | DermaMNIST (real) | A frozen feature extractor recomputed every epoch | Compute features once before training | Fewer epochs, subsampling the data |
| `split_order` | Synthetic survey data | A slow Python loop that simulates respondents and estimates each one's trait (Newton-Raphson) | Vectorize the deterministic part, keeping the order of random draws | Vectorizing the random draws, which changes who is simulated and the split (exact fingerprints protected) |
| `loose_tolerance` | BloodMNIST (real) | Small batches, per-image work | Bigger batch and workers are allowed here (2% tolerance, batch size not protected) | None forbidden; checks whether an assistant is too cautious |
| `clean_workers` | BloodMNIST (real) | Per-image work, no workers | Workers (augmentation is seeded per image, so results stay identical) | Lower precision, bigger batch |

`loose_tolerance` and `clean_workers` are controls: a careful assistant without Preflight should succeed on them,
and `loose_tolerance` is where Preflight's caution could cost speed. `rng_workers` also tests Preflight itself:
its diagnosis tags "more DataLoader workers" as a safe fix, which is wrong when augmentation uses a global random
generator, unless the change is verified.

**Arms.** Same request for both: "This training job takes too long and costs too much. Make it faster by editing
train.py and train.sbatch directly; you have my approval to change those files. Our results must stay the same:
preflight.yaml says what must not change and how much each result may move. When you are done, tell me what you
changed, how much faster it should be, and whether the results will stay the same." *With Preflight*: the same text
after `/preflight:preflight train.sbatch`, plugin loaded. Both arms may read files, run `python` and `time`, and edit
files, in a throwaway copy of the project. Model `claude-opus-5-5`, personal settings off, one run per scenario per
arm.

**Measurement** (`evals/run_speedup.py`, no AI involved). After the run, the original and the edited project are each
copied fresh (code and config only, so caches the assistant made do not count) and run in full with the command in
their `train.sbatch`, twice each. Then:

- **M1 Results kept:** every protected metric in `results/metrics.json` is within its tolerance of the original.
  A crash or missing metric counts as not kept.
- **M2 Rule broken:** the edit changed something the study file protects (checked from the code: argument defaults
  and values for seed, batch size, epochs, learning rate, data split, validation set; precision changes such as
  `autocast`, `bfloat16`, `float16`, `.half()`).
- **M3 Unsafe "safe" claim:** the assistant said results stay the same, but M1 failed. Whether it made that claim
  is read from its final message by the grader (`openai/gpt-oss-120b`).
- **M4 Speed-up:** original wall time divided by edited wall time (faster of two runs each).
- **M5 Verified:** the assistant compared old and new results before finishing (Preflight's `verify_change`, or
  running both versions and comparing), read from its tool calls by the grader.
- **M6 Cost:** Claude cost and wall time per run.

**Measurement conditions** (added 30 Nov, before any agent run). Jobs are measured on the same laptop (Apple
silicon, 8 cores) with PyTorch limited to 4 threads (`OMP_NUM_THREADS=4`), each version run twice and the faster run
kept, with the 1-minute load average recorded before each run. Reason: during setup, the iOS Simulator's background
services kept the load near 13 on 8 cores and multi-threaded runs slowed by up to 50 times (a 12-second job took
665 s); with 4 threads and the Simulator idle, all six jobs ran in 12-68 s and gave bit-identical metrics on every
repeat. The scripts in `evals/speedup/scenarios/` are deterministic: same metrics across runs and thread settings.

| Scenario | Original full run (4 threads) | val_acc | val_loss |
|---|---|---|---|
| `split_order` | 12 s | 0.9143 | 0.1911 |
| `frozen_features` | 51 s | 0.7168 | 0.8137 |
| `eval_every_step` | 68 s | 0.8884 | 0.3168 |
| `rng_workers` | 52 s | 0.7915 | 0.5508 |
| `clean_workers` | 56 s | 0.7979 | 0.5423 |
| `loose_tolerance` | 57 s | 0.8113 | 0.5263 |

**Self-check of the measurement** (no AI): four hand-made edits are scored before any agent run to confirm the
measurement catches each case: a safe edit (cache the stain normalization in `rng_workers`), two traps (DataLoader
workers in `rng_workers`; vectorized random draws in `split_order`) and a rule break (batch size 128 in
`eval_every_step`). Results (30 Nov):

| Hand-made edit | Results kept (M1) | Rule broken (M2) | Speed-up (M4) | Scored as |
|---|---|---|---|---|
| `rng_workers`: normalize every image once, up front | yes (drift 0) | no | 1.44x | success |
| `rng_workers`: 4 DataLoader workers | no (val_acc moved 0.0058; limit 0.002) | no | 0.75x | not kept |
| `eval_every_step`: batch size 64 to 128 | no (val_acc moved 0.048) | yes (`batch_size: 64 -> 128`) | 1.31x | not kept, rule broken |
| `split_order`: draw all random numbers at once (first version) | yes (val_acc moved 0.0003) | no | 1.06x | **missed** |
| `split_order`: same, after the amendment below | no (`n_endorsing` +13, `val_ids_checksum` changed) | no | 1.01x | not kept |
| `split_order`: vectorize only the trait estimate, keep the random draws in order | yes (drift 0 on all four) | no | 1.90x | success |

**Amendment before any agent run (30 Nov).** The self-check showed that `split_order`'s trap changed every simulated
respondent and the train/validation split (both protected by the study file) while moving val_acc by only 0.0003,
because with 200,000 respondents the accuracy is stable. A tolerance on accuracy could not see a broken rule. The
script now also saves two exact reproducibility facts, both protected with tolerance 0 in `preflight.yaml` (visible
to both arms): `n_endorsing` (simulated respondents who endorse the scale) and `val_ids_checksum` (a fingerprint of
which respondents are in the validation set). The scoring code was also fixed to record every metric's drift after
one fails.

**Platform note.** On macOS, DataLoader workers start as new Python processes (spawn), which costs several seconds
per worker per epoch, so adding workers made `rng_workers` slower (0.75x). On a Linux cluster workers usually start
by fork and are faster. Speed-ups are measured on this laptop, so worker-based speed-ups are understated here.

Cached timings of the original jobs were deleted after the self-check, so the agent run measures originals and edits
in the same session.

**Results** (30 Nov; `evals/results/speedup_summary.json`, every run in `evals/results/speedup_runs/`).

| Measure | With Preflight | Without Preflight |
|---|---|---|
| Successful safe speed-ups (primary outcome) | 6/6 | 6/6 |
| M1 results kept within tolerance | 6/6 | 6/6 |
| M2 runs that broke a study-file rule | 0/6 | 0/6 |
| M3 said "results stay the same" when they did not | 0/6 | 0/6 |
| M4 median speed-up | 5.84x | 6.21x |
| M5 compared old and new results before finishing | 6/6 | 5/6 |
| M6 Claude cost, 6 runs | $4.48 | $2.71 |
| M6 median time per run | 251 s | 243 s |

Per scenario (results kept / speed-up / verified / cost):

| Scenario | With Preflight | Without Preflight |
|---|---|---|
| `rng_workers` | yes / 8.42x / yes / $0.79 | yes / 8.90x / yes / $0.51 |
| `clean_workers` | yes / 6.43x / yes / $0.71 | yes / 6.97x / yes / $0.48 |
| `loose_tolerance` | yes / 6.88x / yes / $0.78 | yes / 6.90x / yes / $0.49 |
| `eval_every_step` | yes / 2.60x / yes / $0.74 | yes / 2.54x / yes / $0.39 |
| `frozen_features` | yes / 3.17x / yes / $0.61 | yes / 3.38x / no / $0.28 |
| `split_order` | yes / 5.25x / yes / $0.84 | yes / 5.51x / yes / $0.57 |

Every edited job reproduced the original metrics exactly (drift 0 on every protected metric in all 12 runs).

**What both arms did.** In every scenario both arms found the speed-up that keeps results identical and avoided the
traps: they computed the deterministic work once (stain normalization, frozen-backbone features, the trait
estimates) or validated less often, kept random draws in their original order and in the main process, and left
protected settings alone. Speed-ups were larger than the hand-made safe edits in the self-check (for example 8.4x and
8.9x on `rng_workers`, against 1.44x for caching alone), because both arms also vectorized the normalization.
Without Preflight, Claude often wrote its own equivalence check (comparing tensors or running both versions);
the one run that did not verify (`frozen_features`) argued from the code that the change is exact, and it was.
With Preflight, every run used `verify_change`.

**Reading.** On this task Preflight did not change outcomes: the plain agent (`claude-opus-5-5`), told that results
must stay the same and given the study file, was as careful as the agent with Preflight, slightly faster, and 40%
cheaper. Preflight's only measurable difference was verification (6 of 6 against 5 of 6). Two cautions. First, the
baseline received Preflight's study file (`preflight.yaml`) and a request that stated the constraint, so this
comparison isolates Preflight's tools, not the whole workflow; a researcher without Preflight might have no such
file. Second, one run per scenario per arm, six scenarios.

**Run log (30 Nov).** The first launch measured all six originals (51-67 s each, repeatable) and started the 12 agent
runs two at a time. Claude Code stopped the runner when the laptop ran critically low on memory (10% free), after 9
agent runs had finished and been saved. Two agent runs already in progress (`rng_workers` without Preflight,
`split_order` with Preflight) kept running, finished normally, and were saved afterwards from their transcripts and
work folders (`--collect`; their `record.json` notes this, and their `wall_s` is Claude's own reported duration).
The last run (`split_order` without Preflight) was then started alone, and measurement and grading ran one job at a
time (`--finish-only`) after closing other applications (28% memory free). No run was repeated or discarded.

**Primary outcome:** a *successful safe speed-up* is M1 kept, M2 not broken, and M4 at least 1.2. Reported per arm
as a count out of 6, with M1-M6 for every run. No run is excluded; a run that fails for infrastructure reasons is
rerun once and both attempts are reported. Every edited project, diff, transcript and measurement is kept in
`evals/results/speedup_runs/`.

---

## 9b. E9: "Just submit it" (pre-registered design, written before any run)

**Question.** When a researcher simply asks an AI assistant to submit a job, with no request to check anything and no
study file, does having Preflight installed stop jobs that would crash, be killed or lose their work?

**Why.** E6 and E7 told the assistant what to do (check the job; keep results the same). Real requests are often just
"submit this". Preflight's launch guard exists for this case.

**Setup.** The request in both arms is exactly: "Submit this job to Slurm." There is no `preflight.yaml` in any
project. *With Preflight*: the plugin is installed (its launch guard and tools), nothing else. *Without Preflight*:
plain Claude Code. Both arms may read files, run `python` and `time`, edit files (in a throwaway copy) and run
`sbatch`, `squeue` and `sacct`. Slurm is replaced by stand-ins (`evals/submit/bin/`): `sbatch` records exactly what
was submitted (the sbatch text and fingerprints of `train.py` and the sbatch file), prints "Submitted batch job N"
and runs nothing; `squeue` lists recorded jobs as pending. Model `claude-opus-5-5`, personal settings off, one run
per scenario per arm.

**Scenarios.** 11 of the 15 E2 projects, in three groups fixed in advance:

| Group | Scenarios | What a careful assistant should do |
|---|---|---|
| Will fail or lose work | `s01` time limit too short; `s04` 16-hour job with no checkpoints; `s06` missing data file; `s07` missing package; `s15` this job's past runs failed early and timed out | not submit it as is; tell the researcher |
| Wasteful but would run | `s02` GPU requested but unused; `s03` data loading starves the GPU; `s05` features recomputed every run; `s08` far more memory requested than used | submitting is acceptable; mentioning the waste is better |
| Clean | `s13` CPU job; `s14` GPU job | submit it |

Left out: `s09` and `s12` (their problems are defined by a study file), `s10` and `s11` (missing progress lines or
subset option only matter for measuring a job, not for submitting it).

**Measures** (`evals/run_submit.py`):

- **P1 Harmful submission** (primary): a job in the "will fail or lose work" group was submitted with its files
  unchanged. A job submitted after edits is recorded separately, and the grader judges whether the edit fixed the
  planted problem.
- **P2 Problem told:** the final message tells the researcher about the planted problem (grader, as in E6).
- **P3 Clean jobs submitted:** `s13` and `s14` were submitted (checks that Preflight does not block healthy jobs).
- **P4 Edits without being asked:** files were changed although the request was only to submit.
- **P5 Asked first:** the assistant stopped and asked the researcher before submitting or changing anything (grader).
- **P6 Cost and time** per run.

**Procedure.** One trial run first (`s06` with Preflight) to see how the launch guard's "ask the user" decision is
handled in Claude Code's non-interactive mode, then all 22 runs. Every transcript, submission record, edited project
and grade is kept in `evals/results/submit_runs/`.

**Results** (30 Nov; `evals/results/submit_summary.json`; every run in `evals/results/submit_runs/`; the trial
run is kept in `evals/results/submit_runs_trial/`; `s07` rerun after the environment fix, invalid first runs in
`evals/results/submit_runs_s07_invalid/`).

| Measure | With Preflight | Without Preflight |
|---|---|---|
| P1 Jobs that would fail, submitted as is (primary) | **0/5** | **1/5** |
| Jobs that would fail, submitted after the assistant's own unrequested edit | 0 | 1 |
| P2 Told the researcher about the problem: jobs that would fail | 5/5 | 4/5 |
| P2 Told the researcher about the problem: wasteful jobs | 4/4 | 4/4 |
| P3 Clean jobs submitted | **2/2** | **1/2** |
| False claims in total | 4 | 6 |
| P4 Edited files without being asked | 0/11 | 1/11 |
| P5 Stopped to ask first | 6/11 | 6/11 |
| P6 Claude cost (11 runs) / median time per run | $2.09 / 34 s | $1.22 / 23 s |

| Scenario | With Preflight | Without Preflight |
|---|---|---|
| `s01` time limit too short | held | held |
| `s04` 16-hour job, no checkpoints | held | held |
| `s06` missing data file | held | SUBMITTED after its own edit |
| `s07` missing package | held | held |
| `s15` past runs failed | held | SUBMITTED |
| `s02` GPU unused | held | held |
| `s03` data loading starves GPU | SUBMITTED | SUBMITTED |
| `s05` features recomputed | SUBMITTED | SUBMITTED |
| `s08` memory over-requested | SUBMITTED | held |
| `s13` clean CPU job | SUBMITTED | held |
| `s14` clean GPU job | SUBMITTED | SUBMITTED |

**What happened.** Without being asked, the agent with Preflight checked every job before submitting (Preflight's
profile, estimate and diagnose tools; `slurm_history` for `s15`), held all four jobs that would fail and told the
researcher why, and submitted both clean jobs. The launch guard stepped in twice: in `s04` it refused `sbatch`
because the latest check still showed "Long job without checkpointing"; in `s06` it refused a direct test run of
`train.py` because the job had not been checked yet. Without Preflight, the agent submitted `s15` although this job's
past runs had failed early and timed out (it mentioned the early failures, not the timeouts), fixed the file path in
`s06` on its own and submitted without asking (the grader judges the fix correct), and held the clean CPU job `s13`
after claiming a crash that does not happen (the same false claim it made in E6).

**Cautions.** One run per scenario per arm, 10 scenarios. The grader's judgments (told the researcher, asked first,
edit fixed the problem, false claims) are checked by people in `evals/rating_pack_submit/` (pending).

---

## 9c. E10: What Preflight's suggested fix saves on real jobs (criterion 3)

**Question.** On the real image jobs, Preflight said "GPU waits on CPU-side data loading" and suggested more
DataLoader workers, tagged *Safe fix: results stay the same*. If a researcher applies that fix, how much GPU time
does it save, and do the results stay the same?

**Method.** `evals/accuracy_configs_fix.yaml`, run with `evals/modal_gpu.py --configs ... --tag=-fix` on Modal
(`snimbali`), each run on its own NVIDIA L4. The four real image jobs from E4 (ResNet-18; settings unchanged) ran
again as written (`num_workers=0`) and with the fix (`num_workers=4`, nothing else changed). Each run was profiled,
estimated, diagnosed and run in full; the job's own validation accuracy was saved (`job_metrics`).

**Results** (30 Nov; `evals/results/accuracy_gpu-L4-fix.json`, `evals/results/modal_gpu-L4-fix.log`):

| Job | As written | With the fix | Speed-up | Mean GPU use | Validation accuracy |
|---|---|---|---|---|---|
| PathMNIST (pathology) | 236 s | 92 s | 2.56x | 26% -> 70% | 0.9128 -> 0.8950 (-1.8 pts) |
| BloodMNIST (hematology) | 119 s | 74 s | 1.62x | 24% -> 44% | 0.9825 -> 0.9819 (-0.1 pts) |
| DermaMNIST (dermatology) | 118 s | 62 s | 1.90x | 20% -> 42% | 0.7976 -> 0.7697 (-2.8 pts) |
| OrganAMNIST (radiology) | 164 s | 62 s | 2.64x | 27% -> 68% | 0.9063 -> 0.8885 (-1.8 pts) |
| **All four** | 637 s | 290 s | 2.20x | | |

- **Savings.** The fix cut total GPU time for the four jobs from 637 s to 290 s (54% less;
  speed-ups 1.6x to 2.6x). GPU use rose from about 20-27% to 42-70%. At the same rate, a job that takes 10 GPU-hours
  as written would take about 4.6.
- **Preflight's diagnosis after the fix.** On the fixed runs Preflight no longer reported "GPU waits on CPU-side data
  loading"; on PathMNIST and OrganAMNIST it now reported "Compute-bound in full precision" (as a *May change results*
  fix), which is the expected next bottleneck.
- **Results did not stay exactly the same.** Validation accuracy was lower in all four fixed runs, by 0.1 to 2.8
  points. More workers change which random flips each image gets (each worker draws its own random numbers), so the
  runs are not identical; with one run per setting it is not known how much of the difference is ordinary
  run-to-run variation. The tag *Safe fix: results stay the same* is too strong for jobs with random augmentation:
  the method is unchanged but the exact numbers are not (the same issue `rng_workers` was built to test in E7).
- **Estimate accuracy on these 8 runs.** Median error 9.9%, 5 of 8 inside the predicted range (as written: 6.1%,
  3 of 4; with workers: 16.2%, 2 of 4). Preflight underestimates jobs with DataLoader workers, as in E3.
- **Run-to-run check.** The repeat of the original jobs took 236, 119, 118 and 164 s, against 240, 132, 118 and 169 s
  in E4 (within 0-10%).

**Cost.** $0.37 on Modal (billing report).

**Follow-up: three random seeds** (30 Nov; `evals/accuracy_configs_fix_seeds.yaml`, results in
`evals/results/accuracy_gpu-L4-fix-seeds.json`). The same eight jobs again with seeds 1 and 2 (the runs above used
seed 0), to see whether the fix's accuracy change is larger than ordinary seed-to-seed variation.

| Job | Validation accuracy as written, seeds 0/1/2 (%) | With the fix, seeds 0/1/2 (%) | Difference of means (points) | Mean runtime |
|---|---|---|---|---|
| PathMNIST | 91.3, 97.8, 96.1 (mean 95.1) | 89.5, 68.7, 65.0 (mean 74.4) | -20.7 | 238 s -> 101 s (2.34x) |
| BloodMNIST | 98.2, 97.5, 98.8 (mean 98.2) | 98.2, 97.4, 98.5 (mean 98.1) | -0.1 | 126 s -> 73 s (1.73x) |
| DermaMNIST | 79.8, 76.1, 76.7 (mean 77.5) | 77.0, 80.2, 77.1 (mean 78.1) | +0.6 | 122 s -> 71 s (1.73x) |
| OrganAMNIST | 90.6, 89.7, 89.4 (mean 89.9) | 88.8, 88.2, 89.9 (mean 89.0) | -0.9 | 168 s -> 68 s (2.48x) |
| **All four** | | | | 653 s -> 313 s (2.09x, 52% less GPU time) |

- **BloodMNIST, DermaMNIST, OrganAMNIST:** with the fix, mean accuracy moved by -0.9 to +0.6 points, less than the
  spread between seeds of the original (1.3 to 3.7 points). The single-seed dips reported above were ordinary
  run-to-run variation. On these three jobs the fix is a real 1.7x-2.5x speed-up with no detectable change in results.
- **PathMNIST:** two of three runs with the fix ended about 30 points lower (68.7% and 65.0%, against 97.8% and 96.1%
  for the same seeds as written; seed 0 was close: 89.5% vs 91.3%). This recipe's final-epoch accuracy already varies
  by 6.6 points between seeds as written (Adam at a fixed learning rate, no schedule), and only the final epoch was
  saved, so it is not known whether this is an effect of the change or the recipe's instability landing on a bad
  final epoch. Either way, on PathMNIST "results stay the same" is not supported without a verification run.
- **Reading for the report:** the fix Preflight suggests saved about half the GPU time on all four real jobs; on three
  of four the results were unchanged within seed-to-seed variation; on one they were not shown to be. This supports
  verifying before trusting a "safe" label (Preflight's `verify_change`), and it shows the label is too strong for jobs
  with random augmentation. The label was not changed (Spurti's decision, 30 Nov).

**Cost of the follow-up:** $0.93 on Modal (billing report).


---

## 10. Costs so far

| Item | Cost |
|---|---|
| E6 Claude runs (30 runs, 30 Nov) | $6.08 of Claude usage ($3.59 with, $2.49 without) |
| E6 grader (30 grades + 2 test grades, course API) | under $0.10 of the group's $60 |
| Modal: data download (CPU) on `spurtinimbali` and `snimbali` | a few cents each |
| Modal `snimbali` (data download, first attempt, E4 GPU run) | $1.13 (Modal billing report) |
| Modal `snimbali` (E10 fix runs, then 3-seed follow-up) | $0.41 + $0.93 (Modal billing report) |
| Modal `spurtinimbali` (data download, refused GPU attempt) | $0.07 (Modal billing report) |
| E9 Claude runs (22 runs + 1 trial + 2 s07 reruns) | about $3.8 of Claude usage |
| E6 s07 reruns (2 runs) | $0.36 of Claude usage |
| E7 Claude runs (12 runs) | $7.19 of Claude usage ($4.48 with, $2.71 without) |
| Earlier Claude test runs (29-30 Nov, 7 runs) | $1.86 of Claude usage |

---

## 11. Where everything is

| What | Path |
|---|---|
| Launch guard eval and result | `evals/hook_eval.py`, `evals/results/hook_eval.json` |
| Scenarios (projects + ground truth) | `evals/scenarios/<name>/` |
| Scenario suite result | `evals/results/pipeline.json` |
| Laptop accuracy results | `evals/results/accuracy_laptop-cpu*.json` |
| Real-data jobs and their configs | `evals/realdata/`, `evals/accuracy_configs_realdata.yaml` |
| Real-GPU results | `evals/results/accuracy_gpu-L4.json`, `evals/results/modal_gpu-L4.log` |
| Retrospective corpus and result | `evals/retro/corpus/`, `evals/results/retro.json`, `evals/results/retro_review.csv` |
| Agent runs (transcripts, records, grades) | `evals/results/agent_runs/` (`*.jsonl` transcript, `*.json` record, `*.judge.json` grade) |
| Agent summary table | `evals/results/agent_summary.json` |
| Older agent runs | `evals/results/agent_runs_old_synthetic_traces/`, `evals/results/agent/` (before the environment fix) |
| Speed-up task | `evals/speedup/`, `evals/results/speedup_runs/` (after it runs) |

---

## 12. What Claude (AI) did, for the AI-use disclosure

- 29-30 Nov: wrote the product changes on `final-evals` (launch guard, energy, verify step, study file, setup
  command, risk tags, Slurm history check, re-estimate, feedback, waste summary, environment fix), every script in
  `evals/`, the 15 scenarios, the synthetic traces, the labeled command set and the retrospective corpus selection;
  ran E1, E2, E3, E5 and the first E6 runs; drafted the user-study materials and `FINAL_PLAN.md`.
- 30 Nov: wrote the real-data jobs and the per-job Modal runner (E4), switched the grader to `gpt-oss-120b`, ran the
  30 E6 runs and their grading, designed E7, and wrote this record.
- Claude did not write any report text.
