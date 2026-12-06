# FALCON Neural Decoding

DSCI 550 group project studying how movement decoders generalize across recording days, and how a small amount of labeled new-day data can restore performance.

We compare ridge regression with a causal temporal convolutional network (TCN) on the movement tasks in [FALCON](https://snel-repo.github.io/falcon/) (M1, M2, H1). The repository contains matched ridge and TCN cross-day experiments with six calibration methods, a calibration-data efficiency study, slide-ready figures, and a Docker submission pipeline for EvalAI.

**12/05/2026 Findings: matched ridge vs. TCN, calibration-data efficiency, submission (M1, M2, H1):**

Ridge was rerun with the same days, EMA smoothing, 30-bin history (M1/H1; 7 for M2), calibration minute, and scoring as the TCN (`results/ridge_matched/`; ridge has no randomness, so one run per day). Mean R²:

| Method | M1 ridge | M1 TCN | M2 ridge | M2 TCN | H1 ridge | H1 TCN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No calibration | −0.100 | **0.456** | −0.010 | −0.007 | −0.079 | **0.212** |
| Output correction | 0.496 | 0.493 | **0.178** | 0.088 | 0.185 | **0.256** |
| Anchored refit | **0.516** | 0.502 | 0.257 | 0.252 | 0.237 | **0.324** |
| Weighted recalibration | 0.506 | **0.535** | 0.279 | **0.354** | 0.229 | **0.387** |
| Normalization only | 0.411 | **0.588** | 0.172 | **0.251** | 0.200 | **0.371** |
| Normalization + anchored refit | 0.491 | **0.586** | 0.185 | **0.269** | 0.220 | **0.378** |
| Alignment + anchored refit (ridge only) | 0.463 | | 0.198 | | 0.076 | |
| Best method per model | 0.516 | **0.589** | 0.279 | **0.354** | 0.237 | **0.416** |

The TCN wins on every task when each model uses its best method. Without labels the TCN is far more robust: uncalibrated ridge falls below zero on all three tasks, while normalization helps the TCN much more than ridge. With labeled calibration the gap narrows (ridge's anchored refit ties or slightly beats the TCN's on M1 and M2). For ridge, normalization + anchored refit is worse than anchored refit alone (0/2, 0/2, 0/4 day pairs). Latent-factor alignment helps uncalibrated ridge on M1 but stays below anchored refit everywhere.

Calibration-data efficiency (first 5, 15, 30, 60 s of new-day data; scoring fixed to after 60 s): the TCN with normalization reaches most of its accuracy in 15–30 s on M1 and H1 (M1: 0.58 at 15 s vs. 0.59 at 60 s) and is roughly flat on M2. Ridge needs more data and is unstable with very little (M2 anchored refit 0.06 at 15 s). On M1, ridge with 5 trials (~24 s) matches 60 s. M1 has no labeled bins in the first 5 s, so only normalization has a 5-s point there; one ridge M2 alignment point at 5 s diverged numerically (R² −453) and is excluded.

Submission: Docker images for M1, M2, and H1 (normalization + anchored refit, and a full fine-tuning variant) pass FALCON's local evaluator. Local minival (held-in only, not new-day performance) R²: 0.581 / 0.380 / 0.688 (fine-tuning 0.595 / 0.530 / 0.752); local normalized latency 0.02–0.08 (real-time). Official held-out scores and the stability gap are pending the EvalAI submission (see [EVALAI_GUIDE.md](EVALAI_GUIDE.md)).

**12/02/2026 Final findings (M1, M2, H1; nested selection, 3 seeds, all methods):**

| Method | M1 | M2 | H1 | Calibration time per day |
| --- | ---: | ---: | ---: | --- |
| No calibration | 0.456 | −0.007 | 0.212 | none |
| Output correction | 0.493 | 0.088 | 0.256 | milliseconds |
| Anchored refit | 0.502 | 0.252 | 0.324 | milliseconds |
| Full fine-tuning | 0.552 | 0.326 | 0.413 | 2–22 s |
| Weighted recalibration | 0.535 | **0.354** | 0.387 | 1–8 min |
| Normalization only | 0.588 | 0.251 | 0.371 | none (no labels) |
| Normalization + anchored refit | 0.586 | 0.269 | 0.378 | milliseconds |
| Normalization + full fine-tuning | **0.589** | 0.312 | **0.416** | 2–22 s |

Normalization + fine-tuning is best on H1 and tied best on M1, where every normalized method is within 0.003. M2 drifts the most, and methods that retrain more of the model do best there (weighted recalibration 0.354; fine-tuning without normalization 0.326).
Retraining the whole network beats refitting only the output layer on every task (fine-tuning beat anchored refit in 5/6, 6/6, and 12/12 seed/day pairs), but costs seconds instead of milliseconds; weighted recalibration costs minutes.
Fine-tuning often reached its 10-epoch cap on M2 and H1, so those scores are a lower bound.

**12/01/2026 Findings (M1, M2, H1; nested selection, 3 seeds):**
Channel normalization is the strongest method: rescaling each channel with its own calibration-minute mean and spread (no labels) beat no calibration in every seed/day pair (M1 6/6, M2 6/6, H1 12/12), raising mean R² from 0.456 to 0.588 (M1), −0.007 to 0.251 (M2), and 0.212 to 0.371 (H1).
Normalization also made results far more stable across seeds (M1 SD across seeds 0.060 → 0.006).
Normalization + anchored refit is best or tied on every task (M1 0.586, M2 0.269, H1 0.378); the refit adds little on top of normalization except on H1 (11/12 pairs improved).
Without normalization, anchored refit remains the best labeled method, beating output correction in 4/6 (M1), 6/6 (M2), and 11/12 (H1) pairs.
Nested selection (judged by normalization + anchored refit) chose 2 epochs for most test days (M1 Sep 28: 10; M2 Oct 28: 5).

**11/30/2026 M1 Developmental Findings:** 
Regularization helped: reducing width and increasing dropout/weight decay raised initial rolling-validation R² from 0.275 to 0.395 in one seed.
Calibration consistently improves transfer: in the nested experiment, anchored refitting increased mean R² from 0.473 to 0.517, improving all six seed/day cases.
Anchored refitting generally performs best, beating output correction in five of six nested comparisons.
Longer training has mixed effects: it improves uncalibrated decoding, but doesn’t necessarily improve performance after calibration.
Validation choice matters: chronological validation selected earlier checkpoints than same-day minival in all nine comparisons, suggesting minival can favor excessive training.
Nested selection chose 10 epochs, but calibrated accuracy was essentially tied with the earlier two-epoch procedure on matching days.

**11/22/2026 finding:** with stronger regularization, a two-epoch TCN followed by anchored output-head refitting gives our best calibrated M1 development result. Longer training improves uncalibrated predictions but reduces calibration's benefit. Chronological validation selects earlier checkpoints than same-day minival.

These are simulated cross-day experiments using public held-in recordings, **not official held-out EvalAI results**.

## Tasks and data

Recordings use 20 ms spike-count bins paired with continuous movement targets.

| Task | Prediction target | Neural channels | Outputs | DANDI dataset |
| --- | --- | ---: | ---: | --- |
| M1 | Monkey arm/hand muscle activity | 64 | 16 | [000941](https://dandiarchive.org/dandiset/000941) |
| M2 | Monkey finger movement velocities | 96 | 2 | [000953](https://dandiarchive.org/dandiset/000953) |
| H1 | Human robotic-arm control velocities | 176 | 7 | [000954](https://dandiarchive.org/dandiset/000954) |

NWB loading and spike binning use the official `falcon_challenge` package. Raw recordings are downloaded separately and are not committed.

## Repository structure

```text
TCN/
  configs.py               Final settings per task (shared defaults + per-task overrides)
  model.py                 Causal convolution layers and TCN output head
  data.py                  Original EMA preprocessing and history windows
  data_long.py             Extended smoothing, target standardization, Windows dataset
  train.py                 Original command-line trainer
  train_refactored.py      Reusable training, normalization, and evaluation
  adaptations.py           Shared calibration methods (NumPy; usable by ridge): calibration split,
                           output correction, anchored refit, channel normalization stats
  tcn_adaptations.py       TCN-only methods: full fine-tuning, weighted recalibration
  cross_day_tcn.py         Cross-day and rolling experiments, --task flag, evaluate_day
  multiseed_calibration.py Multi-seed rolling runner and summary
  nested_duration.py       Final runs: epoch selection on earlier days, all methods, 3 seeds
  run_tcn_cross_day.ipynb  Original Colab notebook (superseded by the commands below)
Ridge regression/
  Code/                    Original Colab ridge scripts (FALCON starter decoder, history 0/5)
  Matched ridge/           Ridge matched to the TCN setup: all calibration methods, alignment, efficiency (Colab)
  Cache/                   Saved ridge models
  results.md               Ridge experiment notes
  *.png                    Ridge comparison figures
results/
  TCN Progress Report.docx  Dated TCN findings and experiment history
  experiments/2026-11-22/   Archived multi-seed results, configs, and summaries
  experiments/2026-11-24/   Nested duration selection (M1)
  experiments/2026-12-01/   Nested runs with channel normalization (M1, M2, H1; 3 seeds)
  experiments/2026-12-02/   Final nested runs, all methods (M1, M2, H1; 3 seeds)
  ridge_matched/            Matched ridge results per task (summary, per-day, calibration efficiency)
  ridge_tcn_efficiency/     TCN calibration-efficiency runs and combined ridge/TCN summary
  {task}_tcn_*minival.json  Submission decoder local/Docker minival results (held-in only)
  *.json                    Earlier and single-seed TCN results
submission/
  decoder.py, run.py       Streaming TCN decoder and FALCON evaluator runner
  prepare.py               Train and calibrate the submission model per task
  prepare_finetune.py      Full fine-tuning variant of the submission model
  Dockerfile, README.md    EvalAI container and submission notes
figures/                   Slide-ready PNG/PDF figures and figures/README.md (what each shows)
scripts/
  download_m1.py           Local downloader for M1 held-in data
  download_submission_data.py  Calibration + minival files for one task
  run_tcn_efficiency.py    TCN calibration-data efficiency runs
  run_ridge_local.py       Local rerun of the original ridge cross-day evaluation
  plot_*.py                Figure scripts (see figures/README.md)
  requirements-local.txt   Core versions verified on the local Mac setup
  run_local_m1.sh          Launcher for the original parent-workspace layout
tests/                    Experiment dispatch, split, summary, and submission streaming checks
RIDGE_INTERFACE.md         Handoff: ridge comparison and calibration-data efficiency
SUBMISSION.md              Handoff: EvalAI submission and official metrics
EVALAI_GUIDE.md            EvalAI steps: back up, free space, set up, private/public runs, results
requirements.txt           General project dependencies
Project Proposal.docx      Project scope and proposed methods
```

## Local setup

Python 3.12 is recommended for a new environment. The recorded local experiments used Python 3.9.6, PyTorch 2.8.0, NumPy 1.26.4, and scikit-learn 1.6.1 on Apple Silicon CPU.

```bash
git clone https://github.com/baolongphan-oss/falcon-neural-decoding.git
cd falcon-neural-decoding

python3 -m venv falcon-env
source falcon-env/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r scripts/requirements-local.txt
```

The additional requirements file includes the official FALCON package and pins the core versions used locally. NumPy 1.26.4 avoids reproducible matrix-multiplication warnings observed with NumPy 2.0.2 on that Mac.

Run all commands below from the repository root with the environment activated. Windows users should activate their environment using the corresponding Windows command.

## Download M1 data

```bash
python scripts/download_m1.py --out data/000941
export FALCON_DATA="$PWD/data/000941"
```

This downloads eight public M1 files, approximately 289 MB: four held-in calibration recordings and four held-in minival recordings. It preserves DANDI's directory structure, records a download manifest, checks byte sizes, and skips complete downloads. It does not download held-out calibration files.

Expected layout:

```text
data/000941/
  download_manifest.json
  sub-MonkeyL-held-in-calib/
    ...ses-20120924_behavior+ecephys.nwb
    ...ses-20120926_behavior+ecephys.nwb
    ...ses-20120927_behavior+ecephys.nwb
    ...ses-20120928_behavior+ecephys.nwb
  sub-MonkeyL-held-in-minival/
    ... corresponding minival files ...
```

Set `FALCON_DATA` again in each new terminal, or point it to an existing download. Without that variable, the TCN experiments look under `~/falcon_data/000941`.

## TCN method

- Causal neural smoothing: EMA or the finite exponential filter in `data_long.py`.
- Training-only channel normalization and target standardization in the refactored trainer.
- History windows of 30 bins for M1/H1 and 7 bins for M2; windows include the current bin.
- Four causal kernel-3 convolutions with dilations 1, 2, 4, and 8, ReLU, and dropout.
- A linear head predicts movement from the final time step's hidden features.
- Standardized-target MSE training with AdamW, weight decay, gradient clipping, and early stopping by validation MSE; R² is calculated after restoring target units.

History remains continuous across trials and resets between files. Masked targets are excluded from training and scoring, while their neural observations remain available as history.

The current regularized configuration uses **hidden width 32, dropout 0.3, weight decay 0.001, and EMA alpha 0.2**. The architecture can represent the three movement tasks, but the cross-day runner is currently configured for M1; switching tasks requires checking dates, paths, and task settings in the code.

## Experiment procedures

### Rolling chronological validation

Train a fresh model on all earlier days and use the next day for checkpoint selection:

```text
Train Sep 24             -> validate Sep 26
Train Sep 24 and 26      -> validate Sep 27
Train Sep 24, 26, and 27 -> validate Sep 28
```

All files from a day stay together. Normalization is fitted only on each fold's training data. The selected next-day score is a **model-selection score**, not an independent test score.

### Rolling calibration

Use the same expanding training days, but select the checkpoint using **minival files from those earlier days**. On the next day:

1. Reserve the first 3,000 bins (60 seconds) of the first recording for calibration.
2. Fit calibration using eligible target bins within that interval.
3. Compare all methods on the same remaining eligible bins.

The methods are:

- **No calibration:** unchanged pretrained decoder.
- **Output correction:** ridge regression maps initial predictions to their residual errors.
- **Anchored refit:** freeze the temporal network and refit its output weights and bias with a penalty toward the pretrained head. Select lambda on a chronological 70/30 split within calibration, then refit using all calibration examples.
- **Full fine-tuning:** retrain the whole network (a copy) on the calibration examples at a low learning rate (1e-4). Select the number of epochs (up to 10) on the same 70/30 split, then retrain on all calibration examples.
- **Weighted recalibration:** train a fresh TCN on the training days plus the calibration examples repeated ω times, so they make up about 25% of training examples. Same settings, seed, epoch count, and gradient clipping as the base model. Run in the nested final test only (it needs the training sessions and retrains from scratch).
- **Channel normalization** (prefix `norm_`): rescale each channel with its own mean and spread from the calibration interval (neural data only, no labels); channels that are nearly silent in that interval keep their training-day stats. Every method above is also scored after normalization.

The calibration interval is 60 seconds of elapsed recording, not necessarily 60 seconds of eligible movement targets (bins outside FALCON's evaluation mask are excluded from both calibration and scoring but still serve as input history). Calibration time is recorded for anchored refit, fine-tuning, and weighted recalibration.

### Nested duration selection (final results)

Choose how long to train without looking at the test day, then score every method on it:

1. For each test day, run practice rounds on earlier days only: train with each candidate epoch count (1, 2, 5, 10), calibrate on the next earlier day, and score.
2. Average one chosen score (`norm_anchored_refit` for our final runs) over practice days and seeds; the highest average sets the epoch count (ties go to fewer epochs).
3. Train on all earlier days for that many epochs, then calibrate and score every method on the test day.
4. Repeat for seeds 0, 1, 2 and report mean ± SD across seeds.

The first test day needs at least two earlier days, so M1 and M2 have two test days each and H1 has four. Implemented in `TCN/nested_duration.py`.

## Run TCN experiments

### Single seed

```bash
# Chronological validation, regularized configuration
python -m TCN.cross_day_tcn --mode rolling-validation --epochs 50 --patience 8

# Earlier-day minival checkpoint selection plus next-day calibration
python -m TCN.cross_day_tcn --mode rolling-calibration --epochs 2

# Original cross-day experiment and original model-size defaults
python -m TCN.cross_day_tcn --mode cross-day --epochs 2
```

`cross-day` is the default mode and uses width 64, dropout 0.1, and weight decay 0.0001. Both rolling modes default to the regularized configuration. Override settings with `--hidden`, `--dropout`, `--weight-decay`, `--smoothing`, and `--seed`. The original cross-day split strategy still reads `VALIDATION=minival` or `VALIDATION=next_day` from the environment.

### Multiple seeds

```bash
# Two-epoch calibrated reference
python -m TCN.multiseed_calibration --mode calibration --epochs 2 --seeds 0 1 2

# Longer training with earlier-day minival early stopping
python -m TCN.multiseed_calibration --mode calibration --epochs 50 --patience 8 --seeds 0 1 2

# Longer training with next-day chronological early stopping
python -m TCN.multiseed_calibration --mode validation --epochs 50 --patience 8 --seeds 0 1 2
```

The multi-seed runner defaults to one PyTorch CPU thread. The trainer automatically uses CUDA when available; otherwise it uses CPU. A 50-epoch cap does not force 50 epochs: patience 8 stops training after eight epochs without validation-MSE improvement.

New runs create timestamped folders under ignored `runs/`. Single-seed runs save `config.json` and `results.json`; multi-seed runs save configuration, per-seed results, and a running aggregate summary. `--out` accepts a custom **new directory**; existing directories are rejected to prevent overwriting. Copy selected completed results into `results/` when archiving an experiment for Git.

## How to run final results

These are the runs the report's tables come from. Each one selects the training length on earlier days only, then scores every calibration method on later days, for three seeds.

### 1. Setup (once)

```bash
git pull --no-rebase origin main
python3.12 -m venv falcon-env && source falcon-env/bin/activate
python -m pip install -r requirements.txt -r scripts/requirements-local.txt dandi
```

### 2. Data (once per dataset)

Each dataset goes in its own folder named after its DANDI ID:

```bash
mkdir -p ~/falcon_data && cd ~/falcon_data
dandi download https://dandiarchive.org/dandiset/000941/draft   # M1
dandi download https://dandiarchive.org/dandiset/000953/draft   # M2 (large: ~15 GB)
dandi download https://dandiarchive.org/dandiset/000954/draft   # H1
cd -
```

The code looks in `~/falcon_data/<id>` by default. To use another location, set `FALCON_DATA` to the dataset's folder; the folder name must match the task's ID, or the run stops with an error. Run `unset FALCON_DATA` before switching tasks.

### 3. Final runs

```bash
caffeinate -i sh -c 'for t in m1 m2 h1; do python -m TCN.nested_duration --task $t --selection-metric norm_anchored_refit; done'
```

(`caffeinate -i` keeps a Mac awake; drop it on other systems.) Always pass `--selection-metric norm_anchored_refit`; the default (`no_calibration`) picks training length for an uncalibrated model.

Defaults: seeds 0 1 2, candidate epochs 1 2 5 10. Check the plan without training using `--dry-run`. Model settings come from `TCN/configs.py` (hidden 32, dropout 0.3, weight decay 1e-3, EMA α 0.2).

### 4. Outputs

Each run writes a new folder `runs/nested_duration_<timestamp>/` (ignored by Git):

| File | Contents |
| --- | --- |
| `config.json` | Task, settings, seeds, data folder, package versions |
| `selections.json` | Epoch count chosen for each test day, with each candidate's average score |
| `inner_results.json` | Every practice-round score, all methods (shows what other selection metrics would pick) |
| `seed_<n>.json` | Per test day: all method scores, λ, ω, epochs, calibration and scored bin counts, timings |
| `summary.json` | Mean ± SD across seeds per method, per-day means, and paired gains between methods |

To archive a finished run for the report:

```bash
cp -r runs/nested_duration_<timestamp> results/experiments/<date>/<task>_nested_final
```

### Methods in the results

| Key | Method | Labels used | Notes |
| --- | --- | --- | --- |
| `no_calibration` | Trained model as-is | none | |
| `output_correction` | Ridge fix on the model's outputs | calibration minute | Baseline adaptation |
| `anchored_refit` | Refit the output layer, kept close to the original (λ) | calibration minute | Head-only; λ picked on a 70/30 time split |
| `finetune` | Retrain the whole network on the calibration minute | calibration minute | lr 1e-4, up to 10 epochs picked on a 70/30 split |
| `weighted` | Retrain a fresh model on training days + ω copies of the calibration minute | calibration minute | ω makes the minute ~25% of examples; final test only |
| `norm_*` | The same methods after channel normalization | normalization uses none | Each channel rescaled with its own calibration-minute mean and spread |

Timing keys (`anchored_seconds`, `finetune_seconds`, `weighted_seconds`) give calibration time per test day. The calibration minute is the first 3,000 bins (60 s) of the first test-day file; all methods are scored on the same remaining action bins.

### Quick checks

```bash
python -m unittest discover -s tests -v
python -m TCN.nested_duration --task m1 --candidate-epochs 1 --seeds 0 --selection-metric norm_anchored_refit
```

## Handoffs

- [SUBMISSION.md](SUBMISSION.md): EvalAI submission of the current best TCN (normalization + anchored refit), plus held-in/held-out R², stability gap, and normalized latency.
- [EVALAI_GUIDE.md](EVALAI_GUIDE.md): back up model files, free space, set up EvalAI, private then public runs, and the results to record.
- [RIDGE_INTERFACE.md](RIDGE_INTERFACE.md): run ridge with the same calibration methods, days, and scoring as the TCN; latent-factor alignment; calibration-data efficiency.

## Current M1 findings

All figures below use width 32, dropout 0.3, weight decay 0.001, EMA smoothing, and seeds 0/1/2. Days are weighted equally within each seed; uncertainty is the **sample standard deviation across seed averages**, not across independent future days.

### Calibration with earlier-day minival checkpoint selection

| Method | 2-epoch cap R² | 50-epoch cap R² |
| --- | ---: | ---: |
| No calibration | 0.286 ± 0.123 | 0.393 ± 0.027 |
| Output correction | 0.448 ± 0.024 | 0.409 ± 0.021 |
| Anchored refit | **0.473 ± 0.019** | **0.430 ± 0.028** |

- With the two-epoch cap, both calibration methods improve all nine seed/day pairs; anchored refit beats output correction in eight of nine.
- With the 50-epoch cap, each calibration method improves seven of nine pairs.
- Longer training improves the uncalibrated decoder, but the two-epoch model remains better after calibration.

### Chronological checkpoint selection

The 50-epoch-cap rolling-validation experiment gives **R² = 0.414 ± 0.047**. Selected epochs are earlier than earlier-day minival selection in all nine matched comparisons:

| Next day | Chronological epochs, seeds 0/1/2 | Earlier-day minival epochs, seeds 0/1/2 |
| --- | --- | --- |
| Sep 26 | 2, 18, 17 | 47, 47, 32 |
| Sep 27 | 4, 3, 8 | 25, 36, 26 |
| Sep 28 | 9, 9, 1 | 23, 33, 24 |

Do not directly rank the rolling-validation score against the calibration table: the checkpoint-selection data and scoring intervals differ. These development days have already informed configuration choices; a separate future-day evaluation is needed to assess the selected procedure independently.

See [archived experiment results](results/experiments/2026-11-22/), their [manifest and reproduction commands](results/experiments/2026-11-22/manifest.json), and the [TCN progress report](results/TCN%20Progress%20Report.docx).

## Ridge experiments

**Matched ridge (use for comparisons):** `Ridge regression/Matched ridge/` reruns ridge with the TCN's days, smoothing, history, calibration minute, and scoring, for every calibration method plus latent-factor alignment and the calibration-efficiency windows. `run_ridge_matched.py` is a Colab driver (Drive paths at the top); results are in `results/ridge_matched/`.

**Original ridge (development reference):** the scripts below currently assume **Google Colab**, `/content/` paths, and Google Drive storage. They are not standalone local CLI tools without changes to those dependencies and paths.

In Colab, review and run the scripts in this order:

1. `Ridge regression/Code/load_data.py`: select the task and download its recordings.
2. `Ridge regression/Code/train_ridge.py`: prepare the official FALCON repository and train/evaluate history settings 0 and 5.
3. `Ridge regression/Code/cross_day_ridge.py`: train on earlier dates and compare no calibration with output correction on later dates.
4. `Ridge regression/Code/summarize_results.py`: plot manually recorded scores; this script does not retrain models or read newly generated metrics automatically.

Ridge history 5 means five lagged bins plus the current bin. It is not the same history length as the TCN's 30-bin M1 window. Existing ridge comparisons are useful development references; a controlled model comparison should match preprocessing, temporal history, splits, and calibration examples.

## Checks

```bash
python -m unittest discover -s tests -v
python -m TCN.cross_day_tcn --help
python -m TCN.multiseed_calibration --help
```

The lightweight checks cover chronological day grouping, earlier-day-only minival selection, experiment-mode dispatch, output protection, seed-summary calculations, and that the streaming submission decoder reproduces the training window pipeline. They do not replace a real-data run or official benchmark evaluation.

## Remaining work

- EvalAI test-phase submissions (M1, then M2 and H1): official held-out R², held-in R², stability gap, and normalized latency ([EVALAI_GUIDE.md](EVALAI_GUIDE.md)).
- Regenerate the ridge vs. TCN and calibration-efficiency figures from the matched ridge results (`results/ridge_matched/`); the current ridge figures in `figures/` use the original ridge setup (history 0/5, different smoothing) and are exploratory.
- Optional: fine-tuning variant on EvalAI; public leaderboard entry after private results.
- Report and slides.
- Limitations to state: settings tuned on M1 and reused for M2/H1; no joint hyperparameter search; regularization chosen from a single-seed comparison; full fine-tuning capped at 10 epochs; ridge alpha not tuned; EMA vs FALCON smoothing compared before regularization; development results use held-in days as simulated new days; latency measured locally until EvalAI returns.

## References

- [FALCON benchmark](https://snel-repo.github.io/falcon/)
- [Official FALCON repository](https://github.com/snel-repo/falcon-challenge)
- [EvalAI challenge](https://eval.ai/web/challenges/challenge-page/2319/overview)
- [DANDI Archive](https://dandiarchive.org/)

The official repository supplies the data-loading/evaluation interfaces and the ridge reference used by the group. Cite the benchmark and dataset sources when reporting project results.
