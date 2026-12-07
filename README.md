# FALCON Neural Decoding

DSCI 550 group project studying how movement decoders generalize across recording days, and how a small amount of labeled new-day data can restore performance.

We compare ridge regression with a causal temporal convolutional network (TCN) on the movement tasks in [FALCON](https://snel-repo.github.io/falcon/) (M1, M2, H1). The repository contains matched ridge and TCN cross-day experiments with six calibration methods, a calibration-data efficiency study, slide-ready figures, and a Docker submission pipeline for EvalAI.

**12/05/2026 Findings (matched ridge vs. TCN, calibration-data efficiency, submission):**

| Method (mean R²) | M1 ridge | M1 TCN | M2 ridge | M2 TCN | H1 ridge | H1 TCN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No calibration | −0.100 | **0.456** | −0.010 | −0.007 | −0.079 | **0.212** |
| Output correction | 0.496 | 0.493 | **0.178** | 0.088 | 0.185 | **0.256** |
| Anchored refit | **0.516** | 0.502 | 0.257 | 0.252 | 0.237 | **0.324** |
| Weighted recalibration | 0.506 | **0.535** | 0.279 | **0.354** | 0.229 | **0.387** |
| Normalization only | 0.411 | **0.588** | 0.172 | **0.251** | 0.200 | **0.371** |
| Normalization + anchored refit | 0.491 | **0.586** | 0.185 | **0.269** | 0.220 | **0.378** |
| Alignment + anchored refit (ridge only) | 0.463 | | 0.198 | | 0.076 | |
| Best method per model | 0.516 | **0.589** | 0.279 | **0.354** | 0.237 | **0.416** |

- **Fair comparison:** ridge was rerun with the TCN's days, smoothing, history, calibration minute, and scoring (`results/ridge_matched/`).
- **TCN wins overall:** best method per model, R² ridge vs. TCN: M1 0.52 vs. **0.59**, M2 0.28 vs. **0.35**, H1 0.24 vs. **0.42**.
- **TCN is far more robust without labels:** uncalibrated ridge falls below zero on every task; normalization lifts the TCN much more than ridge (M1 0.41 vs. 0.59).
- **Labeled calibration narrows the gap:** with anchored refit, ridge ties the TCN on M1 and M2.
- **Normalization + refit hurts ridge,** unlike the TCN (worse than refit alone on 7 of 8 test days).
- **Latent-factor alignment** helps only uncalibrated ridge on M1 and stays below anchored refit everywhere.
- **Calibration data:** the normalized TCN gets most of its accuracy from 15–30 s of new-day data (M1: 0.58 at 15 s vs. 0.59 at 60 s); ridge needs more and is unstable with little (M2 refit 0.06 at 15 s).
- **Submission:** Docker images for M1, M2, H1 pass FALCON's local evaluator (held-in R² 0.58 / 0.38 / 0.69; real-time latency). Official held-out scores and stability gap are pending on EvalAI.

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

Reproduces the TCN and ridge results for M1, M2, and H1. All commands run from the repo root.

### 1. Setup (once)

```bash
git clone https://github.com/baolongphan-oss/falcon-neural-decoding.git
cd falcon-neural-decoding
python3.12 -m venv falcon-env && source falcon-env/bin/activate     # Python 3.12 recommended
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r scripts/requirements-local.txt dandi
```

Already cloned? Run `git pull --no-rebase origin main` instead of `git clone`.

### 2. Data (once)

Each dataset goes in a folder named after its DANDI ID:

```bash
mkdir -p ~/falcon_data && cd ~/falcon_data
dandi download https://dandiarchive.org/dandiset/000941/draft    # M1 (~0.3 GB)
dandi download https://dandiarchive.org/dandiset/000953/draft    # M2 (~15 GB)
dandi download https://dandiarchive.org/dandiset/000954/draft    # H1 (~0.1 GB)
cd -
```

The code reads `~/falcon_data/<DANDI ID>/` by default. To keep data elsewhere, set `FALCON_DATA` to the dataset's folder for TCN runs (the folder name must be the DANDI ID, or the run stops with an error; `unset FALCON_DATA` before switching tasks), and pass `--data-root` for ridge runs.

### 3. Quick checks (about 1 minute)

```bash
python -m unittest discover -s tests -v
python -m TCN.nested_duration --task m1 --dry-run
```

The dry run prints the train and test days without training.

### 4. TCN: final results

```bash
python -m TCN.nested_duration --task m1 --selection-metric norm_anchored_refit
python -m TCN.nested_duration --task m2 --selection-metric norm_anchored_refit
python -m TCN.nested_duration --task h1 --selection-metric norm_anchored_refit
```

- **What it does:** for each test day, picks the training length using earlier days only, then trains on all earlier days and scores every calibration method on the test day, for seeds 0, 1, 2.
- **Always pass `--selection-metric norm_anchored_refit`;** the default (`no_calibration`) picks training length for an uncalibrated model.
- **Settings:** from `TCN/configs.py` (hidden 32, dropout 0.3, weight decay 1e-3, EMA α 0.2); candidate epochs 1, 2, 5, 10.
- **Run time on a laptop CPU:** about 2.5 h (M1), 1 h (M2), 4–5 h (H1); weighted recalibration takes most of it. On a Mac, prefix with `caffeinate -i` to keep it awake.
- **Smoke test (a few minutes):** add `--candidate-epochs 1 --seeds 0`.
- **Archived results:** `results/experiments/2026-12-02/<task>_nested_final/`.

Each run writes a new folder `runs/nested_duration_<timestamp>/` (ignored by Git):

| File | Contents |
| --- | --- |
| `config.json` | Task, settings, seeds, data folder, package versions |
| `selections.json` | Epoch count chosen for each test day, with each candidate's average score |
| `inner_results.json` | Every practice-round score, all methods |
| `seed_<n>.json` | Per test day: all method scores, λ, ω, epochs, calibration and scored bin counts, timings |
| `summary.json` | Mean ± SD across seeds per method, per-day means, and paired gains between methods |

Methods in the results:

| Key | Method | Labels used | Notes |
| --- | --- | --- | --- |
| `no_calibration` | Trained model as-is | none | |
| `output_correction` | Ridge fix on the model's outputs | calibration minute | Baseline adaptation |
| `anchored_refit` | Refit the output layer, kept close to the original (λ) | calibration minute | Head-only; λ picked on a 70/30 time split |
| `finetune` | Retrain the whole network on the calibration minute | calibration minute | lr 1e-4, up to 10 epochs picked on a 70/30 split |
| `weighted` | Retrain a fresh model on training days + ω copies of the calibration minute | calibration minute | ω makes the minute ~25% of examples; final test only |
| `norm_*` | The same methods after channel normalization | normalization uses none | Each channel rescaled with its own calibration-minute mean and spread |

Timing keys (`anchored_seconds`, `finetune_seconds`, `weighted_seconds`) give calibration time per test day. The calibration minute is the first 3,000 bins (60 s) of the first test-day file; all methods are scored on the same remaining action bins.

### 5. Ridge: matched comparison

```bash
python "Ridge regression/Matched ridge/ridge_matched.py" --task m1 --data-root ~/falcon_data --efficiency --dry-run
python "Ridge regression/Matched ridge/ridge_matched.py" --task m1 --data-root ~/falcon_data --efficiency --out runs/ridge_m1_efficiency
```

Repeat for `m2` and `h1`.

- Same days, smoothing, history, calibration minute, and scoring as the TCN; runs locally (no Colab needed).
- `--efficiency` adds the 5/15/30-second calibration windows (and 2/5 trials on M1).
- Use a new `--out` folder to refit all dates; the runner reuses completed dates when the folder has a matching configuration.
- **Archived results:** `results/ridge_matched/matched_<task>_efficiency/` (`summary.json` for the 60-second comparison, `calibration_efficiency.json` for the windows). Details: [Ridge regression/README.md](Ridge%20regression/README.md).

### 6. Submission decoder: local check (optional)

Prepares the model submitted to EvalAI and scores it with FALCON's local evaluator (held-in data only):

```bash
python -m submission.prepare --task m1 --data-root ~/falcon_data/000941 --out submission_artifacts/m1.pt
EVAL_DATA_PATH=~/falcon_data python -m submission.run --task m1 --model submission_artifacts/m1.pt --phase minival
```

Expected held-in R² ≈ 0.58 (M1), 0.38 (M2), 0.69 (H1); small machine-to-machine differences are normal. EvalAI steps: [EVALAI_GUIDE.md](EVALAI_GUIDE.md).

### 7. Where the results are

| Result | Location |
| --- | --- |
| TCN, all methods, 3 seeds | `results/experiments/2026-12-02/<task>_nested_final/summary.json` |
| Ridge, all methods | `results/ridge_matched/matched_<task>_efficiency/summary.json` |
| Calibration-data efficiency | `results/ridge_matched/*/calibration_efficiency.json`, `results/ridge_tcn_efficiency/combined_summary.json` |
| Submission decoder (local minival) | `results/<task>_tcn_*minival.json` |
| Figures | `figures/` (see `figures/README.md`) |
| Summary of findings | Top of this README |

### Notes

- Development results use held-in days as simulated new days; official held-out scores come from EvalAI.
- Exact numbers can differ slightly across machines and Python versions, even with the same seed; method rankings are stable.
- M2 is large (~15 GB); to check everything quickly, start with M1 and H1.

## Handoffs

- [SUBMISSION.md](SUBMISSION.md): EvalAI submission of the current best TCN (normalization + anchored refit), plus held-in/held-out R², stability gap, and normalized latency.
- [EVALAI_GUIDE.md](EVALAI_GUIDE.md): back up model files, free space, set up EvalAI, private then public runs, and the results to record.
- [RIDGE_INTERFACE.md](RIDGE_INTERFACE.md): run ridge with the same calibration methods, days, and scoring as the TCN; latent-factor alignment; calibration-data efficiency.

## Earlier M1 development findings (11/22)

Kept for history; superseded by the findings at the top of this README. All figures below use width 32, dropout 0.3, weight decay 0.001, EMA smoothing, and seeds 0/1/2. Days are weighted equally within each seed; uncertainty is the **sample standard deviation across seed averages**, not across independent future days.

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

How to run the matched ridge: "How to run final results," step 5. Details and full ridge results: [Ridge regression/README.md](Ridge%20regression/README.md).

**Earlier ridge runs (development reference):** `Ridge regression/Code/` uses the official FALCON starter decoder (history 0 or 5) and assumes Google Colab paths; see `Ridge regression/results.md`. Use the matched results for all ridge vs. TCN comparisons.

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
- Limitations to state: settings tuned on M1 and reused for M2/H1; no joint hyperparameter search; regularization chosen from a single-seed comparison; full fine-tuning capped at 10 epochs; ridge alpha not tuned; EMA vs FALCON smoothing compared before regularization; development results use held-in days as simulated new days; latency measured locally until EvalAI returns.

## References

- [FALCON benchmark](https://snel-repo.github.io/falcon/)
- [Official FALCON repository](https://github.com/snel-repo/falcon-challenge)
- [EvalAI challenge](https://eval.ai/web/challenges/challenge-page/2319/overview)
- [DANDI Archive](https://dandiarchive.org/)

The official repository supplies the data-loading/evaluation interfaces and the ridge reference used by the group. Cite the benchmark and dataset sources when reporting project results.
