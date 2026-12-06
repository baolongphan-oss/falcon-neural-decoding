# Ridge regression baseline

Ridge regression maps recent neural activity to continuous movement outputs using a linear model with an L2 penalty. It provides a baseline for the temporal convolutional network (TCN) on FALCON tasks H1, M1, and M2.

## Evaluation protocol

The matched ridge and TCN experiments use the same recording dates, exponential moving average smoothing, history windows, and eligible calibration and scoring bins. Ridge flattens each neural history window and fits a linear decoder with a fixed penalty of 1.0 using earlier recording days.

| Task | DANDI ID | History bins, including the current bin | Test dates |
| --- | --- | ---: | --- |
| H1 | 000954 | 30 | `19250113`, `19250115`, `19250119`, `19250120` |
| M1 | 000941 | 30 | `20120927`, `20120928` |
| M2 | 000953 | 7 | `20201027`, `20201028` |

Each bin spans 20 ms. We reserve the first 60 seconds of the first recording on each test day for calibration. The efficiency runs use the first 5, 15, 30, or 60 seconds of that interval and keep the scored rows fixed across budgets. We pool the eligible scored rows by date, compute variance-weighted R² across the movement outputs, and give each test date equal weight in the task mean. Ridge runs once per date. The ridge standard deviation in the summary describes variation across test dates.

## Ridge adaptation methods

| Method | Uses new movement labels? | What changes |
| --- | --- | --- |
| No adaptation | No | Applies the decoder trained on earlier days. |
| Output correction | Yes | Fits a correction to the movement prediction errors on the calibration data. |
| Anchored refit | Yes | Updates the weights and intercept with a penalty for moving away from the original decoder. |
| Weighted recalibration | Yes | Refits on earlier and new data, giving the new examples more weight. |
| Channel normalization | No | Rescales each neural channel using the new recording’s calibration statistics. |
| Latent factor alignment | No | Fits factors on the new recording’s calibration data and aligns them to a reference day. |

We also evaluated output correction and anchored refit after channel normalization and after latent factor alignment. Those combined variants use movement labels for the correction or refit.

## Run in Colab

1. Place the repository files in `/content/drive/MyDrive/DSCI550_FALCON`, with `TCN/` at the project root. The matched ridge scripts use shared data and evaluation code from that directory.
2. Open [load_data.py](Matched%20ridge/load_data.py), set `task` to `h1`, `m1`, or `m2`, and run the download cells for each task you want. Keep DANDI’s directory structure under `/content/data/<dandiset_id>/`. The matched runner reads the `*held-in-calib/*.nwb` files.
3. Run [run_ridge_matched.py](Matched%20ridge/run_ridge_matched.py) cell by cell. Start with Colab setup and the data check, then run the task cells you need. The results go to `DSCI550_FALCON/ridge_results/matched_<task>_efficiency/` on Drive.

You can also run [ridge_matched.py](Matched%20ridge/ridge_matched.py) directly. From the repository root, with the dependencies in the [team setup](../README.md#local-setup) installed and the recordings under `data/<dandiset_id>/`, run the following for one task.

```bash
python "Ridge regression/Matched ridge/ridge_matched.py" \
  --task h1 --data-root data --efficiency --out runs/ridge_h1_efficiency
```

Replace `h1` and the output folder for other tasks. Add `--dry-run` to check the test dates and file splits. The runner reuses completed dates when the output folder contains a matching configuration. Use a fresh output folder to refit all dates.

## Results with 60 seconds of calibration

| Ridge method | H1 mean R² | M1 mean R² | M2 mean R² |
| --- | ---: | ---: | ---: |
| No adaptation | −0.079 | −0.100 | −0.010 |
| Output correction | 0.185 | 0.496 | 0.178 |
| Anchored refit | **0.237** | **0.516** | 0.257 |
| Weighted recalibration | 0.229 | 0.506 | **0.279** |
| Channel normalization only | 0.200 | 0.411 | 0.172 |
| Channel normalization + output correction | 0.207 | 0.510 | 0.172 |
| Channel normalization + anchored refit | 0.220 | 0.491 | 0.185 |
| Latent factor alignment only | 0.054 | 0.435 | 0.016 |
| Latent factor alignment + output correction | 0.050 | 0.455 | 0.016 |
| Latent factor alignment + anchored refit | 0.076 | 0.463 | 0.198 |

Anchored refit improved on unadapted ridge on all eight dates and had the highest mean on H1 and M1. Weighted recalibration had the highest mean on M2.

At 5 seconds, M1 had no eligible movement labels on either test date, so the methods that require labels have no scores at that budget. The M1 trial analysis reports 2 and 5 trials. The runner skipped 10 trials because it could not verify 10 complete trials within the first minute on either date. Latent factor alignment on M2 produced an extreme 5-second score (R² = −895.23) on `20201028`. The duration JSON retains that value.

## Saved outputs

The [matched ridge results](../results/ridge_matched/) are organized by task under `matched_<task>_efficiency/`.

| Output | Contents |
| --- | --- |
| `summary.json` | Task means and standard deviations across test dates for the 60-second comparison. |
| `calibration_efficiency.json` | Per-date scores and method summaries for each available calibration budget. |
| `<date>.json` | Training and test files, calibration and scored row counts, method scores, and skipped budgets for one test date. |
| `seed_0.json` | Per-date rows for the 60-second comparison in the shared summary format. |
| `config.json` | Task, history length, smoothing, ridge penalty, run mode, and test dates. |
| `calibration_efficiency_seconds.png` | Ridge calibration duration plot. See the JSON for the individual date scores. |

## Earlier runs with the FALCON starter decoder

The project first trained and evaluated the official FALCON ridge starter decoder locally. These runs provide a benchmark reference for the team and document how the ridge pipeline developed.

| Location | What it contains |
| --- | --- |
| [Code/](Code/) | `train_ridge.py` uses the starter trainer and the FALCON local evaluator on the public held-in `minival` split. `cross_day_ridge.py` uses the starter trainer in a separate project experiment that trains on earlier days and tests on a simulated new day, with and without one minute of output correction. |
| [Cache/](Cache/) | Saved ridge checkpoints that can be reused by the earlier evaluation scripts. |
| [results.md](results.md) | Training validation scores, local `minival` R² and latency, and simulated new day scores, reported separately. |

The earlier runs used `history=0` (the current bin only) or `history=5` (the current bin plus five previous bins). The local `minival` scores cover public held-in data. For the final ridge and TCN comparison in this project, use the matched JSONs under [results/ridge_matched/](../results/ridge_matched/).