# EvalAI submission guide

Goal: get official **held-out** scores for the TCN (normalization + anchored refit) on M1, M2, and H1. These are the only results scored on the same test data as the FALCON paper's baselines.

---

## Quick path (one person, about an hour of work plus waiting)

Done on the laptop that already has the model files (`submission_artifacts/`). No data is needed to submit.

**1. Back up the model files.** Drag `submission_artifacts/` (`m1.pt`, `m2.pt`, `h1.pt`, and any `*_finetune.pt`) into the shared Drive. They're gitignored, so this is the only other copy.

**2. Free up space.**

```bash
rm -rf data/000953          # M2 data (~15 GB); not needed to submit
docker image prune -a       # unused Docker images
docker builder prune        # Docker build cache
```

**3. Set up EvalAI.**

- Everyone: create an account at eval.ai.
- Submitter: open the FALCON challenge (ID 2319), create a participant team, click **Participate**, and invite teammates by email.
- Submitter: install the command-line tool in its own environment and add the token from the challenge's **Submit** tab:

```bash
python3 -m venv evalai-env && source evalai-env/bin/activate
pip install evalai
evalai set_token <token from the Submit tab>
```

From the Submit tab, also note the exact **test phase name** and how the evaluator selects M1/M2/H1. Docker must run without `sudo`.

**4. Build and push, private, one task at a time (M1 first).**

```bash
docker build --platform linux/amd64 -f submission/Dockerfile --build-arg TASK=m1 -t falcon-tcn-m1 .
evalai push falcon-tcn-m1:latest --phase <test phase name> --private
```

When M1 returns results, repeat with `m2` and `h1`. Paste results in the group chat; Long records them (section B).

---

## Rollout

| Phase | Submit (all private) | Move on when |
| --- | --- | --- |
| 1 | M1, normalization + anchored refit | Results return without errors |
| 2 | M2 and H1, same method | Both return; results freeze for the report |
| 3 (optional) | All three with fine-tuning (`--build-arg MODEL_VARIANT=_finetune`, tag e.g. `falcon-tcn-m1-ft`) | Results return |
| 4 (optional) | Best submission per task made public | TA approves |

If phase 1 fails, open the error on the challenge's **My Submissions** page, fix, rebuild, and push M1 again before moving on.

---

## A. While you wait

Runs can take hours (6-hour limit). Check status on **My Submissions** or with `evalai submission <id>` (the ID is printed by `push`).

---

## B. Record the results

A test-phase submission reports, per task:

| Field | Meaning |
| --- | --- |
| Held In R² (mean, std) | Score on evaluation data from the training days |
| Held Out R² (mean, std) | Score on new days: **our main official result** |
| Normalized latency | Processing time ÷ data duration; 1 or less is real-time |

Save each as `results/evalai_{task}_{variant}_test.json` and push to GitHub:

```json
{
  "task": "m1",
  "phase": "test",
  "method": "TCN, normalization + anchored refit",
  "evalai_submission_id": 0,
  "submitted": "2026-12-06",
  "held_in_r2": 0.0,
  "held_in_r2_std": 0.0,
  "held_out_r2": 0.0,
  "held_out_r2_std": 0.0,
  "normalized_latency": 0.0
}
```

**Stability gap = held-in R² − held-out R²**, both from the same submission (smaller = holds up better on new days). Don't combine numbers from different runs, such as local minival held-in with EvalAI held-out.

Held-out R² only comes from the EvalAI test phase; local minival scores only held-in data. No code changes are needed.

---

## C. Public leaderboard (later, optional)

1. Check with the TA that a public entry is fine.
2. On **My Submissions**, turn on leaderboard visibility for the best submission per task.
3. The team name is public; if asked for a description: "TCN + label-free channel normalization + anchored output refit (DSCI 550, USC)".

---

## D. Plan B: someone else submits

Any team member can submit for the team with their own token:

1. Install Docker Desktop.
2. `git pull`, then download the `.pt` files from the shared Drive into `submission_artifacts/` at the repo root.
3. Follow Quick path steps 3–4. No data is needed.

---

## E. Optional: local test before pushing

Only if a model file is new or in doubt. Already done for all current files (`results/{task}_tcn_docker_minival.json`).

```bash
EVAL_DATA_PATH=~/falcon_data python -m submission.run --task m2 --model submission_artifacts/m2.pt --phase minival
```

`EVAL_DATA_PATH` points at a folder holding `<DANDI ID>/<...minival>/` files (e.g. `~/falcon_data/000953/sub-MonkeyN-held-in-minival/`); only the minival files are read. Expected held-in R²: M1 0.581, M2 0.380, H1 0.688 (fine-tuning: 0.595, 0.530, 0.752).

---

## Good to know

- **Nothing is official until EvalAI returns it.** Local minival scores, our cross-day development results, and laptop latencies are development results.
- **Latency covers decoding only.** Calibration is prepared offline from the released calibration files.
- **Never put the token in the repo or a Docker image.**
- **Presentation is Wednesday, Dec 9.** Submit M1 as early as possible to leave time for fixes.
