# EvalAI submission guide

Goal: get official **held-out** scores for the TCN (normalization + anchored refit) on M1, M2, and H1. No data is needed to submit; only the model files in `submission_artifacts/`.

---

## 1. Back up the model files

Drag `submission_artifacts/` (`m1.pt`, `m2.pt`, `h1.pt`, and any `*_finetune.pt`) into the shared Drive. They're gitignored, so this is the only other copy.

## 2. Free up space

```bash
rm -rf data/000953          # M2 data (~15 GB); not needed to submit
docker image prune -a       # unused Docker images
docker builder prune        # Docker build cache
```

## 3. Set up EvalAI

- Everyone: create an account at eval.ai.
- Submitter: open the FALCON challenge (ID 2319), create a participant team, click **Participate**, and invite teammates by email.
- Submitter: install the command-line tool in its own environment and add the token from the challenge's **Submit** tab:

```bash
python3 -m venv evalai-env && source evalai-env/bin/activate
pip install evalai
evalai set_token <token from the Submit tab>
```

From the Submit tab, also note the exact **test phase name** and how the evaluator selects M1/M2/H1. Docker must run without `sudo`.

## 4. Private run (try this first)

Build and push one task at a time, starting with M1:

```bash
docker build --platform linux/amd64 -f submission/Dockerfile --build-arg TASK=m1 -t falcon-tcn-m1 .
evalai push falcon-tcn-m1:latest --phase <test phase name> --private
```

For M2 and H1, change `TASK=` and the tag. For the fine-tuning version, add `--build-arg MODEL_VARIANT=_finetune` and use a new tag (e.g. `falcon-tcn-m1-ft`).

**While you wait:** the push only uploads the image; EvalAI runs it on its own servers, which can take hours (6-hour limit). Check status on the challenge's **My Submissions** page or with `evalai submission <id>` (the ID is printed by `push`). If a run fails, open its error there, fix, rebuild, and push again.

## 5. Public run (after private results look right)

1. Check with the TA that a public entry is fine.
2. On **My Submissions**, turn on leaderboard visibility for the best submission per task. (Or push again with `--public` instead of `--private`.)
3. The team name is public; if asked for a description: "TCN + label-free channel normalization + anchored output refit (DSCI 550, USC)".

## 6. Results to record

Record these five measures for each task and method, from the test-phase results:

| Measure | Why it matters |
| --- | --- |
| Held-out R² (mean, std) | Main official result: accuracy on new days |
| Held-in R² (mean, std) | Accuracy on the training days |
| Stability gap = held-in − held-out | How much accuracy drops on new days (smaller is better); use both numbers from the same submission |
| Normalized latency | Processing time ÷ data duration; 1 or less means real-time |
| Submission ID and date | So results can be traced back |

Suggested format: save each as `results/evalai_{task}_{variant}_test.json` and push to GitHub:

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
