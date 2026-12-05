# TCN FALCON submission

This is an in-progress submission for channel normalization plus anchored head refitting. The `prepare` command uses only released calibration files. It trains on held-in calibration and fits each day's normalization and output head using up to its first 60 seconds of calibration data. Minival files are excluded from training and calibration for local evaluation. For multi-file days, verify the mapping and aggregation before use; the preparer refuses duplicate tags.

```bash
falcon-env/bin/python -m submission.prepare --task m1 --data-root data/000941 --out submission_artifacts/m1.pt
EVAL_DATA_PATH="$PWD/data" falcon-env/bin/python -m submission.run --task m1 --model submission_artifacts/m1.pt --phase minival
```

Minival evaluates held-in data only; it cannot yield an official held-out score or stability gap. The test set is available remotely through EvalAI. Record remote held-in/out mean and session standard deviation, and normalized latency as reported by the evaluator; calculate the stability gap as held-in minus held-out. The evaluation timer covers decoder inference calls, not offline calibration.

Docker (after model preparation and installing Docker):

```bash
docker build --platform linux/amd64 -f submission/Dockerfile -t falcon-tcn-m1 .
docker run --rm --platform linux/amd64 -v "$PWD/data:/dataset/evaluation_data:ro" \
  -e EVALUATION_LOC=local -e PHASE=minival -e SPLIT=m1 falcon-tcn-m1
```

The Linux amd64 container built and passed local minival smoke tests for M1, M2, and H1. Sequential reruns are saved as `results/{task}_tcn_docker_minival.json`. Normalized latencies were 0.04158, 0.06672, and 0.04649 respectively under emulation on this Apple silicon Mac; their R² values match native results to rounding precision. Latency under emulation is hardware-specific and is not an EvalAI measurement. Confirm current challenge registration, tag mappings, and applicable submission rules before pushing. Never include credentials in the image. No results should be described as official until returned by EvalAI.

The optional full-network alternative can be prepared from an anchored base bundle using `python -m submission.prepare_finetune --task m1 --data-root data/000941 --base submission_artifacts/m1.pt --out submission_artifacts/m1_finetune.pt`. It selects the fine-tuning duration using a chronological 70/30 calibration split and refits on the available calibration rows, following the development procedure. Use `--build-arg TASK=m1 --build-arg MODEL_VARIANT=_finetune` when building an image for that variant; use the matching task and bundle for M2 or H1. The saved model bundles are ignored by Git and must be preserved or regenerated separately.

The full-network alternative passed both native and Docker minival on all three tasks. Native held-in R² (session SD) was M1 0.59550 (0.10856), M2 0.53010 (0.04435), and H1 0.75217 (0.05792). See `results/{task}_tcn_finetune_local_minival.json` and corresponding `*_docker_minival.json`. These results use training-day minival and are not held-out performance. Some runs were executed while other jobs were active; do not use their latency to compare methods without repeating them under matched conditions.

## Local M1 minival result

On this Mac, the two-epoch M1 model with per-session channel normalization and anchored head refitting returned held-in R² 0.58138, held-in session standard deviation 0.17925, and normalized inference latency 0.01675. The machine-specific output is in `results/m1_tcn_local_minival.json`. This is a local, held-in minival result; no held-out R² or stability gap is available from this run.

H1 local minival returned held-in R² 0.68768, held-in session standard deviation 0.05723, and normalized inference latency 0.01850; see `results/h1_tcn_local_minival.json`. H1 calibration is fitted separately per evaluator session tag (including individual sets), using up to one minute from each corresponding calibration file. These local metrics are not a cross-day or official held-out result.

M2 local minival returned held-in R² 0.37976, held-in session standard deviation 0.09707, and normalized inference latency 0.01898; see `results/m2_tcn_local_minival.json`. M2 calibration is fitted separately for each run tag using up to one minute from its corresponding file.
