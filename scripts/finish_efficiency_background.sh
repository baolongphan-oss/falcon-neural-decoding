#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p results/ridge_tcn_efficiency
pids=()
for task in m1 m2 h1; do
  falcon-env/bin/python scripts/run_tcn_efficiency.py --task "$task" --seeds 0 1 2 --out results/ridge_tcn_efficiency > "results/ridge_tcn_efficiency/${task}_run.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
falcon-env/bin/python scripts/plot_calibration_efficiency_available.py
if [ "$status" -eq 0 ]; then
  falcon-env/bin/python scripts/plot_calibration_efficiency.py || status=1
fi
zip -q -FS -j figures/falcon_results_figures.zip figures/*.png figures/*.pdf figures/README.md
if [ "$status" -eq 0 ]; then echo 'Complete: all duration runs and the full figure are available.'; else echo 'Incomplete: inspect task logs for errors.'; fi
exit "$status"
