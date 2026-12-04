# Results figures

PNG files are slide-friendly; matching PDFs are vector exports. Regenerate from the project root with `falcon-env/bin/python scripts/plot_tcn_results.py`, `falcon-env/bin/python scripts/plot_additional_results.py`, and `falcon-env/bin/python scripts/plot_minival.py`.

- `tcn_development_methods`: compares all archived TCN methods on simulated new days. Error bars are sample standard deviations across the three seed averages, not uncertainty across sessions.
- `tcn_normalization_paired`: shows each matched day/seed result before and after label-free channel normalization. Each day has three seeds, which are not independent new sessions.
- `tcn_calibration_tradeoff`: compares archived anchored-refit, full-fine-tuning, and weighted-retraining accuracy and calibration time. Small points are day/seed runs; diamonds use the median time and mean score, which need not describe one particular run. Times reflect the original CPU experiment environment, and the methods have different training workloads. This is not streaming inference latency.
- `tcn_local_minival`: the newly prepared decoder's held-in local evaluator scores; error bars are the evaluator's session standard deviations. Calibration is fitted separately per evaluator session tag from its corresponding released calibration file.
- `tcn_minival_adaptation`: compares the prepared anchored-head and full-network fine-tuned decoders, both with channel normalization. Error bars are session SDs; this is held-in minival, not an independent new-day test. Regenerate using `falcon-env/bin/python scripts/plot_minival_comparison.py`.

The development figures use `results/experiments/2026-12-02/*_nested_final/seed_*.json` and `summary.json`. All three datasets were previously inspected for development. M1 and M2 each have two simulated test days and H1 has four; the three seeds measure training variability, not additional independent days. Their calibration windows are the first 60 seconds and scoring is on the remainder. The local minival figure instead uses the separately trained submission decoder and held-in minival; it should not be compared as if it were an independent held-out test. None of these figures is an official EvalAI held-out result.

The archive does not contain Bo's latest matched ridge/TCN and calibration-duration results. The exploratory figures below use the available local models and disclose the resulting limitations.

## Exploratory ridge and TCN comparisons

- `ridge_tcn_exploratory`: compares locally rerun ridge results with the archived TCN results on the same simulated test days. These are exploratory: ridge and TCN use different smoothing and history lengths, and M2/H1 aggregate scores differently. They do not establish a controlled head-to-head comparison.
- `ridge_calibration_efficiency`: locally rerun ridge output correction at 5, 15, 30 and 60 seconds. Every point scores data after the first 60 seconds. The M1 five-second point is omitted because some test days have no labeled calibration bins in that window. Vertical scales differ across panels.
- `ridge_tcn_calibration_efficiency_interim`: uses only completed local runs, identified by day and TCN seed count on the figure. This is preliminary and is regenerated as runs finish.
- `ridge_tcn_calibration_efficiency`: combines local ridge reruns with freshly retrained TCN models, using the same outer days and scoring period. TCN points average three training seeds. The same preprocessing and aggregation differences limit comparisons; the TCN is retrained in a different PyTorch version from the archived experiments. Normalization uses unlabeled calibration data; output correction and anchored refitting use labels. This is a duration analysis, not the proposed 2/5/10-reach analysis.

Ridge results are in `results/ridge_{m1,m2,h1}_efficiency.json`, and TCN duration runs and their combined summary are in `results/ridge_tcn_efficiency/`. Regenerate the plots with `scripts/plot_ridge_tcn_exploratory.py`, `scripts/plot_ridge_efficiency.py`, and `scripts/plot_calibration_efficiency.py` respectively. The latest private code or results from Bo were unavailable; these results use the code and cached models present in this snapshot. They are local development results, not official EvalAI scores.

The duration analysis has completed for all selected days and three TCN seeds per day.
