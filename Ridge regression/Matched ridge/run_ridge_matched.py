# %% Set up Colab paths
import json
from pathlib import Path
import subprocess
import sys

from google.colab import drive

drive.mount("/content/drive")

PROJECT_ROOT = Path("/content/drive/MyDrive/DSCI550_FALCON")
DATA_ROOT = Path("/content/data")
RESULTS_ROOT = PROJECT_ROOT / "ridge_results"
TASKS = ("h1", "m1", "m2")

runner_paths = (
    PROJECT_ROOT / "Ridge regression" / "Matched ridge" / "ridge_matched.py",
    PROJECT_ROOT / "Ridge regression" / "Code" / "ridge_matched.py",
    PROJECT_ROOT / "ridge_matched.py",
)
RUNNER = next((path for path in runner_paths if path.is_file()), None)
if RUNNER is None:
    checked_paths = "\n".join(str(path) for path in runner_paths)
    raise FileNotFoundError(f"Could not find ridge_matched.py. Checked paths:\n{checked_paths}")

shared_tcn_file = PROJECT_ROOT / "TCN" / "data_long.py"
if not shared_tcn_file.is_file():
    raise FileNotFoundError(f"Missing required project file: {shared_tcn_file}")


def run_task(task, *, dry_run=False):
    """Run the shared ridge script from the project root."""
    output_dir = RESULTS_ROOT / f"matched_{task}_efficiency"
    command = [
        sys.executable,
        str(RUNNER),
        "--task", task,
        "--data-root", str(DATA_ROOT),
        "--efficiency",
        "--out", str(output_dir),
    ]
    if dry_run:
        command.append("--dry-run")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


# %% Check the data and test dates
# Run load_data.py for any task with missing NWB files, then repeat this cell.
for task in TASKS:
    run_task(task, dry_run=True)


# %% Run H1
run_task("h1")


# %% Run M1
run_task("m1")


# %% Run M2
run_task("m2")


# %% Review saved results and 60-second row counts
for task in TASKS:
    output_dir = RESULTS_ROOT / f"matched_{task}_efficiency"
    print(f"\n{task.upper()} | {output_dir}")
    comparison_file = output_dir / "summary.json"
    efficiency_file = output_dir / "calibration_efficiency.json"
    for path in (comparison_file, efficiency_file):
        print(f"  {path.name} ({'saved' if path.is_file() else 'missing'})")

    per_day_file = output_dir / "seed_0.json"
    if per_day_file.is_file():
        for day in json.loads(per_day_file.read_text(encoding="utf-8")):
            print(
                f"  {day['calibration_day']}: {day['calibration_bins']:,} calibration bins, "
                f"{day['scored_bins']:,} scored bins"
            )

# %%
