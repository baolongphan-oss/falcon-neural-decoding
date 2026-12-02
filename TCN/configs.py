"""
Final settings for every dataset, used by experiments and the Docker submission.
Shared values live in DEFAULTS; per-dataset overrides go in TASKS.
Dataset sizes (channels, outputs, history) live in SPECS in data_long.py.
"""

DEFAULTS = dict(
    hidden=32, dropout=0.3, weight_decay=1e-3,  # regularization preset (Uma's Nov 22 runs, M1)
    smoothing="ema", alpha=0.2,                 # EMA beat FALCON smoothing on M1
    epochs=10,                                  # picked by nested selection on M1
    seed=0,
)

TASKS = {
    "m1": dict(dandiset="000941"),
    "m2": dict(dandiset="000953"),
    "h1": dict(dandiset="000954"),
}


def settings_for(task):
    """Return the final settings for one dataset (defaults plus its overrides)."""
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; choose from {sorted(TASKS)}")
    return {**DEFAULTS, **TASKS[task]}
