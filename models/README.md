# models

Small, final models that ship to the web page: weights as JSON, and neural
network weights as `.npz` files run with numpy only.

- `champion.json`: the champion's weights (`DEFAULT` in
  `bots/heuristic_bot.py` reads this file), evolved by `training/evolve.py`
  in the overnight run of 2026-12-09: generation 18, the run's
  `best-weights.json`, unchanged. To promote other weights, replace this file
  (after checking them on fresh seeds) and update the fingerprints in
  `tests/test_reproducible.py`.
- `personalities/`: the five HeuristicBot personalities (aggressive, turtle,
  good neighbour, leader-basher, opportunist), each `DEFAULT_M4` with a few
  weights changed. `bots/personalities.py` says what each one changes and
  why; rewrite these files with `python -m bots.personalities` after
  changing it.

Training checkpoints and other large files go in `runs/`, which Git ignores.
Never commit a file over 50 MB.
