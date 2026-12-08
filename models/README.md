# models

Small, final models that ship to the web page: weights as JSON, and neural
network weights as `.npz` files run with numpy only.

- `personalities/`: the five HeuristicBot personalities (aggressive, turtle,
  good neighbour, leader-basher, opportunist), each `DEFAULT` with a few
  weights changed. `bots/personalities.py` says what each one changes and
  why; rewrite these files with `python -m bots.personalities` after
  changing it.
- Evolved weights (M5) will go here too.

Training checkpoints and other large files go in `runs/`, which Git ignores.
Never commit a file over 50 MB.
