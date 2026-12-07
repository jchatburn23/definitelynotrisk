# Strategy game AI (working title)

A Risk-style world-conquest strategy game on the classic 42-territory map that
you can play in your browser, and an AI that teaches itself to play it. The AI
starts with an evolutionary algorithm and moves on to neural-network self-play.
People who play against it always know it's an AI.

This is a non-commercial portfolio project, written mostly by vibe coding with
Claude Code. [`CLAUDE.md`](CLAUDE.md) is the full project brief: the rules
specification, the architecture, the AI roadmap and the decisions so far.

> This project isn't affiliated with or endorsed by Hasbro or SMG.
> RISK is a trademark of Hasbro. The public site uses an original map drawing.

## Status

Milestone M1 is done: the classic map (42 territories, 6 continents, 83 borders)
is in `engine/map_classic.py`, with tests. Next is M2, the full 1v1 rules. See
[`CLAUDE.md` section 8](CLAUDE.md#8-milestones) for all the milestones.

## Running it

You need [conda](https://conda-forge.org/download/). From this folder:

```bash
conda env create -f environment.yml   # one-off: creates the `risk` environment
conda activate risk
python -m pytest                      # runs all the tests
```

## How it's organised

| Folder | What's in it |
|---|---|
| `engine/` | The game rules, in pure Python and numpy, so the same code runs in training, tests and the browser (through Pyodide) |
| `bots/` | Players: random, greedy, evolved and neural |
| `training/` | Evolution and self-play training scripts |
| `eval/` | Tournaments, and win rates with confidence intervals |
| `tests/` | A pytest test for every rule |
| `web/` | The static web page (no server) |
| `scripts/` | Helper scripts, such as building the web page |
| `models/` | Small, final trained models that the web page uses |

## Speed

Games per second: not measured yet. It's first measured in milestone M2.
