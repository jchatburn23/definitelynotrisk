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

Milestones M1 and M2 are done: the classic map, and the full rules for 2 to 6
players (6-player free-for-all by default) in `engine/`, with 445 tests.
10,000 games between random bots ran with no errors.

M3, playing in the browser, is under way. The engine now runs in a web page
through [Pyodide](https://pyodide.org) and plays exactly the same games there
as in Python (below). Next come the map and a human player. See
[`CLAUDE.md` section 8](CLAUDE.md#8-milestones) for all the milestones.

## Running it

You need [conda](https://conda-forge.org/download/). From this folder:

```bash
conda env create -f environment.yml   # one-off: creates the `risk` environment
conda activate risk
python -m pytest                      # runs all the tests
python scripts/random_games.py        # 10,000 random games: checks for errors, measures speed
```

To watch six random bots play in your browser:

```bash
python scripts/build_web.py           # copies engine/ and bots/ into web/py/
cd web
python -m http.server 8000            # a local web server; stop it with Ctrl+C
```

Then open http://localhost:8000 (or http://localhost:8000/?seed=7 for game 7).
The first load downloads Pyodide and numpy from the jsDelivr CDN, so it needs
the internet.

To check the page against Python without opening a browser yourself:

```bash
python scripts/seed_result.py 7       # game 7's winner and finishing order, in Python
python scripts/check_browser.py       # plays the page in headless Chrome and compares
```

## Same game in the browser

The page runs the same Python engine as everything else, so a seed gives the
same game there as on a computer. Game 0 (the page's default), checked with
`scripts/check_browser.py` on 2026-12-07:

| | Browser | Python on the Mac |
|---|---|---|
| Versions | Pyodide 314.0.8: Python 3.14.2, numpy 2.4.6 | Python 3.12.16, numpy 2.5.5 |
| Winner | Player 0 | Player 0 |
| Finishing order | 0, 5, 2, 3, 4, 1 | 0, 5, 2, 3, 4, 1 |
| Length | 118 rounds, 355 turns, 3,672 moves | 118 rounds, 355 turns, 3,672 moves |

Players are numbered by seat, 0 to 5. Game 7 matched too (player 3 wins;
3, 1, 0, 5, 4, 2), as did every game in the 20-game speed test below.

## How it's organised

| Folder | What's in it |
|---|---|
| `engine/` | The game rules, in pure Python and numpy, so the same code runs in training, tests and the browser (through Pyodide) |
| `bots/` | Players: random, greedy, evolved and neural |
| `training/` | Evolution and self-play training scripts |
| `eval/` | Tournaments, and win rates with confidence intervals |
| `tests/` | A pytest test for every rule |
| `web/` | The static web page (no server): `index.html`, `app.js`, and `bridge.py`, the page's own Python |
| `scripts/` | Helper scripts, such as building the web page |
| `models/` | Small, final trained models that the web page uses |

## Speed

Six `RandomBot`s playing the default rules (6-player FFA, fixed cards, Balanced
Blitz, a draw after 200 rounds), measured with `scripts/random_games.py` over
10,000 games:

| | Games per second |
|---|---|
| One core | 20 |
| All 10 cores | 137 |

An average game lasts 97 rounds and about 3,200 moves, so one core runs about
64,000 moves a second. Random bots choose instantly; smarter bots will be slower.

In the browser, the same Python runs at about half that speed. Both sides
played the same 20 games (seeds 0 to 19, 58,356 moves), timed with
`scripts/check_browser.py` in three runs:

| | Moves per second |
|---|---|
| Python on the Mac (one core) | about 62,000 |
| Browser (Pyodide 314.0.8 in Chrome, same Mac) | about 30,500 (49%) |

So a whole random game takes about a tenth of a second in the browser.

Measured on 2026-12-07 on a MacBook with Apple Silicon (10 cores: 6
performance and 4 efficiency), Python 3.12 and numpy 2.5; the browser was
headless Google Chrome 158.
