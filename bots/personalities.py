"""Personality bots: HeuristicBots with hand-set weights that play in
recognisable styles (CLAUDE.md section 6, stage 0).

Each personality is the M4 weights, ``DEFAULT_M4`` (bots/heuristic_bot.py),
with a few weights changed, a change that can be said in one line
(``about``): an aggressive player, a turtle, a good neighbour who plays
tit-for-tat, a leader-basher and an opportunist who hunts weak players
holding cards.

**Sparring partners only** (decided 2026-12-08, M5 step 1). The AI is one
bot, the champion (``DEFAULT``), tuned for the best placement score at any
table. The personalities stay as they were at the end of M4, frozen, to
make the tables it trains and is tested at varied: a good-neighbour style
only works when the table cooperates, so the champion must also hold up
against aggressive and turtling players. They aren't developed further.

The weights ship as JSON in ``models/personalities/<name>.json`` (the web
page loads them from there too), and the bots read them from those files.
``personality_weights(name)`` is what each file must hold: ``DEFAULT_M4``
with the personality's ``changes``; tests/test_personalities.py checks they
agree. If the list of features changes, rewrite the files from the project
folder with:

    python -m bots.personalities

The changes were chosen on tuning games (seeds 10000 and up), never on the
seeds results are reported on: each personality had to show its style
clearly in eval/style.py's numbers against five M4 ``DEFAULT`` bots,
without throwing its games away. Python and numpy only, so it runs in the browser.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from bots.heuristic_bot import DEFAULT_M4, HeuristicBot, check_weights, load_weights, save_weights

#: Where the weights files live: models/personalities/ next to bots/, on
#: the Mac and in the browser alike (scripts/build_web.py copies them).
FOLDER = Path(__file__).resolve().parent.parent / "models" / "personalities"


class Personality(NamedTuple):
    """A personality: its label (as the page shows it), what it does in one
    line, and the weights it changes from ``DEFAULT_M4``."""

    label: str
    about: str
    changes: dict


#: The five personalities, in the order the page and reports list them.
PERSONALITIES: dict[str, Personality] = {
    "aggressive": Personality(
        "Aggressive",
        "Attacks a lot: a lower bar for attacking, and less worry about losses and thin borders.",
        {
            "attack": -1.1,
            "expected_losses": -3.0,
            "thin_after": -0.5,
        },
    ),
    "turtle": Personality(
        "Turtle",
        "Stacks and guards its continents, and attacks only at great odds.",
        {
            "attack": -1.8,
            "expected_losses": -8.0,
            "thin_after": -1.5,
            "stack": 2.0,
            "defend_continent": 6.0,
            "border_exposure": -0.8,
        },
    ),
    "good_neighbour": Personality(
        "Good neighbour",
        "Tit-for-tat: keeps truces and leaves bonuses alone while others do, hits back hard and holds a grudge.",
        {
            "truce_partner": -1.2,
            "bonus_truce": -2.5,
            "hit_back": 0.6,
            "grudge": 0.6,
            "ongoing_war": 0.3,
        },
    ),
    "leader_basher": Personality(
        "Leader-basher",
        "Goes after whoever is ahead or closest to winning, joins in when others do, and won't play kingmaker.",
        {
            "leader_gap": 2.0,
            "target_closeness": 1.5,
            "join_in": 1.0,
            "kingmaking": -1.5,
        },
    ),
    "opportunist": Personality(
        "Opportunist",
        "Hunts weak players holding cards and knockout chains, whoever that helps.",
        {
            "prey": 3.0,
            "knockout": 1.5,
            "knockout_cards": 3.0,
            "leaves_prey": 0.0,
            "kingmaking": 0.0,
        },
    ),
}


def personality_weights(name: str) -> dict[str, float]:
    """``DEFAULT_M4`` with personality ``name``'s changes: what its file holds."""
    return check_weights({**DEFAULT_M4, **_personality(name).changes})


def weights_path(name: str) -> Path:
    """Personality ``name``'s weights file."""
    _personality(name)
    return FOLDER / f"{name}.json"


@cache
def _loaded(name: str) -> tuple:
    return tuple(load_weights(weights_path(name)).items())


def load_personality(name: str) -> dict[str, float]:
    """Personality ``name``'s weights, read from its file (once, then kept)."""
    return dict(_loaded(name))


def personality_bot(name: str, rng: np.random.Generator) -> HeuristicBot:
    """A HeuristicBot with personality ``name``'s weights, named by its label."""
    return HeuristicBot(load_personality(name), rng, name=_personality(name).label)


def write_files(folder: Path = FOLDER) -> list[Path]:
    """Write every personality's weights file into ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, p in PERSONALITIES.items():
        changed = {k: {"default": DEFAULT_M4.get(k, 0.0), "here": float(v)} for k, v in p.changes.items()}
        path = folder / f"{name}.json"
        save_weights(personality_weights(name), path, name, label=p.label, about=p.about, changed_from_default=changed)
        written.append(path)
    return written


def _personality(name: str) -> Personality:
    try:
        return PERSONALITIES[name]
    except KeyError:
        raise ValueError(f"unknown personality {name!r} (known: {', '.join(PERSONALITIES)})") from None


if __name__ == "__main__":
    for path in write_files():
        print(f"Wrote {path.relative_to(FOLDER.parent.parent)}")
