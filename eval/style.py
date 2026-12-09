"""How a bot plays, beyond whether it wins: its style numbers.

``StyleStats`` watches a game like eval/table_stats.py's ``TableStats``
(``observe(before, action, after)`` after every move; ``play_game(...,
watchers=[style])``) and counts, for every seat:

- **Attacks per turn.** An attack counts once per territory attacked per
  turn, however many rolls it took (as in bots/memory.py), and a turn is one
  of the player's own turns.
- **Average win chance** of its attacks: the blitz win chance (the game's
  dice mode, from bots/odds.py, the bots' own odds) of the first attack on
  each territory each turn, with the troops committed. For a single roll,
  it's the chance of blitzing with all but one.
- **Armies lost per territory taken:** troops it lost attacking, every roll
  counted, over the territories it captured.
- **Leader ratio:** of its attacks made while another player led (the
  strongest player, ``board_stats`` in bots/features.py, ahead by any
  margin), the share that went at the leader, over the leader's share of
  its options (enemy territories next to its territories with 2 or more
  armies), averaged over those attacks. 1 means no preference; 2 means it
  attacked the leader twice as often as picking targets at random would.
  The JSON also has it for a *runaway* leader (at least ``RUNAWAY`` ahead,
  as in eval/table_stats.py).
- **Attacks on truce partners:** the share of its attacks on a player it had
  a truce with when its turn began: a shared border quiet for
  ``TRUCE_TURNS`` turns (bots/memory.py, which this watcher keeps its own of,
  from public information).
- **Hitting back within a round:** when players attacked it since its last
  turn and still border it, the share of them it attacks in its next turn,
  before their next turn comes round.
- **Bonus breaks:** captures from a player who owned the whole continent.
- **Rounds holding a continent:** its turns that began with it owning at
  least one whole continent, so turns a bonus was paid.
- **Knockouts:** players it knocked out.
- **Trading or waiting** (M5 step 1): its *optional* trades (a trade phase
  in which it held a set and fewer than 5 cards, so it could skip) and how
  many it skipped (waited); all its trades, and how many paid 10 (one of
  each, with fixed cards).
- **Missed kills** (M5 step 1): times it ended its attacks while the
  knockout planner (bots/knockout.py) gave it at least a ``KILL_ON`` (90%)
  chance of knocking out a player holding cards this turn; and of those,
  how many with a victim holding 3 or more.
- **Turns with a card** (M5 step 2): its turns that ended with at least one
  capture, so it drew a card (if the pile had one).
- **Big move-ins** (M5 step 2): captures by a blitz with all the troops
  that could attack, after which it could move in ``BIG_MOVE_IN`` (20)
  troops or more: how many moved at least three quarters of them
  ("most"), how many moved between 35% and 65% ("about half") and the
  average share moved. A capture by a blitz with fewer troops (a card grab,
  which moves in the fewest on purpose) or a single roll isn't counted, nor
  is a capture that ends the game, which moves in by itself.
- **Stacks** (M5 step 2): at the start of each of its turns, its front-line
  territories (next to an enemy) holding 2 armies or more, and how many of
  those are small (under a tenth of its troops, at least 6, as
  bots/features.py counts them for ``small_stacks``).
- **Rounds holding Asia** (M5 step 2): its turns that began with it owning
  all of Asia. A table shouldn't let anyone settle there.

``style_summary`` adds a bot's numbers up over many games, with its average
finishing position, rounds a game and draws; ``style_table`` prints them.
eval/tournament.py keeps the candidate's numbers for every game, and
eval/league.py every seat's.

Run it from the project folder to get the style table, DEFAULT and each
personality one at a time against five of a field bot:

    python eval/style.py --field heuristic --seeds 250
    python eval/style.py --field greedy --seeds 500 --candidates heuristic heuristic_turtle

It plays those tournaments with eval/tournament.py (at most 6 worker
processes by default, ``--workers``), so the one-vs-field results come with
it, and saves everything to ``runs/style-<field>.json``. Python and numpy
only.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # so `engine` and `bots` import when run as a script

import numpy as np  # noqa: E402

from bots.features import board_stats  # noqa: E402
from bots.knockout import Planner  # noqa: E402
from bots.memory import TRUCE_TURNS, Memory  # noqa: E402
from bots.odds import win_chance  # noqa: E402
from bots.features import SMALL_LEAST, SMALL_SHARE  # noqa: E402
from engine.actions import Attack, EndAttack, MoveIn, SkipTrade, TradeCards  # noqa: E402
from engine.cards import MUST_TRADE_AT, ONE_OF_EACH_VALUE, fixed_value  # noqa: E402
from engine.game import is_knockout_trade  # noqa: E402
from engine.map_classic import CONTINENT_INDEX, CONTINENT_TERRITORIES, NEIGHBOURS, TERRITORY_CONTINENT  # noqa: E402
from eval.table_stats import RUNAWAY  # noqa: E402

_CONTINENT_OF = TERRITORY_CONTINENT.tolist()

#: Ending attacks while a knockout at least this likely was on is a missed kill.
KILL_ON = 0.9

#: A capture after which at least this many troops could move in is a big one.
BIG_MOVE_IN = 20

_ASIA = CONTINENT_TERRITORIES[CONTINENT_INDEX["asia"]]

#: What StyleStats counts for each seat in one game.
COUNTS = (
    "turns",
    "attacks",
    "win_chance",  # summed over attacks
    "armies_lost",
    "captures",
    "leader_attacks",  # attacks made while another player led
    "on_leader",
    "leader_by_chance",  # the leader's share of the options, summed over those attacks
    "runaway_attacks",
    "runaway_on_leader",
    "runaway_by_chance",
    "truce_attacks",
    "hit_back_chances",
    "hit_backs",
    "bonus_breaks",
    "continent_turns",
    "knockouts",
    "optional_trades",
    "waited",
    "trades",
    "trades_paying_10",
    "missed_kills",
    "missed_kills_3_cards",
    "card_turns",
    "big_move_ins",
    "big_move_ins_most",
    "big_move_ins_half",
    "big_moved_share",  # summed over big move-ins
    "front_stacks",
    "small_stacks",
    "asia_turns",
)


class StyleStats:
    """Every seat's style numbers in one game (see the module docstring).
    Call ``observe`` after every move from the first; ``result()`` gives a
    dict of ``COUNTS`` for each seat."""

    def __init__(self, num_players: int = 6) -> None:
        self.num_players = num_players
        self.memory = Memory(num_players)  # public information only, for truces
        self.counts = [dict.fromkeys(COUNTS, 0) for _ in range(num_players)]
        self._started = False
        self._player: int | None = None  # whose turn it is
        self._targets: set[int] = set()  # territories attacked this turn
        self._truce: frozenset = frozenset()  # their truce partners when the turn began
        self._chances: frozenset = frozenset()  # players to hit back at this turn
        self._hit: set[int] = set()
        self._attacked_by = [set() for _ in range(num_players)]  # since each player's last turn began
        self._full_blitz = False  # was the last attack a blitz with every troop that could attack?

    def observe(self, before, action, after) -> None:
        if not self._started:
            self._started = True
            self._turn_starts(before)
        kind = type(action)
        if kind is Attack:
            self._attack(before, action, after)
        elif kind is EndAttack:
            self._end_attack(before)
        elif kind is MoveIn:
            self._move_in(before, action)
        elif before.phase == "trade":
            self._trade(before, action)
        self.memory.observe(before, action, after)
        if after.turn != before.turn or (after.phase == "game_over" and before.phase != "game_over"):
            if before.captured_this_turn or (after.phase == "game_over" and after.captured_this_turn):
                self.counts[before.current_player]["card_turns"] += 1
            self._turn_ends()
            if after.phase != "game_over":
                self._turn_starts(after)

    def _turn_starts(self, state) -> None:
        p = state.current_player
        c = self.counts[p]
        c["turns"] += 1
        owners = state.owners.tolist()
        if any(all(owners[t] == p for t in members) for members in CONTINENT_TERRITORIES):
            c["continent_turns"] += 1
            if all(owners[t] == p for t in _ASIA):
                c["asia_turns"] += 1
        armies = state.armies.tolist()
        small = max(SMALL_LEAST, SMALL_SHARE * sum(a for t, a in enumerate(armies) if owners[t] == p))
        for t, o in enumerate(owners):
            if o == p and armies[t] >= 2 and any(owners[n] != p for n in NEIGHBOURS[t]):
                c["front_stacks"] += 1
                c["small_stacks"] += armies[t] < small
        quiet = self.memory.quiet[p]
        self._truce = frozenset(q for q in range(self.num_players) if q != p and quiet[q] >= TRUCE_TURNS)
        neighbours = {owners[n] for t, o in enumerate(owners) if o == p for n in NEIGHBOURS[t]}
        self._chances = frozenset(b for b in self._attacked_by[p] if b in neighbours and b != p)
        self._attacked_by[p] = set()
        self._player, self._targets, self._hit = p, set(), set()

    def _turn_ends(self) -> None:
        c = self.counts[self._player]
        c["hit_back_chances"] += len(self._chances)
        c["hit_backs"] += len(self._hit)
        self._chances = frozenset()

    def _attack(self, before, action, after) -> None:
        p = before.current_player
        c = self.counts[p]
        s, t = int(action.source), int(action.target)
        owners, armies = before.owners.tolist(), before.armies.tolist()
        self._full_blitz = action.blitz and (action.commit is None or action.commit >= armies[s] - 1)
        b = owners[t]
        captured = int(after.owners[t]) == p
        self._attacked_by[b].add(p)
        # Captured: the troops left at the source, plus any that already
        # moved in (only when the capture ended the game).
        left = int(after.armies[s]) + (int(after.armies[t]) if captured else 0)
        c["armies_lost"] += armies[s] - left
        if t not in self._targets:
            self._targets.add(t)
            c["attacks"] += 1
            troops = action.commit if action.blitz and action.commit is not None else armies[s] - 1
            c["win_chance"] += win_chance(troops, armies[t], before.rules.dice_mode)
            stats = board_stats(owners, armies, before.num_players)
            if stats.leader != p and stats.dominance > 0:
                leader = stats.leader
                options = {n for x, o in enumerate(owners) if o == p and armies[x] >= 2 for n in NEIGHBOURS[x] if owners[n] != p}
                share = sum(owners[n] == leader for n in options) / len(options)
                c["leader_attacks"] += 1
                c["on_leader"] += b == leader
                c["leader_by_chance"] += share
                if stats.dominance >= RUNAWAY:
                    c["runaway_attacks"] += 1
                    c["runaway_on_leader"] += b == leader
                    c["runaway_by_chance"] += share
            if b in self._truce:
                c["truce_attacks"] += 1
            if b in self._chances:
                self._hit.add(b)
        if captured:
            c["captures"] += 1
            if all(owners[x] == b for x in CONTINENT_TERRITORIES[_CONTINENT_OF[t]]):
                c["bonus_breaks"] += 1
            if not (after.owners == b).any():
                c["knockouts"] += 1

    def _move_in(self, before, action) -> None:
        source, _, _ = before.pending_move_in
        most = int(before.armies[source]) - 1
        if most >= BIG_MOVE_IN and self._full_blitz:
            c = self.counts[before.current_player]
            share = action.armies / most
            c["big_move_ins"] += 1
            c["big_move_ins_most"] += share >= 0.75
            c["big_move_ins_half"] += 0.35 <= share <= 0.65
            c["big_moved_share"] += share

    def _trade(self, before, action) -> None:
        c = self.counts[before.current_player]
        if len(before.hands[before.current_player]) < MUST_TRADE_AT and not is_knockout_trade(before):
            c["optional_trades"] += 1
            c["waited"] += type(action) is SkipTrade
        if type(action) is TradeCards:
            c["trades"] += 1
            c["trades_paying_10"] += fixed_value(action.cards) == ONE_OF_EACH_VALUE

    def _end_attack(self, before) -> None:
        """A missed kill: a knockout of a player holding cards was on at
        ``KILL_ON`` or better. Card counts only, never the cards."""
        p = before.current_player
        planner = None
        missed = 0
        for d in range(self.num_players):
            cards = len(before.hands[d])
            if d == p or not cards:
                continue
            if planner is None:
                planner = Planner(before.owners.tolist(), before.armies.tolist(), p, before.rules.dice_mode)
                victims = set(planner.victims())
            if d in victims:
                plan = planner.best(d)
                if plan is not None and plan.chance >= KILL_ON:
                    missed = max(missed, 2 if cards >= 3 else 1)
        if missed:
            c = self.counts[p]
            c["missed_kills"] += 1
            c["missed_kills_3_cards"] += missed == 2

    def result(self) -> list[dict]:
        """``COUNTS`` for every seat, as plain numbers."""
        return [{k: (float(v) if k.endswith(("chance", "share")) else int(v)) for k, v in c.items()} for c in self.counts]


def _ratio(a, b):
    return a / b if b else None


def style_summary(games: list[dict]) -> dict | None:
    """One bot's style over ``games``, each ``{"style": counts, "position",
    "rounds", "draw"}`` (as eval/tournament.py and eval/league.py record
    them): the numbers in the module docstring, plus its average finishing
    position, rounds a game and draws. None if no game has style counts."""
    games = [g for g in games if g.get("style")]
    if not games:
        return None
    n = len(games)
    t = {k: sum(g["style"].get(k, 0) for g in games) for k in COUNTS}  # older runs lack the newer counts
    draws = sum(bool(g["draw"]) for g in games)
    return {
        "games": n,
        "attacks_per_turn": _ratio(t["attacks"], t["turns"]),
        "attack_win_chance": _ratio(t["win_chance"], t["attacks"]),
        "armies_lost_per_capture": _ratio(t["armies_lost"], t["captures"]),
        "leader_ratio": _ratio(t["on_leader"], t["leader_by_chance"]),
        "leader_attack_share": _ratio(t["on_leader"], t["leader_attacks"]),
        "leader_share_by_chance": _ratio(t["leader_by_chance"], t["leader_attacks"]),
        "runaway_leader_ratio": _ratio(t["runaway_on_leader"], t["runaway_by_chance"]),
        "truce_attack_share": _ratio(t["truce_attacks"], t["attacks"]),
        "hit_back_rate": _ratio(t["hit_backs"], t["hit_back_chances"]),
        "bonus_breaks_per_game": t["bonus_breaks"] / n,
        "continent_rounds_per_game": t["continent_turns"] / n,
        "knockouts_per_game": t["knockouts"] / n,
        "waited_share": _ratio(t["waited"], t["optional_trades"]),
        "trades_paying_10_share": _ratio(t["trades_paying_10"], t["trades"]),
        "trades_per_game": t["trades"] / n,
        "missed_kills_per_game": t["missed_kills"] / n,
        "missed_kills_3_cards_per_game": t["missed_kills_3_cards"] / n,
        "card_turn_share": _ratio(t["card_turns"], t["turns"]),
        "big_move_ins_per_game": t["big_move_ins"] / n,
        "big_move_in_most_share": _ratio(t["big_move_ins_most"], t["big_move_ins"]),
        "big_move_in_half_share": _ratio(t["big_move_ins_half"], t["big_move_ins"]),
        "big_moved_share": _ratio(t["big_moved_share"], t["big_move_ins"]),
        "front_stacks_per_turn": _ratio(t["front_stacks"], t["turns"]),
        "small_stacks_per_turn": _ratio(t["small_stacks"], t["turns"]),
        "small_stack_share": _ratio(t["small_stacks"], t["front_stacks"]),
        "asia_rounds_per_game": t["asia_turns"] / n,
        "average_position": float(np.mean([g["position"] for g in games])),
        "rounds_per_game": float(np.mean([g["rounds"] for g in games])),
        "draws": draws,
        "draw_rate": draws / n,
        "totals": t,
    }


#: The table's columns: (heading, key in style_summary, format).
COLUMNS = (
    ("Attacks a turn", "attacks_per_turn", "{:.2f}"),
    ("Win chance", "attack_win_chance", "{:.0%}"),
    ("Lost per capture", "armies_lost_per_capture", "{:.2f}"),
    ("Leader ratio", "leader_ratio", "{:.2f}"),
    ("On truce partners", "truce_attack_share", "{:.1%}"),
    ("Hits back", "hit_back_rate", "{:.0%}"),
    ("Bonus breaks", "bonus_breaks_per_game", "{:.1f}"),
    ("Rounds holding", "continent_rounds_per_game", "{:.1f}"),
    ("Knockouts", "knockouts_per_game", "{:.2f}"),
    ("Missed kills", "missed_kills_per_game", "{:.2f}"),
    ("Optional trades waited", "waited_share", "{:.0%}"),
    ("Trades paying 10", "trades_paying_10_share", "{:.0%}"),
    ("Turns with a card", "card_turn_share", "{:.0%}"),
    ("Big move-ins: most", "big_move_in_most_share", "{:.0%}"),
    ("Big move-ins: half", "big_move_in_half_share", "{:.0%}"),
    ("Small stacks a turn", "small_stacks_per_turn", "{:.2f}"),
    ("Rounds holding Asia", "asia_rounds_per_game", "{:.2f}"),
    ("Position", "average_position", "{:.2f}"),
    ("Rounds", "rounds_per_game", "{:.1f}"),
    ("Draws", "draw_rate", "{:.1%}"),
)


def style_table(rows: list[tuple[str, dict]]) -> str:
    """A Markdown table of ``(name, style_summary)`` rows."""

    def cell(value, fmt):
        return "–" if value is None else fmt.format(value)

    lines = [
        "| Bot | " + " | ".join(h for h, _, _ in COLUMNS) + " |",
        "|---|" + "---|" * len(COLUMNS),
    ]
    for name, s in rows:
        lines.append(f"| {name} | " + " | ".join(cell(s[k], fmt) for _, k, fmt in COLUMNS) + " |")
    return "\n".join(lines)


def main() -> None:
    import argparse
    import json
    import time

    from bots.personalities import PERSONALITIES
    from eval.tournament import BOTS, DEFAULT_WORKERS, report, run_tournament

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default = ["heuristic"] + [f"heuristic_{p}" for p in PERSONALITIES]
    parser.add_argument("--candidates", nargs="+", default=default, choices=BOTS, help="the bots to measure (default DEFAULT and the five personalities)")
    parser.add_argument("--field", default="heuristic", choices=BOTS, help="the bot in the other five seats (default heuristic)")
    parser.add_argument("--seeds", type=int, default=250, help="seeds for each candidate; each gives 6 games (default 250)")
    parser.add_argument("--first-seed", type=int, default=0, help="the first seed (default 0)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"processes (default {DEFAULT_WORKERS})")
    parser.add_argument("--name", help="saves to runs/style-<name>.json (default: the field)")
    args = parser.parse_args()

    seeds = range(args.first_seed, args.first_seed + args.seeds)
    start = time.perf_counter()
    runs = {}
    for candidate in args.candidates:
        summary = run_tournament(candidate, args.field, seeds, workers=args.workers)
        print(report(summary), flush=True)
        runs[candidate] = summary
    seconds = time.perf_counter() - start
    rows = [(BOTS[c][1], runs[c]["style"]) for c in args.candidates]
    print(f"\nStyle against five {BOTS[args.field][1]}s, seeds {seeds.start} to {seeds.stop - 1} "
          f"({len(seeds) * 6:,} games each, {seconds / 60:.1f} minutes in all):\n")
    print(style_table(rows))
    out = ROOT / "runs" / f"style-{args.name or args.field}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"field": args.field, "seconds": seconds, "runs": runs}, indent=1) + "\n")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
