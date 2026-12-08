"""eval/table_stats.py: bonus breaks, continent holds and attacks on a
runaway leader, counted from hand-made moves; and the tournament's summary
of them."""

import numpy as np
import pytest
from positions import T, board, share_out, watched_step

from bots.features import board_stats
from engine.actions import Attack, EndAttack, MoveIn, Place, SkipFortify
from engine.rules import RuleSet
from eval.table_stats import RUNAWAY, TableStats, continent_owners
from eval.tournament import run_tournament, table_summary

THREE = RuleSet(num_players=3)
AUSTRALIA = ("indonesia", "new_guinea", "western_australia", "eastern_australia")


def move_in_all(state):
    source, _, _ = state.pending_move_in
    return MoveIn(int(state.armies[source]) - 1)


def pass_turn(state, rng, stats):
    """A whole turn without attacking: every army on the player's first territory."""
    first = int(np.flatnonzero(state.owners == state.current_player)[0])
    for action in (Place(first, state.armies_to_place), EndAttack(), SkipFortify()):
        state = watched_step(state, action, rng, stats)
    return state


def test_breaking_a_bonus_ends_a_hold_and_completing_a_continent_starts_one():
    rng, stats = np.random.default_rng(0), TableStats()
    # Player 2 holds Australia and Argentina; player 0 takes Australia from Siam.
    state = board({"siam": 40}, {"argentina": (2, 1), **{t: (2, 1) for t in AUSTRALIA}}, rules=THREE)
    assert continent_owners(state.owners.tolist())[5] == 2
    path = [("siam", "indonesia"), ("indonesia", "new_guinea"), ("new_guinea", "western_australia"), ("western_australia", "eastern_australia")]
    for source, target in path:
        state = watched_step(state, Attack(T[source], T[target]), rng, stats)
        assert state.owners[T[target]] == 0
        state = watched_step(state, move_in_all(state), rng, stats)
    assert stats.bonus_breaks == 1  # only the first capture broke a bonus
    assert stats.holds == [{"continent": 5, "player": 2, "paid": 0}]  # broken before player 2's next turn
    for action in (EndAttack(), SkipFortify()):
        state = watched_step(state, action, rng, stats)
    state = pass_turn(state, rng, stats)  # player 1
    state = pass_turn(state, rng, stats)  # player 2
    assert state.current_player == 0  # player 0's turn starts: the bonus is paid
    stats.finish(state)
    australia = [(h["player"], h["paid"]) for h in stats.holds if h["continent"] == 5]
    assert australia == [(2, 0), (0, 1)]
    # Player 1 held North America, Europe and Africa all along: one turn each.
    assert sorted((h["continent"], h["player"], h["paid"]) for h in stats.holds if h["continent"] != 5) == [(0, 1, 1), (2, 1, 1), (3, 1, 1)]
    result = stats.result()
    assert result["bonus_breaks"] == 1 and sorted(result["holds"]) == [0, 1, 1, 1, 1]
    assert result["attacks"] == 4


def test_a_hold_pays_once_for_every_turn_the_holder_starts():
    rng, stats = np.random.default_rng(0), TableStats()
    # Player 1 holds Australia from the start; nobody attacks for two rounds.
    state = board({"ukraine": 3}, {t: (1, 3) for t in AUSTRALIA}, rules=THREE, rest=2, phase="reinforce", armies_to_place=3)
    for _ in range(6):
        state = pass_turn(state, rng, stats)
    stats.finish(state)
    # Player 2, who holds the rest, holds the other continents but Europe.
    assert [(h["continent"], h["player"], h["paid"]) for h in stats.holds if h["continent"] == 5] == [(5, 1, 2)]
    assert all(h["paid"] == 2 for h in stats.holds) and len(stats.holds) == 5


def runaway_board():
    """Player 1 leads by far: 20 territories to the others' 5 or so. Player
    0 holds Ukraine (20), next to Afghanistan (player 1) and Middle East
    (player 2), and four more territories with 1 army each."""
    ids = list(T)
    mine = ["ukraine", "scandinavia", "northern_europe", "southern_europe", "ural"]
    rest = [t for t in ids if t not in mine and t not in ("afghanistan", "middle_east")]
    shares = {0: mine, 1: ["afghanistan"] + rest[:19], 2: ["middle_east"], 3: [], 4: [], 5: []}
    for i, t in enumerate(rest[19:]):
        shares[2 + i % 4].append(t)
    state = share_out(shares)
    for t in mine:
        state.armies[T[t]] = 1
    state.armies[T["ukraine"]] = 20
    return state


def test_attacks_on_a_runaway_leader_and_the_share_by_chance():
    state = runaway_board()
    owners, armies = state.owners.tolist(), state.armies.tolist()
    s = board_stats(owners, armies, 6)
    assert s.leader == 1 and s.dominance >= RUNAWAY
    rng = np.random.default_rng(0)
    on_leader, on_other = TableStats(), TableStats()
    watched_step(state, Attack(T["ukraine"], T["afghanistan"], blitz=False, dice=1), rng, on_leader)
    watched_step(state, Attack(T["ukraine"], T["middle_east"], blitz=False, dice=1), rng, on_other)
    # Ukraine is player 0's only territory with 2 or more armies; its enemy
    # neighbours are Afghanistan (the leader's) and Middle East.
    for stats, hit in ((on_leader, 1), (on_other, 0)):
        r = stats.result()
        assert (r["attacks"], r["runaway_attacks"], r["runaway_on_leader"]) == (1, 1, hit)
        assert r["runaway_leader_targets"] == pytest.approx(1 / 2)
    # The same territory attacked twice in a turn counts once.
    twice = TableStats()
    after = watched_step(state, Attack(T["ukraine"], T["afghanistan"], blitz=False, dice=1), rng, twice)
    watched_step(after, Attack(T["ukraine"], T["afghanistan"], blitz=False, dice=1), rng, twice)
    assert twice.result()["attacks"] == 1


def test_no_runaway_leader_no_runaway_attacks():
    state = board({"brazil": 9}, {"north_africa": (2, 2)}, rules=RuleSet(num_players=3))
    state.owners[state.owners == 1] = 2  # player 2 holds everything else: but player 0 attacks the leader
    state.owners[T["peru"]] = 1
    s = board_stats(state.owners.tolist(), state.armies.tolist(), 3)
    stats = TableStats()
    watched_step(state, Attack(T["brazil"], T["peru"], blitz=False, dice=1), np.random.default_rng(0), stats)
    r = stats.result()
    assert r["attacks"] == 1
    assert r["runaway_attacks"] == (1 if s.dominance >= RUNAWAY else 0)


def test_the_tournament_adds_the_table_stats_up():
    summary = run_tournament("greedy", "greedy", [0, 1], workers=1)
    games = summary["results"]
    assert all("table" in g for g in games)
    t = summary["table"]
    assert t == table_summary(games)
    breaks = sum(g["table"]["bonus_breaks"] for g in games)
    assert t["bonus_breaks_per_game"] == pytest.approx(breaks / len(games))
    assert t["bonus_breaks_per_10_rounds"] == pytest.approx(10 * breaks / sum(g["rounds"] for g in games))
    holds = [h for g in games for h in g["table"]["holds"]]
    assert t["holds"] == len(holds) > 0
    assert t["hold_turns_mean"] == pytest.approx(np.mean(holds))
    if t["runaway_attacks"]:
        assert 0 <= t["runaway_on_leader_share"] <= 1 and 0 <= t["runaway_on_leader_by_chance"] <= 1
