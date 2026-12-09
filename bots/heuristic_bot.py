"""HeuristicBot: scores a short list of candidate moves with weights · features.

The stage 1 bot (CLAUDE.md section 6). Its weights are a dict of named
floats, one per feature in bots/features.py (a missing name counts as 0).
The champion's weights, ``DEFAULT``, were evolved by training/evolve.py and
are read from models/champion.json; older hand-set weights are kept for
comparison (``DEFAULT_M5S2``, ``DEFAULT_M5S1``, ``DEFAULT_M4``). At each
decision it lists a few candidates, scores each one as the sum of weight x
feature, and plays the best; the rng breaks exact ties only.

Candidates, decision by decision:

- **Trade:** every valid set in its hand, and skipping when that's allowed.
- **Reinforce:** all its armies on one territory, for every territory that
  borders an enemy, plus one split: half on the best of those and half on
  the second best (it remembers to place the other half there next).
- **Attack:** a blitz with every troop that can go (all but one) for every
  attack it can make, or ending its attacks.
- **Move in:** the fewest, about half, or all but one (as ``legal_actions``).
- **Fortify:** all but one for every pair of territories it can fortify
  between, or skipping.

Ending attacks and skipping a trade or a fortify score 0 on every feature,
so a move is made only if it scores above 0 (an exact tie with doing nothing
is broken by the rng).

**Attacks it could make next.** Placing, moving in and fortifying also count
how much they improve the best attack the bot could then make, scored with
the same weights: their features include that attack's features, less those
of the best attack before. So the bot puts troops where they'll attack what
it wants to attack. For placing, "the best attack" may come from any of its
territories, so armies go where they make its best attack better (which
stacks them); for moving in and fortifying it's the better of the two
territories the move changes. An attack only counts if it beats ending
attacks (scores above 0).

Every move it picks is legal: one ``legal_actions`` lists, except that the
first half of a split places some of the armies, which ``legal_actions``
leaves out to keep its list short but ``step()`` accepts. It sees only public
information plus its own hand, and remembers what others have done through
``observe`` (bots/memory.py). ``explain()`` gives the features behind its
last big decision. Python and numpy only, so it runs in the browser.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from bots.features import (
    ARMIES_LOST,
    CARD_GRAB,
    DEATH_RISK,
    GRAB_CHANCE,
    GRAB_MOST,
    GUARD_CHANCE,
    M5S2,
    PUSH_CHANCE,
    EXPECTED_KILLS,
    EXPECTED_LOSSES,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    FEEDS_LEADER,
    LEAVES_PREY,
    MY_KNOCKOUT_RISK,
    NUM_FEATURES,
    SKIPPABLE,
    THIN_AFTER,
    Context,
    blitz_stats,
    dense,
    min_attackers,
)
from bots.memory import Memory
from engine.actions import (
    Attack,
    EndAttack,
    Fortify,
    MoveIn,
    Place,
    SkipFortify,
    SkipTrade,
    TradeCards,
    action_to_dict,
    fortify_moves,
    move_in_choices,
)
from engine.cards import MUST_TRADE_AT, card_name, valid_sets
from engine.map_classic import NEIGHBOURS, NUM_TERRITORIES, TERRITORY_NAMES
from engine.state import GameState

#: The hand-set weights from M4 (2026-12-08), DEFAULT until M5 step 1, chosen
#: by hand on tuning games (seeds 10000 and up, never the seeds results are
#: reported on). Frozen: the personalities (bots/personalities.py) are these
#: with a few changes, and eval/tournament.py calls them ``heuristic_m4``.
#: They give the M5 step 1 features (trade or wait, the knockout planner)
#: weight 0, so they play exactly as before. Sensible play first: attack
#: only for a reason (a card, a continent, breaking a bonus, a knockout that
#: pays in cards) and where the territory won't just be taken back, stack
#: armies on the front line, and guard continents it owns. Then mild
#: reciprocity (leave quiet neighbours alone, hit back at aggressors) and a
#: clear preference for attacking a runaway leader.
#:
#: M4 step 3 (2026-12-08) added what my game against HeuristicBots showed:
#: leave alone the bonus of a player who has left mine alone (bonus_truce,
#: the strongest change: it alone halved TurtleBot's win rate, but at -2 it
#: also turned 12-20% of games into 200-round draws, so -1.5), think twice
#: before breaking the bonus of someone who can hit back (bonus_retaliation),
#: don't fight non-leaders while someone runs away (feeds_leader, -20 cost
#: too much against GreedyBots), build up next to the leader's biggest stack
#: (contain_leader), and don't leave weak players with cards for the leader
#: to knock out (leaves_prey). continent_income stays 0: valuing big bonuses
#: made TurtleBot win more.
DEFAULT_M4: dict[str, float] = {
    # Decisions
    "attack": -1.6,
    "fortify": -0.05,
    "trade": 0.0,
    # Board
    "win_chance": 1.0,
    "expected_losses": -4.0,
    "expected_kills": 0.3,
    "continent_income": 0.0,
    "continent_holdable": 5.0,
    "takes_continent": 3.0,
    "breaks_continent": 1.0,
    "earns_card": 0.7,
    "border_exposure": -0.3,
    "stack": 1.0,
    "trade_armies": 1.0,
    "cards_held": -0.1,
    "spends_wild": -0.05,
    # Threats and the leader
    "target_strength": 0.4,
    "target_income": 0.1,
    "target_closeness": 0.5,
    "leader_gap": 1.0,
    "press_win": 0.8,
    "removes_threat": 0.6,
    "defend_continent": 3.0,
    "feeds_leader": -12.0,
    "contain_leader": 2.0,
    # Knockout chains
    "knockout": 0.4,
    "knockout_cards": 0.8,
    "prey": 0.4,
    "my_knockout_risk": -1.0,
    "leaves_prey": -1.5,
    # Greed limits
    "thin_after": -1.0,
    "bonus_breaks": -0.3,
    "becomes_leader": -0.3,
    "bonus_retaliation": -0.4,
    # Relationships
    "truce_partner": -0.3,
    "hit_back": 0.25,
    "grudge": 0.15,
    "ongoing_war": 0.1,
    "join_in": 0.3,
    "bonus_truce": -1.5,
    "kingmaking": -0.5,
}

#: The champion's weights in M5 step 1 (2026-12-08), DEFAULT until M5 step
#: 2: the one HeuristicBot meant to get the best placement score it can at any 6-player table
#: (eval/scoring.py). The Turtle personality's weights (it beat DEFAULT_M4 at
#: the sparring tables, +5.3 against +2.1 on the tuning seeds, and matched it
#: against GreedyBots) plus the M5 step 1 features, set by hand on tuning
#: seeds 10000 and up, never the seeds results are reported on:
#:
#: - Knockouts this turn (kill_*): strong, so it no longer ends its attacks
#:   with a likely knockout on (missed kills fell from 7 a game to 0.1).
#: - Trade or wait: it waits for a 10 when the odds are good and nothing
#:   needs the armies now (about a quarter of its optional trades). Waiting
#:   even more (-5 on wait_for_ten) gained nothing; not waiting at all
#:   scored a little lower.
#: - A lower bar for attacking (-1.6) won more against GreedyBots but cost a
#:   lot at mixed tables, so attack stays at the Turtle's -1.8.
#:
#: Frozen since M5 step 2: eval/tournament.py calls it ``heuristic_m5s1``.
#: It gives the M5 step 2 features weight 0, so it plays exactly as before.
DEFAULT_M5S1: dict[str, float] = {
    **DEFAULT_M4,
    # The Turtle personality's changes (bots/personalities.py)
    "attack": -1.8,
    "expected_losses": -8.0,
    "thin_after": -1.5,
    "stack": 2.0,
    "defend_continent": 6.0,
    "border_exposure": -0.8,
    # Trade or wait
    "trade": -0.5,
    "wait_for_ten": -3.0,
    "forced_next_turn": -0.4,
    "trade_defends": 2.0,
    "trade_knockout": 2.0,
    # Knockouts this turn
    "kill_chance": 2.0,
    "kill_cards": 2.0,
    "kill_armies": 1.5,
    "kill_chain": 1.0,
}

#: The champion's weights in M5 step 2 (2026-12-09), DEFAULT until M5 step
#: 3: ``DEFAULT_M5S1`` plus
#: the M5 step 2 features, hand-set so the bot leans the way strong human
#: players play (CLAUDE.md section 6, "How strong players play"), as a
#: starting point for evolution (training/evolve.py), which is free to find
#: its own way. Chosen on tuning seeds 10000 and up, never the seeds results
#: are reported on (decisions log, 2026-12-09):
#:
#: - Move most troops in (big stacks win, small stacks bleed), keep stacks
#:   on the chokepoints that guard my bonuses and thin borders facing
#:   players I trust. These scored best.
#: - Value continents by what they earn against how hard they are to hold
#:   (``continent_hold``: Asia hardly at all), on top of the step 1
#:   champion's ``continent_holdable``: replacing most of that with
#:   ``continent_hold`` cost most of a point against GreedyBots.
#: - Cards most turns: a card grab (the fewest troops for a 90% chance,
#:   moving in the fewest) is worth a little more than its flat cost of
#:   attacking, and losses count in armies too. At twice these weights the
#:   bot grabbed cards it couldn't afford.
#: - Trade 10s rather than smaller sets when the trade is optional.
#: - Break anyone clearly out-earning the table, judged against a fair share
#:   for the players left, and don't become that player; avoid fights early;
#:   grind a weak player with a willing partner and don't betray the partner;
#:   take a knockout when it leaves me strong enough. At a quarter of the
#:   first hand-set weights: at full weight each cost placement score.
#:
#: Frozen since M5 step 3: eval/tournament.py calls it ``heuristic_m5s2``.
#: The overnight evolution run (training/evolve.py) started from these, and
#: still does.
DEFAULT_M5S2: dict[str, float] = {
    **DEFAULT_M5S1,
    # Continents
    "continent_hold": 2.0,
    # Cards
    "card_grab": 0.7,
    "armies_lost": -0.2,
    "trade_below_ten": -0.25,
    # Moving in and stacks
    "moved_share": 0.6,
    "guard_left": 0.3,
    "second_push": 0.3,
    "chokepoint": 2.0,
    "trusted_border": -1.0,
    "small_stacks": -0.5,
    # Balance of power, survival and the trap
    "runaway_target": 0.375,
    "cuts_runaway": 0.5,
    "truce_runaway": 0.15,
    "outearns_table": -0.5,
    "early_fight": -0.125,
    "death_risk": -0.5,
    "trap_grind": 0.2,
    "trap_betray": -0.25,
    "kill_strength": 0.25,
}

#: The hand-set weights from M4 step 2 (2026-12-08), before the features
#: from the game against HeuristicBots (M4 step 3) were added: every new
#: feature 0, and continent_holdable is the old continent_progress. They play
#: exactly the same games as the bot did then (tests/test_reproducible.py).
#: Kept for comparison (eval/tournament.py's ``heuristic_v1``).
DEFAULT_V1: dict[str, float] = {
    # Decisions
    "attack": -1.6,
    "fortify": -0.05,
    "trade": 0.0,
    # Board
    "win_chance": 1.0,
    "expected_losses": -4.0,
    "expected_kills": 0.3,
    "continent_income": 0.0,
    "continent_holdable": 5.0,
    "takes_continent": 3.0,
    "breaks_continent": 1.0,
    "earns_card": 0.7,
    "border_exposure": -0.3,
    "stack": 1.0,
    "trade_armies": 1.0,
    "cards_held": -0.1,
    "spends_wild": -0.05,
    # Threats and the leader
    "target_strength": 0.4,
    "target_income": 0.1,
    "target_closeness": 0.5,
    "leader_gap": 1.0,
    "press_win": 0.8,
    "removes_threat": 0.6,
    "defend_continent": 3.0,
    "feeds_leader": 0.0,
    "contain_leader": 0.0,
    # Knockout chains
    "knockout": 0.4,
    "knockout_cards": 0.8,
    "prey": 0.4,
    "my_knockout_risk": -1.0,
    "leaves_prey": 0.0,
    # Greed limits
    "thin_after": -1.0,
    "bonus_breaks": -0.3,
    "becomes_leader": -0.3,
    "bonus_retaliation": 0.0,
    # Relationships
    "truce_partner": -0.3,
    "hit_back": 0.25,
    "grudge": 0.15,
    "ongoing_war": 0.1,
    "join_in": 0.3,
    "bonus_truce": 0.0,
    "kingmaking": -0.5,
}

#: Scores this close count as a tie, broken by the rng.
TIE = 1e-9

#: The phases whose choices ``explain()`` keeps. Moving in is a detail of an
#: attack, so it isn't one.
BIG_DECISIONS = ("trade", "reinforce", "attack", "fortify")

#: Marks a card-grab candidate (see ``HeuristicBot._attacks``).
GRAB = "grab"

# ---- Weights ---------------------------------------------------------------------------

WEIGHTS_FORMAT = "definitelynotrisk heuristic weights"
WEIGHTS_VERSION = 1


def check_weights(weights) -> dict[str, float]:
    """``weights`` as a dict of every feature name to a float, in feature
    order. A missing name counts as 0; an unknown name, or a value that isn't
    a finite number, raises ValueError."""
    if not isinstance(weights, dict):
        raise ValueError(f"weights must be a dict of feature names to numbers, not {type(weights).__name__}")
    unknown = sorted(set(weights) - set(FEATURE_NAMES), key=str)
    if unknown:
        raise ValueError(f"unknown features {', '.join(map(repr, unknown))} (see bots/features.py)")
    checked = {}
    for name in FEATURE_NAMES:
        value = weights.get(name, 0.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"the weight for {name!r} must be a finite number, not {value!r}")
        checked[name] = float(value)
    return checked


def weights_to_json(weights, name: str | None = None, **notes) -> str:
    """Weights as a JSON document, every feature listed in feature order.
    ``notes`` (plain data, such as ``about="..."``) go in before the weights,
    for people reading the file; ``weights_from_json`` ignores them."""
    clash = sorted(set(notes) & {"format", "version", "name", "weights"})
    if clash:
        raise ValueError(f"{', '.join(clash)} can't be a note: the file uses that name itself")
    data = {"format": WEIGHTS_FORMAT, "version": WEIGHTS_VERSION, "name": name, **notes, "weights": check_weights(weights)}
    return json.dumps(data, indent=1) + "\n"


def weights_from_json(text: str) -> dict[str, float]:
    """The weights in a document from ``weights_to_json``."""
    data = json.loads(text)
    if not isinstance(data, dict) or data.get("format") != WEIGHTS_FORMAT:
        raise ValueError(f"not a weights file (its format should be {WEIGHTS_FORMAT!r})")
    if data.get("version") != WEIGHTS_VERSION:
        raise ValueError(f"weights file version {data.get('version')!r}; this code reads version {WEIGHTS_VERSION}")
    return check_weights(data.get("weights"))


def save_weights(weights, path, name: str | None = None, **notes) -> None:
    """Write weights to a JSON file (``weights_to_json``)."""
    Path(path).write_text(weights_to_json(weights, name, **notes))


def load_weights(path) -> dict[str, float]:
    """Read weights from a JSON file written by ``save_weights``."""
    return weights_from_json(Path(path).read_text())


#: Where the champion's weights live: models/champion.json, next to bots/,
#: on the Mac and in the browser (scripts/build_web.py ships models/).
CHAMPION_FILE = Path(__file__).resolve().parent.parent / "models" / "champion.json"

#: The champion's weights (M5 step 3, 2026-12-09): evolved by
#: training/evolve.py, overnight from ``DEFAULT_M5S2`` (34 generations,
#: 313,344 games), generation 18, the best on the run's held-out tables and
#: confirmed on fresh seeds (decisions log, 2026-12-09). Read from
#: ``CHAMPION_FILE``, so promoting other weights means replacing that file.
DEFAULT: dict[str, float] = load_weights(CHAMPION_FILE)


# ---- The bot ----------------------------------------------------------------------------


def _dot(w: list, terms) -> float:
    return sum(w[i] * x for i, x in terms)


def _sub(a: list, b: list) -> list:
    return [x - y for x, y in zip(a, b)]


def _add(*vectors) -> list:
    return [sum(xs) for xs in zip(*vectors)]


_ZEROS = [0.0] * NUM_FEATURES


def _nothing() -> list:
    return list(_ZEROS)


class _Scorer:
    """Scores attacks for one decision, fast: an attack's score is
    ``u + W x v`` from its target's terms (worked out once per target) plus
    the few terms that depend on the troops. ``attack_terms`` in
    bots/features.py gives the same features one by one."""

    def __init__(self, w: list, ctx: Context) -> None:
        self.w = w
        self.ctx = ctx
        self._targets: dict[int, tuple[float, float, float]] = {}
        self._offence: dict[tuple[int, int], tuple[float, int | None]] = {}
        self._base: list | None = None
        self._best_now: float | None = None
        self.w_losses, self.w_kills = w[EXPECTED_LOSSES], w[EXPECTED_KILLS]
        self.w_thin, self.w_risk = w[THIN_AFTER], w[MY_KNOCKOUT_RISK]
        self.w_feeds, self.w_leaves = w[FEEDS_LEADER], w[LEAVES_PREY]
        self.w_armies_lost, self.w_death = w[ARMIES_LOST], w[DEATH_RISK]

    def attack(self, target: int, attackers: int, source: int | None = None) -> float:
        """The score of a blitz on ``target`` with ``attackers`` troops (from
        ``source``, which the knockout planner's ``kill_*`` terms need)."""
        uv = self._targets.get(target)
        if uv is None:
            U, V = self.ctx.target_terms(target)
            # expected_losses and feeds_leader both scale with my losses.
            loss = self.w_losses + self.w_feeds * self.ctx.feeds(self.ctx.owners[target])
            uv = self._targets[target] = (_dot(self.w, U), _dot(self.w, V), loss)
        win, losses, kills, thin, risk, leaves, armies_lost, death = self.ctx.attack_extras(target, attackers)
        score = (
            uv[0]
            + win * (uv[1] + self.w_thin * thin)
            + uv[2] * losses
            + self.w_kills * kills
            + self.w_risk * risk
            + self.w_leaves * leaves
            + self.w_armies_lost * armies_lost
            + self.w_death * death
        )
        if source is not None and self.ctx.kill_on:
            kill = self.ctx.kill_terms(source, target, attackers)
            if kill:
                score += _dot(self.w, kill)
        return score

    def offence(self, t: int, armies: int) -> tuple[float, int | None]:
        """``(score, target)`` of the best attack ``t`` could make holding
        ``armies``, or ``(0, None)`` if none beats ending attacks."""
        key = (t, armies)
        got = self._offence.get(key)
        if got is None:
            best, target = 0.0, None
            if armies >= 2:
                owners, me = self.ctx.owners, self.ctx.me
                for n in NEIGHBOURS[t]:
                    if owners[n] != me:
                        score = self.attack(n, armies - 1, t)
                        if score > best:
                            best, target = score, n
            got = self._offence[key] = (best, target)
        return got

    def offence_vector(self, t: int, armies: int) -> list:
        """The features of that best attack (all 0 if there's none)."""
        _, target = self.offence(t, armies)
        return _nothing() if target is None else dense(self.ctx.attack_terms(target, armies - 1, t))

    def _ranked(self) -> list[tuple[float, int]]:
        """``(score, territory)`` of the best attack from each of my
        territories, for those that have one, best first."""
        if self._base is None:
            owners, armies, me = self.ctx.owners, self.ctx.armies, self.ctx.me
            ranked = []
            for t in range(NUM_TERRITORIES):
                if owners[t] == me and armies[t] >= 2:
                    score = self.offence(t, armies[t])[0]
                    if score > 0:
                        ranked.append((score, t))
            ranked.sort(key=lambda x: (-x[0], x[1]))
            self._base = ranked
        return self._base

    def best(self, changes=(), everywhere: bool = True) -> tuple[float, int | None, int]:
        """``(score, territory, armies)`` of the best attack I could make if
        each ``(territory, armies)`` in ``changes`` held those armies instead;
        ``(0, None, 0)`` if none beats ending attacks. With ``everywhere``
        the attack may come from any of my territories, otherwise only from
        those in ``changes``."""
        best = (0.0, None, 0)
        if everywhere:
            armies = self.ctx.armies
            changed = {t for t, _ in changes}
            for score, t in self._ranked():
                if t not in changed:
                    best = (score, t, armies[t])
                    break
        for t, after in changes:
            score = self.offence(t, after)[0]
            if score > best[0]:
                best = (score, t, after)
        return best

    def gain(self, changes, everywhere: bool = True) -> float:
        """How much ``changes`` raise the score of the best attack I could
        make: from anywhere, or with ``everywhere=False`` from the changed
        territories only (their armies now against afterwards)."""
        if everywhere:
            if self._best_now is None:
                self._best_now = self.best()[0]
            return self.best(changes)[0] - self._best_now
        armies = self.ctx.armies
        now = self.best([(t, armies[t]) for t, _ in changes], everywhere=False)[0]
        return self.best(changes, everywhere=False)[0] - now

    def gain_vector(self, changes, everywhere: bool = True) -> list:
        """The features behind ``gain``: the new best attack's less the old's."""
        if everywhere:
            before = self.best()
        else:
            armies = self.ctx.armies
            before = self.best([(t, armies[t]) for t, _ in changes], everywhere=False)
        after = self.best(changes, everywhere)
        vectors = [_nothing() if t is None else self.offence_vector(t, a) for _, t, a in (after, before)]
        return _sub(*vectors)


class HeuristicBot:
    """Scores candidate moves with ``weights · features`` (see the module
    docstring). ``weights`` is a dict of feature names to numbers (missing
    names count as 0); ``rng`` breaks ties. ``name`` says which weights
    these are, e.g. a personality's ("Turtle"), for labels and logs; it
    doesn't change how the bot plays. Use one bot per seat per game: it
    remembers what every player has done (``observe``)."""

    def __init__(self, weights, rng: np.random.Generator, name: str | None = None) -> None:
        self.name = name
        self.weights = check_weights(weights)
        self.w = [self.weights[name] for name in FEATURE_NAMES]
        # Costly features it gives no weight aren't worked out at all.
        self.skip = frozenset(i for i in SKIPPABLE if self.w[i] == 0)
        # The M5 step 2 candidates (card grabs, more move-in amounts) come
        # with the M5 step 2 features: older weights play exactly as before.
        self.m5s2 = any(self.w[i] for i in M5S2)
        self.rng = rng
        self.memory: Memory | None = None
        self._plan: tuple[int, int] | None = None  # (turn, territory) for the second half of a split
        self._grab: tuple[int, int, int] | None = None  # (turn, source, target) of a card grab
        self._last = None  # the last big decision, for explain()

    # -- The two hooks a game calls --

    def observe(self, before: GameState, action, after: GameState) -> None:
        """Remember a move, whoever made it (bots/memory.py)."""
        if self.memory is None:
            self.memory = Memory(before.num_players)
        self.memory.observe(before, action, after)

    def choose_action(self, state: GameState):
        if self.memory is None:
            self.memory = Memory(state.num_players)
        phase = state.phase
        grab, self._grab = self._grab, None
        if phase == "reinforce":
            planned = self._planned(state)
            if planned is not None:
                return planned
        elif phase == "move_in":
            choices = move_in_choices(state)
            if len(choices) == 1:  # nothing to choose
                return MoveIn(choices[0])
            source, target, fewest = state.pending_move_in
            if grab == (state.turn, source, target):  # a card grab moves in the fewest
                return MoveIn(fewest)
        return self._pick(state, self.options(state))

    def options(self, state: GameState) -> list:
        """Every candidate for this decision, scored: ``(score, action,
        features, plan)``, where ``features()`` builds the candidate's
        feature vector (``score`` is the weights · that vector) and ``plan``
        is the territory a split placement puts its other half on, or None."""
        phase = state.phase
        ctx = Context(state, state.current_player, self.memory, next_turn=phase == "fortify", skip=self.skip)
        scorer = _Scorer(self.w, ctx)
        if phase == "attack":
            return self._attacks(ctx, scorer)
        if phase == "reinforce":
            return self._placements(state, ctx, scorer)
        if phase == "move_in":
            return self._move_ins(state, ctx, scorer)
        if phase == "fortify":
            return self._fortifies(state, ctx, scorer)
        if phase == "trade":
            return self._trades(state, ctx)
        raise ValueError(f"no move to make in the {phase!r} phase")

    # -- Choosing --

    def _pick(self, state: GameState, options: list):
        """The best of ``options``, each ``(score, action, features, plan)``:
        ``features()`` builds the candidate's feature vector, and ``plan`` is
        a territory to place the rest on, or None."""
        top = max(o[0] for o in options)
        tied = [o for o in options if o[0] >= top - TIE]
        chosen = tied[0] if len(tied) == 1 else tied[int(self.rng.integers(len(tied)))]
        score, action, features, plan = chosen
        if plan == GRAB:
            self._grab = (state.turn, action.source, action.target)
        elif plan is not None:
            self._plan = (state.turn, plan)
        if state.phase in BIG_DECISIONS and len(options) > 1:
            runner_up = max((o[0] for o in options if o is not chosen), default=None)
            self._last = (state.phase, score, action, features, len(options), runner_up)
        return action

    def _planned(self, state: GameState):
        """The second half of a split placement, if one is due."""
        plan, self._plan = self._plan, None
        if plan is not None and plan[0] == state.turn and state.owners[plan[1]] == state.current_player:
            return Place(plan[1], state.armies_to_place)
        return None

    # -- Each phase's candidates --

    def _trades(self, state: GameState, ctx: Context) -> list:
        w = self.w
        options = []
        for cards in valid_sets(ctx.hand):
            terms = ctx.trade_terms(cards)
            options.append((_dot(w, terms), TradeCards(cards), lambda terms=terms: dense(terms), None))
        if len(ctx.hand) < MUST_TRADE_AT:
            terms = ctx.skip_trade_terms()
            options.append((_dot(w, terms), SkipTrade(), lambda terms=terms: dense(terms), None))
        return options

    def _placements(self, state: GameState, ctx: Context, scorer: _Scorer) -> list:
        w, owners, armies, me = self.w, ctx.owners, ctx.armies, ctx.me
        left = state.armies_to_place
        mine = [t for t in range(NUM_TERRITORIES) if owners[t] == me]
        front = [t for t in mine if ctx.enemy_adjacent(t)] or mine

        def option(placements, plan=None):
            terms = ctx.place_terms(placements)
            changes = [(t, armies[t] + k) for t, k in placements]
            score = _dot(w, terms) + scorer.gain(changes)

            def features():
                return _add(dense(terms), scorer.gain_vector(changes))

            return (score, Place(placements[0][0], placements[0][1]), features, plan)

        options = [option(((t, left),)) for t in front]
        if left >= 2 and len(options) >= 2:
            first, second = sorted(options, key=lambda o: -o[0])[:2]  # stable: lower territory first on a tie
            t1, t2 = first[1].territory, second[1].territory
            options.append(option(((t1, left - left // 2), (t2, left // 2)), plan=t2))
        return options

    def _attacks(self, ctx: Context, scorer: _Scorer) -> list:
        owners, armies, me = ctx.owners, ctx.armies, ctx.me
        options = [(0.0, EndAttack(), _nothing, None)]
        # Card grabs (M5 step 2): before the turn's first capture, the
        # fewest troops that give a GRAB_CHANCE blitz, moving in the fewest.
        grabs = self.m5s2 and ctx.cards_in_play and not ctx.captured
        w_grab, mode = self.w[CARD_GRAB], ctx.mode
        for s in range(NUM_TERRITORIES):
            if owners[s] == me and armies[s] >= 2:
                spare = armies[s] - 1
                for n in NEIGHBOURS[s]:
                    if owners[n] != me:
                        options.append(
                            (
                                scorer.attack(n, spare, s),
                                Attack(s, n, blitz=True, commit=spare),
                                lambda n=n, spare=spare, s=s: dense(ctx.attack_terms(n, spare, s)),
                                None,
                            )
                        )
                        if grabs and armies[n] <= GRAB_MOST:
                            k = min_attackers(armies[n], GRAB_CHANCE, mode)
                            if k <= min(spare, GRAB_MOST):
                                win = blitz_stats(k, armies[n], mode)[0]
                                options.append(
                                    (
                                        scorer.attack(n, k, s) + w_grab * win,
                                        Attack(s, n, blitz=True, commit=k),
                                        lambda n=n, k=k, s=s, win=win: dense(ctx.attack_terms(n, k, s) + [(CARD_GRAB, win)]),
                                        GRAB,
                                    )
                                )
        return options

    def move_in_amounts(self, state: GameState, ctx: Context) -> list[int]:
        """The move-in amounts it weighs up: the fewest, about half and all
        but one (``move_in_choices``), and with the M5 step 2 features also
        amounts sized for what comes next: enough in the target for a
        ``PUSH_CHANCE`` blitz on each enemy next to it, enough left on the
        source for one on each enemy next to that (two pushes), and a guard
        left on the source that holds it against the strongest enemy stack
        next door with ``GUARD_CHANCE`` or less."""
        choices = move_in_choices(state)
        if not self.m5s2:
            return choices
        source, target, fewest = state.pending_move_in
        owners, armies, me, mode = ctx.owners, ctx.armies, ctx.me, ctx.mode
        a_s = armies[source]
        most = a_s - 1
        amounts = set(choices)
        pushes = ((target, lambda need: need + 1), (source, lambda need: a_s - need - 1)) if most >= 2 else ()
        for t, sized in pushes:
            for n in NEIGHBOURS[t]:
                # Only pushes the troops here can make (so the search for the
                # fewest stays among stacks this size).
                if owners[n] != me and armies[n] > 0 and blitz_stats(most - 1, armies[n], mode)[0] >= PUSH_CHANCE:
                    amounts.add(sized(min_attackers(armies[n], PUSH_CHANCE, mode)))
        if ctx.enemy_adjacent(source) and ctx.take_chance(source, a_s - fewest) <= GUARD_CHANCE:
            lo, hi = 1, a_s - fewest  # the fewest left that guard it well enough
            while lo < hi:
                mid = (lo + hi) // 2
                if ctx.take_chance(source, mid) <= GUARD_CHANCE:
                    hi = mid
                else:
                    lo = mid + 1
            amounts.add(a_s - lo)
        return sorted(k for k in amounts if fewest <= k <= most)

    def _move_ins(self, state: GameState, ctx: Context, scorer: _Scorer) -> list:
        w, armies = self.w, ctx.armies
        source, target, _ = state.pending_move_in
        options = []
        for k in self.move_in_amounts(state, ctx):
            terms = ctx.move_in_terms(source, target, k)
            changes = [(target, k), (source, armies[source] - k)]
            options.append(
                (
                    _dot(w, terms) + scorer.gain(changes, everywhere=False),
                    MoveIn(k),
                    lambda terms=terms, changes=changes: _add(dense(terms), scorer.gain_vector(changes, False)),
                    None,
                )
            )
        return options

    def _fortifies(self, state: GameState, ctx: Context, scorer: _Scorer) -> list:
        w, armies = self.w, ctx.armies
        options = [(0.0, SkipFortify(), _nothing, None)]
        # A target with no enemy next to it adds nothing (no exposure, threat,
        # attack or front-line stack), so every such move from one source
        # scores the same: work it out once per source.
        inland: dict[int, tuple] = {}
        for s, t, k in fortify_moves(state):
            front = ctx.enemy_adjacent(t) > 0
            scored = None if front else inland.get(s)
            if scored is None:
                terms = ctx.fortify_terms(s, t, k)
                changes = [(t, armies[t] + k), (s, armies[s] - k)]
                score = _dot(w, terms) + scorer.gain(changes, everywhere=False)

                def features(terms=terms, changes=changes):
                    return _add(dense(terms), scorer.gain_vector(changes, False))

                scored = (score, features)
                if not front:
                    inland[s] = scored
            options.append((scored[0], Fortify(s, t, k), scored[1], None))
        return options

    # -- Explaining --

    def explain(self, top: int = 5) -> dict | None:
        """The features behind the last big decision (a trade, placement,
        attack or fortify with more than one candidate), or None before its
        first. Returns ``{"phase", "action", "move", "score", "runner_up",
        "options", "reasons", "text"}``; ``reasons`` lists up to ``top``
        features by how much they added to the score, each ``{"feature",
        "group", "value", "weight", "contribution"}``."""
        if self._last is None:
            return None
        phase, score, action, features, options, runner_up = self._last
        f = features()
        rows = sorted(
            ((self.w[i] * x, i, x) for i, x in enumerate(f) if x and self.w[i]),
            key=lambda r: (-abs(r[0]), r[1]),
        )[:top]
        reasons = [
            {
                "feature": FEATURE_NAMES[i],
                "group": FEATURE_GROUPS[FEATURE_NAMES[i]],
                "value": x,
                "weight": self.w[i],
                "contribution": c,
            }
            for c, i, x in rows
        ]
        move = describe(action)
        why = ", ".join(f"{r['feature']} {r['contribution']:+.2f}" for r in reasons) or "no feature was non-zero"
        return {
            "phase": phase,
            "action": action_to_dict(action),
            "move": move,
            "score": score,
            "runner_up": runner_up,
            "options": options,
            "reasons": reasons,
            "text": f"{move} (score {score:+.2f}): {why}",
        }


def describe(action) -> str:
    """A move in words, e.g. "attack Kamchatka from Alaska"."""
    name = TERRITORY_NAMES
    if isinstance(action, Attack):
        return f"attack {name[action.target]} from {name[action.source]}"
    if isinstance(action, Place):
        return f"place {action.armies} on {name[action.territory]}"
    if isinstance(action, Fortify):
        return f"fortify {action.armies} from {name[action.source]} to {name[action.target]}"
    if isinstance(action, MoveIn):
        return f"move {action.armies} in"
    if isinstance(action, TradeCards):
        return "trade " + ", ".join(card_name(c) for c in action.cards)
    return {EndAttack: "end attacks", SkipFortify: "skip fortifying", SkipTrade: "skip trading"}[type(action)]


def default_bot(rng: np.random.Generator) -> HeuristicBot:
    """A HeuristicBot with the ``DEFAULT`` weights."""
    return HeuristicBot(DEFAULT, rng)
