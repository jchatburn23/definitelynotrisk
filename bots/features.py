"""Named features for HeuristicBot (CLAUDE.md section 6, stage 1).

HeuristicBot scores every candidate move with ``weights · features`` and
plays the best. This module works out the features; bots/heuristic_bot.py
holds the weights and makes the choice.

``FEATURES`` lists every feature with its group and what it measures. Each is
roughly 0 to 1; a few are changes, roughly -1 to 1. A feature that doesn't
apply to a kind of move is 0 for it, and "doing nothing" (ending attacks,
skipping a trade or a fortify) scores 0 on everything, so it's the bar the
other choices must clear. Where a feature is about the board after a move
whether it's an attack or ending attacks (``leaves_prey``), an attack scores
the change it makes and ending attacks scores 0, which ranks the moves the
same way as scoring both. Many attack features are multiplied by ``W``, the
attack's exact blitz win chance: they're what a capture would bring, so they
count as expected values.

**Placing, moving in and fortifying** also count how much they improve the
best attack the bot could then make (bots/heuristic_bot.py): the features of
the new best-scoring attack, less those of the old. So the bot puts troops
where they'll attack what it wants to attack, judged with the same weights.

**Public information only.** A ``Context`` reads the board, whose turn it
is, the bot's own hand, how many cards everyone holds and the bot's
``Memory`` (bots/memory.py), which includes the traded cards known to be in
the draw pile. It never reads other players' cards or the draw pile itself
(CLAUDE.md section 6).

**Trade or wait** (the ``cards`` group, M5 step 1). Skipping an optional
trade scores only ``cards_held``; each set's features say what waiting might
add (``wait_for_ten``: the odds of the next card, from bots/deck.py), whether
waiting still ends in a forced trade at 5 next turn, and how much the armies
are needed now: against a threat to a continent I own, or for a knockout
they'd make possible.

**Knockouts this turn** (``kill_*``, M5 step 1) come from the knockout
planner (bots/knockout.py): the chance of taking every territory the
defender holds this turn, from one stack or several, if I start with this
attack, and what their cards would bring: a trade straight away, the armies
of the forced trades, and the chance of a second knockout after.

**Exact dice.** Win chances and expected losses come from the exact blitz
tables in engine/battle.py, with the game's dice mode (Balanced Blitz by
default: SMG Studio's method, used with permission), never from sampling.
Stacks of 256 or more are looked up rounded by less than 1%, so that long
stalemates with huge stacks stay fast (``blitz_stats`` in bots/odds.py).

Python and numpy only, so it can run in the browser.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from bots.deck import deck_size, forced_trade_armies, next_card_odds, symbol_counts, ten_or_wild_chance
from bots.knockout import KO_MAX, Planner
from bots.odds import blitz_stats
from engine.cards import MUST_TRADE_AT, ONE_OF_EACH_VALUE, fixed_value, is_wild
from engine.game import trade_value
from engine.map_classic import (
    BORDERS,
    CONTINENT_BONUS,
    CONTINENT_TERRITORIES,
    NEIGHBOURS,
    NUM_CONTINENTS,
    NUM_TERRITORIES,
    TERRITORY_CONTINENT,
)

# ---- The features ------------------------------------------------------------------

#: (name, group, what it measures). "W" is the attack's blitz win chance.
FEATURES: tuple[tuple[str, str, str], ...] = (
    # Decisions: a fixed score for acting at all. Doing nothing scores 0.
    ("attack", "decision", "1 for every attack: the fixed cost (or pull) of attacking at all"),
    ("fortify", "decision", "1 for every fortify"),
    ("trade", "decision", "1 for every card trade"),
    # Board
    ("win_chance", "board", "attack: W, the exact chance the blitz takes the territory"),
    ("expected_losses", "board", "attack: expected attacking troops lost, as a share of all my troops"),
    ("expected_kills", "board", "attack: expected defending troops killed, as a share of all the defender's troops"),
    ("continent_income", "board", "attack: W x how much taking it raises my continent progress, each continent counted by bonus / 7 (continent_progress with INCOME_VALUE): big bonuses count most over a long game"),
    ("continent_holdable", "board", "attack: W x how much taking it raises my continent progress, each continent counted by bonus per border territory (continent_progress with CONTINENT_VALUE): easy to hold counts most"),
    ("takes_continent", "board", "attack: W x bonus / 7 if taking it completes a continent"),
    ("breaks_continent", "board", "attack: W x bonus / 7 if the defender owns that whole continent"),
    ("earns_card", "board", "attack: W if I haven't captured anything yet this turn, so a capture earns a card"),
    ("border_exposure", "board", "place, move in, fortify: change in exposure of the territories it changes (negative is safer); exposure is enemy armies next to a territory / (those + its armies)"),
    ("stack", "board", "place: share of my troops on the territory that gets the armies, afterwards; fortify: how much it grows the bigger front-line stack of the two territories, as a share of my troops (front line: next to an enemy)"),
    ("trade_armies", "board", "trade: armies the set pays, +2 territory bonus included, / 10"),
    ("cards_held", "board", "trade or skip it: cards I'd hold afterwards / 5"),
    ("spends_wild", "board", "trade: wild cards in the set / 2"),
    # Cards: trade now or wait (only trades and skipping them)
    ("wait_for_ten", "cards", "trade: the chance my next card is a wild or turns my hand into one holding a 10 x (10 - what this set pays) / 10: what waiting might add. The odds come from the unseen cards (the deck less my hand and the traded cards known to be in the pile; bots/deck.py). Fixed cards only"),
    ("forced_next_turn", "cards", "trade: 1 if I hold 4 or more cards, so if I wait and draw a card I must trade at 5 next turn anyway"),
    ("trade_defends", "cards", "trade: how much the set's armies cut the biggest threat to a continent I own, if they and my reinforcements all went on the territory there that most needs them: the cut in the best enemy stack's blitz chance of taking it x bonus / 7"),
    ("trade_knockout", "cards", "trade: how much the set's armies raise my best chance of knocking out a player holding cards this turn (the knockout planner, with my reinforcements and the set's armies placed first)"),
    # Threats and the leader
    ("target_strength", "threats", "attack: W x the defender's strength, the average of its shares of territories, troops and income"),
    ("target_income", "threats", "attack: W x the armies the defender got last turn (cards included) / the most anyone got"),
    ("target_closeness", "threats", "attack: W x how close the defender is to winning, (its share of territories)^2"),
    ("leader_gap", "threats", "attack: W x how much stronger the leader is than the next player (ratio - 1, at most 1), if the defender is the leader"),
    ("press_win", "threats", "attack: W x how close I am to winning, (my share of territories)^2"),
    ("removes_threat", "threats", "attack: W x the threat the target's stack poses to a continent I own: its blitz chance of taking a territory there x bonus / 7"),
    ("defend_continent", "threats", "place, move in, fortify: how much it cuts the chance that the strongest enemy stack next door takes a territory of a continent I own, x bonus / 7"),
    ("feeds_leader", "threats", "attack: dominance x expected losses (of all my troops), when neither I nor the defender is the leader: fighting each other feeds the leader"),
    ("contain_leader", "threats", "place, fortify: dominance x how much it raises my armies on the territories next to the leader's biggest stack, compared with that stack (at most 1), if I'm not the leader"),
    # Knockout chains
    ("knockout", "knockout", "attack: W if it's the defender's last territory"),
    ("knockout_cards", "knockout", "attack: W x what that knockout pays in cards: 1 if theirs and mine make 5 or more (a trade straight away), otherwise their cards / 5"),
    ("prey", "knockout", "attack: W x how easy and rewarding the defender is to knock out soon: their cards / 5 x (1 - their troops / mine) x (1 - (their territories - 1) / 8)"),
    ("my_knockout_risk", "knockout", "attack, trade: change in my own risk of being such prey, my cards / 5 x (1 - my troops / the strongest opponent's)"),
    ("leaves_prey", "knockout", "attack (ending attacks scores 0): the change it makes to how easy and rewarding the defender is for the leader to knock out next turn, if the defender holds cards and borders the leader and neither of us is the leader: what their cards pay the leader x (1 - their troops / the leader's troops and income) x (1 - (their territories - 1) / 8)"),
    ("kill_chance", "knockout", "attack: the knockout planner's chance of taking every territory the defender holds this turn, starting with this attack (bots/knockout.py; W itself on their last territory; 0 if they hold more than 4)"),
    ("kill_cards", "knockout", "attack: kill_chance x what their cards give me: 1 if theirs and mine make 5 or more (a trade straight away), otherwise their cards / 5"),
    ("kill_armies", "knockout", "attack: kill_chance x the armies the forced trades after that knockout would pay mid-turn / 10 (their cards drawn from the unseen ones)"),
    ("kill_chain", "knockout", "attack: kill_chance x the best chance of knocking out another player this turn after it, with those armies placed first: a knockout chain"),
    # Greed limits
    ("thin_after", "greed", "attack: W x the chance the strongest enemy stack next to the captured territory takes it back, if the troops expected to survive all move in"),
    ("bonus_breaks", "greed", "attack: W if it breaks a player's continent bonus after I've already broken another player's this turn"),
    ("becomes_leader", "greed", "attack: W x my lead in territories after it (/ 7, at most 1) x the share of the board I don't own: leading early makes me a target"),
    ("bonus_retaliation", "greed", "attack: W x how well the defender can hit back, if it breaks their continent bonus: their armies next to my territories / (those + my armies next to theirs)"),
    # Relationships (from Memory)
    ("truce_partner", "relations", "attack: how long my border with the defender has been quiet: quiet turns / 8, at most 1"),
    ("hit_back", "relations", "attack: W x how much the defender has attacked me lately (fading; 3 attacks = 1)"),
    ("grudge", "relations", "attack: W x the defender's slower-fading record against me: territories taken / 4 + bonuses broken + truces broken, at most 1"),
    ("ongoing_war", "relations", "attack: W x how much I've attacked the defender lately (3 attacks = 1): carrying on a fight, not starting a new one"),
    ("join_in", "relations", "attack: W x how much the others have attacked the defender lately (4 attacks = 1), if the defender is the leader"),
    ("bonus_truce", "relations", "attack: W x how long the defender has left my continent bonus alone while able to break it (turns / 4, at most 1), if it breaks their bonus: tit-for-tat on bonuses"),
    ("kingmaking", "relations", "attack: W x the leader's gap, if it knocks out a player who isn't the leader, I'm not the leader, and the cards don't pay a trade straight away"),
    # M5 step 2: how strong players play (CLAUDE.md section 6). Board
    ("continent_hold", "board", "attack: W x how much taking it raises my continent progress, each continent counted by HOLD_VALUE: what it earns (bonus + territories / 3) over how hard it is to hold (entry territories x territories / 4), so Australia 1, South America 0.5, North America 0.36, Africa 0.33, Europe 0.31, Asia 0.22"),
    ("armies_lost", "board", "attack: expected attacking troops lost, in armies, counting at most 10 (/ 10): so a small cost, a card grab's say, can be weighed against a card's worth (about 2.5 to 3 armies) even when my stacks are big and expected_losses (a share of all my troops) hardly sees it"),
    ("card_grab", "board", "attack: W for a card grab: before my first capture of the turn, a blitz with the fewest troops that give a 90% chance (from any of my territories), then moving in the fewest"),
    ("moved_share", "board", "move in: the share of the troops that could move in that do (0 the fewest, 1 all but one): big stacks win, small stacks bleed"),
    ("guard_left", "board", "move in: how much the troops left behind cut the chance that the strongest enemy stack next to the source takes it, if the source is in a continent I hold or am building"),
    ("second_push", "board", "move in: the lower of the two territories' best blitz chances on an enemy next to them afterwards (0 if either has none): attacking in two directions at once"),
    ("chokepoint", "board", "place, move in, fortify: change in my armies on the entry territories of continents I hold whole that border an enemy, as a share of my troops: big stacks on the chokepoints that guard my bonuses"),
    ("trusted_border", "board", "place, move in, fortify: change in my armies on territories whose only enemy neighbours are truce partners, x the weakest of those truces (quiet turns / 8), as a share of my troops: thin borders facing players I trust"),
    ("small_stacks", "board", "place, move in, fortify: change in how many of my front-line territories hold a small stack (from 2 armies up to a tenth of my troops, at least 6), / 4: small stacks bleed"),
    # Balance of power, survival and the trap
    ("runaway_target", "balance", "attack: W x how far the defender out-earns the table: its runaway excess, from its shares of income (plus half the bonus of each continent it holds all but one territory of) and troops against a fair share for the players left, beyond a slack that grows with the players left (0 up to the slack, 1 at twice it)"),
    ("cuts_runaway", "balance", "attack: W x the defender's runaway excess x how much the capture cuts its income (a bonus broken, or one it nearly holds put further off), / 7"),
    ("truce_runaway", "balance", "attack: my truce with the defender (quiet turns / 8) x its runaway excess: a truce is worth keeping only while the partner isn't pulling clearly ahead"),
    ("outearns_table", "balance", "attack: W x how much the capture raises my own runaway excess: clearly out-earning everyone makes me the table's target (taking Asia, say)"),
    ("early_fight", "balance", "attack: how early it is (1 in round 1, falling to 0 by round 11), if the target isn't in a continent I'm building (half mine or more, or my best by HOLD_VALUE): early on, grab a bonus and avoid fights"),
    ("death_risk", "balance", "attack: change in my risk of being knocked out from the troops I expect to lose: (the strongest neighbour's troops and income / mine - 1) / 4, from 0 to 1"),
    ("trap_grind", "balance", "attack: how weak the defender is (1 - its share / a fair share) x how willing a partner looks: an opponent near my strength whose border with me is quiet and who has been attacking the defender. Not x W: bleeding the weak player counts too"),
    ("trap_betray", "balance", "attack: how much the defender looks like a partner in a trap (near my strength, a quiet border with me) x how weak the weakest player bordering us both is: don't break the trap"),
    ("kill_strength", "knockout", "attack: kill_chance x how strong the knockout leaves me against the strongest player left: (my troops - its cost + the armies its cards pay) / (their troops + income) - 1, from -1 to 1"),
    ("trade_below_ten", "cards", "trade: (10 - what the set pays) / 10 when the trade is optional (fewer than 5 cards): trade only 10s unless forced"),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f[0] for f in FEATURES)
FEATURE_GROUPS: dict[str, str] = {name: group for name, group, _ in FEATURES}
GROUPS: tuple[str, ...] = tuple(dict.fromkeys(group for _, group, _ in FEATURES))
INDEX: dict[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}
NUM_FEATURES = len(FEATURES)

(
    ATTACK, FORTIFY, TRADE,
    WIN_CHANCE, EXPECTED_LOSSES, EXPECTED_KILLS, CONTINENT_INCOME, CONTINENT_HOLDABLE, TAKES_CONTINENT,
    BREAKS_CONTINENT, EARNS_CARD, BORDER_EXPOSURE, STACK, TRADE_ARMIES, CARDS_HELD, SPENDS_WILD,
    WAIT_FOR_TEN, FORCED_NEXT_TURN, TRADE_DEFENDS, TRADE_KNOCKOUT,
    TARGET_STRENGTH, TARGET_INCOME, TARGET_CLOSENESS, LEADER_GAP, PRESS_WIN, REMOVES_THREAT, DEFEND_CONTINENT,
    FEEDS_LEADER, CONTAIN_LEADER,
    KNOCKOUT, KNOCKOUT_CARDS, PREY, MY_KNOCKOUT_RISK, LEAVES_PREY, KILL_CHANCE, KILL_CARDS, KILL_ARMIES, KILL_CHAIN,
    THIN_AFTER, BONUS_BREAKS, BECOMES_LEADER, BONUS_RETALIATION,
    TRUCE_PARTNER, HIT_BACK, GRUDGE, ONGOING_WAR, JOIN_IN, BONUS_TRUCE, KINGMAKING,
) = range(INDEX["continent_hold"])  # fmt: skip
(
    CONTINENT_HOLD, ARMIES_LOST, CARD_GRAB, MOVED_SHARE, GUARD_LEFT, SECOND_PUSH, CHOKEPOINT, TRUSTED_BORDER,
    SMALL_STACKS, RUNAWAY_TARGET, CUTS_RUNAWAY, TRUCE_RUNAWAY, OUTEARNS_TABLE, EARLY_FIGHT, DEATH_RISK,
    TRAP_GRIND, TRAP_BETRAY, KILL_STRENGTH, TRADE_BELOW_TEN,
) = range(KINGMAKING + 1, NUM_FEATURES)  # fmt: skip
assert FEATURE_NAMES[KINGMAKING] == "kingmaking" and FEATURE_NAMES[STACK] == "stack"
assert FEATURE_NAMES[LEAVES_PREY] == "leaves_prey" and FEATURE_NAMES[BONUS_TRUCE] == "bonus_truce"
assert FEATURE_NAMES[WAIT_FOR_TEN] == "wait_for_ten" and FEATURE_NAMES[KILL_CHAIN] == "kill_chain"
assert FEATURE_NAMES[CONTINENT_HOLD] == "continent_hold" and FEATURE_NAMES[TRADE_BELOW_TEN] == "trade_below_ten"

#: The features added in M5 step 2 (how strong players play): every one
#: from ``continent_hold`` on. A bot that gives any of them a weight also
#: gets the M5 step 2 candidate moves (bots/heuristic_bot.py: card grabs and
#: more move-in amounts).
M5S2: frozenset[int] = frozenset(range(CONTINENT_HOLD, NUM_FEATURES))

#: The features added in M5 step 1 (trade or wait, the knockout planner) and
#: step 2. They cost time to work out, so a bot whose weight for one is 0
#: skips it (``Context(skip=...)``): bots without them play exactly as before.
SKIPPABLE: frozenset[int] = frozenset(
    {WAIT_FOR_TEN, FORCED_NEXT_TURN, TRADE_DEFENDS, TRADE_KNOCKOUT, KILL_CHANCE, KILL_CARDS, KILL_ARMIES, KILL_CHAIN}
) | M5S2
_KILL = frozenset({KILL_CHANCE, KILL_CARDS, KILL_ARMIES, KILL_CHAIN, KILL_STRENGTH})
#: The balance-of-power features that need ``Context.balance``.
_BALANCE = frozenset({RUNAWAY_TARGET, CUTS_RUNAWAY, TRUCE_RUNAWAY, OUTEARNS_TABLE, TRAP_GRIND, TRAP_BETRAY})
#: The stack features of placing, moving in and fortifying.
_STACKS = frozenset({CHOKEPOINT, TRUSTED_BORDER, SMALL_STACKS})

#: Quiet turns for a full-strength truce_partner (bots/memory.py counts them).
TRUCE_FULL = 8
#: Turns of leaving my bonus alone for a full-strength bonus_truce
#: (bots/memory.py counts them).
RESPECT_FULL = 4

# ---- The map -----------------------------------------------------------------------

_CONTINENT_OF = TERRITORY_CONTINENT.tolist()
_BONUS = CONTINENT_BONUS.tolist()
_SIZE = [len(m) for m in CONTINENT_TERRITORIES]
_TERRITORIES = range(NUM_TERRITORIES)


def _entry_territories(c: int) -> int:
    """Territories of continent ``c`` that border another continent."""
    return sum(any(_CONTINENT_OF[n] != c for n in NEIGHBOURS[t]) for t in CONTINENT_TERRITORIES[c])


#: How much each continent is worth holding: its bonus per territory that
#: borders another continent (the ones to guard), scaled so the best is 1.
#: Australia 1, North America 0.83, Asia 0.7, Europe 0.63, South America
#: and Africa 0.5.
_PER_ENTRY = [_BONUS[c] / _entry_territories(c) for c in range(NUM_CONTINENTS)]
CONTINENT_VALUE: tuple[float, ...] = tuple(v / max(_PER_ENTRY) for v in _PER_ENTRY)

#: How much each continent pays: its bonus / 7, so Asia is 1, North America
#: and Europe 0.71, Africa 0.43, South America and Australia 0.29.
INCOME_VALUE: tuple[float, ...] = tuple(b / 7 for b in _BONUS)

#: Territories of each continent that border another continent: the ones
#: that guard it (its chokepoints).
ENTRY_TERRITORIES: tuple[frozenset, ...] = tuple(
    frozenset(t for t in CONTINENT_TERRITORIES[c] if any(_CONTINENT_OF[n] != c for n in NEIGHBOURS[t]))
    for c in range(NUM_CONTINENTS)
)

#: How much each continent is worth holding, counting the territories it
#: brings as well as its bonus, against how hard it is to hold (M5 step 2):
#: (bonus + territories / 3) / (entry territories x territories / 4), scaled
#: so the best is 1. Australia 1, South America 0.5, North America 0.36,
#: Africa 0.33, Europe 0.31, Asia 0.22: twelve territories and five ways in
#: make Asia very hard to take and hold, and a table never lets anyone
#: settle there.
_HOLD = [(_BONUS[c] + _SIZE[c] / 3) / (len(ENTRY_TERRITORIES[c]) * _SIZE[c] / 4) for c in range(NUM_CONTINENTS)]
HOLD_VALUE: tuple[float, ...] = tuple(v / max(_HOLD) for v in _HOLD)

# ---- Balance of power (M5 step 2) -------------------------------------------------------

#: The slack before a player counts as out-earning the table grows by this
#: much for every other player still in: a player must hold more than
#: 1 + SLACK x (players left - 1) fair shares (1.75 with six players left,
#: 1.6 with five, 1.3 with three, 1.15 in a 1v1). The more players are left,
#: the bigger the gap must be before it matters.
SLACK = 0.15
#: Rounds over which "early in the game" fades from 1 to 0.
EARLY_ROUNDS = 10
#: A partner in a trap is within this ratio of my strength (both ways).
PARITY = 2 / 3
#: armies_lost counts at most this many armies.
ARMIES_LOST_MOST = 10
#: Card grabs: the fewest troops with at least this blitz chance.
GRAB_CHANCE = 0.9
#: Card grabs are only for targets that need at most this many troops.
GRAB_MOST = 12
#: Move-in amounts sized for an attack from either territory next aim for
#: this blitz chance, and a guard left behind for at most this chance of
#: the source being taken.
PUSH_CHANCE = 0.8
GUARD_CHANCE = 0.3
#: A front-line stack is small from 2 armies up to max(SMALL_LEAST, a
#: SMALL_SHARE of my troops).
SMALL_LEAST = 6
SMALL_SHARE = 0.1


def runaway_threshold(players_left: int) -> float:
    """How many fair shares a player must hold before they count as
    out-earning the table (``SLACK``)."""
    return 1 + SLACK * (max(players_left, 2) - 1)


def runaway_excess(ratio: float, players_left: int) -> float:
    """How far a player holding ``ratio`` fair shares is beyond the slack:
    0 up to it, 1 at twice it."""
    threshold = runaway_threshold(players_left)
    return min(1.0, max(0.0, ratio - threshold) / threshold)


def potential_income(territories: int, counts) -> float:
    """What a player earns at the start of a turn (``max(3, territories //
    3)`` plus whole continents' bonuses), plus half the bonus of every
    continent they hold all but one territory of. ``counts[c]`` is how many
    territories of continent ``c`` they hold."""
    if territories <= 0:
        return 0.0
    income = float(max(3, territories // 3))
    for c in range(NUM_CONTINENTS):
        if counts[c] == _SIZE[c]:
            income += _BONUS[c]
        elif counts[c] == _SIZE[c] - 1:
            income += _BONUS[c] / 2
    return income


def min_attackers(defenders: int, chance: float, mode: str) -> int:
    """The fewest attacking troops whose blitz takes ``defenders`` with at
    least ``chance`` (a binary search: more attackers never do worse)."""
    return _min_attackers(int(defenders), float(chance), mode)


@lru_cache(maxsize=1 << 14)
def _min_attackers(defenders: int, chance: float, mode: str) -> int:
    hi = 2 * defenders + 8
    while blitz_stats(hi, defenders, mode)[0] < chance:
        hi *= 2
    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if blitz_stats(mid, defenders, mode)[0] >= chance:
            hi = mid
        else:
            lo = mid + 1
    return lo


def continent_progress(owners, player: int, value=CONTINENT_VALUE) -> float:
    """How far ``player`` has got towards continents: the sum over continents
    of value x (share of it they own)^2, with ``CONTINENT_VALUE`` (easy to
    hold) or ``INCOME_VALUE`` (big bonus). Owning more of a continent always
    raises it, and the last territories count most. ``owners`` is a list or
    array of owners by territory."""
    total = 0.0
    for c, members in enumerate(CONTINENT_TERRITORIES):
        mine = sum(1 for t in members if owners[t] == player)
        total += value[c] * (mine / len(members)) ** 2
    return total


# ---- The board -----------------------------------------------------------------------


class BoardStats(NamedTuple):
    """Public facts about the board, by player (0 for players who are out).

    - ``territories``, ``troops``: what each player holds on the board.
    - ``income``: the armies they'd get at the start of a turn, before
      cards: ``max(3, territories // 3)`` plus continent bonuses.
    - ``continent_owner``: who owns each whole continent, or -1.
    - ``strength``: the average of a player's shares of all territories, all
      troops and all income. The strengths of players still in add up to 1.
    - ``leader``: the strongest player (the lowest seat on a tie).
    - ``dominance``: how much stronger the leader is than the next player,
      ``strength ratio - 1``, from 0 to at most 1 (twice as strong).
    """

    territories: list
    troops: list
    income: list
    continent_owner: list
    strength: list
    leader: int
    dominance: float


def board_stats(owners: list, armies: list, num_players: int) -> BoardStats:
    """``BoardStats`` for a board given as lists of owners and armies."""
    n = num_players
    territories = [0] * n
    troops = [0] * n
    for o, a in zip(owners, armies):
        territories[o] += 1
        troops[o] += a
    continent_owner = []
    for members in CONTINENT_TERRITORIES:
        first = owners[members[0]]
        for t in members:
            if owners[t] != first:
                continent_owner.append(-1)
                break
        else:
            continent_owner.append(first)
    income = [max(3, k // 3) if k else 0 for k in territories]
    for c, o in enumerate(continent_owner):
        if o >= 0:
            income[o] += _BONUS[c]
    all_troops = max(1, sum(troops))
    all_income = max(1, sum(income))
    strength = [
        (territories[p] / NUM_TERRITORIES + troops[p] / all_troops + income[p] / all_income) / 3
        if territories[p]
        else 0.0
        for p in range(n)
    ]
    leader = max(range(n), key=lambda p: (strength[p], -p))
    second = max((strength[p] for p in range(n) if p != leader), default=0.0)
    dominance = min(1.0, max(0.0, strength[leader] / second - 1)) if second > 0 else 0.0
    return BoardStats(territories, troops, income, continent_owner, strength, leader, dominance)


# ---- One decision's worth of features ---------------------------------------------------


def dense(terms) -> list[float]:
    """A full feature vector (one number per feature) from ``(index, value)``
    terms. Terms for the same feature add up."""
    f = [0.0] * NUM_FEATURES
    for i, x in terms:
        f[i] += x
    return f


def as_dict(vector) -> dict[str, float]:
    """A feature vector as ``{name: value}``."""
    return dict(zip(FEATURE_NAMES, vector))


class Context:
    """What the features need about one moment, from one player's view.

    Built once per decision from ``state``, the player ``me`` and their
    ``memory`` (None means no memory: every relationship is 0). It copies the
    board and works out the per-player facts up front; per-territory facts
    are worked out when first asked for and kept. Feature methods return
    lists of ``(feature index, value)`` terms, which ``dense`` turns into a
    vector.

    ``next_turn=True`` is for fortifying, the end of the turn: attacks it
    considers are next turn's, so a first capture would earn a card again.

    ``skip`` is a set of feature indices from ``SKIPPABLE`` not to work out
    (HeuristicBot passes those it gives weight 0, as they cost time).
    """

    def __init__(self, state, me: int, memory=None, next_turn: bool = False, skip=frozenset()) -> None:
        self.state = state
        self.me = me
        self.memory = memory
        self.skip = skip
        self.kill_on = not _KILL <= skip
        self.mode = state.rules.dice_mode
        self.cards_in_play = state.rules.card_mode != "none"
        self.owners = owners = state.owners.tolist()
        self.armies = armies = state.armies.tolist()
        n = state.num_players
        self.stats = stats = board_stats(owners, armies, n)
        territories, troops = stats.territories, stats.troops
        self.leader, self.dominance = stats.leader, stats.dominance

        # Card counts are public; the cards themselves only for my own hand.
        self.hand = state.hands[me]
        self.cards = [len(h) for h in state.hands]
        to_place = state.armies_to_place if state.current_player == me else 0
        self.my_troops = max(1, troops[me] + to_place)
        self.my_count = [sum(1 for t in members if owners[t] == me) for members in CONTINENT_TERRITORIES]
        self.captured = state.captured_this_turn and not next_turn
        self.opponents = [p for p in range(n) if p != me and territories[p] > 0]
        self.strongest = max((troops[p] for p in self.opponents), default=0)
        self.risk_now = self.risk(len(self.hand), self.my_troops)
        # Losing troops can only raise the risk if I hold cards and someone is
        # stronger than me (risk() is 0 otherwise).
        self.at_risk = bool(self.hand) and self.cards_in_play and self.strongest > 0
        self.closeness = [(k / NUM_TERRITORIES) ** 2 for k in territories]
        self.most_other_territories = max((territories[p] for p in self.opponents), default=0)

        # The leader, from where I sit. Fighting someone else feeds them
        # (feeds_leader); armies next to their biggest stack contain it
        # (contain_leader); weak players holding cards are their prey
        # (leaves_prey).
        leader = self.leader
        self.other_leader = leader != me and self.dominance > 0
        self.big_stack: int | None = None
        self.next_to_big: frozenset = frozenset()
        self.contain_now = 0
        if self.other_leader:
            big = max((t for t in _TERRITORIES if owners[t] == leader), key=lambda t: (armies[t], -t))
            self.big_stack = big
            self.next_to_big = frozenset(x for x in NEIGHBOURS[big] if owners[x] == me)
            self.contain_now = sum(armies[x] for x in self.next_to_big)
        self.leader_strike = troops[leader] + stats.income[leader]

        # Relationships, read once from memory (bots/memory.py).
        zero = [0.0] * n
        self.truce, self.aggression, self.grudge, self.war, self.others_on = (list(zero) for _ in range(5))
        self.respect = list(zero)
        income_seen = list(stats.income)
        self.broken_this_turn: frozenset = frozenset()
        if memory is not None:
            attacks = memory.attacks
            for d in self.opponents:
                self.truce[d] = min(1.0, memory.quiet[me][d] / TRUCE_FULL)
                self.aggression[d] = min(1.0, attacks[d][me] / 3)
                self.grudge[d] = min(
                    1.0, memory.taken[d][me] / 4 + memory.bonuses_broken[d][me] + memory.truces_broken[d][me]
                )
                self.war[d] = min(1.0, attacks[me][d] / 3)
                on_d = sum(row[d] for row in attacks) - attacks[me][d] - attacks[d][d]
                self.others_on[d] = min(1.0, on_d / 4)
                self.respect[d] = min(1.0, memory.bonus_respect[d][me] / RESPECT_FULL)
            for p in range(n):
                if memory.income[p] is not None and territories[p]:
                    income_seen[p] = memory.income[p]
            if state.current_player == me:
                self.broken_this_turn = frozenset(memory.broken_this_turn)
        most_income = max([income_seen[p] for p in range(n) if territories[p]] + [1])
        self.income_share = [income_seen[p] / most_income if territories[p] else 0.0 for p in range(n)]

        self._enemy_adjacent: dict[int, int] = {}
        self._defender: dict[int, tuple] = {}
        self._target: dict[int, tuple] = {}
        self._threat: dict[int, float] = {}
        self._hit_back: dict[int, float] = {}
        self._prey_now: dict[int, float | None] = {}
        self._take: dict[tuple[int, int], float] = {}
        self._planner: Planner | None = None
        self._kill: dict[tuple[int, int, int], list] = {}
        self._kill_armies: dict[int, float] = {}
        self._kill_chain: dict[int, float] = {}
        self._defends: dict[int, float] = {}
        self._knockout_gain: dict[int, float] = {}
        self._ten: float | None = None
        # M5 step 2, worked out when first needed.
        self._balance: tuple | None = None
        self._borders: list | None = None
        self._home: frozenset | None = None
        self._strike: float | None = None
        self._choke: dict[int, bool] = {}
        self._trust: dict[int, float] = {}
        self._small_at: float | None = None
        self._outearns: dict[int, tuple[float, float]] = {}
        self._best_win: dict[tuple[int, int], float] = {}

    # -- Small facts --

    def enemy_adjacent(self, t: int) -> int:
        """Armies next to ``t`` held by anyone but me."""
        got = self._enemy_adjacent.get(t)
        if got is None:
            owners, armies, me = self.owners, self.armies, self.me
            got = sum(armies[x] for x in NEIGHBOURS[t] if owners[x] != me)
            self._enemy_adjacent[t] = got
        return got

    def exposure(self, t: int, armies: int) -> float:
        """Enemy armies next to ``t`` / (those + ``armies``); 0 with no enemy next door."""
        enemy = self.enemy_adjacent(t)
        return enemy / (enemy + armies) if enemy else 0.0

    def guard(self, t: int) -> float:
        """bonus / 7 if ``t`` is in a continent I own whole, else 0."""
        c = _CONTINENT_OF[t]
        return _BONUS[c] / 7 if self.stats.continent_owner[c] == self.me else 0.0

    def take_chance(self, t: int, armies: int) -> float:
        """The best blitz chance any enemy stack next to ``t`` has of taking
        it if it holds ``armies`` (1 if it holds none and a stack could come)."""
        key = (t, armies)
        best = self._take.get(key)
        if best is None:
            owners, stacks, me, mode = self.owners, self.armies, self.me, self.mode
            best = 0.0
            for x in NEIGHBOURS[t]:
                if owners[x] != me and stacks[x] >= 2:
                    if armies <= 0:
                        best = 1.0
                        break
                    chance = blitz_stats(stacks[x] - 1, armies, mode)[0]
                    if chance > best:
                        best = chance
            self._take[key] = best
        return best

    def threat_from(self, n: int) -> float:
        """The biggest threat enemy territory ``n``'s stack poses to a
        continent I own: its chance of taking a neighbouring territory there
        x bonus / 7."""
        got = self._threat.get(n)
        if got is None:
            got = 0.0
            attackers = self.armies[n] - 1
            if attackers >= 1:
                for b in NEIGHBOURS[n]:
                    if self.owners[b] == self.me:
                        g = self.guard(b)
                        if g:
                            # 0 armies: just captured, waiting for the move-in.
                            held = self.armies[b]
                            chance = blitz_stats(attackers, held, self.mode)[0] if held > 0 else 1.0
                            got = max(got, g * chance)
            self._threat[n] = got
        return got

    def risk(self, cards: int, troops: float) -> float:
        """The risk of being knockout prey: my cards / 5 x (1 - my troops /
        the strongest opponent's), each part 0 to 1."""
        if not self.cards_in_play or cards <= 0 or self.strongest <= 0:
            return 0.0
        return min(1.0, cards / 5) * min(1.0, max(0.0, 1 - troops / self.strongest))

    def hit_back_power(self, d: int) -> float:
        """How well player ``d`` can hit back at me: their armies on
        territories next to mine / (those + my armies on territories next to
        theirs). 0 if none of theirs borders mine."""
        got = self._hit_back.get(d)
        if got is None:
            owners, armies, me = self.owners, self.armies, self.me
            theirs = mine = 0
            for t in _TERRITORIES:
                o = owners[t]
                if o == d and any(owners[x] == me for x in NEIGHBOURS[t]):
                    theirs += armies[t]
                elif o == me and any(owners[x] == d for x in NEIGHBOURS[t]):
                    mine += armies[t]
            got = theirs / (theirs + mine) if theirs else 0.0
            self._hit_back[d] = got
        return got

    def feeds(self, d: int) -> float:
        """The leader's dominance if neither I nor ``d`` is the leader (my
        losses fighting ``d`` then feed the leader), else 0."""
        return self.dominance if self.other_leader and d != self.leader else 0.0

    def prey_for_leader(self, d: int, troops: float, territories: float) -> float:
        """How easy and rewarding player ``d`` would be for the leader to
        knock out next turn if they held ``troops`` on ``territories``: what
        their cards pay the leader (1 if both hands make a trade straight
        away, else their cards / 5) x (1 - their troops / the leader's troops
        and income) x (1 - (their territories - 1) / 8)."""
        if territories < 1:
            return 0.0
        cards = self.cards[d]
        payout = 1.0 if self.cards[self.leader] + cards >= MUST_TRADE_AT else min(1.0, cards / 5)
        return payout * max(0.0, 1 - troops / self.leader_strike) * max(0.0, 1 - (territories - 1) / 8)

    def prey_now(self, d: int) -> float | None:
        """``prey_for_leader`` for ``d`` as the board stands, or None if
        ``d`` can't be the leader's prey: they hold no cards, are the leader,
        don't border the leader, or I'm the leader."""
        if d in self._prey_now:
            return self._prey_now[d]
        got = None
        leader, owners = self.leader, self.owners
        if self.cards_in_play and self.cards[d] and d != leader and self.me != leader:
            if any(owners[t] == d and any(owners[x] == leader for x in NEIGHBOURS[t]) for t in _TERRITORIES):
                got = self.prey_for_leader(d, self.stats.troops[d], self.stats.territories[d])
        self._prey_now[d] = got
        return got

    def contain(self, change: int) -> float:
        """contain_leader for changing my armies next to the leader's
        biggest stack by ``change``."""
        if not change or self.big_stack is None:
            return 0.0
        a = self.armies[self.big_stack]
        now = self.contain_now
        return self.dominance * (min(1.0, (now + change) / a) - min(1.0, now / a))

    # -- Balance of power, survival and the trap (M5 step 2) --

    @property
    def balance(self) -> tuple:
        """``(counts, potential, power, ratio, excess, left, total
        potential, total troops)``, by player: territories held in each
        continent, ``potential_income``, power (the average of their shares
        of potential income and of troops), power x players left (1 is a
        fair share) and ``runaway_excess``; then how many players are left."""
        if self._balance is None:
            owners, n, stats = self.owners, self.state.num_players, self.stats
            counts = [[0] * NUM_CONTINENTS for _ in range(n)]
            for t in _TERRITORIES:
                counts[owners[t]][_CONTINENT_OF[t]] += 1
            potential = [potential_income(stats.territories[p], counts[p]) for p in range(n)]
            total = sum(potential) or 1.0
            troops = sum(stats.troops) or 1
            left = sum(1 for k in stats.territories if k)
            power = [
                (potential[p] / total + stats.troops[p] / troops) / 2 if stats.territories[p] else 0.0 for p in range(n)
            ]
            ratio = [x * left for x in power]
            excess = [runaway_excess(r, left) if stats.territories[p] else 0.0 for p, r in enumerate(ratio)]
            self._balance = (counts, potential, power, ratio, excess, left, total, troops)
        return self._balance

    def borders(self, a: int, b: int) -> bool:
        """Do players ``a`` and ``b`` share a border?"""
        if self._borders is None:
            n, owners = self.state.num_players, self.owners
            touching = [[False] * n for _ in range(n)]
            for x, y in BORDERS:
                ox, oy = owners[x], owners[y]
                if ox != oy:
                    touching[ox][oy] = touching[oy][ox] = True
            self._borders = touching
        return self._borders[a][b]

    def outearns(self, n: int) -> tuple[float, float]:
        """``(change in my runaway excess, cut in the defender's potential
        income)`` if I take enemy territory ``n`` (troops as they are)."""
        got = self._outearns.get(n)
        if got is None:
            counts, potential, power, ratio, excess, left, total, troops = self.balance
            me, d, stats = self.me, self.owners[n], self.stats
            c = _CONTINENT_OF[n]
            mine, theirs = list(counts[me]), list(counts[d])
            mine[c] += 1
            theirs[c] -= 1
            my_after = potential_income(stats.territories[me] + 1, mine)
            their_after = potential_income(stats.territories[d] - 1, theirs)
            new_total = total - potential[me] - potential[d] + my_after + their_after
            left_after = left - (stats.territories[d] == 1)
            my_power = (my_after / new_total + stats.troops[me] / troops) / 2
            got = (runaway_excess(my_power * left_after, left_after) - excess[me], potential[d] - their_after)
            self._outearns[n] = got
        return got

    def parity(self, p: int) -> float:
        """How close player ``p`` is to my strength: 0 when either has less
        than ``PARITY`` of the other's power, 1 when level."""
        power = self.balance[2]
        a, b = power[self.me], power[p]
        if a <= 0 or b <= 0:
            return 0.0
        return max(0.0, (min(a, b) / max(a, b) - PARITY) / (1 - PARITY))

    def weakness(self, p: int) -> float:
        """How far player ``p`` is below a fair share: 1 - their power x
        players left, at least 0."""
        return max(0.0, 1 - self.balance[3][p]) if self.stats.territories[p] else 0.0

    def trap_grind(self, d: int) -> float:
        """How weak ``d`` is x how willing a partner looks: an opponent near
        my strength, with a quiet border with me, bordering ``d`` and
        attacking them lately (memory)."""
        weak = self.weakness(d)
        if not weak or self.memory is None:
            return 0.0
        attacks = self.memory.attacks
        best = 0.0
        for p in self.opponents:
            if p != d and self.truce[p] and self.borders(p, d):
                willing = self.parity(p) * self.truce[p] * min(1.0, attacks[p][d] / 2)
                if willing > best:
                    best = willing
        return weak * best

    def trap_betray(self, d: int) -> float:
        """How much ``d`` looks like my partner in a trap (near my strength,
        a quiet border with me) x the weakness of the weakest player
        bordering us both."""
        partner = self.parity(d) * self.truce[d]
        if not partner:
            return 0.0
        weak = max(
            (self.weakness(w) for w in self.opponents if w != d and self.borders(w, d) and self.borders(w, self.me)),
            default=0.0,
        )
        return partner * weak

    @property
    def home(self) -> frozenset:
        """Continents I hold or am building: half mine or more, and my best
        by ``HOLD_VALUE`` x the share I hold."""
        if self._home is None:
            count = self.my_count
            home = {c for c in range(NUM_CONTINENTS) if count[c] * 2 >= _SIZE[c]}
            home.add(max(range(NUM_CONTINENTS), key=lambda c: (HOLD_VALUE[c] * count[c] / _SIZE[c], -c)))
            self._home = frozenset(home)
        return self._home

    def earliness(self) -> float:
        """1 in round 1, falling to 0 by round ``EARLY_ROUNDS + 1``."""
        return max(0.0, 1 - (self.state.round - 1) / EARLY_ROUNDS)

    def death_risk(self, troops: float) -> float:
        """My risk of being knocked out holding ``troops``: (the strongest
        neighbour's troops and income / mine - 1) / 4, from 0 to 1."""
        if self._strike is None:
            stats, me = self.stats, self.me
            self._strike = max(
                (stats.troops[p] + stats.income[p] for p in self.opponents if self.borders(p, me)), default=0
            )
        if self._strike <= 0:
            return 0.0
        return min(1.0, max(0.0, (self._strike / max(troops, 1) - 1) / 4))

    # -- Stacks (M5 step 2) --

    def chokepoint(self, t: int) -> bool:
        """Is ``t`` an entry territory of a continent I hold whole, facing an enemy?"""
        got = self._choke.get(t)
        if got is None:
            c = _CONTINENT_OF[t]
            got = self.stats.continent_owner[c] == self.me and t in ENTRY_TERRITORIES[c] and self.enemy_adjacent(t) > 0
            self._choke[t] = got
        return got

    def trust(self, t: int) -> float:
        """For my territory ``t`` facing enemies that are all truce partners,
        the weakest of those truces; else 0."""
        got = self._trust.get(t)
        if got is None:
            owners, me = self.owners, self.me
            got = 0.0
            enemies = {owners[x] for x in NEIGHBOURS[t] if owners[x] != me}
            if enemies:
                got = min(self.truce[q] for q in enemies)
            self._trust[t] = got
        return got

    def small(self, t: int, armies: int) -> int:
        """1 if my territory ``t`` is on the front line holding a small
        stack of ``armies``, else 0."""
        if self._small_at is None:
            self._small_at = max(SMALL_LEAST, SMALL_SHARE * self.my_troops)
        return int(2 <= armies < self._small_at and self.enemy_adjacent(t) > 0)

    def stack_terms(self, changes) -> list:
        """chokepoint, trusted_border and small_stacks for ``changes``:
        ``(territory, armies before, armies after)`` triples."""
        skip = self.skip
        choke = trusted = small = 0.0
        for t, before, after in changes:
            moved = after - before
            if self.chokepoint(t):
                choke += moved
            trusted += self.trust(t) * moved
            small += self.small(t, after) - self.small(t, before)
        terms = []
        if CHOKEPOINT not in skip and choke:
            terms.append((CHOKEPOINT, choke / self.my_troops))
        if TRUSTED_BORDER not in skip and trusted:
            terms.append((TRUSTED_BORDER, trusted / self.my_troops))
        if SMALL_STACKS not in skip and small:
            terms.append((SMALL_STACKS, small / 4))
        return terms

    def best_win(self, t: int, armies: int) -> float:
        """The best blitz chance my territory ``t`` holding ``armies`` has on
        an enemy territory next to it (all but one attacking); 0 if none."""
        key = (t, armies)
        got = self._best_win.get(key)
        if got is None:
            got = 0.0
            if armies >= 2:
                owners, stacks, me, mode = self.owners, self.armies, self.me, self.mode
                for n in NEIGHBOURS[t]:
                    if owners[n] != me and stacks[n] > 0:
                        chance = blitz_stats(armies - 1, stacks[n], mode)[0]
                        if chance > got:
                            got = chance
            self._best_win[key] = got
        return got

    # -- Attacks --

    def defender_terms(self, d: int) -> tuple[list, list]:
        """The attack terms that depend only on the defender ``d``:
        ``(U, V)``, where U counts as it is and V is multiplied by W."""
        got = self._defender.get(d)
        if got is not None:
            return got
        me, stats = self.me, self.stats
        U = [(ATTACK, 1.0)]
        if self.truce[d]:
            U.append((TRUCE_PARTNER, self.truce[d]))
        V = [
            (WIN_CHANCE, 1.0),
            (TARGET_STRENGTH, stats.strength[d]),
            (TARGET_INCOME, self.income_share[d]),
            (TARGET_CLOSENESS, self.closeness[d]),
            (PRESS_WIN, self.closeness[me]),
        ]
        if self.cards_in_play and not self.captured:
            V.append((EARNS_CARD, 1.0))
        if d == self.leader:
            if self.dominance:
                V.append((LEADER_GAP, self.dominance))
            if self.others_on[d]:
                V.append((JOIN_IN, self.others_on[d]))
        mine = stats.territories[me]
        lead = (mine + 1 - self.most_other_territories) / 7
        if lead > 0:
            V.append((BECOMES_LEADER, min(1.0, lead) * (1 - (mine + 1) / NUM_TERRITORIES)))
        for index, value in ((HIT_BACK, self.aggression[d]), (GRUDGE, self.grudge[d]), (ONGOING_WAR, self.war[d])):
            if value:
                V.append((index, value))
        if self.cards_in_play and self.cards[d]:
            prey = (
                min(1.0, self.cards[d] / 5)
                * max(0.0, 1 - stats.troops[d] / self.my_troops)
                * max(0.0, 1 - (stats.territories[d] - 1) / 8)
            )
            if prey:
                V.append((PREY, prey))
        if stats.territories[d] == 1:
            V.append((KNOCKOUT, 1.0))
            payout = 0.0
            if self.cards_in_play and self.cards[d]:
                payout = 1.0 if len(self.hand) + self.cards[d] >= MUST_TRADE_AT else self.cards[d] / 5
                V.append((KNOCKOUT_CARDS, payout))
            if d != self.leader and me != self.leader and self.dominance and payout < 1:
                V.append((KINGMAKING, self.dominance * (1 - payout)))
        skip = self.skip
        if not _BALANCE <= skip:
            excess = self.balance[4][d]
            if excess:
                if RUNAWAY_TARGET not in skip:
                    V.append((RUNAWAY_TARGET, excess))
                if TRUCE_RUNAWAY not in skip and self.truce[d]:
                    U.append((TRUCE_RUNAWAY, self.truce[d] * excess))
            if TRAP_GRIND not in skip:
                grind = self.trap_grind(d)
                if grind:
                    U.append((TRAP_GRIND, grind))
            if TRAP_BETRAY not in skip:
                betray = self.trap_betray(d)
                if betray:
                    U.append((TRAP_BETRAY, betray))
        got = (U, V)
        self._defender[d] = got
        return got

    def target_terms(self, n: int) -> tuple[list, list]:
        """All the attack terms for enemy territory ``n`` that don't depend on
        how many troops attack: ``(U, V)``, where V is multiplied by W."""
        got = self._target.get(n)
        if got is not None:
            return got
        d = self.owners[n]
        U, V = self.defender_terms(d)
        V = list(V)
        c = _CONTINENT_OF[n]
        m, size = self.my_count[c], _SIZE[c]
        progress = ((m + 1) ** 2 - m * m) / (size * size)
        V.append((CONTINENT_INCOME, INCOME_VALUE[c] * progress))
        V.append((CONTINENT_HOLDABLE, CONTINENT_VALUE[c] * progress))
        if m + 1 == size:
            V.append((TAKES_CONTINENT, _BONUS[c] / 7))
        if self.stats.continent_owner[c] == d:
            V.append((BREAKS_CONTINENT, _BONUS[c] / 7))
            if any(p != d for p in self.broken_this_turn):
                V.append((BONUS_BREAKS, 1.0))
            power = self.hit_back_power(d)
            if power:
                V.append((BONUS_RETALIATION, power))
            if self.respect[d]:
                V.append((BONUS_TRUCE, self.respect[d]))
        threat = self.threat_from(n)
        if threat:
            V.append((REMOVES_THREAT, threat))
        skip = self.skip
        if CONTINENT_HOLD not in skip:
            V.append((CONTINENT_HOLD, HOLD_VALUE[c] * progress))
        if CUTS_RUNAWAY not in skip or OUTEARNS_TABLE not in skip:
            mine, cut = self.outearns(n)
            if OUTEARNS_TABLE not in skip and mine:
                V.append((OUTEARNS_TABLE, mine))
            excess = self.balance[4][d]
            if CUTS_RUNAWAY not in skip and excess and cut:
                V.append((CUTS_RUNAWAY, excess * cut / 7))
        if EARLY_FIGHT not in skip and c not in self.home:
            early = self.earliness()
            if early:
                U = U + [(EARLY_FIGHT, early)]
        got = (U, V)
        self._target[n] = got
        return got

    def attack_extras(self, n: int, attackers: int) -> tuple[float, float, float, float, float, float, float, float]:
        """The attack features that depend on the troops: ``(W,
        expected_losses, expected_kills, thin, my_knockout_risk,
        leaves_prey, armies_lost, death_risk)``, where thin_after is ``W x
        thin`` and feeds_leader is ``feeds(defender) x expected_losses``
        (armies_lost and death_risk are 0 when skipped)."""
        defenders = self.armies[n]
        win, lost, killed, survivors = blitz_stats(attackers, defenders, self.mode)
        thin = self.take_chance(n, max(1, round(survivors))) if win > 0 else 0.0
        risk = self.risk(len(self.hand), self.my_troops - lost) - self.risk_now if self.risk_now or self.at_risk else 0.0
        d = self.owners[n]
        their_troops = self.stats.troops[d]
        leaves = 0.0
        now = self.prey_now(d)
        if now is not None:
            # Taken: they lose every army there and the territory. Held: they
            # lose what the attack kills when it fails.
            land = self.stats.territories[d]
            after = win * self.prey_for_leader(d, their_troops - defenders, land - 1)
            if win < 1:
                killed_if_held = (killed - win * defenders) / (1 - win)
                after += (1 - win) * self.prey_for_leader(d, their_troops - killed_if_held, land)
            leaves = after - now
        armies_lost = min(lost, ARMIES_LOST_MOST) / 10 if ARMIES_LOST not in self.skip else 0.0
        death = 0.0
        if DEATH_RISK not in self.skip and lost:
            death = self.death_risk(self.my_troops - lost) - self.death_risk(self.my_troops)
        return win, lost / self.my_troops, killed / their_troops, thin, risk, leaves, armies_lost, death

    def attack_terms(self, n: int, attackers: int, source: int | None = None) -> list:
        """Every term of a blitz on enemy territory ``n`` with ``attackers``
        troops, from ``source`` (needed for the ``kill_*`` terms; without it
        they're left out)."""
        U, V = self.target_terms(n)
        win, losses, kills, thin, risk, leaves, armies_lost, death = self.attack_extras(n, attackers)
        terms = list(U)
        terms += [(i, win * x) for i, x in V]
        terms += [(EXPECTED_LOSSES, losses), (EXPECTED_KILLS, kills), (THIN_AFTER, win * thin), (MY_KNOCKOUT_RISK, risk)]
        if armies_lost:
            terms.append((ARMIES_LOST, armies_lost))
        if death:
            terms.append((DEATH_RISK, death))
        feeds = self.feeds(self.owners[n])
        if feeds:
            terms.append((FEEDS_LEADER, feeds * losses))
        if leaves:
            terms.append((LEAVES_PREY, leaves))
        if source is not None:
            terms += self.kill_terms(source, n, attackers)
        return terms

    # -- Knockouts this turn (the planner) --

    @property
    def planner(self) -> Planner:
        """The knockout planner for this board (bots/knockout.py), made when
        first needed."""
        if self._planner is None:
            self._planner = Planner(self.owners, self.armies, self.me, self.mode)
        return self._planner

    def pile_known(self) -> tuple:
        """The traded cards my memory knows are in the draw pile."""
        return tuple(self.memory.pile_known) if self.memory is not None else ()

    def kill_terms(self, source: int, n: int, attackers: int) -> list:
        """The ``kill_*`` terms of blitzing enemy territory ``n`` from
        ``source`` with ``attackers`` troops."""
        if not self.kill_on:
            return []
        d = self.owners[n]
        if self.stats.territories[d] > KO_MAX:
            return []
        key = (source, n, attackers)
        got = self._kill.get(key)
        if got is not None:
            return got
        chance, cost = self.planner.opening(d, source, n, attackers)
        got = []
        if chance > 0:
            skip = self.skip
            if KILL_CHANCE not in skip:
                got.append((KILL_CHANCE, chance))
            if KILL_CARDS not in skip and self.cards_in_play and self.cards[d]:
                payout = 1.0 if len(self.hand) + self.cards[d] >= MUST_TRADE_AT else self.cards[d] / 5
                got.append((KILL_CARDS, chance * payout))
            if KILL_ARMIES not in skip:
                armies = self.kill_armies(d)
                if armies:
                    got.append((KILL_ARMIES, chance * armies / 10))
            if KILL_CHAIN not in skip:
                chain = self.kill_chain(d)
                if chain:
                    got.append((KILL_CHAIN, chance * chain))
            if KILL_STRENGTH not in skip:
                strength = self.kill_strength(d, cost)
                if strength:
                    got.append((KILL_STRENGTH, chance * strength))
        self._kill[key] = got
        return got

    def kill_strength(self, d: int, cost: float) -> float:
        """How strong knocking out ``d`` at a cost of ``cost`` troops leaves
        me against the strongest player left (they move before I can use
        the troops again): (my troops - cost + the armies ``d``'s cards pay)
        / (their troops + income) - 1, from -1 to 1. 1 if nobody is left."""
        stats = self.stats
        rival = max((stats.troops[p] + stats.income[p] for p in self.opponents if p != d), default=0)
        if rival <= 0:
            return 1.0
        mine = self.my_troops - cost + self.kill_armies(d)
        return min(1.0, max(-1.0, mine / rival - 1))

    def kill_armies(self, d: int) -> float:
        """The armies I'd expect from the forced trades after knocking out
        ``d`` and taking their cards (0 if I'd hold fewer than 5)."""
        got = self._kill_armies.get(d)
        if got is None:
            got = 0.0
            if self.cards_in_play and self.cards[d]:
                state = self.state
                got = forced_trade_armies(state.rules, self.hand, self.cards[d], state.sets_traded, self.pile_known())
            self._kill_armies[d] = got
        return got

    def kill_chain(self, d: int) -> float:
        """The best chance of a second knockout this turn once the best plan
        to knock out ``d`` has worked, with the armies of the forced trades
        their cards bring placed first."""
        got = self._kill_chain.get(d)
        if got is None:
            plan = self.planner.best(d)
            got = 0.0 if plan is None else self.planner.next_knockout(plan, int(round(self.kill_armies(d))))
            self._kill_chain[d] = got
        return got

    # -- Placing, moving in, fortifying --

    def place_terms(self, placements) -> list:
        """Terms for placing armies, ``placements`` being ``(territory,
        armies)`` pairs (one, or two for a split), not counting the attacks
        they make possible."""
        armies = self.armies
        exposure = defend = stack = 0.0
        placed = contained = 0
        for t, k in placements:
            a = armies[t]
            exposure += self.exposure(t, a + k) - self.exposure(t, a)
            g = self.guard(t)
            if g:
                defend += g * (self.take_chance(t, a) - self.take_chance(t, a + k))
            if self.enemy_adjacent(t):
                stack += k * (a + k)
            if t in self.next_to_big:
                contained += k
            placed += k
        terms = [(BORDER_EXPOSURE, exposure), (DEFEND_CONTINENT, defend), (STACK, stack / (placed * self.my_troops))]
        if contained:
            terms.append((CONTAIN_LEADER, self.contain(contained)))
        if not _STACKS <= self.skip:
            terms += self.stack_terms([(t, armies[t], armies[t] + k) for t, k in placements])
        return terms

    def _moved(self, s: int, s_after: int, t: int, t_before: int, t_after: int) -> tuple[float, float]:
        """(exposure change, defend_continent) for troops moving from ``s``
        (left with ``s_after``) to ``t`` (from ``t_before`` to ``t_after``)."""
        a_s = self.armies[s]
        exposure = (self.exposure(t, t_after) - self.exposure(t, t_before)) + (
            self.exposure(s, s_after) - self.exposure(s, a_s)
        )
        defend = 0.0
        g = self.guard(t)
        if g:
            defend += g * (self.take_chance(t, t_before) - self.take_chance(t, t_after))
        g = self.guard(s)
        if g:
            defend += g * (self.take_chance(s, a_s) - self.take_chance(s, s_after))
        return exposure, defend

    def move_in_terms(self, source: int, target: int, armies: int) -> list:
        """Terms for moving ``armies`` into ``target``, just captured from
        ``source``, not counting the attacks they make possible."""
        a_s = self.armies[source]
        left = a_s - armies
        exposure, defend = self._moved(source, left, target, 0, armies)
        terms = [(BORDER_EXPOSURE, exposure), (DEFEND_CONTINENT, defend)]
        skip = self.skip
        if MOVED_SHARE not in skip:
            fewest, most = self.state.pending_move_in[2], a_s - 1
            terms.append((MOVED_SHARE, (armies - fewest) / (most - fewest) if most > fewest else 1.0))
        if GUARD_LEFT not in skip and _CONTINENT_OF[source] in self.home and self.enemy_adjacent(source):
            guard = self.take_chance(source, 1) - self.take_chance(source, left)
            if guard:
                terms.append((GUARD_LEFT, guard))
        if SECOND_PUSH not in skip:
            push = min(self.best_win(source, left), self.best_win(target, armies))
            if push:
                terms.append((SECOND_PUSH, push))
        if not _STACKS <= skip:
            terms += self.stack_terms([(target, 0, armies), (source, a_s, left)])
        return terms

    def fortify_terms(self, source: int, target: int, armies: int) -> list:
        """Terms for fortifying ``armies`` from ``source`` to ``target``, not
        counting the attacks they make possible."""
        a_s, a_t = self.armies[source], self.armies[target]
        exposure, defend = self._moved(source, a_s - armies, target, a_t, a_t + armies)
        stack = 0.0
        if self.enemy_adjacent(target):
            biggest = max(a_t, a_s if self.enemy_adjacent(source) else 0)
            stack = (a_t + armies - biggest) / self.my_troops
        terms = [(FORTIFY, 1.0), (BORDER_EXPOSURE, exposure), (DEFEND_CONTINENT, defend), (STACK, stack)]
        near = self.next_to_big
        contained = armies * ((target in near) - (source in near))
        if contained:
            terms.append((CONTAIN_LEADER, self.contain(contained)))
        if not _STACKS <= self.skip:
            terms += self.stack_terms([(target, a_t, a_t + armies), (source, a_s, a_s - armies)])
        return terms

    # -- Cards --

    def trade_terms(self, cards) -> list:
        """Terms for trading ``cards``, a valid set from my hand."""
        gain = trade_value(self.state, self.me, cards)
        armies = gain.armies + gain.bonus_armies
        held = len(self.hand) - 3
        terms = [(TRADE, 1.0), (TRADE_ARMIES, armies / 10), (CARDS_HELD, held / 5)]
        wild = sum(1 for c in cards if is_wild(c))
        if wild:
            terms.append((SPENDS_WILD, wild / 2))
        risk = self.risk(held, self.my_troops + armies) - self.risk_now
        if risk:
            terms.append((MY_KNOCKOUT_RISK, risk))
        skip = self.skip
        if WAIT_FOR_TEN not in skip and self.state.rules.card_mode == "fixed":
            value = fixed_value(cards)
            if value < ONE_OF_EACH_VALUE:
                chance = self.ten_or_wild()
                if chance:
                    terms.append((WAIT_FOR_TEN, chance * (ONE_OF_EACH_VALUE - value) / 10))
        if FORCED_NEXT_TURN not in skip and len(self.hand) >= MUST_TRADE_AT - 1:
            terms.append((FORCED_NEXT_TURN, 1.0))
        if TRADE_DEFENDS not in skip:
            cut = self.defends(gain.armies)
            if cut:
                terms.append((TRADE_DEFENDS, cut))
        if TRADE_KNOCKOUT not in skip:
            more = self.knockout_gain(gain.armies)
            if more:
                terms.append((TRADE_KNOCKOUT, more))
        if TRADE_BELOW_TEN not in skip and self.state.rules.card_mode == "fixed" and len(self.hand) < MUST_TRADE_AT:
            value = fixed_value(cards)
            if value < ONE_OF_EACH_VALUE:
                terms.append((TRADE_BELOW_TEN, (ONE_OF_EACH_VALUE - value) / 10))
        return terms

    def ten_or_wild(self) -> float:
        """The chance my next card is a wild or turns my whole hand into one
        holding a 10, from the unseen cards (bots/deck.py)."""
        if self._ten is None:
            rules = self.state.rules
            pile = deck_size(rules) - sum(self.cards)  # public: the deck less every hand
            odds = next_card_odds(rules, self.hand, self.pile_known(), pile)
            self._ten = ten_or_wild_chance(symbol_counts(self.hand), odds)
        return self._ten

    def defends(self, armies: int) -> float:
        """How much ``armies`` more cut the biggest threat to a continent I
        own, on top of my armies still to place, if all went on the
        territory there where they cut it most (x bonus / 7)."""
        got = self._defends.get(armies)
        if got is None:
            got = 0.0
            owners, stacks, me = self.owners, self.armies, self.me
            to_place = self.state.armies_to_place if self.state.current_player == me else 0
            for t in _TERRITORIES:
                if owners[t] == me and self.enemy_adjacent(t):
                    g = self.guard(t)
                    if g:
                        a = stacks[t] + to_place
                        cut = g * (self.take_chance(t, a) - self.take_chance(t, a + armies))
                        if cut > got:
                            got = cut
            self._defends[armies] = got
        return got

    def knockout_gain(self, armies: int) -> float:
        """How much ``armies`` more raise my best chance of knocking out a
        player holding cards this turn, on top of my armies still to place
        (the knockout planner, placing them all on the best stack)."""
        got = self._knockout_gain.get(armies)
        if got is None:
            got = 0.0
            victims = [d for d in self.planner.victims() if self.cards[d]] if self.cards_in_play else []
            if victims:
                to_place = self.state.armies_to_place if self.state.current_player == self.me else 0
                planner = self.planner

                def best(extra):
                    plans = [planner.best(d, extra) for d in victims]
                    return max((p.chance for p in plans if p is not None), default=0.0)

                got = best(to_place + armies) - best(to_place)
            self._knockout_gain[armies] = got
        return got

    def skip_trade_terms(self) -> list:
        """Terms for not trading (when that's allowed)."""
        return [(CARDS_HELD, len(self.hand) / 5)]
