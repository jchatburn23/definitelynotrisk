"""What a player can know about the cards, from public information and their
own hand (CLAUDE.md section 4.3), for HeuristicBot's trade-or-wait decision
and its knockout planner.

**What's public.** Everyone sees their own hand, how many cards each player
holds, and every set traded (traded cards go to the bottom of the draw pile,
in the order given). Nobody sees other players' cards or the order of the
pile. So a player knows the deck's make-up (14 infantry, 14 cavalry, 14
artillery and the wild cards), which cards they hold, and which traded cards
sit at the bottom of the pile, still waiting to be drawn again
(``Memory.pile_known`` in bots/memory.py). Every other card is *unseen*: in
another player's hand or in the unknown top part of the pile, which can't be
told apart.

**The next card.** While the pile still has unseen cards on top, the next
card is one of the unseen ones, each as likely as any other
(``next_card_odds``). Once only traded cards are left in the pile, the next
card is known: the first of them.

**Sets from symbols.** ``best_set`` finds the set in a hand (given as counts
of each symbol) that pays most, keeping wilds when it can;
``forced_trade_armies`` adds up what trading down below 5 cards would pay
after a knockout, when the loser's cards come from the unseen ones.

Python and numpy only, so it runs in the browser.
"""

from __future__ import annotations

from functools import lru_cache
from math import factorial

from engine.cards import (
    ARTILLERY,
    CAVALRY,
    FIXED_SET_VALUE,
    INFANTRY,
    MUST_TRADE_AT,
    ONE_OF_EACH_VALUE,
    TERRITORY_CARD_SYMBOL,
    WILD,
    card_symbol,
    progressive_value,
)

#: The three plain symbols, then the wild.
SYMBOLS = (INFANTRY, CAVALRY, ARTILLERY, WILD)
_PLAIN = (INFANTRY, CAVALRY, ARTILLERY)
_TERRITORY_COUNTS = tuple(int((TERRITORY_CARD_SYMBOL == s).sum()) for s in _PLAIN)

#: Compositions of the loser's cards are listed up to this many; a bigger
#: hand counts as this many (only happens if a player hoards cards).
MAX_UNSEEN_CARDS = 10


def deck_size(rules) -> int:
    """How many cards the game has in all (0 with ``card_mode="none"``)."""
    return 0 if rules.card_mode == "none" else len(TERRITORY_CARD_SYMBOL) + rules.wild_cards


def symbol_counts(cards) -> tuple[int, int, int, int]:
    """How many infantry, cavalry, artillery and wild cards ``cards`` holds."""
    counts = [0, 0, 0, 0]
    for c in cards:
        counts[card_symbol(c)] += 1
    return tuple(counts)


def unseen_counts(rules, hand, pile_known=()) -> tuple[int, int, int, int]:
    """The make-up of the cards a player can't see: the whole deck minus
    their ``hand`` and the traded cards known to be in the pile."""
    if rules.card_mode == "none":
        return (0, 0, 0, 0)
    deck = (*_TERRITORY_COUNTS, rules.wild_cards)
    mine, known = symbol_counts(hand), symbol_counts(pile_known)
    return tuple(max(0, d - m - k) for d, m, k in zip(deck, mine, known))


def next_card_odds(rules, hand, pile_known, pile_size: int) -> tuple[float, float, float, float]:
    """The chance the top card of the pile is infantry, cavalry, artillery or
    wild, from what the player with ``hand`` can see. ``pile_known`` is the
    traded cards known to be at the bottom of the pile, in order, and
    ``pile_size`` the pile's size (public: the deck less every hand). All 0
    if the pile is empty."""
    if pile_size <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    if pile_size <= len(pile_known):  # only known cards left: the next is the first of them
        odds = [0.0, 0.0, 0.0, 0.0]
        odds[card_symbol(pile_known[0])] = 1.0
        return tuple(odds)
    unseen = unseen_counts(rules, hand, pile_known)
    total = sum(unseen)
    return tuple(u / total for u in unseen) if total else (0.0, 0.0, 0.0, 0.0)


# ---- Sets from symbol counts -------------------------------------------------------------


def _sets(counts) -> list[tuple[int, tuple[int, int, int, int]]]:
    """Every kind of valid set in ``counts`` (fixed values), as ``(value,
    cards used by symbol)``, using as few wilds as possible."""
    found = []
    wilds = counts[WILD]
    present = [s for s in _PLAIN if counts[s]]
    # One of each: one card of each symbol held, wilds for the rest.
    k = min(3, len(present))
    if k + wilds >= 3:
        used = [0, 0, 0, 3 - k]
        for s in present[:k]:
            used[s] = 1
        found.append((ONE_OF_EACH_VALUE, tuple(used)))
    # Three of one symbol, wilds standing in.
    for s in _PLAIN:
        have = min(3, counts[s])
        if have and have + wilds >= 3:
            used = [0, 0, 0, 3 - have]
            used[s] = have
            found.append((FIXED_SET_VALUE[s], tuple(used)))
    return found


@lru_cache(maxsize=4096)
def best_set(counts: tuple[int, int, int, int]) -> tuple[int, tuple[int, int, int, int] | None]:
    """The set in a hand of ``counts`` (by symbol) that pays most with fixed
    card values, and the cards it uses by symbol; on a tie, the one using
    fewer wilds. ``(0, None)`` if there's no set."""
    options = _sets(counts)
    if not options:
        return 0, None
    return max(options, key=lambda o: (o[0], -o[1][WILD]))


def makes_ten(counts) -> bool:
    """True if a hand of ``counts`` holds a set paying 10 (one of each)."""
    return best_set(tuple(counts))[0] == ONE_OF_EACH_VALUE


def ten_or_wild_chance(hand_counts, odds) -> float:
    """The chance the next card, drawn with ``odds`` (by symbol), is a wild
    or turns a hand of ``hand_counts`` into one holding a 10."""
    chance = odds[WILD]
    for s in _PLAIN:
        if odds[s]:
            after = list(hand_counts)
            after[s] += 1
            if makes_ten(after):
                chance += odds[s]
    return chance


# ---- What a knockout's forced trades pay ------------------------------------------------------


def _compositions(n: int, parts: int = 4):
    """Every way to split ``n`` cards between ``parts`` symbols."""
    if parts == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in _compositions(n - first, parts - 1):
            yield (first, *rest)


def _trade_down(counts, mode: str, sets_traded: int) -> int:
    """Armies from trading the best set again and again while holding 5 or
    more cards (with fixed values; the next sets' values when progressive)."""
    counts = list(counts)
    armies = 0
    while sum(counts) >= MUST_TRADE_AT:
        value, used = best_set(tuple(counts))
        if used is None:  # can't happen with 5 or more cards, but be safe
            break
        armies += value if mode == "fixed" else progressive_value(sets_traded)
        sets_traded += 1
        counts = [c - u for c, u in zip(counts, used)]
    return armies


@lru_cache(maxsize=4096)
def _expected_trade_down(mine: tuple, extra: int, odds: tuple, mode: str, sets_traded: int) -> float:
    if sum(mine) + extra < MUST_TRADE_AT:
        return 0.0
    if extra == 0:
        return float(_trade_down(mine, mode, sets_traded))
    # Each unseen card is drawn with ``odds`` (as if with replacement: close
    # enough for a few cards out of dozens).
    total = 0.0
    for comp in _compositions(extra):
        p = factorial(extra)
        for k, q in zip(comp, odds):
            if k:
                if q == 0:
                    p = 0.0
                    break
                p *= q**k / factorial(k)
        if p:
            total += p * _trade_down(tuple(m + k for m, k in zip(mine, comp)), mode, sets_traded)
    return total


def forced_trade_armies(rules, hand, unseen_cards: int, sets_traded: int, pile_known=()) -> float:
    """The armies a player holding ``hand`` expects from the forced trades
    after taking ``unseen_cards`` cards from a player they knock out: trading
    the best set while holding 5 or more (section 4.3). The taken cards are
    unseen, so each is drawn from the make-up of the unseen cards. 0 if the
    player would still hold fewer than 5."""
    if rules.card_mode == "none" or len(hand) + unseen_cards < MUST_TRADE_AT:
        return 0.0
    unseen = unseen_counts(rules, hand, pile_known)
    total = sum(unseen)
    odds = tuple(u / total for u in unseen) if total else (1 / 3, 1 / 3, 1 / 3, 0.0)
    extra = min(unseen_cards, MAX_UNSEEN_CARDS)
    return _expected_trade_down(symbol_counts(hand), extra, odds, rules.card_mode, sets_traded)
