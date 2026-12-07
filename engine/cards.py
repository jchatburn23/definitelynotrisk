"""The deck: 42 territory cards plus the wild cards (CLAUDE.md section 4.3).

Cards are plain whole numbers (card ids):

- **0 to 41 are territory cards.** Card ``i`` shows territory ``i`` (the
  index from map_classic.py), so the +2 territory bonus needs no lookup.
- **42 and up are wild cards**: 42 and 43 with the default 2 wilds.

**Symbols.** Which territory shows which symbol differs between editions,
and we don't have the app's list. We use a fixed, even pattern: the symbol
goes infantry, cavalry, artillery, infantry, ... in territory index order,
so territory ``i`` shows symbol ``i % 3``. That gives exactly 14 of each.
For example Alaska (0) is infantry, Northwest Territory (1) cavalry and
Greenland (2) artillery.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np

from engine.map_classic import NUM_TERRITORIES, TERRITORY_NAMES
from engine.rules import RuleSet

INFANTRY, CAVALRY, ARTILLERY, WILD = 0, 1, 2, 3
SYMBOL_NAMES = ("infantry", "cavalry", "artillery", "wild")

#: The symbol on each territory card, by card id (= territory index).
TERRITORY_CARD_SYMBOL: np.ndarray = np.arange(NUM_TERRITORIES, dtype=np.int64) % 3
TERRITORY_CARD_SYMBOL.setflags(write=False)

#: Fixed card values (the app): three of one symbol, or one of each.
FIXED_SET_VALUE = {INFANTRY: 4, CAVALRY: 6, ARTILLERY: 8}
ONE_OF_EACH_VALUE = 10

#: Progressive card values (classic): these, then +5 for each set after.
PROGRESSIVE_VALUES = (4, 6, 8, 10, 12, 15)
PROGRESSIVE_STEP = 5

#: Extra armies on a traded card's territory, if the player owns it.
TERRITORY_BONUS = 2

#: Holding this many cards at the start of a turn means you must trade, and
#: a forced trade goes on until you hold fewer than this.
MUST_TRADE_AT = 5

#: Holding more than this many cards after taking a knocked-out player's
#: cards forces trades straight after the move-in (section 4.3).
KNOCKOUT_HAND_LIMIT = 5


def is_wild(card: int) -> bool:
    """True for a wild card."""
    return card >= NUM_TERRITORIES


def card_symbol(card: int) -> int:
    """The symbol on a card: INFANTRY, CAVALRY, ARTILLERY or WILD."""
    return WILD if card >= NUM_TERRITORIES else int(TERRITORY_CARD_SYMBOL[card])


def card_name(card: int) -> str:
    """A readable name, such as "Alaska (infantry)" or "wild"."""
    if is_wild(card):
        return "wild"
    return f"{TERRITORY_NAMES[card]} ({SYMBOL_NAMES[card_symbol(card)]})"


def is_valid_set(cards: Sequence[int]) -> bool:
    """Three of one symbol, one of each symbol, or any two plus a wild."""
    if len(cards) != 3:
        return False
    symbols = {card_symbol(c) for c in cards}
    return WILD in symbols or len(symbols) in (1, 3)


def has_set(hand: Sequence[int]) -> bool:
    """True if some three cards in ``hand`` make a valid set."""
    if len(hand) < 3:
        return False
    symbols = [card_symbol(c) for c in hand]
    if WILD in symbols:
        return True
    counts = [symbols.count(s) for s in (INFANTRY, CAVALRY, ARTILLERY)]
    return max(counts) >= 3 or min(counts) >= 1


def valid_sets(hand: Sequence[int]) -> list[tuple[int, int, int]]:
    """Every valid set in ``hand``, each once, with cards in the order held."""
    return [combo for combo in itertools.combinations(hand, 3) if is_valid_set(combo)]


def progressive_value(sets_traded: int) -> int:
    """Value of the next set when ``sets_traded`` sets have been traded so far."""
    if sets_traded < len(PROGRESSIVE_VALUES):
        return PROGRESSIVE_VALUES[sets_traded]
    return PROGRESSIVE_VALUES[-1] + PROGRESSIVE_STEP * (sets_traded - len(PROGRESSIVE_VALUES) + 1)


def fixed_value(cards: Sequence[int]) -> int:
    """Value of a set with fixed cards, or 0 if it isn't a valid set.

    A wild card stands for whichever symbol makes the set pay most: for
    example infantry + cavalry + wild is one of each (10), and artillery +
    wild + wild is also one of each (10, more than three artillery's 8).
    """
    symbols = [card_symbol(c) for c in cards]
    known = [s for s in symbols if s != WILD]
    best = 0
    for stand_ins in itertools.product((INFANTRY, CAVALRY, ARTILLERY), repeat=len(symbols) - len(known)):
        trio = known + list(stand_ins)
        if len(set(trio)) == 3:
            best = max(best, ONE_OF_EACH_VALUE)
        elif len(set(trio)) == 1:
            best = max(best, FIXED_SET_VALUE[trio[0]])
    return best


def set_value(cards: Sequence[int], rules: RuleSet, sets_traded: int) -> int:
    """Armies a valid set is worth under ``rules.card_mode``."""
    if rules.card_mode == "fixed":
        return fixed_value(cards)
    if rules.card_mode == "progressive":
        return progressive_value(sets_traded)
    raise ValueError("there are no card sets when card_mode is 'none'")


def new_deck(rules: RuleSet, rng: np.random.Generator) -> tuple[int, ...]:
    """A shuffled deck, top card first. Empty when the game has no cards."""
    if rules.card_mode == "none":
        return ()
    size = NUM_TERRITORIES + rules.wild_cards
    return tuple(int(card) for card in rng.permutation(size))
