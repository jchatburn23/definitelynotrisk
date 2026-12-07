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

import numpy as np

from engine.map_classic import NUM_TERRITORIES
from engine.rules import RuleSet

INFANTRY, CAVALRY, ARTILLERY, WILD = 0, 1, 2, 3
SYMBOL_NAMES = ("infantry", "cavalry", "artillery", "wild")

#: The symbol on each territory card, by card id (= territory index).
TERRITORY_CARD_SYMBOL: np.ndarray = np.arange(NUM_TERRITORIES, dtype=np.int64) % 3
TERRITORY_CARD_SYMBOL.setflags(write=False)


def is_wild(card: int) -> bool:
    """True for a wild card."""
    return card >= NUM_TERRITORIES


def card_symbol(card: int) -> int:
    """The symbol on a card: INFANTRY, CAVALRY, ARTILLERY or WILD."""
    return WILD if card >= NUM_TERRITORIES else int(TERRITORY_CARD_SYMBOL[card])


def new_deck(rules: RuleSet, rng: np.random.Generator) -> tuple[int, ...]:
    """A shuffled deck, top card first. Empty when the game has no cards."""
    if rules.card_mode == "none":
        return ()
    size = NUM_TERRITORIES + rules.wild_cards
    return tuple(int(card) for card in rng.permutation(size))
