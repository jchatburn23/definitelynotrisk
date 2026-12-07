"""RuleSet: one dataclass holding every configurable rule (ground rule 5).

To be written in milestone M2. Planned settings and defaults, from CLAUDE.md
sections 4 and 4.6 (the defaults copy the app's Classic 6-player FFA game):

- ``num_players``: 6 (default), anything from 2 to 6
- ``card_mode``: ``"fixed"`` (default), ``"progressive"`` or ``"none"``
- ``territory_card_bonus``: True (to check in the app for fixed cards)
- ``fortify_mode``: ``"connected"`` (default) or ``"adjacent"``
- ``dice_mode`` for blitz: ``"balanced"`` (default) or ``"true_random"``;
  single rolls are always true random
- ``setup_mode``: ``"random"`` (the app's auto setup)
- ``starting_armies``: by player count, the classic 40 / 35 / 30 / 25 / 20
  for 2–6 players (to check in the app)
- ``neutral_player``: False (the app has none)
- ``defender_always_max``: True
- ``max_turns``: 500 (reaching it is a draw)
"""
