"""RuleSet: one dataclass holding every configurable rule (ground rule 5).

To be written in milestone M2. Planned settings and defaults, from CLAUDE.md
sections 4 and 4.6 (the defaults copy the app's Classic 1v1 game):

- ``card_mode``: ``"fixed"`` (default), ``"progressive"`` or ``"none"``
- ``territory_card_bonus``: True (to check in the app for fixed cards)
- ``fortify_mode``: ``"connected"`` (default) or ``"adjacent"``
- ``setup_mode``: ``"random"`` (the app's auto setup)
- ``starting_armies``: 40 each in 1v1 (to check in the app)
- ``neutral_player``: False (the app has none in 1v1)
- ``defender_always_max``: True
- ``max_turns``: 500 (reaching it is a draw)
"""
