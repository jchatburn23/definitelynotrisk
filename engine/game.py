"""The engine's public interface (CLAUDE.md section 5.1).

To be written in milestone M2:

- ``new_game(rules, rng) -> GameState``
- ``step(state, action, rng) -> GameState`` (never changes the old state)
- ``is_terminal(state)`` and ``winner(state)``
- ``observation(state, player) -> numpy array``, for the learning code
- ``to_json(state)`` and ``from_json(...)``, for the web page and replays

All randomness comes from the ``numpy.random.Generator`` passed in, so the
same seed and the same actions always give the same game (ground rule 3).
"""
