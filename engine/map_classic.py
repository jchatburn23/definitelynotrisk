"""The classic 42-territory map: territories, continents, bonuses and borders.

The data comes from CLAUDE.md section 4.1. This module uses only Python and
numpy (ground rule 2), so it can also run in the browser through Pyodide.

Every territory has three handles:

* a stable ``snake_case`` id, such as ``"northwest_territory"``. Ids never
  change, so saved games, tests and ``web/map.json`` stay valid.
* a display name, such as ``"Northwest Territory"``. It can be changed to
  match the app (CLAUDE.md section 4.6) without touching anything else.
* a fixed index from 0 to 41. The engine and the learning code work with
  indices and numpy arrays for speed, and the neural network needs the
  territories in a fixed order.

Continents work the same way: an id, a display name and an index from 0 to 5.

Example::

    from engine import map_classic as m
    i = m.TERRITORY_INDEX["alaska"]        # 0
    m.TERRITORY_NAMES[i]                   # "Alaska"
    [m.TERRITORY_IDS[j] for j in m.NEIGHBOURS[i]]
    m.is_border("alaska", "kamchatka")     # True
"""

from __future__ import annotations

import numpy as np

# --- Source data: edit only here ---------------------------------------------

# (id, display name, bonus), in index order.
_CONTINENTS: tuple[tuple[str, str, int], ...] = (
    ("north_america", "North America", 5),
    ("south_america", "South America", 2),
    ("europe", "Europe", 5),
    ("africa", "Africa", 3),
    ("asia", "Asia", 7),
    ("australia", "Australia", 2),
)

# (id, display name, continent id), in index order.
_TERRITORIES: tuple[tuple[str, str, str], ...] = (
    # North America
    ("alaska", "Alaska", "north_america"),
    ("northwest_territory", "Northwest Territory", "north_america"),
    ("greenland", "Greenland", "north_america"),
    ("alberta", "Alberta", "north_america"),
    ("ontario", "Ontario", "north_america"),
    ("quebec", "Quebec", "north_america"),
    ("western_united_states", "Western United States", "north_america"),
    ("eastern_united_states", "Eastern United States", "north_america"),
    ("central_america", "Central America", "north_america"),
    # South America
    ("venezuela", "Venezuela", "south_america"),
    ("peru", "Peru", "south_america"),
    ("brazil", "Brazil", "south_america"),
    ("argentina", "Argentina", "south_america"),
    # Europe
    ("iceland", "Iceland", "europe"),
    ("scandinavia", "Scandinavia", "europe"),
    ("great_britain", "Great Britain", "europe"),
    ("northern_europe", "Northern Europe", "europe"),
    ("western_europe", "Western Europe", "europe"),
    ("southern_europe", "Southern Europe", "europe"),
    ("ukraine", "Ukraine", "europe"),
    # Africa
    ("north_africa", "North Africa", "africa"),
    ("egypt", "Egypt", "africa"),
    ("east_africa", "East Africa", "africa"),
    ("congo", "Congo", "africa"),
    ("south_africa", "South Africa", "africa"),
    ("madagascar", "Madagascar", "africa"),
    # Asia
    ("ural", "Ural", "asia"),
    ("siberia", "Siberia", "asia"),
    ("yakutsk", "Yakutsk", "asia"),
    ("kamchatka", "Kamchatka", "asia"),
    ("irkutsk", "Irkutsk", "asia"),
    ("mongolia", "Mongolia", "asia"),
    ("japan", "Japan", "asia"),
    ("afghanistan", "Afghanistan", "asia"),
    ("china", "China", "asia"),
    ("middle_east", "Middle East", "asia"),
    ("india", "India", "asia"),
    ("siam", "Siam", "asia"),
    # Australia
    ("indonesia", "Indonesia", "australia"),
    ("new_guinea", "Papua New Guinea", "australia"),  # the app's name (section 4.6)
    ("western_australia", "Western Australia", "australia"),
    ("eastern_australia", "Eastern Australia", "australia"),
)

# Each territory's neighbours, as listed in CLAUDE.md section 4.1. Borders work
# both ways, and tests/test_map.py checks that each one is listed from both sides.
_NEIGHBOURS: dict[str, tuple[str, ...]] = {
    "alaska": ("northwest_territory", "alberta", "kamchatka"),
    "northwest_territory": ("alaska", "alberta", "ontario", "greenland"),
    "greenland": ("northwest_territory", "ontario", "quebec", "iceland"),
    "alberta": ("alaska", "northwest_territory", "ontario", "western_united_states"),
    "ontario": (
        "northwest_territory",
        "alberta",
        "western_united_states",
        "eastern_united_states",
        "quebec",
        "greenland",
    ),
    "quebec": ("ontario", "eastern_united_states", "greenland"),
    "western_united_states": (
        "alberta",
        "ontario",
        "eastern_united_states",
        "central_america",
    ),
    "eastern_united_states": (
        "western_united_states",
        "ontario",
        "quebec",
        "central_america",
    ),
    "central_america": ("western_united_states", "eastern_united_states", "venezuela"),
    "venezuela": ("central_america", "peru", "brazil"),
    "peru": ("venezuela", "brazil", "argentina"),
    "brazil": ("venezuela", "peru", "argentina", "north_africa"),
    "argentina": ("peru", "brazil"),
    "iceland": ("greenland", "great_britain", "scandinavia"),
    "scandinavia": ("iceland", "great_britain", "northern_europe", "ukraine"),
    "great_britain": ("iceland", "scandinavia", "northern_europe", "western_europe"),
    "northern_europe": (
        "great_britain",
        "scandinavia",
        "ukraine",
        "southern_europe",
        "western_europe",
    ),
    "western_europe": (
        "great_britain",
        "northern_europe",
        "southern_europe",
        "north_africa",
    ),
    "southern_europe": (
        "western_europe",
        "northern_europe",
        "ukraine",
        "middle_east",
        "egypt",
        "north_africa",
    ),
    "ukraine": (
        "scandinavia",
        "northern_europe",
        "southern_europe",
        "middle_east",
        "afghanistan",
        "ural",
    ),
    "north_africa": (
        "brazil",
        "western_europe",
        "southern_europe",
        "egypt",
        "east_africa",
        "congo",
    ),
    "egypt": ("north_africa", "southern_europe", "middle_east", "east_africa"),
    "east_africa": (
        "egypt",
        "north_africa",
        "congo",
        "south_africa",
        "madagascar",
        "middle_east",
    ),
    "congo": ("north_africa", "east_africa", "south_africa"),
    "south_africa": ("congo", "east_africa", "madagascar"),
    "madagascar": ("south_africa", "east_africa"),
    "ural": ("ukraine", "siberia", "china", "afghanistan"),
    "siberia": ("ural", "yakutsk", "irkutsk", "mongolia", "china"),
    "yakutsk": ("siberia", "irkutsk", "kamchatka"),
    "kamchatka": ("yakutsk", "irkutsk", "mongolia", "japan", "alaska"),
    "irkutsk": ("siberia", "yakutsk", "kamchatka", "mongolia"),
    "mongolia": ("siberia", "irkutsk", "kamchatka", "japan", "china"),
    "japan": ("kamchatka", "mongolia"),
    "afghanistan": ("ukraine", "ural", "china", "india", "middle_east"),
    "china": ("afghanistan", "ural", "siberia", "mongolia", "siam", "india"),
    "middle_east": (
        "southern_europe",
        "ukraine",
        "afghanistan",
        "india",
        "egypt",
        "east_africa",
    ),
    "india": ("middle_east", "afghanistan", "china", "siam"),
    "siam": ("india", "china", "indonesia"),
    "indonesia": ("siam", "new_guinea", "western_australia"),
    "new_guinea": ("indonesia", "western_australia", "eastern_australia"),
    "western_australia": ("indonesia", "new_guinea", "eastern_australia"),
    "eastern_australia": ("western_australia", "new_guinea"),
}

# --- Derived tables: built from the data above, don't edit ---------------------

NUM_TERRITORIES: int = len(_TERRITORIES)
NUM_CONTINENTS: int = len(_CONTINENTS)

#: Territory ids, names and lookups, by territory index.
TERRITORY_IDS: tuple[str, ...] = tuple(t[0] for t in _TERRITORIES)
TERRITORY_NAMES: tuple[str, ...] = tuple(t[1] for t in _TERRITORIES)
TERRITORY_INDEX: dict[str, int] = {tid: i for i, tid in enumerate(TERRITORY_IDS)}

#: Continent ids, names and lookups, by continent index.
CONTINENT_IDS: tuple[str, ...] = tuple(c[0] for c in _CONTINENTS)
CONTINENT_NAMES: tuple[str, ...] = tuple(c[1] for c in _CONTINENTS)
CONTINENT_INDEX: dict[str, int] = {cid: i for i, cid in enumerate(CONTINENT_IDS)}

#: Armies for owning a whole continent, by continent index.
CONTINENT_BONUS: np.ndarray = np.array([c[2] for c in _CONTINENTS], dtype=np.int64)

#: The continent index of each territory, by territory index.
TERRITORY_CONTINENT: np.ndarray = np.array(
    [CONTINENT_INDEX[t[2]] for t in _TERRITORIES], dtype=np.int64
)

#: The territory indices in each continent, by continent index.
CONTINENT_TERRITORIES: tuple[tuple[int, ...], ...] = tuple(
    tuple(int(i) for i in np.flatnonzero(TERRITORY_CONTINENT == c))
    for c in range(NUM_CONTINENTS)
)

#: CONTINENT_MASK[c, t] is True when territory t is in continent c.
CONTINENT_MASK: np.ndarray = (
    TERRITORY_CONTINENT[np.newaxis, :] == np.arange(NUM_CONTINENTS)[:, np.newaxis]
)

#: The neighbours of each territory as indices, by territory index.
NEIGHBOURS: tuple[tuple[int, ...], ...] = tuple(
    tuple(TERRITORY_INDEX[n] for n in _NEIGHBOURS[tid]) for tid in TERRITORY_IDS
)

#: ADJACENCY[a, b] is True when territory a lists territory b as a neighbour.
#: The lists work both ways, so this matrix is symmetric (the tests check it).
ADJACENCY: np.ndarray = np.zeros((NUM_TERRITORIES, NUM_TERRITORIES), dtype=bool)
for _a, _ns in enumerate(NEIGHBOURS):
    ADJACENCY[_a, list(_ns)] = True
del _a, _ns

#: Every border once, as (a, b) territory indices with a < b, in sorted order.
BORDERS: tuple[tuple[int, int], ...] = tuple(
    (int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(ADJACENCY | ADJACENCY.T)))
)

# The tables are shared by every game, so make the arrays read-only.
for _array in (CONTINENT_BONUS, TERRITORY_CONTINENT, CONTINENT_MASK, ADJACENCY):
    _array.setflags(write=False)
del _array


def territory_index(territory: str | int) -> int:
    """Return the index (0-41) of a territory given by id or index."""
    if isinstance(territory, str):
        return TERRITORY_INDEX[territory]
    index = int(territory)
    if not 0 <= index < NUM_TERRITORIES:
        raise IndexError(f"territory index out of range: {territory}")
    return index


def is_border(a: str | int, b: str | int) -> bool:
    """Return True if territories ``a`` and ``b`` (ids or indices) share a border."""
    return bool(ADJACENCY[territory_index(a), territory_index(b)])


def connected_groups(mask: np.ndarray) -> np.ndarray:
    """Label the groups of territories in ``mask`` that join up through each other.

    ``mask[t]`` is True for the territories to consider, for example one
    player's territories. Returns an array with, for each territory, the
    number of its group (0, 1, 2, ...), or -1 if it isn't in ``mask``. Two
    territories have the same number when there's a chain of bordering
    territories, all in ``mask``, from one to the other.
    """
    inside = mask.tolist()
    labels = [-1] * NUM_TERRITORIES
    group = 0
    for start in range(NUM_TERRITORIES):
        if not inside[start] or labels[start] >= 0:
            continue
        labels[start] = group
        stack = [start]
        while stack:
            t = stack.pop()
            for n in NEIGHBOURS[t]:
                if inside[n] and labels[n] < 0:
                    labels[n] = group
                    stack.append(n)
        group += 1
    return np.array(labels, dtype=np.int64)
