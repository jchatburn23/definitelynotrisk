"""Tests for the classic map (CLAUDE.md section 4.1, milestone M1).

The counts here (42 territories, 83 borders, 14 between continents, bonuses
adding up to 24) are independent checks on the data in engine/map_classic.py.
The spot checks catch a border that was typed wrongly on both sides, which
the counts alone would miss.
"""

import re

import numpy as np
import pytest

from engine import map_classic as m

EXPECTED_CONTINENTS = {
    # id: (number of territories, bonus)
    "north_america": (9, 5),
    "south_america": (4, 2),
    "europe": (7, 5),
    "africa": (6, 3),
    "asia": (12, 7),
    "australia": (4, 2),
}


def test_there_are_42_territories_with_unique_ids_and_names():
    assert m.NUM_TERRITORIES == 42
    assert len(m.TERRITORY_IDS) == 42
    assert len(set(m.TERRITORY_IDS)) == 42
    assert len(set(m.TERRITORY_NAMES)) == 42


# Display names that differ from the section 4.1 names the ids come from,
# because the app uses a different name (CLAUDE.md section 4.6).
RENAMED = {"new_guinea": "Papua New Guinea"}


def test_ids_are_snake_case_versions_of_the_names():
    for tid, name in zip(m.TERRITORY_IDS, m.TERRITORY_NAMES):
        assert re.fullmatch(r"[a-z]+(_[a-z]+)*", tid), tid
        if tid in RENAMED:
            assert name == RENAMED[tid]
        else:
            assert tid == name.lower().replace(" ", "_")


def test_index_lookups_match_the_order():
    for i, tid in enumerate(m.TERRITORY_IDS):
        assert m.TERRITORY_INDEX[tid] == i
        assert m.territory_index(tid) == i
        assert m.territory_index(i) == i
    assert m.TERRITORY_IDS[0] == "alaska"
    assert m.TERRITORY_IDS[-1] == "eastern_australia"


def test_unknown_territories_are_rejected():
    with pytest.raises(KeyError):
        m.territory_index("atlantis")
    with pytest.raises(IndexError):
        m.territory_index(42)


def test_six_continents_with_the_right_sizes_and_bonuses():
    assert m.NUM_CONTINENTS == 6
    assert set(m.CONTINENT_IDS) == set(EXPECTED_CONTINENTS)
    for c, cid in enumerate(m.CONTINENT_IDS):
        size, bonus = EXPECTED_CONTINENTS[cid]
        assert len(m.CONTINENT_TERRITORIES[c]) == size, cid
        assert m.CONTINENT_BONUS[c] == bonus, cid


def test_continent_bonuses_add_up_to_24():
    assert int(m.CONTINENT_BONUS.sum()) == 24


def test_each_territory_is_in_exactly_one_continent():
    listed = [t for members in m.CONTINENT_TERRITORIES for t in members]
    assert sorted(listed) == list(range(42))
    # The mask agrees: every column has exactly one True.
    assert m.CONTINENT_MASK.shape == (6, 42)
    assert (m.CONTINENT_MASK.sum(axis=0) == 1).all()
    for c, members in enumerate(m.CONTINENT_TERRITORIES):
        for t in members:
            assert m.TERRITORY_CONTINENT[t] == c
            assert m.CONTINENT_MASK[c, t]


def test_every_territory_has_a_neighbour_list_of_known_territories():
    assert set(m._NEIGHBOURS) == set(m.TERRITORY_IDS)
    for tid, neighbours in m._NEIGHBOURS.items():
        assert neighbours, tid
        assert len(set(neighbours)) == len(neighbours), f"{tid} repeats a neighbour"
        assert tid not in neighbours, f"{tid} borders itself"
        for n in neighbours:
            assert n in m.TERRITORY_INDEX, f"{tid} lists unknown neighbour {n}"


def test_every_border_works_both_ways():
    one_way = [
        (m.TERRITORY_IDS[a], m.TERRITORY_IDS[b])
        for a, b in zip(*np.nonzero(m.ADJACENCY & ~m.ADJACENCY.T))
    ]
    assert one_way == []
    assert not m.ADJACENCY.diagonal().any()


def test_neighbour_lists_match_the_adjacency_matrix():
    for a, neighbours in enumerate(m.NEIGHBOURS):
        assert sorted(neighbours) == list(np.flatnonzero(m.ADJACENCY[a]))


def test_there_are_83_borders():
    assert len(m.BORDERS) == 83
    assert int(m.ADJACENCY.sum()) == 2 * 83
    assert all(a < b for a, b in m.BORDERS)


def test_there_are_14_borders_between_continents():
    between = [
        (a, b) for a, b in m.BORDERS if m.TERRITORY_CONTINENT[a] != m.TERRITORY_CONTINENT[b]
    ]
    assert len(between) == 14


@pytest.mark.parametrize(
    "a, b",
    [
        ("alaska", "kamchatka"),
        ("brazil", "north_africa"),
        ("siam", "indonesia"),
        ("greenland", "iceland"),
        ("central_america", "venezuela"),
        ("egypt", "middle_east"),
    ],
)
def test_these_are_borders(a, b):
    assert m.is_border(a, b)
    assert m.is_border(b, a)


@pytest.mark.parametrize(
    "a, b",
    [
        ("alaska", "greenland"),
        ("north_africa", "middle_east"),
        ("iceland", "northern_europe"),
        ("japan", "china"),
    ],
)
def test_these_are_not_borders(a, b):
    assert not m.is_border(a, b)
    assert not m.is_border(b, a)


def test_every_territory_can_reach_every_other():
    seen, frontier = {0}, [0]
    while frontier:
        for n in m.NEIGHBOURS[frontier.pop()]:
            if n not in seen:
                seen.add(n)
                frontier.append(n)
    assert len(seen) == 42


def test_map_tables_are_read_only():
    with pytest.raises(ValueError):
        m.ADJACENCY[0, 1] = False
    with pytest.raises(ValueError):
        m.CONTINENT_BONUS[0] = 99
