"""The bots' battle odds (bots/odds.py): exact below 256 troops, big stacks
rounded by under 1%."""

import pytest

from bots.odds import BIG_STACK, blitz_stats, odds_size, win_chance
from engine import battle

# blitz_stats as it was before big stacks were rounded: straight from the exact table.
from bots.odds import _exact_stats as exact_stats


def test_small_stacks_are_not_rounded():
    assert [odds_size(n) for n in range(BIG_STACK)] == list(range(BIG_STACK))


def test_big_stacks_are_rounded_by_under_one_percent():
    previous = 0
    for n in range(BIG_STACK, 20_000):
        r = odds_size(n)
        assert abs(r - n) <= n / 128
        assert r >= previous  # bigger stacks never look up smaller ones
        previous = r


def test_the_grid_grows_with_the_stack():
    assert {odds_size(n) for n in range(256, 512)} <= set(range(256, 513, 4))
    assert {odds_size(n) for n in range(512, 1024)} <= set(range(512, 1025, 8))
    assert {odds_size(n) for n in range(2048, 4096)} <= set(range(2048, 4097, 32))
    assert odds_size(257) == 256 and odds_size(258) == 260  # ties round up
    assert odds_size(3871) == 3872 and odds_size(5000) == 4992


def test_numpy_integers_work():
    import numpy as np

    assert odds_size(np.int64(3871)) == 3872


@pytest.mark.parametrize("mode", ["balanced", "true_random"])
def test_below_256_the_odds_are_exact(mode):
    for a, d in [(1, 1), (3, 2), (9, 4), (48, 50), (255, 255), (200, 3), (2, 250)]:
        assert win_chance(a, d, mode) == battle.attacker_win_chance(a, d, mode)
        assert blitz_stats(a, d, mode) == exact_stats(a, d, mode)


@pytest.mark.parametrize("a, d", [(3871, 3500), (3700, 5), (5, 3700), (300, 290), (1000, 1030)])
def test_big_stacks_are_close_to_exact(a, d):
    win, lost, killed, survivors = blitz_stats(a, d, "balanced")
    exact = exact_stats(a, d, "balanced")
    assert win == win_chance(a, d, "balanced")
    assert win == pytest.approx(exact[0], abs=0.03)
    # Troop counts are within 1% of the bigger stack. (In a close battle the
    # survivors, a small difference of two big numbers, can move by more
    # than 1% of themselves: 52 instead of 54 for 300 against 290.)
    within = max(a, d) / 100
    assert lost == pytest.approx(exact[1], abs=within)
    assert killed == pytest.approx(exact[2], abs=within)
    assert survivors == pytest.approx(exact[3], abs=within)
    assert 0 <= lost <= a and 0 <= killed <= d and 0 <= survivors <= a


def test_lopsided_battles_keep_the_real_stack():
    # 3,700 against 5 is looked up as 3,712 against 5, but the survivors are
    # scaled back to the real 3,700 troops.
    win, lost, killed, survivors = blitz_stats(3700, 5, "balanced")
    assert win == 1.0 and killed == 5.0
    assert survivors == pytest.approx(3700 - lost, abs=0.5)


# ---- The precomputed table (M5 step 2) ----------------------------------------------------

import numpy as np  # noqa: E402

from bots import odds  # noqa: E402


def test_the_grid_lists_every_size_odds_size_gives_in_order():
    sizes = odds.grid_sizes(5000)
    assert sizes[:255] == list(range(1, 256))
    assert sizes == sorted(set(sizes))
    assert {odds_size(n) for n in range(1, 5000) if odds_size(n) <= 5000} <= set(sizes)
    assert all(odds.grid_index(s) == i for i, s in enumerate(sizes))
    assert len(odds.grid_sizes()) == 255 + 64 * 4  # up to TABLE_MAX, 4,064
    assert odds.grid_sizes()[-1] == odds.TABLE_MAX


@pytest.fixture
def no_table():
    odds.unload_tables()
    yield
    odds.unload_tables()


def test_a_table_holds_exactly_what_blitz_stats_works_out(tmp_path, no_table):
    sizes = odds.grid_sizes(30)
    stats = np.stack([odds.compute_row(a, sizes, "balanced") for a in sizes])
    worked_out = {(a, d): blitz_stats(a, d, "balanced") for a in sizes for d in sizes}
    path = tmp_path / "small.npz"
    odds.save_table(path, "balanced", stats, 30)
    assert odds.load_table(path) == "balanced" and odds.table_loaded("balanced")
    assert not odds.table_loaded("true_random")
    for (a, d), expected in worked_out.items():
        assert blitz_stats(a, d, "balanced") == expected  # bit for bit
        assert win_chance(a, d, "balanced") == expected[0]
    # Beyond the table, the odds are worked out as before.
    assert blitz_stats(40, 31, "balanced") == exact_stats(40, 31, "balanced")


def test_a_table_answers_only_for_sizes_on_its_grid(tmp_path, no_table):
    # A made-up table, so a lookup in it is easy to spot: every entry -1.
    largest = 270
    n = len(odds.grid_sizes(largest))
    path = tmp_path / "marked.npz"
    odds.save_table(path, "balanced", np.full((n, n, 4), -1.0), largest)
    odds.load_table(path)
    assert odds._exact_stats(260, 3, "balanced") == (-1.0, -1.0, -1.0, -1.0)  # 260 is on the grid
    assert odds._exact_stats(261, 3, "balanced")[0] == pytest.approx(1.0)  # 261 isn't: worked out
    assert odds._exact_stats(300, 3, "balanced")[0] == pytest.approx(1.0)  # beyond the table
    odds.unload_tables()
    assert odds._exact_stats(260, 3, "balanced")[0] == pytest.approx(1.0)


def test_a_table_file_must_be_one(tmp_path, no_table):
    path = tmp_path / "wrong.npz"
    np.savez(path, format=np.array("something else"), version=np.array(1))
    with pytest.raises(ValueError):
        odds.load_table(path)
    with pytest.raises(ValueError):
        odds.save_table(tmp_path / "x.npz", "balanced", np.zeros((3, 3, 4)), 30)


def test_the_built_table_matches_worked_out_odds(no_table):
    """If scripts/build_odds.py has been run, spot-check its file."""
    from eval.tournament import ODDS_TABLE

    if not ODDS_TABLE.exists():
        pytest.skip("no precomputed table (scripts/build_odds.py)")
    sizes = odds.grid_sizes()
    rng = np.random.default_rng(0)
    pairs = [(int(sizes[i]), int(sizes[j])) for i, j in rng.integers(0, 400, size=(40, 2))]  # sizes up to ~1,700
    expected = {p: blitz_stats(*p, "balanced") for p in pairs}
    odds.load_table(ODDS_TABLE)
    for p in pairs:
        assert blitz_stats(*p, "balanced") == expected[p], p
