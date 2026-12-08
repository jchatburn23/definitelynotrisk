# Strategy game AI (working title)

A Risk-style world-conquest strategy game on the classic 42-territory map that
you can play in your browser, and an AI that teaches itself to play it. The AI
starts with an evolutionary algorithm and moves on to neural-network self-play.
People who play against it always know it's an AI.

This is a non-commercial portfolio project, written mostly by vibe coding with
Claude Code. [`CLAUDE.md`](CLAUDE.md) is the full project brief: the rules
specification, the architecture, the AI roadmap and the decisions so far.

> This project isn't affiliated with or endorsed by Hasbro or SMG.
> RISK is a trademark of Hasbro. The public site uses an original map drawing.

## Status

Milestones M1 and M2 are done: the classic map, and the full rules for 2 to 6
players (6-player free-for-all by default) in `engine/`. There are 984 tests.
10,000 games between random bots ran with no errors.

M3, playing in the browser, is done. The engine runs in a web page through
[Pyodide](https://pyodide.org) and plays exactly the same games there as in
Python (below), and you can play a whole game on the map against five AI bots
(random bots, GreedyBots, HeuristicBots or the five personalities, one
each). See
[`CLAUDE.md` section 8](CLAUDE.md#8-milestones) for all the milestones.

M4, baselines and evaluation, is done: `GreedyBot`, `TurtleBot`,
`HeuristicBot` (the bot that evolution will tune in M5, with hand-set
weights for now, retuned after my own game against it) and five
personalities built on it, plus a tournament script, style numbers for each
bot and a league of mixed tables with ratings (results below). The page can
play any of them, or all five personalities at once.

## Running it

You need [conda](https://conda-forge.org/download/). From this folder:

```bash
conda env create -f environment.yml   # one-off: creates the `risk` environment
conda activate risk
python -m pytest                      # runs all the tests
python scripts/random_games.py        # 10,000 random games: checks for errors, measures speed
python eval/tournament.py --candidate greedy --field random --seeds 1000   # one bot v five, 6,000 games
python eval/tournament.py --candidate heuristic --field greedy --seeds 1000
python eval/tournament.py --candidate turtle --field heuristic --seeds 1000
python eval/style.py --field heuristic --seeds 150    # DEFAULT and each personality v 5 DEFAULT: the style table
python eval/league.py --seeds 504                     # mixed tables: all 84 lineups of 9 bots, 6 times, with ratings
```

Batches of games use 6 worker processes unless you add `--workers N`.
Besides wins, every tournament reports what happened at the table
(`eval/table_stats.py`): continent bonuses broken per game and per 10
rounds, how many turns a continent hold paid its bonus, and the share of
attacks made while a runaway leader was ahead that went at the leader. It
also gives the candidate's style numbers (`eval/style.py`, below).

To play in your browser, start the local server:

```bash
python scripts/serve_local.py         # rebuilds web/py/, then serves web/; stop it with Ctrl+C
```

Then open:

- http://127.0.0.1:8000 to play: you are red, against five AI bots (add
  `?seed=7` for deal 7). The **Bots** menu, or `?bots=greedy`,
  `?bots=heuristic` or `?bots=mixed`, swaps the random bots for GreedyBots,
  HeuristicBots or **mixed personalities**: the five personalities, one
  each, labelled like "Bot 2 (Turtle)", in a seat order set by the deal;
- http://127.0.0.1:8000/calibrate.html to place the markers: click each
  territory in turn, then save `web/map.json`.

**How to play.** Your territories that you can use right now have a yellow
ring. Click one, then use the panel on the right:

- *Place*: click a territory, then +1, +5 or All.
- *Attack*: click one of your territories, then a highlighted neighbour. The
  panel shows the chance that a blitz takes it (Balanced Blitz). Blitz with
  as many troops as the slider says, or roll once with 1 to 3 dice.
- *Move in* after a capture with the slider, then attack again or **End attacks**.
- *Fortify* once: click where from, then where to, then the amount; or end
  your turn without fortifying.
- *Cards*: **Your cards** always shows your hand (each card's territory and
  symbol, with a green +2 when you own the territory), every set you could
  trade and what it would pay now. At the start of your turn the panel offers
  each set to trade. With 5 or more cards you must trade: at the start of
  your turn, or straight after knocking a player out and taking their cards
  (then you place those armies and carry on attacking). Point at a set to see
  which territory its +2 would go on: it lights up on the map.

**Players** lists everyone strongest first (most troops, then most
territories), with their territories, troops, the armies they'd get next turn
and their cards; the leader is marked. Under it, every continent with its
bonus, who holds it whole and since which round. On the map, a continent
someone holds whole gets an outline in their colour with a label like
"+5 Bot 4". (`map.json` only has the markers' centres, so the outline is a
padded shape round the continent's markers; where it would reach another
continent's marker, that continent gets thick rings round its own markers
instead. With the current calibration every continent gets an outline.) Big
stacks have bigger markers. With **Animations** on, each attack's losses float up from the two territories, a
captured territory flashes in its new owner's colour, and a knockout gets a
banner. Untick it, or add `?animations=0`, to turn them off.

The bots move one move at a time; **Bot speed** sets the delay. **Let a bot
play my seat** hands your seat to a bot of the kind you're playing against
(a DEFAULT HeuristicBot with mixed personalities).
At the end the page shows the finishing order and a **Download game log
(JSON)** button. The log holds
the deal, the rules and every move, and replays exactly:

```bash
python scripts/replay_log.py ~/Downloads/game-0.json   # replays it and checks the final state matches
```

Logs saved before 2026-12-08 (version 1) may not replay: the rule for trading
after a knockout was fixed then, and the script says so.

The first load downloads Pyodide and numpy from the jsDelivr CDN, so it needs
the internet. `scripts/serve_local.py` is for development only and is never
deployed: it listens on 127.0.0.1, so only your own computer can reach it.

**The map picture.** Locally the pages show a private screenshot,
`assets/private/map.png`, which Git ignores and the server reads straight
from there; it is never copied into `web/` or committed. Screenshots saved
as WebP can be turned into PNG on a Mac with:

```bash
sips -s format png assets/private/map_source.webp --out assets/private/map.png
```

The public site will use an original map drawing instead (milestone M6).

To check the page against Python without opening a browser yourself:

```bash
python scripts/seed_result.py 7       # game 7's winner and finishing order, in Python
python scripts/check_browser.py       # plays the page in headless Chrome and compares
python scripts/check_browser.py --bots heuristic   # the same against HeuristicBots (or greedy, or mixed)
```

## Same game in the browser

The page runs the same Python engine as everything else, so a deal gives the
same game there as on a computer. `scripts/check_browser.py` plays a whole
game in headless Chrome: a random bot chooses each of your moves, and the page
makes it by clicking the map and the buttons, as you would. If a random bot
makes every move for your seat, the game must be exactly game 0 of
`scripts/random_games.py`. The check runs with the page's animations off.
Deal 0, checked on 2026-12-08:

| | Browser | Python on the Mac |
|---|---|---|
| Versions | Pyodide 314.0.8: Python 3.14.2, numpy 2.4.6 | Python 3.12.16, numpy 2.5.5 |
| Winner | Player 0 (your seat) | Player 0 |
| Finishing order | 0, 2, 3, 5, 4, 1 | 0, 2, 3, 5, 4, 1 |
| Length | 97 rounds, 336 turns, 3,713 moves | 97 rounds, 336 turns, 3,713 moves |
| Game log | the same 3,713 moves (same SHA-256), replays exactly | the same |

Players are numbered by seat, 0 to 5. Deals 7 (player 3 wins; 3, 0, 5, 1, 4,
2, with your seat second) and 1 matched too, as did every game in the 20-game
speed test below.

`--bots greedy` and `--bots heuristic` play the other five seats with
GreedyBots or HeuristicBots, your seat still played by a random bot clicking
the page; Python plays the same table (`scripts/seed_result.py --bots`).
Deal 0 matched for both on 2026-12-08: against GreedyBots, player 4 wins after
14 rounds and 607 moves (finishing order 4, 5, 2, 1, 0, 3); against
HeuristicBots, player 3 wins after 62 rounds and 2,714 moves (3, 4, 2, 5, 1,
0), each with the same game log and SHA-256 on both sides. Every run also
opens the page normally, as a visitor would, once for each kind of bot, and
checks that the bots play up to your first turn with no error and with the
same moves as in Python.

## Same game on every computer

Bot decisions use win chances rounded to 12 decimal places and treat scores
within 1e-9 of each other as ties, broken by the bot's own random numbers.
The blitz tables are built with numpy sums and powers, whose last binary
digit can differ between computers, so without this a sure win could be 1.0
on one machine and 0.9999999999999999 on another, and a bot choosing between
two sure wins would pick differently. (The tables the dice are drawn from
aren't rounded.) `tests/test_reproducible.py` holds fingerprints (SHA-256 of
the finishing order, rounds and moves) of 14 games made on the Mac: GreedyBot
mirrors, HeuristicBot against GreedyBots and HeuristicBot mirrors. They must
come out the same on any computer.

## Bots and results

Four kinds of bot so far, all in `bots/`, plus five personalities:

- **`RandomBot`** picks a random legal move.
- **`GreedyBot`** follows a few fixed rules. It trades whenever it can,
  choosing the set that pays most. It picks a target continent (the one it
  owns most of) and puts all its armies on one territory: the best placed to
  attack it, or a threatened border of a continent it owns. It blitzes while
  the Balanced Blitz win chance is at least 70%, and takes one easier capture
  (60%) to earn a card. It prefers knocking players out, its target
  continent and weakly held territories. Finally it fortifies its biggest
  interior stack to its most threatened border.
- **`TurtleBot`** plays the strategy that beat five HeuristicBots in my own
  game (below): it takes the easiest small continent (Australia, else South
  America), stacks all its armies on that continent's most threatened
  border and waits. It attacks only to take its home continent (at a 80%
  win chance or better), to earn a card (one capture with as few troops as
  give a 90% chance, moving in the fewest so the stack stays home), when a
  knockout chain is on (a weak player whose cards and its own make a trade
  straight away), or to break out: once its stack is at least 40 troops and
  four times the enemy armies next to it, it sweeps out with it for the
  rest of the turn.
- **`HeuristicBot`** weighs up each move. At every decision it lists a few
  candidates (each set to trade; all its armies on one front-line territory,
  or split between the best two; a blitz for each attack it could make; and
  so on), scores each as a weighted sum of 41 named features, and plays the
  best. The features, in `bots/features.py`, cover the board (continent
  progress, the exact Balanced Blitz win chance and expected losses, how
  exposed its borders are, what a trade pays), threats and the leader (how
  strong each opponent is, how close anyone is to winning), knockout chains
  (weak players holding many cards), greed limits (thin borders after an
  attack, becoming the obvious leader too early, breaking the bonus of
  someone who can hit back hard) and relationships. For the
  relationships it keeps a memory (`bots/memory.py`) of what every player has
  done to every other: attacks (fading each round), territories taken,
  quiet borders that count as truces, broken truces, broken continent
  bonuses (and when), and how many turns each player has left another's
  bonus alone while able to break it. The memory uses only what anyone at the table can see, so never
  another player's cards. `explain()` says which features decided its last
  big move. Its weights are a JSON file of named numbers. `DEFAULT`, the
  hand-set weights, stacks its armies, attacks with good odds for a reason
  (a card, a continent, a knockout that pays in cards), leaves quiet
  neighbours alone, hits back mildly and prefers attacking a runaway
  leader. Since my own game against it (below) it also leaves alone the
  continent bonus of a player who has left its own alone, thinks twice
  before breaking the bonus of someone who can hit back, avoids fighting
  other players while one runs away with the game, builds up next to the
  leader's biggest stack and doesn't leave weak players holding cards for
  the leader to knock out. The weights were chosen on other seeds (10000
  and up) than the ones reported below.
- **Five personalities** (`bots/personalities.py`) are HeuristicBots that
  play in recognisable styles, so the tables bots train and are tested at
  are varied. Each is `DEFAULT` with a few weights changed, a change you can
  say in one line, and ships as a JSON file in `models/personalities/`:

  | Personality | In one line | Weights changed from `DEFAULT` |
  |---|---|---|
  | Aggressive | Attacks a lot: a lower bar for attacking, and less worry about losses and thin borders. | `attack` −1.6 → −1.1, `expected_losses` −4 → −3, `thin_after` −1 → −0.5 |
  | Turtle | Stacks and guards its continents, and attacks only at great odds. | `attack` −1.6 → −1.8, `expected_losses` −4 → −8, `thin_after` −1 → −1.5, `stack` 1 → 2, `defend_continent` 3 → 6, `border_exposure` −0.3 → −0.8 |
  | Good neighbour | Tit-for-tat: keeps truces and leaves bonuses alone while others do, hits back hard and holds a grudge. | `truce_partner` −0.3 → −1.2, `bonus_truce` −1.5 → −2.5, `hit_back` 0.25 → 0.6, `grudge` 0.15 → 0.6, `ongoing_war` 0.1 → 0.3 |
  | Leader-basher | Goes after whoever is ahead or closest to winning, joins in when others do, and won't play kingmaker. | `leader_gap` 1 → 2, `target_closeness` 0.5 → 1.5, `join_in` 0.3 → 1, `kingmaking` −0.5 → −1.5 |
  | Opportunist | Hunts weak players holding cards and knockout chains, whoever that helps. | `prey` 0.4 → 3, `knockout` 0.4 → 1.5, `knockout_cards` 0.8 → 3, `leaves_prey` −1.5 → 0, `kingmaking` −0.5 → 0 |

`eval/tournament.py` plays **one bot against five copies of another**. For
every seed the bot plays six games, one from each seat, all from the same
deal, so the luck of the deal and of the turn order evens out. Every bot
meets the same deals. Chance in 6-player FFA is a 16.7% win rate and an
average finishing position of 3.5 (1 is first, 6 last). Seeds 0 to 999, so
6,000 games each, run on 2026-12-08 after the fix to trading after a
knockout; the GreedyBot rows were run again the same day once bot decisions
became the same on every computer (above), and the HeuristicBot and
TurtleBot rows after M4 step 3 retuned HeuristicBot's weights (below):

| One bot v five | Wins | Win rate (95% CI) | Draws | Finishing position (95% CI) | Rounds |
|---|---|---|---|---|---|
| RandomBot v 5 RandomBots | 1,000 | 16.7% (15.7% to 17.6%) | 75 (1.2%) | 3.48 (3.44 to 3.53) | 97.4 |
| GreedyBot v 5 RandomBots | 5,544 | **92.4%** (91.7% to 93.0%) | 3 (0.1%) | **1.23** (1.21 to 1.25) | 20.0 |
| GreedyBot v 5 GreedyBots | 1,011 | 16.9% (15.9% to 17.8%) | 0 | 3.52 (3.48 to 3.56) | 17.8 |
| RandomBot v 5 GreedyBots | 0 | **0%** (0% to 0.06%) | 0 | **5.29** (5.26 to 5.32) | 16.7 |
| HeuristicBot v 5 RandomBots | 5,995 | **99.9%** (99.8% to 100.0%) | 0 | **1.00** (1.00 to 1.01) | 11.0 |
| HeuristicBot v 5 GreedyBots | 3,341 | **55.7%** (54.4% to 56.9%) | 0 | **2.29** (2.24 to 2.33) | 20.3 |
| HeuristicBot v 5 HeuristicBots | 980 | 16.3% (15.4% to 17.3%) | 41 (0.7%) | 3.47 (3.42 to 3.51) | 53.0 |
| TurtleBot v 5 RandomBots | 5,378 | **89.6%** (88.8% to 90.4%) | 1 (0.0%) | **1.16** (1.15 to 1.17) | 32.3 |
| TurtleBot v 5 GreedyBots | 478 | **8.0%** (7.3% to 8.7%) | 43 (0.7%) | 3.36 (3.32 to 3.40) | 23.5 |
| TurtleBot v 5 HeuristicBots | 545 | **9.1%** (8.4% to 9.8%) | 197 (3.3%) | **3.71** (3.66 to 3.75) | 55.3 |

The RandomBot and GreedyBot mirrors land on chance, as they should with six
identical bots; on 2,000 other seeds (12,000 games) the GreedyBot mirror gives
16.2% (15.6% to 16.9%). GreedyBot beats random play almost every time, and a
RandomBot won none of 6,000 games among GreedyBots. Among GreedyBots, playing
first helps a little: the bot that moved first won 19.2% of its games (95% CI
16.9% to 21.8%). Win rates use the Wilson score interval; finishing positions
use the mean ± 1.96 standard errors.

Before the knockout trading fix (2026-12-07) the first four rows were 16.2%,
92.2%, 16.1% and 0%, so the fix moved them only a little. Making bot
decisions the same on every computer changed almost every game with
GreedyBots in it (94% to 99% of them): GreedyBot often has several sure wins
to choose from, and before, the last binary digit of each win chance picked
one, where now its random numbers do. The results barely moved: the
GreedyBot rows were 92.6%, 15.6% and 0.03% (2 wins) before, and HeuristicBot
against GreedyBots 58.3%. The HeuristicBot mirror and HeuristicBot against
RandomBots changed in only 2 and 1 of their 6,000 games, with the same
results.

HeuristicBot, with its hand-set `DEFAULT` weights, wins 56% of its games
against five GreedyBots, more than three times chance, and its average
finishing position is 2.3. It wins from every place in the turn order, from
62% when it moves first to 48% when it moves last. Against random play it
lost 5 games in 6,000. Among six HeuristicBots the win rate is chance again,
as it should be, but their games last nearly three times as long as
GreedyBots' (53 rounds, 0.7% drawn), because they don't attack without a
reason, leave quiet neighbours alone and leave alone the bonuses of players
who leave theirs alone. Before M4 step 3 these rows were 58.1% against
GreedyBots, 99.9% against RandomBots and 16.1% in the mirror with no draws
and 44 rounds.

TurtleBot, my own strategy as a bot, beats random play 90% of the time but
does badly against both kinds of bot (8% against GreedyBots, 9% against
HeuristicBots): sitting on Australia and waiting only pays if the others
weaken each other for long enough, and against GreedyBots games last only
24 rounds. It plays my strategy more rigidly than I did.

### What my game against HeuristicBots taught them (M4 step 3)

I played five HeuristicBots and won in round 18 by sitting in Australia,
never attacking, while the bots broke each other's continent bonuses 17
times in 16 rounds. They often ranked me the leader, yet made only 1 of 42
attacks on me, because my borders were stacked; then I swept out with a
stack of 51. So the bots got six new features (`bonus_retaliation`,
`bonus_truce`, `feeds_leader`, `contain_leader`, `leaves_prey`, and
`continent_progress` split into `continent_income` and
`continent_holdable`), their memory now records bonus breaks and how long
each player has left another's bonus alone while able to break it, and
`TurtleBot` plays my strategy so the bots can be measured against it.

The new weights were set by hand on tuning seeds (10000 and up). Before
uses the old weights (`heuristic_v1` in the tournament script, which plays
exactly the old games); after is the new `DEFAULT`. Seeds 0 to 999, 6,000
games each, 2026-12-08:

| | Before | After |
|---|---|---|
| **TurtleBot v 5 HeuristicBots:** TurtleBot's win rate | 12.3% (11.5% to 13.1%) | **9.1%** (8.4% to 9.8%) |
| TurtleBot's finishing position | 3.43 | 3.71 |
| **HeuristicBot v 5 GreedyBots:** win rate | 58.1% (56.8% to 59.3%) | 55.7% (54.4% to 56.9%) |
| **Six HeuristicBots:** bonus breaks a game | 68.0 (15.4 per 10 rounds) | 58.3 (11.0 per 10 rounds) |
| Turns a continent hold pays its bonus | 1.06 (13% pay 3 or more) | **2.06** (22% pay 3 or more) |
| Attacks made while a runaway leader was ahead that went at the leader | 64.8% (50.0% by chance) | 62.7% (48.6% by chance) |
| Rounds a game | 44.1 | 53.0 |
| Draws (200 rounds) | 0 | 41 (0.7%) |
| **At TurtleBot's table:** bonus breaks per 10 rounds | 13.0 | 9.4 |
| Turns a continent hold pays | 1.37 | 2.63 |
| Attacks on a runaway leader | 64.1% (52.2% by chance) | 65.3% (51.9% by chance) |
| Rounds a game, draws | 41.4, none | 55.3, 197 (3.3%) |

A runaway leader is one at least 25% stronger than the next player; "by
chance" is the share of each attacker's possible targets that were the
leader's.

What changed:

- **TurtleBot wins a quarter less often**, 9.1% against 12.3%. It was
  already below chance (16.7%) against the old weights, as it plays my
  strategy more rigidly than I did, but the bots now beat it clearly more
  often.
- **Bonuses last.** Six HeuristicBots break 29% fewer bonuses per 10 rounds,
  and a continent hold pays its bonus twice as many times.
- **The bonus truce did most of it.** Leaving alone the bonus of a player
  who has left yours alone (tit-for-tat on bonuses) was the one feature
  that clearly hurt TurtleBot. Raising its weight from -1 to -2, with
  nothing else changed, more than halved TurtleBot's win rate on the tuning
  seeds (13.7% to 6.0%), but it also turned 12% to 20% of games into
  200-round draws, so `DEFAULT` uses -1.5. It costs nothing against
  GreedyBots, which hardly ever leave a bonus alone: their results didn't
  change at all.
- **Attacks on a runaway leader** stay about 14 points above chance, as
  before. On its own, `feeds_leader` (don't fight others while someone runs
  away) at -20 raised them by about 5 points on the tuning seeds, but the
  bonus truce also spares a leader who leaves your bonus alone, and at -20
  it cost too many wins against GreedyBots; at -12 with the rest, the share
  ends up where it was.
- **The cost:** 2.4 points against GreedyBots (55.7%, still above the 55%
  target), and longer games: 53 rounds instead of 44, with 0.7% drawn.
  Long games are fine: in strong FFA play games stalemate until someone
  picks a kingmaker.

### Personalities, style numbers and a league (M4 step 4)

The five personalities (above) are there to make tables varied, so that
playing socially matters. Two new tools measure them:

- **Style numbers** (`eval/style.py`) say how a bot plays, not just whether
  it wins: attacks per turn (each territory attacked counts once a turn),
  the average blitz win chance of its attacks, armies lost per territory
  taken, its **leader ratio** (how often it attacks the leader compared
  with the leader's share of the targets it could attack: 1 is no
  preference), the share of its attacks on **truce partners** (a shared
  border quiet for 4 turns), how often it **hits back** within a round at a
  player who attacked it, bonus breaks, rounds holding a continent and
  knockouts per game, plus finishing position, rounds a game and draws.
  Every tournament now records them for its candidate.
- **A league** (`eval/league.py`) seats six *different* bots from a pool of
  nine at every table (RandomBot, GreedyBot, TurtleBot, DEFAULT and the five
  personalities). It goes through all 84 ways of choosing six of the nine in
  turn, rotating each lineup through every seat of the deal and seeding the
  games as the tournament does, so every bot meets every other bot at 35 of
  every 84 tables. Besides win rates and finishing positions it fits a
  **rating** from who finished above whom at each table (15 pairs a game; a
  Bradley-Terry model on the Elo scale, DEFAULT fixed at 1500, so a bot 100
  points higher finishes above DEFAULT 64% of the time). Its 95% intervals
  come from resampling the seeds.

The personalities' weights were chosen on tuning seeds 10000 to 10079
(about 22 minutes of games); everything below uses other seeds, from 0.
These runs took **19 minutes** on 6 worker processes: 4.4 against
GreedyBots, 8.2 against DEFAULT and 6.8 for the league.

**Style, each bot against five DEFAULT HeuristicBots** (seeds 0 to 149, 900
games each, from all six seats):

| Bot | Attacks a turn | Win chance | Lost per capture | Leader ratio | On truce partners | Hits back | Bonus breaks | Rounds holding | Knockouts | Position | Rounds | Draws |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 2.87 | 98% | 0.87 | 1.25 | 7.7% | 65% | 10.2 | 17.7 | 0.81 | 3.45 | 53.7 | 0.6% |
| Aggressive | **3.16** | 97% | 0.64 | 1.27 | 9.4% | 63% | 3.0 | 3.1 | 0.13 | 5.38 | 47.0 | 0.4% |
| Turtle | **2.28** | **99%** | 1.00 | 1.21 | 7.0% | 63% | 13.8 | **35.8** | 1.37 | 2.20 | 66.1 | 2.7% |
| Good neighbour | 2.59 | 97% | 0.82 | 1.02 | **4.0%** | **71%** | **5.3** | 12.2 | 0.61 | 4.13 | 49.5 | 2.1% |
| Leader-basher | 2.78 | 98% | 0.80 | **1.59** | 9.8% | 60% | 8.0 | 10.5 | 0.36 | 4.45 | 52.7 | 0.2% |
| Opportunist | 3.03 | 98% | 0.87 | 1.17 | 7.8% | 65% | 8.1 | 13.5 | 1.11 | 3.39 | 46.1 | 0.7% |

Bonus breaks, rounds holding a continent and knockouts are per game, so a
bot knocked out early has fewer of everything.

**One personality against five of a field bot** (seats rotated; seeds 0 to
499 against GreedyBots, 3,000 games each; seeds 0 to 149 against DEFAULT,
900 games each):

| Bot | v 5 GreedyBots: win rate (95% CI) | Position | Draws | v 5 DEFAULT: win rate (95% CI) | Position | Draws |
|---|---|---|---|---|---|---|
| DEFAULT | 56.1% (54.4% to 57.9%) | 2.27 | 0 | 14.2% (12.1% to 16.7%) | 3.45 | 5 (0.6%) |
| Aggressive | 39.4% (37.7% to 41.2%) | 2.94 | 0 | **0.7%** (0.3% to 1.4%) | 5.38 | 4 (0.4%) |
| Turtle | 47.1% (45.4% to 48.9%) | 2.38 | 22 (0.7%) | **45.6%** (42.3% to 48.8%) | **2.20** | 24 (2.7%) |
| Good neighbour | 42.3% (40.6% to 44.1%) | 2.76 | 9 (0.3%) | 8.8% (7.1% to 10.8%) | 4.13 | 19 (2.1%) |
| Leader-basher | 48.7% (46.9% to 50.5%) | 2.67 | 1 (0.0%) | 5.6% (4.2% to 7.2%) | 4.45 | 2 (0.2%) |
| Opportunist | 53.3% (51.5% to 55.0%) | 2.30 | 0 | 16.3% (14.1% to 18.9%) | 3.39 | 6 (0.7%) |

Chance is 16.7% and position 3.5. The DEFAULT mirror's 14.2% is a little
under chance on these 900 games; on 6,000 games (above) it's 16.3%.

**The league** (seeds 0 to 503: all 84 lineups six times, 3,024 games, each
bot at 2,016 of them; 213 draws, 47.6 rounds a game):

| Bot | Games | Wins | Win rate (95% CI) | Draws | Finishing position (95% CI) | Rating (95% CI) |
|---|---|---|---|---|---|---|
| Turtle (personality) | 2,016 | 807 | **40.0%** (37.9% to 42.2%) | 178 | **2.15** (2.09 to 2.21) | **1604** (1588 to 1621) |
| TurtleBot | 2,016 | 328 | 16.3% (14.7% to 17.9%) | 195 | 2.48 (2.43 to 2.54) | 1547 (1531 to 1563) |
| Opportunist | 2,016 | 486 | 24.1% (22.3% to 26.0%) | 121 | 2.71 (2.65 to 2.77) | 1510 (1492 to 1526) |
| DEFAULT | 2,016 | 537 | 26.6% (24.8% to 28.6%) | 129 | 2.77 (2.71 to 2.84) | 1500 (fixed) |
| Good neighbour | 2,016 | 259 | 12.8% (11.5% to 14.4%) | 123 | 3.32 (3.26 to 3.39) | 1414 (1400 to 1430) |
| Leader-basher | 2,016 | 291 | 14.4% (13.0% to 16.0%) | 136 | 3.51 (3.45 to 3.58) | 1385 (1369 to 1400) |
| Aggressive | 2,016 | 90 | 4.5% (3.6% to 5.5%) | 130 | 4.28 (4.22 to 4.33) | 1261 (1245 to 1277) |
| GreedyBot | 2,016 | 13 | 0.6% (0.4% to 1.1%) | 123 | 4.61 (4.56 to 4.67) | 1200 (1182 to 1218) |
| RandomBot | 2,016 | 0 | 0% (0% to 0.2%) | 143 | 5.66 (5.62 to 5.70) | 929 (903 to 951) |

What it shows:

- **Each personality plays its style.** Against the same five DEFAULT bots,
  Aggressive attacks 10% more a turn (and 19% more against GreedyBots), at
  slightly worse odds. The Turtle attacks a fifth less, at the best odds,
  and holds a continent for twice as many rounds. The Good neighbour attacks truce
  partners half as often, hits back most and breaks half as many bonuses.
  The Leader-basher's leader ratio is 1.59 against DEFAULT's 1.25. The
  Opportunist knocks out a third more players than DEFAULT (1.11 a game
  against 0.81) in the shortest games, and the most of any bot in the
  league (1.51 a game).
- **Careful play beats DEFAULT by a wide margin.** The Turtle personality
  (DEFAULT with a higher bar for attacking, twice the weight on losses, on
  stacking and on guarding its continents) wins 45.6% of its games against
  five DEFAULT bots, nearly three times its share, and tops the league. It's
  the strategy that beat the HeuristicBots in my own game, played with
  HeuristicBot's judgement, and it says DEFAULT's hand-set weights are far
  from the best: there's a lot for evolution (M5) to find.
- **Aggression is punished.** Every version of Aggressive I tried that
  lowered the bar for attacking won 0% to 3% against five DEFAULT bots,
  which hit back and hold grudges. It still wins 39% against GreedyBots,
  which don't.
- **Being nice doesn't pay on its own.** The Good neighbour and the
  Leader-basher both play for the table (keeping truces, stopping the
  leader) and win less than their share, against DEFAULT and in the league:
  the others profit from the fights they pick. That's the classic
  leader-basher's dilemma.
- **TurtleBot survives but seldom wins**: second-best finishing position in
  the league (2.48), but a 16.3% win rate.
- **Turtles together stall.** 7% of league games were 200-round draws:
  12.8% of the games with both TurtleBot and the Turtle personality at the
  table, 4.5% with TurtleBot alone, 2.2% with the Turtle alone and 0.4% with
  neither.

## How it's organised

| Folder | What's in it |
|---|---|
| `engine/` | The game rules, in pure Python and numpy, so the same code runs in training, tests and the browser (through Pyodide) |
| `bots/` | Players: random, greedy, turtle, heuristic (to be evolved) with five personalities, and later neural |
| `training/` | Evolution and self-play training scripts |
| `eval/` | Tournaments (one bot against five of another) and a league of mixed tables with ratings: win rates with confidence intervals, bonus breaks, continent holds, attacks on a runaway leader and each bot's style numbers |
| `tests/` | A pytest test for every rule |
| `web/` | The static web page (no server): `index.html`, `app.js`, and `bridge.py`, the page's own Python, which holds the game |
| `scripts/` | Helper scripts: building and serving the web page, checking it in Chrome, replaying game logs |
| `models/` | Small, final models that the web page uses: the personalities' weights now, evolved weights later |

## Speed

Six `RandomBot`s playing the default rules (6-player FFA, fixed cards, Balanced
Blitz, a draw after 200 rounds), measured with `scripts/random_games.py` over
10,000 games:

| | Games per second |
|---|---|
| One core | 20 |
| All 10 cores | 137 |

An average game lasts 97 rounds and about 3,200 moves, so one core runs about
64,000 moves a second. Random bots choose instantly; smarter bots will be slower.
After the knockout trading fix (2026-12-08), 1,000 games ran with no errors
and 1.7% draws (1.1% for the same games before), at 19.7 games/s on one core.

Six `GreedyBot`s, measured with `eval/tournament.py` (600 games on one core,
6,000 on all cores):

| | Games per second |
|---|---|
| One core | 82 |
| All 10 cores | 548 |

GreedyBot games are much shorter, 18 rounds and about 840 moves, because the
bots attack. So GreedyBot plays about 69,000 moves a second on one core, about
the same as random bots. (Measured again on 2026-12-08 after the change that
makes bot decisions the same on every computer. Rounding every win chance
first cost GreedyBot 12% of its speed, so the rounded chances are now kept
in memory like the tables, which more than won it back.)

Six `HeuristicBot`s, measured the same way (600 games on one core, 6,000 on
all cores, 2026-12-08):

| | Games per second |
|---|---|
| One core | 6.7 |
| All 10 cores | 46.5 |

That's below the target of 10 games a second on one core, for two reasons.
Their games are long, 45 rounds and about 1,950 moves, because they don't
attack without a reason. And each move costs about 75 microseconds, five
times a random bot's: at every decision the bot works out every candidate's
features in plain Python, including the best attack it could make after
each placement or fortify. The engine's own work is under a tenth of that.
With one HeuristicBot at a table of GreedyBots, one core plays 34.4 games a
second (600 games); against five RandomBots, 58.

**After M4 step 3 (2026-12-08) they are slower.** Six HeuristicBots with
the retuned `DEFAULT` play **3.3 games a second on one core** (600 games)
and 17.0 on 6 cores (6,000 games, the most cores tournaments now use). Their
games are longer, 53 rounds and about 2,100 moves, and each move costs
about 140 microseconds instead of 75: the new features cost about a quarter
more on every move (the old weights on the new code play 5.5 games a
second, 93 microseconds a move), and the longer games grow bigger stacks,
so more battles need a new exact odds table (about a quarter of the time).
Making this faster is a job for later.

**Long stalemates.** In a 200-round stalemate the stacks reach thousands of
troops, and the exact odds table for every battle a bot weighs up used to
take 10 to 30 ms to build: one such game took over a minute. Since M4 step
3, bots look up the odds for stacks of 256 or more rounded by under 1%
(`bots/odds.py`), so nearby stack sizes share one table, and the exact table
stops once every battle has ended instead of running through empty steps
(bit-for-bit the same table). Such a game now takes about 20 seconds. Real
battles still use the exact table for the real numbers.

**Six worker processes.** On my Mac, batches of games use at most 6
worker processes (every core makes it too hot), so since 2026-12-08 that's
the default in `eval/tournament.py`, `eval/league.py`, `eval/style.py` and
`scripts/random_games.py` (`--workers` changes it). Results never depend on
the number. Games are now handed out one at a time, so a long stalemate
can't hold up the end of a run. Tournaments and the league also count table
stats and style numbers in every game. That costs about 11% in
HeuristicBot games (98 against 110 microseconds a move) and about a third in
GreedyBot games: in a tournament six GreedyBots now play 48 games a second
on one core, against 82 before. A game played without them (`play_game`
with no watchers, as training will) is as fast as before. The league plays
7.5 games a second on 6 workers.

In the browser, the same Python runs at about half the speed it does on the
Mac. Both sides
played the same 20 games (seeds 0 to 19, 58,356 moves), timed with
`scripts/check_browser.py` in three runs:

| | Moves per second |
|---|---|
| Python on the Mac (one core) | about 62,000 |
| Browser (Pyodide 314.0.8 in Chrome, same Mac) | about 30,500 (49%) |

So a whole random game takes about a tenth of a second in the browser.

Measured on 2026-12-07 on a MacBook with Apple Silicon (10 cores: 6
performance and 4 efficiency), Python 3.12 and numpy 2.5; the browser was
headless Google Chrome 158.
