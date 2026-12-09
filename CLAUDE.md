# Risk AI — project brief

> **How to use this file**
> - **Claude Project:** upload this file to the project's files. Paste section 9 ("How Claude should work with me") into the project's custom instructions.
> - **Claude Code:** copy it into the root of the code folder as `CLAUDE.md`. Claude Code reads it automatically at the start of every session.
> - **Keep it current:** when we make a decision, add it to the decisions log (section 10). This file is the project's memory.
> - **Things for me to check:** section 11 is the running list of things to check in the app and decisions waiting on me. Tick them off there.

---

## 1. Goal

Build a portfolio project, writing as much of the code as possible by vibe coding with Claude Code:

1. **An exact copy of classic Risk** (the 42-territory classic map) that I can play in my browser. The target is **6-player free-for-all (FFA)**, the way people actually play; the engine supports 2–6 players, and 1v1 is only a quick test mode. The board is drawn over a picture of the map.
2. **One AI, the "champion"**, that gets the best placement it can in 6-player FFA **at any table**, measured by the placement score (section 7), and gets better over time by playing itself and other bots. It plays the way strong humans do: "good neighbour" truces, not being too greedy, remembering how each opponent has treated it, reacting to threats and to the leader, trading cards at the right moment and finishing off weak players. A good-neighbour style only works when the table cooperates, so it must also hold up against aggressive and turtling players. The champion is a `HeuristicBot` whose weights are tuned (and in M5 evolved) for the placement score; the personalities, TurtleBot and GreedyBot are only its sparring partners and test tables (section 6).
3. **A public demo** hosted on GitHub, where people can play the AI knowing it's an AI, plus a write-up of the results.

This is not a commercial project.

## 2. About me and my setup

- PhD student in London (King's College London and the Francis Crick Institute). I'm comfortable with Python and Jupyter, but I'm not a software engineer. I vibe code, so explain things plainly and keep steps small.
- **Computer:** a MacBook with Apple Silicon (arm64). It's **managed by IT, so I have no admin rights**. Avoid anything that needs `sudo` or Homebrew.
- **Already installed:** VS Code (with the Python, Pylance and Jupyter extensions), the Claude Code extension for VS Code, Anaconda (`/opt/anaconda3`), Python 3.12, and Git (from Apple's Command Line Tools).
- **Python environment:** the conda environment `risk` (Python 3.12), at `/opt/anaconda3/envs/risk`. Packages come from conda-forge only (see `environment.yml`).
- **Code folder:** `~/Code/risk-ai`, deliberately **not** in OneDrive or iCloud. Sync tools can corrupt `.git` folders and struggle with large training files. **GitHub is the backup.**
- **GitHub:** account `jchatburn23`. The public repo is https://github.com/jchatburn23/definitelynotrisk, so the site will be at https://jchatburn23.github.io/definitelynotrisk/ once GitHub Pages is set up (M6).
- **Possible extra compute later:** the KCL CREATE HPC cluster. Only use it with written permission from my supervisor and from e-research@kcl.ac.uk. Jobs go through the Slurm queue. Each job can run for at most 48 hours, and each user can use at most 8 A100 GPUs at a time, so training must save its progress and be able to resume. Any outputs must acknowledge CREATE.

## 3. Ground rules (don't break these)

1. **One rules engine, written in Python.** Training, tests and the browser game all use the same engine code. The web page never implements game rules. It only shows the game state and sends the player's actions.
2. **The engine uses only Python and numpy.** Nothing else in `engine/` or in the bots that ship to the browser, so they can run there through **Pyodide** (Python compiled to run in a web page). The training code can use any library.
3. **Same seed, same game.** All randomness comes from one `numpy.random.Generator` that's passed in. The same seed plus the same actions must always give the same game, so bugs can be reproduced and games replayed.
4. **Test every rule.** Every rule gets a pytest test. AI-written code tends to get rules subtly wrong, and the tests catch it. Run `pytest` before saying anything works.
5. **Make the rules configurable.** A `RuleSet` dataclass holds the settings (card mode, fortify mode and so on), because the Risk editions and the Risk: Global Domination app differ.
6. **Keep it fast.** Training needs millions of games. Keep graphics, logging and deep copies out of the main game loop. Measure **games per second** from the start and record it in the README. Optimise only after profiling, and only with tests showing the results haven't changed.
7. **Play fair.** Never use this AI in Risk: Global Domination's public or ranked games, and never relay its moves there. That breaks SMG's fair-play rules. People who play against the AI must know it's an AI.
8. **Respect Hasbro and SMG's rights.** "RISK" is a Hasbro trademark, and the app's artwork belongs to SMG and Hasbro. Screenshots from the app stay private: they live in `assets/private/`, which Git ignores. The public repo and site use an original map drawing and a different name, such as "a Risk-style strategy game".

## 4. Rules specification (classic rules, 2–6 players; 6-player FFA is the target)

### 4.1 Map: 42 territories, 6 continents, 83 borders

Each territory is followed by its neighbours. Borders work both ways, and the list has been checked for that. Territory IDs in code should be `snake_case` versions of these names, for example `northwest_territory`.

**North America** (bonus 5, 9 territories)

- Alaska: Northwest Territory, Alberta, Kamchatka
- Northwest Territory: Alaska, Alberta, Ontario, Greenland
- Greenland: Northwest Territory, Ontario, Quebec, Iceland
- Alberta: Alaska, Northwest Territory, Ontario, Western United States
- Ontario: Northwest Territory, Alberta, Western United States, Eastern United States, Quebec, Greenland
- Quebec: Ontario, Eastern United States, Greenland
- Western United States: Alberta, Ontario, Eastern United States, Central America
- Eastern United States: Western United States, Ontario, Quebec, Central America
- Central America: Western United States, Eastern United States, Venezuela

**South America** (bonus 2, 4 territories)

- Venezuela: Central America, Peru, Brazil
- Peru: Venezuela, Brazil, Argentina
- Brazil: Venezuela, Peru, Argentina, North Africa
- Argentina: Peru, Brazil

**Europe** (bonus 5, 7 territories)

- Iceland: Greenland, Great Britain, Scandinavia
- Scandinavia: Iceland, Great Britain, Northern Europe, Ukraine
- Great Britain: Iceland, Scandinavia, Northern Europe, Western Europe
- Northern Europe: Great Britain, Scandinavia, Ukraine, Southern Europe, Western Europe
- Western Europe: Great Britain, Northern Europe, Southern Europe, North Africa
- Southern Europe: Western Europe, Northern Europe, Ukraine, Middle East, Egypt, North Africa
- Ukraine: Scandinavia, Northern Europe, Southern Europe, Middle East, Afghanistan, Ural

**Africa** (bonus 3, 6 territories)

- North Africa: Brazil, Western Europe, Southern Europe, Egypt, East Africa, Congo
- Egypt: North Africa, Southern Europe, Middle East, East Africa
- East Africa: Egypt, North Africa, Congo, South Africa, Madagascar, Middle East
- Congo: North Africa, East Africa, South Africa
- South Africa: Congo, East Africa, Madagascar
- Madagascar: South Africa, East Africa

**Asia** (bonus 7, 12 territories)

- Ural: Ukraine, Siberia, China, Afghanistan
- Siberia: Ural, Yakutsk, Irkutsk, Mongolia, China
- Yakutsk: Siberia, Irkutsk, Kamchatka
- Kamchatka: Yakutsk, Irkutsk, Mongolia, Japan, Alaska
- Irkutsk: Siberia, Yakutsk, Kamchatka, Mongolia
- Mongolia: Siberia, Irkutsk, Kamchatka, Japan, China
- Japan: Kamchatka, Mongolia
- Afghanistan: Ukraine, Ural, China, India, Middle East
- China: Afghanistan, Ural, Siberia, Mongolia, Siam, India
- Middle East: Southern Europe, Ukraine, Afghanistan, India, Egypt, East Africa
- India: Middle East, Afghanistan, China, Siam
- Siam: India, China, Indonesia

**Australia** (bonus 2, 4 territories)

- Indonesia: Siam, New Guinea, Western Australia
- New Guinea: Indonesia, Western Australia, Eastern Australia
- Western Australia: Indonesia, New Guinea, Eastern Australia
- Eastern Australia: Western Australia, New Guinea

**Map tests must check:** 42 territories, 83 borders, every border works both ways, every territory belongs to exactly one continent, and the continent bonuses add up to 24. There are 14 borders between continents (for example Alaska–Kamchatka, Brazil–North Africa and Siam–Indonesia).

### 4.2 A turn

1. **Trade cards.** This is required when you hold 5 or more cards at the start of your turn, and optional otherwise.
2. **Reinforce.** You get `max(3, territories // 3)` armies, plus the bonus for each continent you fully own, plus any card trade-in. All of them must be placed.
3. **Attack** (optional, as often as you like).
   - You can attack from your own territory with **at least 2 armies** into a neighbouring enemy territory.
   - The attacker rolls `min(3, armies - 1)` dice and may choose to roll fewer. The defender rolls `min(2, armies)` dice. Default: the defender always rolls the maximum (`defender_always_max = True`).
   - Sort both sets of dice from highest to lowest and compare them in pairs. **Ties go to the defender.** Each side loses one army for each pair it loses.
   - **Capturing a territory:** you must move in at least as many armies as you rolled dice in the last roll, and at most `armies - 1`.
   - The engine supports both **single rolls** (for humans) and **blitz**: keep attacking until you capture the territory or fall to a stop limit. For blitz, use an exact, cached probability table of the final result, so a whole battle costs one random draw. That's much faster for training.
   - **Blitz dice mode** (`dice_mode`): `balanced` (**default**, the app's Balanced Blitz) or `true_random`. Balanced Blitz takes the exact true-random table of final results and reshapes it, so very unlikely results can't happen and likely ones become more likely. Single rolls always use true-random dice, as in the app. See section 4.6.
4. **Fortify** (optional, once per turn). Move armies from one of your territories to another, leaving at least 1 behind. `fortify_mode` is either `adjacent` (classic rules) or `connected` (through a chain of your own territories). The default is `connected`, which is what the app uses (section 4.6).
5. **Draw a card** if you captured at least one territory this turn. Maximum one card per turn, taken from the top of the draw pile (none if the pile is empty). Play then passes to the next player in turn order who is still in the game.

### 4.3 Cards

- **Deck:** 42 territory cards, with 14 each of infantry, cavalry and artillery, plus 2 wild cards (44 in total). Exactly which territory has which symbol differs between editions. Spread them evenly unless I give the app's list.
- **A valid set:** three of the same symbol, one of each symbol, or any two cards plus a wild.
- **Value of a set** (`card_mode`):
  - `progressive` (classic): 4, 6, 8, 10, 12, 15, then +5 for each set after that. One counter is shared by all players.
  - `fixed` (**default**, the mode we copy from the app): 3 infantry = 4, 3 cavalry = 6, 3 artillery = 8, one of each = 10. Confirmed by SMG's help pages.
  - `none`
- **Territory bonus:** if a traded card shows a territory you own, you get +2 armies on that territory. This happens at most once per trade.
- **Elimination** (multiplayer only): you take the eliminated player's cards. If you then hold **5 or more**, you must trade straight away, and keep trading until you hold 4 or fewer. This happens after the move-in: you then place the new armies and carry on attacking. With 4 or fewer cards there is **no trade mid-turn at all**, not even an optional one: any set you hold waits for the start of your next turn. Checked in the app on 2026-12-08 (SMG's help page says "if over 5 this will force a trade in and put you back into the draft phase", but the app forces it at 5). Trading at the start of a turn is unchanged: optional with a set, forced at 5 or more. In 1v1, eliminating the other player ends the game.

### 4.4 Setup and end of game

- **Setup** (`setup_mode`): the default is `random`. The territories are dealt randomly (7 each with 6 players, 21 each in 1v1), and each player's starting armies are spread randomly across their own territories. `starting_armies` is configurable, with a default of 40 each in 1v1 until it's checked in the app. The classic board-game values are 40 / 35 / 30 / 25 / 20 for 2–6 players. Classic 2-player rules also add a **neutral** third army (`neutral_player`), but the app has none in 1v1, so it's off by default.
- **Win:** one player owns all 42 territories, so every other player has been knocked out (the app's World Domination). The finishing order is the winner first, then the others in reverse order of being knocked out, so the last player knocked out comes second.
- **Round limit:** stop after `max_rounds` rounds (default 200) and record a draw. A round is one turn for every player still in the game: the game starts in round 1, and a new round starts each time play passes the end of the turn order. When round `max_rounds + 1` would start, the game ends as a draw instead (`winner()` is None). Track how often this happens, because it can reveal bugs or bots that never attack.
- **Finishing order after a draw:** the players still in come first, ranked by territories, then armies, then seat number (most territories first; on a tie, most armies; then the lower seat number). The knocked-out players follow in reverse order of being knocked out, so the last one out comes next.

### 4.5 Exact dice odds for one roll (use these in tests)

| Attacker dice vs defender dice | Attacker wins all | Split (1 each) | Defender wins all |
|---|---|---|---|
| 1 v 1 | 15/36 = 41.67% | – | 58.33% |
| 2 v 1 | 125/216 = 57.87% | – | 42.13% |
| 3 v 1 | 855/1296 = 65.97% | – | 34.03% |
| 1 v 2 | 55/216 = 25.46% | – | 74.54% |
| 2 v 2 | 295/1296 = 22.76% | 420/1296 = 32.41% | 581/1296 = 44.83% |
| 3 v 2 | 2890/7776 = 37.17% | 2611/7776 = 33.58% | 2275/7776 = 29.26% |

Test them two ways: check the exact numbers by listing every possible roll, and check that a simulation with a fixed seed lands within about 1% of them.

### 4.6 Confirmed against the Risk: Global Domination app

Answered on 2026-12-07, from my own checks in the app and from SMG's help pages ("WIKI - Card Trading", "WIKI - Draft", "WIKI - Fortify", "WIKI - Attack Blitz Roll" at smgstudio.freshdesk.com). The app isn't open source, so anything not listed here can only be checked by playing it.

- [x] **Mode:** Classic map, **6-player FFA** (1v1 only for quick tests), World Domination (win by taking every territory), **fixed cards**, and **no** fog of war, blizzards, portals or alliances. Ranked and casual only differ in whether the game changes your rank, so the settings above are what matter.
- [x] **Cards:** fixed values 4 / 6 / 8 / 10 are confirmed by SMG. You must trade when you hold 5 cards. After knocking a player out and taking their cards, you must trade if you hold 5 or more, until you hold 4 or fewer, and there's no optional trade mid-turn (checked in the app, 2026-12-08). Traded cards go back into the bottom of the deck, so it never runs out. A set with a wild counts as the best-paying set it can make (our choice; the app doesn't say).
- [ ] **Territory bonus with fixed cards:** SMG describes the +2 armies for owning a territory on a traded card only in its progressive-cards paragraph. Kept as a setting, `territory_card_bonus`, on by default (classic rules) until checked in the app.
- [ ] **Wild cards:** SMG says there's one card per territory (42) plus jokers, without saying how many jokers. We use 2 (classic) until checked.
- [x] **Fortify:** `connected`, along a chain of your own territories, once per turn. Confirmed in the app.
- [x] **Neutral player:** none. Confirmed in the app for 1v1; 6-player FFA has no spare territories to give one.
- [ ] **Starting armies:** not published anywhere. Defaults are the classic numbers, 20 each with 6 players and 40 each in 1v1, until checked in the app (section 11).
- [x] **Setup:** the app has auto setup (random territories and troops) and manual placement. We use auto setup: territories are dealt at random (7 each with 6 players) and starting armies are spread at random (`setup_mode = "random"`, section 4.4). Confirmed by me.
- [ ] **Territory names:** the app uses the section 4.1 names, except that it appears to call New Guinea "Papua New Guinea". The only list built from the app (a JetPunk quiz) says so, and SMG's pages don't list names. The display name is changed; the id stays `new_guinea`.
- [x] **Draft:** at least 3 armies, `territories // 3`, plus bonuses for continents owned at the start of the turn, plus cards. Matches section 4.2 (SMG "WIKI - Draft").
- [x] **Blitz:** I want **Balanced Blitz** (default), with true random as an option. SMG published the app's dice code, Balanced Blitz included, at github.com/smgstudio/risk-dice (as of app version 3.3). Its v3.20 update (Steam news, April 2025) only changed how very large battles (over 2,000 troops) are estimated, "nothing to do with the balancing algorithm itself", so for real games the published method is exact. An independent Python version reproduced every published number we checked: SMG's README examples (3 v 2 round odds; 49 attackers needed for an 80% balanced win against 50), and the fan wiki's 1 attacker v 1 (41.7% true random, 36.5% balanced) and 3 v 1 (91.6% true random, 100% balanced). SMG's public licence on that code only allows evaluation, but **SMG has given me permission to use the method** (through a developer there, 2026-12-07). We write our own Python version, credit SMG wherever it's used, and never copy SMG's files into the repo. The exact method is in section 4.7.
- [x] **Blitz details:** the app's slider for how many troops to commit is our blitz stop limit. After a blitz capture with 3 or more attacking troops, at least 3 move in, which matches section 4.2. Manual rolls always use true-random dice, even in Balanced Blitz games.
- [x] **Fog of war:** off.

When a rule is still unclear, check this list and ask me. Don't guess.

### 4.7 Balanced Blitz (SMG's method, used with permission)

The method is SMG Studio's, from the RISK: Global Domination dice code (github.com/smgstudio/risk-dice), used with SMG's permission and credited wherever it appears. Only blitz uses it; single rolls are always true random.

**Inputs.** `A` = attacking troops that take part (the territory's armies minus the one that stays behind), `D` = defending troops. Every round the attacker rolls `min(3, A)` dice and the defender rolls `min(2, D)`; dice are compared in pairs and ties go to the defender.

**Step 0: the exact true-random table.** Work out the probability of every final result by following every round (dynamic programming, cached by `(A, D)`):

- `att_win[i]` = P(attacker wins, having lost `i` troops), for `i = 0 … A−1`
- `def_win[j]` = P(defender wins, having lost `j` troops), for `j = 0 … D−1`
- `W = sum(att_win)`, `L = sum(def_win)`, and `W + L = 1`.

Then apply four adjustments, in this order, with SMG's default settings:

1. **Win-chance cutoff (5%).** If `W ≤ 0.05`, the attacker can't win: set every `att_win` to 0 and rescale `def_win` to sum to 1. If `L ≤ 0.05`, do the reverse.
2. **Win-chance power (1.3).** New totals: `W' = W^1.3 / (W^1.3 + L^1.3)` and `L' = L^1.3 / (W^1.3 + L^1.3)`. Rescale `att_win` to sum to `W'` and `def_win` to sum to `L'`.
3. **Outcome cutoff (10%).** Lay every result on one line, from best for the attacker to best for the defender: `att_win[0], att_win[1], …, att_win[A−1], def_win[D−1], …, def_win[1], def_win[0]`. From each end, remove 0.10 of probability: set results to 0 working inwards until the running total passes 0.10, and reduce that last result by just enough that exactly 0.10 has gone. Then rescale the whole line to sum to 1 again (each side keeps its share).
4. **Outcome power (1.8).** Raise every result's probability to the power 1.8, then rescale each side back to the total it had after step 3, so this step doesn't change the win chance.

**Rescaling, as SMG does it:** to rescale a list to a target total, multiply each entry by target ÷ current sum. If the target is 0, set every entry to 0. If the current sum is 0 but the target isn't, share the target equally.

One random number then picks the final result from the adjusted table.

**Test values** (checked against an independent version on 2026-12-07; TR = true random, BB = balanced):

| Check | Expected |
|---|---|
| One round, 3 v 2: P(attacker loses 2) | 0.2925668724279835 (= 2275/7776) |
| A=1, D=1: attacker win chance | TR 0.416667, BB 0.365447 |
| A=2, D=1 | TR 0.754244, BB 0.888993 |
| A=3, D=1 | TR 0.916375, BB 1.0; BB attacker loses 0 / 1 / 2 troops with 0.869079 / 0.130758 / 0.000163 |
| A=5, D=5 | TR 0.506203, BB 0.510079 |
| A=10, D=10 | TR 0.567593, BB 0.609377 |
| A=10, D=1 | BB attacker never loses more than 2: 0.837015 / 0.161632 / 0.001353 |
| A=48 and A=49, D=50 | BB 0.770980 and 0.821470 (SMG: 49 is the fewest attackers for an 80% balanced win against 50) |

Also test that every adjusted table sums to 1, has no negative entries, and that true-random tables match a fixed-seed simulation within about 1%.

**Not yet matched:** the app's attack-limit slider. Until we match it exactly, a stop limit means committing only that many troops (`A` = troops committed). The app also estimates battles over 2,000 troops; we always calculate exactly, which can differ from the app only in those huge battles.

## 5. Architecture and folder layout

```
risk-ai/
├── CLAUDE.md                 ← this file
├── README.md                 ← overview, how to run, results, games/sec
├── engine/                   ← pure Python + numpy, rules only
│   ├── map_classic.py        ← territories, continents, bonuses, borders
│   ├── rules.py              ← RuleSet dataclass (all configurable rules)
│   ├── state.py              ← GameState: owners, armies, cards, phase, turn
│   ├── actions.py            ← action types and legal_actions(state)
│   ├── battle.py             ← dice, exact single-roll and blitz odds
│   ├── cards.py              ← the deck: card ids, symbols, wild cards
│   └── game.py               ← new_game(rules, rng), step(state, action, rng)
├── bots/                     ← random, greedy, turtle, heuristic (the champion, evolved), personalities, neural;
│                                deck.py: what a bot knows of the deck; knockout.py: the knockout planner;
│                                odds.py: the bots' blitz odds (big stacks rounded; a precomputed table if loaded)
├── training/                 ← evolution and RL scripts (any library); evolve.py: CMA-ES over the champion's weights
├── eval/                     ← tournament.py: one bot v five, placement score and win rates with confidence intervals,
│                                or the strong tables (--strong: five champions, five of the one before);
│                                scoring.py: the placement score; table_stats.py: bonus breaks, continent holds,
│                                attacks on a runaway leader; style.py: each bot's style numbers;
│                                league.py: mixed tables and ratings, or a candidate at the sparring tables
├── tests/
├── web/                      ← static site: HTML, CSS, JS and Pyodide
│   ├── index.html            ← the game
│   ├── calibrate.html        ← click each territory to record its position
│   ├── app.js                ← the game page: shows HumanGame's views, sends your moves
│   ├── calibrate.js          ← the calibration page's clicking, undo and saving
│   ├── common.js             ← shared: loads Pyodide, reads map.json, fits the map
│   ├── bridge.py             ← the page's own Python: HumanGame (you v five bots), game logs
│   ├── map.json              ← marker positions, as fractions of the map image (0 to 1)
│   └── py/                   ← made by build_web.py, with manifest.json (Git ignores it)
├── scripts/build_web.py      ← copies engine/, bots/, models/ into web/py/
├── scripts/serve_local.py    ← local-only dev server: web/, the private map, saving map.json
├── scripts/random_games.py   ← plays 10,000 random games: bug hunt and games/sec
├── scripts/seed_result.py    ← one game's winner and finishing order, to compare with the page
├── scripts/check_browser.py  ← plays the page in headless Chrome and compares it with Python
├── scripts/replay_log.py     ← replays a downloaded game log and checks the final state
├── scripts/build_odds.py     ← precomputes the bots' blitz odds into runs/odds/ (training and eval load it)
├── models/                   ← small final models to ship (weights JSON: champion.json, the evolved champion; personalities/)
├── docs/                     ← charts for the README (evolution-overnight.svg)
├── assets/private/           ← app screenshots (Git ignores this; never public)
└── runs/                     ← training outputs, checkpoints, logs (Git ignores this)
```

### 5.1 How the engine talks to everything else

- `new_game(rules, rng) -> GameState`
- `legal_actions(state) -> list[Action]`
- `step(state, action, rng) -> GameState` (the old state is never changed)
- `is_terminal(state)`, `winner(state)`
- `observation(state, player) -> numpy array`, for the learning code
- `to_json(state)` and `from_json(...)`, for the web page, saved games and replays

**Each turn is broken into small decisions**, so bots and learning code can handle them:

- **Reinforce:** place armies on a territory one at a time, or in chunks.
- **Attack:** pick (from, to) or "end attacks", then a single roll or a blitz.
- **Move in after a capture:** minimum, half, or all but one.
- **Fortify:** (from, to, amount) or skip.
- **Trade:** which set to trade, or skip when trading is optional.

### 5.2 Web page

- **A static site with no server.** `web/index.html` loads Pyodide from a CDN (jsDelivr, pinned to one version), loads the Python files listed in `web/py/manifest.json` plus `web/bridge.py`, and calls the engine and bots through `bridge.py`, which returns plain JSON.
- **The map:** a background image with a clickable marker on each territory showing its owner's colour and army count, positioned from `map.json`. Dashed lines show the sea links.
- **Calibration tool:** `web/calibrate.html` shows the map image and asks me to click each territory in order, then saves `map.json`. This is how the board lines up with a screenshot. `map.json` holds `{"x": …, "y": …}` for each territory id, as fractions of the image's width and height (0 to 1), so it fits any image of the same map at any size.
- **Map images:**
  - Locally I use a private screenshot from the app: `assets/private/map.png`, which Git ignores. `scripts/serve_local.py` serves it at `/private/map.png`, read straight from `assets/private/`, so it is never copied into `web/`.
  - The public site uses an **original** map image with the same `map.json` positions, for example an SVG drawn by Claude Code or a freely licensed world map.
- **Running it locally:** run `python scripts/serve_local.py` (it rebuilds `web/py/` first), then open http://127.0.0.1:8000 for the game or http://127.0.0.1:8000/calibrate.html for calibration. It is a development tool only, never deployed, listening on 127.0.0.1. Plain `python -m http.server` still runs the game, but without the private map image or saving.
- **Going public:** a GitHub Actions workflow runs `scripts/build_web.py` and publishes `web/` to **GitHub Pages**, which is free for public repos, on every push to `main`.
- **AI in the browser:**
  - Evolved bots ship as a weights JSON file.
  - Neural bots ship as weights in a `.npz` file, run with numpy only. PyTorch can't run in the browser.
- **Game logs:** the page has a "Download game log (JSON)" button. A proper backend for collecting human games can come later.

## 6. AI roadmap (6-player FFA)

Chosen on 2026-12-07: **option A, social rule-based bots tuned by evolution**. Options B and D below are possible later stages.

**One champion** (decided 2026-12-08, M5 step 1): the AI is one `HeuristicBot`, the champion, with the weights `DEFAULT` in `bots/heuristic_bot.py`, tuned by hand at first and evolved in M5 to get the best **placement score** (section 7) at any table. Since M5 step 3 (2026-12-09) they are evolved weights, read from `models/champion.json`. Everything else is there to test it: the personalities, TurtleBot and GreedyBot are sparring partners and test tables, frozen as they were at the end of M4, and aren't developed further.

### Stage 0: baselines

- `RandomBot` plays a random legal move.
- `GreedyBot` follows simple fixed rules: reinforce borders, attack when the blitz win chance is high, and go for the easiest continent.
- `TurtleBot` plays the strategy that beat the HeuristicBots in my play-test (section 11): take and hold the easiest small continent (Australia, else South America), stack its border, attack only for a card, a knockout chain or to break out once its stack dwarfs its neighbours.
- **Personality bots** are `HeuristicBot`s (Stage 1) with hand-set weights that play in recognisable styles: aggressive, turtle, "good neighbour" (tit-for-tat), leader-basher and opportunist. They make the training and test tables varied, so social play actually matters. Built in M4 step 4: `bots/personalities.py` (each is the M4 weights, `DEFAULT_M4`, with a few weights changed, explained in one line) and `models/personalities/*.json`; `eval/style.py` measures each one's style and `eval/league.py` rates them all at mixed tables. **Sparring partners only** since M5 step 1: frozen, not developed further.

These are the yardstick for everything that follows. `eval/league.py`'s `SPARRING` (GreedyBot, TurtleBot, the M4 weights and the five personalities) are the tables the champion is tuned and tested at.

### Stage 1 (current): social rule-based bot + evolution

- `HeuristicBot(weights)` scores every option at each small decision (section 5.1) with a weighted sum of named features (68 since M5 step 2):
  - **Board:** progress towards each continent, how exposed my borders are, the exact blitz win chance and expected losses of each attack (section 4.7), cards held and the value of a trade.
  - **Threats and the leader:** each opponent's strength (territories, armies, income per turn), who's leading, who threatens my continents, and how close anyone is to winning.
  - **Not too greedy:** penalties for thin borders after attacking, for breaking several players' bonuses at once, and for becoming the obvious leader too early.
  - **Relationships and memory**, kept for each opponent: attacks they made on me and I made on them (fading over time), how many turns our shared border has been quiet (a truce), truces they broke, and who broke my continent bonus. These drive reciprocity: leave quiet neighbours alone, hit back at aggressors, join in against the leader, and don't hand someone else the win (no kingmaking).
  - **Trade or wait** (M5 step 1): what a set pays now, the chance the next card makes a 10 or is a wild (from the deck's make-up less the cards I can see: my hand and the traded sets still in the pile, `bots/deck.py`), whether waiting still ends in a forced trade at 5 next turn, how badly I need armies now (a threat to my continents, a knockout the armies would make possible) and the risk that holding cards makes me prey.
  - **Knockouts this turn** (M5 step 1): a knockout planner (`bots/knockout.py`) works out, for each opponent with at most 4 territories, whether I can take every territory they hold this turn, from one stack or several, at what chance and expected cost, and what their cards give me: a trade straight away, the armies of the forced trades, and a second knockout after. It feeds the attack features, and through them where armies are placed before attacking.
- **Memory only uses what a human could see.** A `Memory` object is updated from the public game log after every move. No peeking at hidden information, such as other players' card types (section 11).
- **Evolving the weights:**
  - CMA-ES (the `cma` package, training code only) or a simple genetic algorithm, with a population of 32–64 weight sets.
  - Each generation plays many 6-player games. Tables mix members of the population, a **hall of fame** of past champions (this stops the bots going round in circles) and the baseline and personality bots.
  - Fair games: rotate seats, and use the same seeds when comparing weight sets.
  - Fitness is the **placement score** (section 7): points by finishing place, so winning counts most and going out early is punished (finishing order is the order of elimination).
- **Show the progress:** each generation's champion plays fixed tables of baseline and personality bots (`eval/league.py --candidate`, and against five GreedyBots). Report the placement score and the win rate with their 95% confidence intervals and the average finishing position, and keep a TrueSkill or Elo rating across generations. That gives the "it gets better over time" chart for the write-up.
- **Explain big decisions:** the bot can log why it did something ("left Blue alone: 6 quiet turns"), for debugging and the write-up.
- **Use every CPU core** for games (`multiprocessing`). The same code scales to the HPC cluster later.

### How strong players play

My notes from playing (2026-12-09). They're tendencies, not rules: the bot gets them as features and candidate moves, with starting weights that lean this way, and evolution is free to find its own strategies, including ones I haven't thought of. The bot's job is to finish as high as possible, which above all means not dying.

- **Early game:** grab a bonus you can hold and avoid fights. Asia doesn't count: the table never lets anyone hold it, because the bonus plus all those territories would out-earn everyone. Anyone who holds or nearly holds a huge-earning set of continents should be broken by the others.
- **Cards:** take one most turns. A card is worth about 2–3 armies, so ending a turn without one is rarely right, unless the only captures would cost more than they're worth, for example by breaking a truce that matters. Bot 5 skipped a card in 15 of its 40 turns while sitting on 150–240 troops: its flat attack cost (−1.8) outweighed a card (+0.7).
- **Move-ins:** usually move most of your troops in; big stacks win and small stacks bleed. But splitting is right sometimes: attacking in more than one direction (send what each push needs), holding a bonus with two stacks side by side, leaving a guard on a border that needs one. The bots split in half by habit (72% of captures with 20+ troops, against my 10%), so their sweeps die out (238, then 119, then 58).
- **Stacks:** one or a handful of big stacks on the chokepoints that guard your bonuses; thin borders facing players you trust, so those troops work elsewhere; hit with a stack and bring it back home.
- **Balance of power, with nuance:** what matters is someone clearly out-earning the rest, not small differences. In a 5-player game, if you hold South America and a neighbour holds North America, you each have a bonus and that's fine. In a 3-player game, someone holding North America and Europe is out-earning you, and that has to be broken. The more players are left, the bigger the gap must be before it matters. A truce is worth keeping only while the partner isn't pulling clearly ahead: I held the Americas for 25+ rounds because Bot 5 kept our truce while I out-earned it.
- **Breaking bonuses to out-earn:** I broke the weakest bot's Africa 10 times at almost no cost (big stack in, then back home), to earn more and build enough troops to absorb the final kill.
- **The deadliest trap** (three left, or a weak player between two strong ones): the two strong players split the board, stay roughly level in troops and income, keep their shared border quiet and grind down the weak player (even attacking into its stack so it bleeds), until one judges the kill worth taking. There's no chat, so infer who's willing from their moves (a quiet shared border, both hitting the weak player, staying level). In my game Bot 5 should have taken Africa as well as Europe, with big stacks on Ukraine and Middle East, while I held the Americas with a stack on Kamchatka.
- **Kill timing:** take a kill when the troops and cards it brings leave you strong enough for what comes next, ideally starting the 1v1 as the attacker (under Balanced Blitz attacking loses fewer troops than defending).
- **Trade only 10s** unless forced at 5 cards.

How M5 step 2 turned these into features and candidates is in the decisions log (2026-12-09).

### Known gaps (for evolution, M5, to work on and measure)

Found while hand-tuning in M4. Each has a number to watch, from `eval/tournament.py`, `eval/style.py` or `eval/league.py`:

- **Attacks on a runaway leader didn't improve** in M4 step 3: about 63% of attacks made while a runaway leader was ahead went at the leader, against about 49% by chance, the same as before. `feeds_leader` at −20 raised it by about 5 points, but cost too many wins against GreedyBots, so it's −12. Watch: the runaway-leader share in the table stats and the leader ratio in the style numbers.
- **Nothing breaks a stalemate.** Stronger bonus truces (`bonus_truce` −2) turned 12–20% of games into 200-round draws, with stacks in the thousands. Humans break a stalemate by choosing a kingmaker, based on how each player has treated them over the game; the bots have no way to do that yet. Watch: the draw rate and rounds a game.
- **Continent holds still pay only about 2 turns** (2.06 among six HeuristicBots, up from 1.06). Watch: how many turns a hold pays, and rounds holding a continent in the style numbers.
- **TurtleBot plays my strategy more rigidly than I did** (9.1% against five HeuristicBots, 8.0% against five GreedyBots), so it's a weak stand-in for a patient human. Watch: TurtleBot's results, and the Turtle personality's next to it.
- **Six champions play under 2 games/s per core.** In M5 step 1 they played 0.3 games/s on one core, 80–95% of it building exact odds tables. Since M5 step 2 a precomputed odds table (`scripts/build_odds.py`) makes the same games 8 times faster (2.5 games/s), and the new champion plays 1.8 games/s; what's left is plain-Python feature scoring, with no single hot spot. The evolved champion (M5 step 3) plays 1.5 games/s, because 42% of its mirror games run to 200 rounds. Watch: games per second in the README and in each generation's log.
- **Champions stall each other** (M5 step 1): the champion's mirror drew 18% of games at 200 rounds, against none for the M4 weights. The M5 step 2 champion, which takes a card most turns, draws 1.7% (2 of 120). Watch: the draw rate in mirror and population tables (each generation's log).
- **The evolved gain is mostly against weaker bots** (M5 step 3). On fresh seeds the evolved champion beats its hand-set start by 1.2 points at the sparring tables and 2.2 against GreedyBots, but head to head the difference is within noise (gen-0018 v 5 start −0.41, start v 5 gen-0018 −0.73, 240 games each), and at a table of five hand-set step 2 bots it scores −0.06 (−0.63 to +0.51), no better than chance. Evolution's tables are weaker bots apart from self-play and the hall of fame. Watch: the strong tables (`eval/tournament.py --strong`).
- **Strong bots stall** (M5 step 3). The champion against its hand-set start drew 17% of games at 200 rounds, and six champions draw 35% (121.7 rounds a game, 600 games), taking a card on only 24% of their turns (the hand-set mirror 82%). A draw ranks the players still in by territories held, so the placement score barely punishes sitting tight, which may be what evolution learnt. Watch: draws at the strong tables and in each generation's log.

### Possible later stages (not chosen yet)

- **B. Value network + exact dice lookahead:** a small network predicts each player's chance of winning from the board plus the memory features. It's trained by self-play (TD(λ)) against a league that includes the Stage 1 bots. The AI picks the turn plan with the best expected result, using the exact blitz tables. It runs in numpy, so it can ship to the browser.
- **D. Search + network (AlphaZero-style):** tree search with chance nodes (the exact blitz tables) and max^n backups, guided by a network that estimates every player's chance of winning. Strongest but heaviest; suits the HPC cluster.
- **Human anchor:** once the demo has collected human games, pull the AI towards human-like play so its truces and signals make sense to people (the approach Meta used for no-press Diplomacy).
- Not planned: plain PPO self-play (option C). It's too sample-hungry and unstable for this project.

### Stage 3: humans

- Play-testing with volunteers who know they're playing an AI. One human against five bots is the main demo table.

## 7. Evaluation: how we know it's better

- **The headline metric is the placement score** (decided 2026-12-08): points by finishing place, **1st +12, 2nd +4, 3rd +1, 4th −2, 5th −5, 6th −10**. The points add up to 0, so chance scores 0. It rewards winning most and punishes low places. The table lives in one place, `eval/scoring.py` (`PLACEMENT_POINTS`), so it's easy to change; `python eval/scoring.py <saved runs>` works it out for saved runs without replaying them.
- Always report the **placement score with its 95% confidence interval, the win rate with its 95% confidence interval, the number of games** and the **average finishing position**. In 6-player FFA, chance is 1 in 6 (16.7%) and a placement score of 0.
- Make tables fair: rotate seats so every bot plays from every seat, and reuse the same seeds when comparing bots.
- Report results against fixed tables (one bot against five baseline or personality bots) as well as mixed tables. The champion is tuned and judged **at the sparring tables** (`eval/league.py --candidate <bot>`: the candidate at every table with five of the eight sparring partners, all 56 lineups in turn) and **against five GreedyBots**, and since M5 step 3 checked **at the strong tables** (`eval/tournament.py --candidate <bot> --strong`: against five copies of the champion and five of the champion before it, `STRONG`).
- **Mixed tables** (`eval/league.py`): every game seats six different bots from a pool, going through every lineup in turn with seats rotated and seeds shared as in `eval/tournament.py`, so every bot meets every other often. Besides win rates and finishing positions it fits a **rating** from who finished above whom (Bradley–Terry, on the Elo scale, DEFAULT = 1500, 95% intervals by bootstrapping the seeds).
- **Style numbers** (`eval/style.py`) say how a bot plays, not just whether it wins: attacks per turn, the win chance of its attacks, armies lost per territory taken, how much it goes for the leader, attacks on truce partners, hitting back, bonus breaks, rounds holding a continent and knockouts, since M5 step 1 the share of optional trades it waited on, the share of trades paying 10, and **missed kills** (ending attacks while the knockout planner gave a 90%+ chance of knocking out a player holding cards), and since M5 step 2 the share of turns with a card, big move-ins moving most or about half, small front-line stacks and rounds holding Asia.
- Rough number of 6-player games needed to show a bot really beats 16.7% (two-sided 5% significance, 80% power):

| True win rate | Games needed |
|---|---|
| 20% | ~1,025 |
| 25% | ~173 |
| 30% | ~71 |
| 35% | ~39 |

- Track how often games hit `max_rounds` (a draw), because it can reveal bugs or bots that never attack.
- 1v1 is only for quick tests: chance is 50%, and about 190 games show a 60% win rate.

## 8. Milestones

- [x] **M0 Setup:** `~/Code/risk-ai`, the conda env `risk`, `git init`, this file as `CLAUDE.md`, `.gitignore`, and published to GitHub from VS Code (Source Control → Publish to GitHub). Repo: https://github.com/jchatburn23/definitelynotrisk
- [x] **M1 Map:** `engine/map_classic.py` and `tests/test_map.py` pass.
- [x] **M2 Rules:** the full rules for 2–6 players (6-player FFA by default) with tests: setup, reinforcements, dice (single rolls, true-random and balanced blitz, section 4.7), cards including elimination (take the loser's cards, forced trades), connected fortify, winning, and a draw at `max_rounds`. 10,000 random 6-player games finish with no errors, and games/sec is recorded in the README. Done 2026-12-07: 413 tests, 10,000 games with 0 errors (1.1% draws), 20 games/s on one core and 137 on all 10.
- [x] **M3 Play locally:** the web page works locally on the private screenshot map (calibration done). I can play a full 6-player game against five `RandomBot`s. Step 1 done 2026-12-07: the engine runs in the page through Pyodide and gives the same games as Python. Step 2 done 2026-12-07: the calibration page, the local server, and a replay of a random game on the map. Calibration done 2026-12-07. Step 3 done 2026-12-07: the page plays a whole game, me against five `RandomBot`s, with a game log to download and `scripts/replay_log.py` to replay it; checked in headless Chrome by clicking through whole games. **Done 2026-12-07:** I played a full game in the browser and its log replayed fine. Wrap-up: the page always shows my hand, with each card's territory and symbol, the sets I could trade and what each pays.
- [x] **M4 Baselines and evaluation:** `GreedyBot` and the personality bots, plus a 6-player tournament script that reports win rates with confidence intervals and average finishing positions. Step 1 done 2026-12-07: `bots/greedy_bot.py` and `eval/tournament.py`. Over 6,000 games each (rerun on 2026-12-08 after the knockout trading fix, and again once bot decisions were the same on every computer), GreedyBot v 5 RandomBots wins 92.4% (95% CI 91.7–93.0%); the mirror matches give 16.7% and 16.9%; RandomBot v 5 GreedyBots wins none. Results table and speed in the README. Step 2 done 2026-12-08: the `HeuristicBot` framework (`bots/memory.py`, `bots/features.py`, `bots/heuristic_bot.py`) with hand-set `DEFAULT` weights. Over 6,000 games each it wins 58.1% (56.8–59.3%) against 5 GreedyBots and 99.9% against 5 RandomBots; six HeuristicBots play 6.7 games/s on one core (target 10; README). Step 3 done 2026-12-08: what my game against HeuristicBots showed (section 11; decisions log): six new features, bonus memory, `TurtleBot`, table stats, retuned `DEFAULT` and continent outlines on the page. TurtleBot v 5 HeuristicBots falls from 12.3% to 9.1%; HeuristicBot v 5 GreedyBots 55.7% (54.4–56.9%); six HeuristicBots break 29% fewer bonuses per 10 rounds and holds pay twice as long; 3.3 games/s on one core. Step 4 done 2026-12-08: the five personality bots (`bots/personalities.py`, `models/personalities/`), style numbers for any bot (`eval/style.py`), a league of mixed tables with ratings (`eval/league.py`), "Mixed personalities" on the page, and 6 worker processes by default. Each personality shows its style; the Turtle personality wins 45.6% (42.3–48.8%) against five DEFAULT bots and tops the league (rating 1604, DEFAULT 1500). **M4 is done.**
- [ ] **M5 Social bot + evolution:** `HeuristicBot` with threat, greed, relationship and memory features, evolutionary training, a progress chart and saved champion weights. Step 1 done 2026-12-08: one champion judged by the placement score (`eval/scoring.py`, `eval/league.py --candidate`), trade-or-wait features (`bots/deck.py`), a knockout planner (`bots/knockout.py`) and missed kills in the style numbers; `DEFAULT` retuned by hand from the Turtle personality. At the sparring tables it scores +5.58 (+5.18 to +5.97) against +2.04 for the M4 weights, and +6.43 against five GreedyBots (+5.88). Step 2 done 2026-12-09: my notes on how strong players play as 19 new features (68 in all) and new candidate moves (card grabs, move-ins sized for what comes next), new hand-set starting weights, a precomputed odds table (8 times faster), and `training/evolve.py` (CMA-ES), started overnight. The new champion scores +5.87 (+5.49 to +6.25) at the sparring tables (step 1: +5.58) and +5.98 (+5.73 to +6.22) against five GreedyBots (+6.43), takes a card on 88% of its turns at the sparring tables (75%), and its mirror draws 2 of 120 games (22). Step 3 done 2026-12-09: the overnight run's best weights (generation 18 of 34, 313,344 games in 6 hours) are the champion (`models/champion.json`, chart in `docs/evolution-overnight.svg`): on fresh seeds +7.05 (+6.66 to +7.44) at the sparring tables (its hand-set start +5.85) and +8.16 (+7.81 to +8.50) against five GreedyBots (+5.92). A strong-table check (`eval/tournament.py --strong`) shows the gain is mostly against weaker bots: it scores −0.06 among five hand-set step 2 bots, and six champions draw 35% of their games.
- [ ] **M6 Public demo:** GitHub Pages with original map art: me against five evolved bots. Nice to have: animations and polish.
- [ ] **M7 Next AI stage** (B or D, still to choose) beats the evolved bot by a statistically significant margin.
- [ ] **M8 Humans and write-up:** play-testing with volunteers and a README or blog post with results and charts.

## 9. How Claude should work with me

- Work on **one milestone at a time**, in small steps I can test. Before writing code, give the plan in 3–5 bullet points.
- **Where the work happens:** code is written in **Claude Code inside VS Code** on my Mac, which edits the files, runs the tests and makes the commits there. The claude.ai project is for planning, research and decisions.
- In the **chat project** (not Claude Code), give me **copy-paste prompts for Claude Code** and exact terminal commands, and explain in plain English what they do.
- In **Claude Code**, run `pytest` after each change, and fix failures before saying something works.
- **Check the web page in a real browser** before saying it works: `python scripts/check_browser.py` runs it in headless Google Chrome and compares it with Python. Add `--bots greedy`, `--bots heuristic` or `--bots mixed` to check against those bots; every run also opens the page normally for each choice in the Bots menu.
- **Save the test output for the chat project:** run the tests as `conda run -n risk python -m pytest 2>&1 | tee runs/pytest-latest.txt`, so Claude in the claude.ai project can read the result. (`runs/` is git-ignored.)
- **The chat project can read `~/Code/risk-ai` directly** through the Claude desktop app, while the app is open and online on my Mac. Folder access is given per chat, so a new chat asks for it again. It can read files, test output and git history, and clone the public repo to run the tests itself.
- **Run every Python command in the `risk` environment.** Claude Code's shell doesn't use the interpreter picked in VS Code, so run tests as `conda run -n risk python -m pytest` (if `conda` isn't found, use `/opt/anaconda3/bin/conda`, or call `/opt/anaconda3/envs/risk/bin/python` directly). Install packages only into `risk`, with `-c conda-forge --override-channels`, and only after asking.
- **Ask before adding a dependency.** Never add one to `engine/` beyond numpy.
- **Don't** hard-code map data in the web page, **don't** commit anything in `assets/private/` or `runs/` or any file over 50 MB, and **don't** add server-side code unless we decide to.
- Suggest a git commit with a clear message at the end of each working step.
- **Measure** speed and win rates instead of guessing them.
- On my Mac, batches of games use at most 6 worker processes.
- If a rule is unclear, check section 4.6 and ask me.
- When we make a decision, add a line to the decisions log.
- Remember I'm on a managed Mac without admin rights. Use conda or pip inside the `risk` environment, never `sudo` or Homebrew.

## 10. Decisions log

- **2026-12-07:**
  - The engine is written in Python with numpy only.
  - The web page is static and runs the engine in the browser with Pyodide, hosted free on GitHub Pages. No server.
  - We start with 1v1 on the classic map: evolutionary algorithm first, neural-network self-play later.
  - The code lives in `~/Code/risk-ai` rather than OneDrive, and GitHub is the backup.
  - App screenshots are only for private local use. The public version uses an original map image and a different name.
  - Packages come from conda-forge only (`environment.yml`). It's free for everyone, while Anaconda's default channel has licence terms for large organisations.
  - The Git branch is `main`, because the GitHub Pages workflow publishes on pushes to `main`.
  - Commits use the GitHub "noreply" email address, so no personal email address appears in the public repo.
  - Test settings live in `pyproject.toml`, so `python -m pytest` works from the project folder.
  - The public repo is called `definitelynotrisk`. The local folder stays `~/Code/risk-ai`.
  - We copy the app's Classic 1v1 World Domination game: fixed cards, `connected` fortify, no neutral player, and no fog of war, blizzards, portals or alliances (section 4.6).
  - `starting_armies` defaults to 40 each until checked in the app. `territory_card_bonus` stays on until checked for fixed cards.
  - New Guinea's display name is "Papua New Guinea", to match the app. Its id stays `new_guinea`.
  - Blitz uses Balanced Blitz by default (`dice_mode = "balanced"`), with true random as an option. Single rolls are always true random.
  - Setup is random: territories dealt at random (21 each) and starting armies spread at random.
  - Things for me to check now live in one list, section 11.
  - **The target is now 6-player FFA, not 1v1**, because that's how people actually play. The engine supports 2–6 players from the start. The AI has to handle multiplayer social play: truces with neighbours, not being too greedy, memory of how each opponent behaved, and ganging up on the leader. This replaces "We start with 1v1" above.
  - **AI approach: option A** for now, social rule-based bots tuned by evolution (section 6). B (value network + lookahead) and D (search + network) are possible later stages; plain PPO is not planned.
  - **Balanced Blitz is SMG's method, used with SMG's permission** (given through a developer there). Our own Python version, credited to SMG; no SMG files in the repo (section 4.7).
  - **Workflow:** code is written in Claude Code inside VS Code; the claude.ai project plans, researches, records decisions and writes the Claude Code prompts.
  - Each territory has a stable `snake_case` id that never changes, a separate display name, and a fixed index from 0 to 41. Display names can follow the app later (section 4.6) without breaking anything. The engine works with indices and numpy arrays (`NEIGHBOURS`, `ADJACENCY`, `CONTINENT_MASK` in `engine/map_classic.py`).
  - `RuleSet.starting_armies = None` means the classic number for the player count (40 / 35 / 30 / 25 / 20), read from `starting_armies_each`. Storing None rather than the number keeps it right when `dataclasses.replace` changes the player count.
  - Cards are whole numbers: card `i` (0–41) shows territory `i`, and 42 and up are wild cards. Territory `i` shows symbol `i % 3` (infantry, cavalry, artillery), so 14 of each, until we have the app's list. They live in `engine/cards.py`.
  - Players are numbered 0 to n−1 (their seat). `turn_order` is a random order of those numbers. `GameState.turn` counts every player's turn, starting at 1.
  - Territories are dealt one at a time in turn order. With 4 or 5 players 42 doesn't split evenly, so the first two players get one extra territory (see section 11).
  - `neutral_player` is only allowed with 2 players, and `new_game` refuses it until it's built.
  - **The draw limit counts rounds, not turns:** `max_turns` (500) is replaced by `max_rounds` (default 200). A round is one turn for every player still in the game. `GameState.turn` still counts every player's turn.
  - **Trading comes before placing.** A turn starts in the trade phase if the player holds a valid set, otherwise in the reinforce phase. Holding 5 or more cards means trading until fewer than 5 are left. Trading can't happen in the middle of placing, which loses nothing, because a trade's value doesn't depend on where armies were placed.
  - **The +2 territory bonus** goes on the first card, in the order the player gives the cards, whose territory they own. It's placed straight away, not added to the armies to place. `legal_actions` lists each set once, in the order the cards are held, but `step()` accepts any order.
  - **Attacks** are `Attack(source, target, blitz=True, commit=None, dice=None)`. For a blitz, `commit=None` means all but the army that stays behind. For a single roll (`blitz=False`), `dice=None` means the most allowed. `legal_actions` lists a full blitz and a single roll with the most dice for each pair, and `step()` accepts any valid `commit` or `dice`.
  - **A captured territory holds 0 armies until the move-in.** `GameState.pending_move_in` holds (source, target, fewest armies to move). `legal_actions` offers the fewest, half the source's armies and all but one.
  - **Taking the last territory ends the game at once.** The fewest armies move in automatically, so the final board has no empty territory and nobody has to make a pointless move-in.
  - **Forced trades after a knockout** reuse the start-of-turn flow: trade, then reinforce, then back to attack. As at the start of a turn, once the player holds fewer than 5 cards, trading any remaining set is optional. (Replaced on 2026-12-08, below: forced at 5 or more, and no optional trade mid-turn.)
  - `defender_always_max = False` (the defender choosing its dice) isn't built.
  - **Fortify ends the turn**, so there's at most one a turn. "Connected" is checked with `connected_groups()` in `engine/map_classic.py`, which labels each chain of a player's own territories. `legal_actions` offers all but one for each reachable (source, target) pair.
  - **Rounds and draws:** `GameState.round` starts at 1 and goes up when play passes the end of `turn_order`, even if the first player in it is out. The game is a draw when round `max_rounds + 1` would start. See section 4.4 for the finishing order.
  - **Bots** are objects with `choose_action(state)`. `play_game(rules, players, rng)` in `engine/game.py` plays a whole game. In `scripts/random_games.py`, game `i` uses `default_rng(i)` for the engine (setup and dice) and `SeedSequence(i).spawn(6)` for the six bots, so any game can be replayed from its number.
  - **M2 is done.** 10,000 random 6-player games ran with no errors, and 1.1% were draws at 200 rounds. Speed is 20 games/s on one core and 137 games/s on all 10 cores (random bots, so real bots will be slower).
  - **Pyodide is pinned to 314.0.8** (Python 3.14.2, numpy 2.4.6), loaded from jsDelivr. Pyodide now numbers its versions after Python (314 = Python 3.14). Change the version only on purpose, in `web/app.js`, and rerun `scripts/check_browser.py`.
  - **What `build_web.py` copies:** every file in `engine/` and `bots/` except caches and hidden files, and only model files (`.json`, `.npz`) from `models/`. It stops with an error, rather than skip quietly, on anything in or linking into `assets/private/` or `runs/`, or outside the project. `web/py/` is rebuilt from scratch each time, and `web/py/manifest.json` lists the files for the page.
  - **`web/bridge.py` is the page's own Python.** It holds the game, asks the bots for moves and hands JavaScript plain JSON. Every move goes through `engine.game.step`, so `app.js` never decides a rule. `bots.random_bot.random_bots(seed, n)` seeds the bots, so `random_games.py`, `seed_result.py` and the page all play the same game for a seed.
  - **The browser gives the same games as Python.** Checked on 2026-12-07 in headless Chrome for game 0 (player 0 wins; finishing order 0, 5, 2, 3, 4, 1), game 7, and all of games 0–19. The browser runs at about 30,500 moves/s, half the Mac's 62,000 (README).
  - `scripts/check_browser.py` drives headless Google Chrome with no extra packages: the page logs its result to the browser console as `RESULT_JSON …`, and the script reads Chrome's log.
  - **A local-only development server is allowed:** `scripts/serve_local.py`. It is never deployed, so the public site stays static with no server. It listens on 127.0.0.1 only and serves `web/`. Outside `web/` it serves just `/private/map.png`, read from `assets/private/map.png`. It refuses any path with `..` (plain or %-encoded), backslashes, links out of `web/`, other Host names and other websites' saves. `POST /save-map-json` writes `web/map.json` only after checking it.
  - **The private map:** the app screenshot came as WebP, so `assets/private/map_source.webp` is the original and `assets/private/map.png` a PNG made with `sips`. Both are git-ignored, and tests check they're never tracked or copied into `web/`.
  - **`map.json`:** `{"x": …, "y": …}` for every territory id, as fractions of the image's width and height (0 to 1), one territory per line, in territory index order. It's either `{}` (not calibrated) or complete: saving refuses missing or unknown ids, values outside 0 to 1, and two territories within 1% of each other, which is nearly always a double click.
  - **The pages hold no map data:** both take territory names and order from the engine (`bridge.territories()`) through Pyodide, and positions from `map.json`.
  - **The game page replays a finished game.** Python plays the whole game first, saving the board at the end of each round (`RandomGame.start_frame()` and `play_round()`). The page then replays those frames, with Play/Pause, a round slider and a speed slider (1 to 20 rounds a second). A captured territory's marker gets a dark ring for one frame. `?check=1` skips the replay and runs the speed test for `check_browser.py`. (Replaced by the playable game below.)
  - **The game page is now a live game: me against five `RandomBot`s** (M3 step 3). `bridge.HumanGame(seed, human_seat=0)` holds it and replaces `RandomGame` and the replay. Its view gives the page everything as JSON, decided by the engine: the board, whose turn, the phase, armies to place, my cards, and `legal`, the moves for this phase taken from `legal_actions` (each attack with its most troops and dice and its Balanced Blitz win chance, the move-in fewest and most, and each territory's fortify targets). The page sends my moves as JSON to `act()`; the engine checks them and `step()` applies them, and a refused move changes nothing and comes back with the reason. `bot_step()` makes one bot move. The engine's rng is `default_rng(seed)` and the bots are `random_bots(seed, 6)`, as everywhere else.
  - **Actions as JSON** live in `engine/actions.py`: `action_to_dict` and `action_from_dict`, e.g. `{"type": "place", "territory": 11, "armies": 3}`. `action_from_dict` checks only the shape (a known type, the right fields); `step()` checks the values, so there's one place that decides what's allowed.
  - **`step_with_battle(state, action, rng)`** in `engine/game.py` is `step()` plus what an attack did (losses, and the dice of a single roll), so the page can show the dice. It draws the same random numbers as `step()`. Measured: no change in games per second.
  - **The page never shows hidden information:** the view has my hand only, the bots' card counts, and "Bot 3 draws a card" without the card. The game log includes the final state (every hand and the draw pile), so the page offers it only once the game is over.
  - **Game log format, version 1:** `format`, `version`, `seed`, `human_seat`, `players`, `rules`, `actions` (every move in order as `{"seat", "action"}`), `over`, `result` and `final_state` (`GameState.to_json()`). The page adds `made_with` (commit, Pyodide, Python and numpy versions, time saved). `scripts/replay_log.py` sets the game up from the seed and rules, replays every move with `step()` and checks it ends in the same state and result.
  - **Names and colours:** I'm "You" and always red; the bots are "Bot 1" to "Bot 5" by seat, each with an AI badge (ground rule 7). `?seat=N` puts me in another seat.
  - **Bots move one move at a time** with an adjustable delay (Bot speed, 0 to 1,000 ms, default 150). "Let a bot play my seat" hands my seat to its RandomBot (`autoplay_action()`). After I'm knocked out, "Finish the game now" plays the bots with no delay.
  - **M3 is done.** I played a full game against five `RandomBot`s and its log replayed fine.
  - **The page always shows my hand:** every card's territory and symbol, a green +2 on cards whose territory I own, every valid set I hold with what it would pay now (`hand_sets` in the view, on every turn, bots' turns included), and a key to the set values. What a set pays comes from `trade_value(state, player, cards)` in `engine/game.py`, which `step()` also uses for every trade, so the page and the engine can't disagree.
  - **`GreedyBot(rng)`** (`bots/greedy_bot.py`, M4 step 1) follows fixed rules. Where my brief left room, these choices were made:
    - **Target continent:** chosen only among continents it can attack into. If several tie, it keeps its previous target when that's one of them, so the target doesn't flip from move to move.
    - **Under pressure:** an adjacent enemy stack has at least a 50% blitz chance of taking a border territory of a continent it owns.
    - **Best placed to attack:** the most armies compared with the weakest enemy territory it borders in the target continent.
    - **Attack preferences,** in order: a knockout (more of the loser's cards is better), then the target continent, then the fewest defenders, then the best win chance.
    - **Most threatened border:** enemy armies next to it minus its own.

    Every move it makes is one `legal_actions` lists, and only ties use the rng.
  - **The game page can play GreedyBots:** a Bots menu (or `?bots=greedy`) picks RandomBot (the default) or GreedyBot. `HumanGame(seed, human_seat, bots)` makes them with `make_bots(seed, 6, kind)`, seeded exactly like `random_bots`, and the labels, the autoplay seat and the game log name the bot. `check_browser.py` still uses RandomBots.
  - **Tournaments (`eval/tournament.py`) are one bot against five copies of another.** For each seed the candidate plays from all six seats. Game (seed, seat) uses `default_rng(seed)` for the engine, so all six share the deal and turn order, and child `6 × seat + p` of `SeedSequence(seed).spawn(36)` for the bot in seat `p`. Nothing depends on which bots play. With a RandomBot candidate in seat 0 against RandomBots, it's exactly game `seed` of `random_games.py`. Win rates use the Wilson score interval; average finishing position uses the mean ± 1.96 standard errors. Results go to `runs/tournament-<name>.json`, with every game.
  - **Baseline results** (seeds 0–999, 6,000 games each; before the 2026-12-08 knockout trading fix, new numbers below): GreedyBot v 5 RandomBots 92.2% (91.5–92.9%); RandomBot v 5 RandomBots 16.2%; GreedyBot v 5 GreedyBots 16.1%; RandomBot v 5 GreedyBots 0%. Among GreedyBots the first player wins 19.0% (16.7–21.5%), a small first-mover edge. GreedyBots play 81 games/s on one core and 498 on all 10 cores, because their games last only 18 rounds.
  - **`check_browser.py` now plays a whole game by clicking:** in `?check=1` mode a RandomBot chooses each of my moves and the page makes it by clicking the highlighted markers and buttons and setting the sliders. Each click must make exactly that move. If a RandomBot makes every move for my seat, the game must be exactly game `seed` of `random_games.py`, with the same log (compared by SHA-256), and the log must replay exactly. Checked for deals 0, 1 and 7.
- **2026-12-08:**
  - **Checked in the app: after a knockout, trading is forced at 5 or more cards.** The player keeps trading until they hold fewer than 5, then places those armies and carries on attacking. With fewer than 5 there's no trade mid-turn, not even an optional one. Start-of-turn trading doesn't change: optional with a set, forced at 5 or more. Before, the engine forced it only above 5 and then offered optional trades below 5 (in my seed-0 log against GreedyBots, move 175 offered a trade at 4 cards and move 354 didn't force one at 5).
  - **How the engine tells the two kinds of trading apart:** `is_knockout_trade(state)` in `engine/game.py`. A trade phase after a capture this turn can only be the knockout one, because the start-of-turn trade comes before any attack. So `GameState` didn't change and its JSON stays at version 4. `KNOCKOUT_HAND_LIMIT` is gone; `MUST_TRADE_AT` (5) is used for both.
  - **Game logs are now version 2.** The layout is the same as version 1, but the moves follow the fixed rule. `replay_log()` still replays version 1 logs; if one fails, the error (and `scripts/replay_log.py`) explains that it was saved before the fix (`OLD_LOG_VERSIONS` in `web/bridge.py`). Of 80 version 1 logs made just before the fix (deals 0–39, against RandomBots and GreedyBots), 67 no longer replay, so the rule comes up in most games. `check_log()` also returns a `note` for an old log that doesn't match. `scripts/replay_log.py` reports any unexpected error in a log instead of crashing.
  - **Results after the fix:** 1,000 random games ran with no errors and 1.7% draws (the same 1,000 games had 1.1% before). Baselines over seeds 0–999, 6,000 games each: GreedyBot v 5 RandomBots 92.6% (91.9–93.3%); RandomBot v 5 RandomBots 16.7% (15.7–17.6%); GreedyBot v 5 GreedyBots 15.6% (14.7–16.6%); RandomBot v 5 GreedyBots 0.03% (2 wins; 0.01–0.12%). The GreedyBot mirror lands just under chance; on 2,000 fresh seeds (1,000–2,999, 12,000 games) it gives 16.2% (15.5–16.8%), so seeds 0–999 were a slightly unlucky sample. Among GreedyBots the first player wins 18.7% (16.4–21.2%).
  - **Game page polish, for human players only.** It all lives in `web/app.js` and `web/index.html`'s CSS; the engine and bridge only supply data, and bots and training are unchanged. The bridge's view now gives each player `next_turn_armies` (`reinforcements()`, 0 once out), the trade phase's `legal` gives `after_knockout`, and knockout events give `cards` (how many were taken).
    - **Battle animation:** each side's losses float up in red from the two territories ("−3"), and a captured territory flashes in its new owner's colour.
    - **Knockout animation:** a banner over the map ("Bot 3 is out! You take their 4 cards"), and the player's row fades to grey.
    - **Player panel:** every player, strongest first (most troops on the board, then most territories; knocked-out players last), with territories, troops, armies next turn and cards. The leader (the strongest player still in) is marked, bots have their AI badge and the human is "You". Turn order is listed underneath. Map markers grow with their troops: 1 army is the normal size, 10 about 1.2 times, 200 or more 1.4.
    - **+2 hint:** pointing at a valid set (in the hand or the trade panel) lights up the territory its +2 would go on, with a "+2" badge, and a note under the cards says so ("+2 would go straight onto Japan, which you own"), or that the set has no +2.
    - **An Animations box** turns the animations off. It starts on unless `?animations=0`, the last choice on that computer (saved in the browser), or the system's "reduce motion" setting says otherwise. With animations off nothing moves on the page. While moves go by with no delay, map effects are shown only for the human's own moves.
    - **`check_browser.py` runs with animations off** (`?animations=0`) and fails if the page reports they were on. Checked deals 0, 1 and 7 on 2026-12-08, plus screenshots with them on.
  - **HeuristicBot framework (M4 step 2):** `bots/memory.py`, `bots/features.py` and `bots/heuristic_bot.py`, Python and numpy only, so they ship to the browser.
    - **Every bot sees every move.** A bot may have `observe(before, action, after)`. `engine.game.observers(players)` lists each bot's `observe` once, so a bot in two seats sees each move once. `play_game` calls them after every step, so the tournament does too, and `HumanGame` calls them after every move, the human seat's bot included (it plays when I hand it my seat).
    - **Memory** keeps tables for every pair of players, `table[a][b]` being what `a` did to `b`, from public information only: the board, the moves and card counts, never card types or the draw pile. Attacks count once per territory attacked per turn and fade by 0.7 a round. Territories taken, truces broken and continent bonuses broken fade more slowly, by 0.9 a round. `quiet[a][b]` counts the turns, of either player, that ended with the two sharing a border and neither attacking the other; any attack between them sets it to 0, and 4 quiet turns make a truce. It also keeps each player's income last turn (reinforcements plus card trades) and the leader.
    - **The leader** is the player with the highest strength: the average of their shares of territories, troops and income, where income is what the board gives (territories ÷ 3, at least 3, plus continent bonuses), lowest seat on a tie (`board_stats` in `bots/features.py`). Dominance, how far ahead the leader is, is the leader's strength ÷ the next player's − 1, between 0 and 1.
    - **35 features in 6 groups** (decision, board, threats and the leader, knockout chains, greed limits, relationships), each roughly 0 to 1, defined in `FEATURES` in `bots/features.py`. Doing nothing (ending attacks, skipping a trade or a fortify) scores 0 on every feature, so it's the bar every move must clear. Most attack features are multiplied by the exact blitz win chance, so they count as expected values; win chances and expected losses come from the exact tables in `engine/battle.py`, never sampling.
    - **Candidates** are the ones in my brief: every set or skip; all armies on one front-line territory, plus half on the best and half on the second best; a blitz with all troops for each attack pair, or end; move-in fewest, half or all but one; all but one for each fortify pair, or skip. Placing, moving in and fortifying also count how much they improve the best attack the bot could make next, scored with the same weights. For placing that's its best attack from anywhere (so it stacks); for moving in and fortifying, from the two territories the move changes.
    - **A split places some of the armies**, which `step()` accepts but `legal_actions` doesn't list (it lists 1 and all). The bot remembers the other half and places it next. Every other move it makes is one `legal_actions` lists.
    - **Weights** are a dict of named floats; a missing name counts as 0, an unknown name or a value that isn't a finite number is refused. Saved as JSON with a format name and version (`save_weights`, `load_weights`).
    - **`explain()`** gives the top features behind the last trade, placement, attack or fortify that had more than one candidate: each feature's value, weight and contribution, plus a line of text.
    - **DEFAULT** weights were chosen by hand on tuning games (seeds 10000 and up), never on seeds 0–999, which the reported results use. Leaving out the leader features would win slightly more against GreedyBots on the tuning seeds (about 61% against 58%), but my brief asks for a clear preference for attacking a runaway leader, so they stay. Leaving out the relationship features made it clearly worse (about 43%).
    - **Tournaments** know three bots: `BOTS` in `eval/tournament.py` maps `random`, `greedy` and `heuristic` (DEFAULT) to a factory taking an rng and a report name. The page's Bots menu (and `?bots=heuristic`) offers HeuristicBots too.
    - **Results** (seeds 0–999, 6,000 games each): HeuristicBot v 5 GreedyBots 58.3% (57.0–59.5%), average position 2.20, from 61% moving first to 53% moving last; v 5 RandomBots 99.9% (99.7–99.9%); HeuristicBot mirror 16.1% (15.2–17.0%) with no draws, 44 rounds a game.
    - **Checked in the browser (2026-12-08):** `check_browser.py` still matches Python for deal 0 (RandomBots). The page against HeuristicBots (`?bots=heuristic&check=1`) played deal 4 in headless Chrome exactly as Python did: 1,454 moves, the same log and the same SHA-256, and the log replays on both sides. Check mode can only click a placement of 1, 5 or all the armies, so it can't click a HeuristicBot's split (deals 0–3 have one for my seat); "Let a bot play my seat" sends moves as JSON, so splits work there.
    - **Speed:** six HeuristicBots play 6.7 games/s on one core and 46.5 on all 10, short of the target of 10. Their games are long (45 rounds, about 1,950 moves) and each move costs about 75 µs of plain-Python feature scoring, five times a random bot's; the engine is under a tenth of that. One HeuristicBot with five GreedyBots plays 33.5 games/s on one core.
  - **Bot decisions use win chances rounded to 12 decimal places and treat scores within 1e-9 as ties, so the same seed gives the same game on every computer.**
    - **Why:** the chat project reran our tournaments on an x86 Linux machine (Python 3.13, numpy 2.5.3). HeuristicBot games matched the Mac's exactly, but about half the GreedyBot games came out differently. Blitz tables are built with numpy sums and powers, whose last binary digit can differ between machines (Mac, Linux, the browser), so a sure win (Balanced Blitz 9 v 4 is exactly 1.0) was 1.0 on one machine and 0.9999999999999999 on another, and GreedyBot's exact ties (score tuples ending in the win chance) broke differently. HeuristicBot already treated scores within `TIE = 1e-9` as ties.
    - `battle.attacker_win_chance` and `features.blitz_stats` round to `battle.DECIMALS` (12); the tables `blitz` draws from are unchanged. `attacker_win_chance` is now cached like the tables: rounding first cost GreedyBot 12% of its speed, and the cache more than won it back (82 games/s on one core, 548 on all 10; the games are identical with and without it).
    - GreedyBot picks its best option with `top_items` in `bots/greedy_bot.py`: numbers within `TIE` (1e-9) of the best count as equal, number by number for tuple scores, and its rng breaks the tie. The same goes for its target continent.
    - `test_defend_continent_rewards_guarding_a_threatened_border` passed on the Mac only by the same luck: 9 attackers take Brazil for sure with 2 or 4 on it, so placing 2 there changes nothing and `defend_continent` is 0. The test now checks that placing 6 beats placing 4 (both above 0) and that placing 2 gives 0.
    - **`tests/test_reproducible.py`** stores fingerprints (SHA-256 of each game's finishing order, rounds and moves), made on the Mac, of 14 games with `eval/tournament.py` seeding and the candidate in seat 0: seeds 0–5 GreedyBot mirror, seeds 0–5 HeuristicBot v 5 GreedyBots and seeds 0–1 HeuristicBot mirror. The chat project runs them on Linux.
    - **New results** (seeds 0–999, 6,000 games each): GreedyBot v 5 RandomBots 92.4% (91.7–93.0%); GreedyBot mirror 16.9% (15.9–17.8%), and 16.2% (15.6–16.9%) on seeds 1,000–2,999; RandomBot v 5 GreedyBots no wins (0–0.06%); HeuristicBot v 5 GreedyBots 58.1% (56.8–59.3%), average position 2.22, from 64% moving first to 51% moving last. HeuristicBot v 5 RandomBots (99.9%) and the HeuristicBot mirror (16.1%) didn't change. 94–99% of the games with GreedyBots in them went differently, because ties between sure wins now go to the rng instead of the last binary digit; only 1 and 2 of the 6,000 HeuristicBot-only games did. Among GreedyBots the first player wins 19.2% (16.9–21.8%).
  - **The browser check covers every kind of bot.** `scripts/check_browser.py --bots random|greedy|heuristic` fills the other five seats with those bots. My seat is still played by a RandomBot by clicking: `HumanGame(seed, seat, bots, autoplay="random")`, with every seat seeded as before (`seat_bots` in `web/bridge.py`), and Python plays the same table (`scripts/seed_result.py --bots`). Deal 0 matched for all three on 2026-12-08: the same game, the same log and SHA-256, and the log replays on both sides. Results go to `runs/browser_check.json`, or `runs/browser_check-<bots>.json`.
  - **Pyodide turns a JavaScript `null` into `jsnull`, not None** (checked in Pyodide 314.0.8; `undefined` or leaving the argument out gives None). Passing `null` for the autoplay bot broke the page in normal play ("ValueError: unknown bots jsnull"), and check mode, which passes "random", didn't notice. The page now leaves the argument out, and `bridge.py` treats `pyodide.ffi.jsnull` like None. **Every `check_browser.py` run now also opens the page normally** (no check mode) once for each kind of bot: the bots play up to my first turn with their usual delay, and the page must get there with no error and with the same moves and game log so far as `HumanGame` in Python. The page logs `PAGE_READY` for this, and its `PAGE_ERROR` line now gives an error's last line (the one that says what went wrong), as Chrome's log splits longer messages.
  - **Long games are fine.** In high-level FFA, games stalemate, and what breaks a stalemate is players choosing a kingmaker based on their relationships over the game. Don't try to shorten games; just track draws.
  - **Moves only, for now.** The AI and human players communicate only through their moves (no press). An alliance system like the online game's comes in a later version (section 11).
  - **M4 step 3: teaching the bots what my game against HeuristicBots showed** (section 11).
    - **Six new features**, 41 in all (`FEATURES` in `bots/features.py`), each roughly 0 to 1:
      - `bonus_retaliation` (attack, greed limits): breaking a player's continent bonus, × the win chance × how well they can hit back: their armies on territories next to mine ÷ (those + my armies on territories next to theirs).
      - `bonus_truce` (attack, relationships): breaking the bonus of a player who has left mine alone while able to break it: the turns they did (memory, below) ÷ 4, at most 1, × the win chance.
      - `feeds_leader` (attack, threats): dominance × my expected losses ÷ my troops, when neither I nor the defender is the leader. Fighting each other feeds the leader.
      - `contain_leader` (place, fortify): dominance × how much the move raises my armies on the territories next to the leader's biggest stack, compared with that stack (at most 1), when I'm not the leader.
      - `leaves_prey` (attack; ending attacks scores 0): how much the attack changes how easy and rewarding the defender is for the leader to knock out next turn, if the defender holds cards and borders the leader and neither of us is the leader: what their cards pay the leader × (1 − their troops ÷ the leader's troops and income) × (1 − (their territories − 1) ÷ 8), expected over winning and losing the battle. Scoring the change, with ending attacks as 0, ranks the moves exactly as scoring the prey left after each would.
      - `continent_progress` is split in two, `continent_income` (each continent counted by bonus ÷ 7) and `continent_holdable` (by bonus per border territory, as before), so the weights decide between them.
    - **Memory** (`bots/memory.py`) adds two tables for every pair: `last_bonus_break[a][b]`, the round `a` last broke `b`'s bonus (or None), and `bonus_respect[a][b]`, the turns `a` ended its attacks while `b` owned a whole continent that `a` could have attacked with at least a 50% blitz chance (`ABLE_CHANCE`) and didn't attack at all that turn. Any attack by `a` on a continent `b` owns whole sets it back to 0, and it doesn't fade.
    - **`TurtleBot(rng)`** (`bots/turtle_bot.py`) plays my strategy: it picks a home, Australia or South America, whichever is easier to take (Australia counts 1.5 times, and it keeps its home unless the other becomes twice as easy), takes it at an 80% blitz chance or better and stacks all its armies on its most threatened border. Otherwise it attacks only to earn a card (one capture with the fewest troops that give a 90% chance, moving in the fewest), for a knockout chain (a player with 3 territories or fewer whose cards and its own make 5) at 60% or better, or to break out: at its first attack of a turn, if its biggest front-line stack is at least 40 and four times the enemy armies next to it, it sweeps out at 70% or better for the rest of the turn, knockouts first. The thresholds were set on tuning seeds 10000 and up: more patience won more. `turtle` is in `eval/tournament.py`'s `BOTS`.
    - **Table stats** (`eval/table_stats.py`): every tournament game is watched by `TableStats`, which counts bonus breaks (captures from a player who owned the whole continent), holds (a continent completed until anyone takes a territory there; its length is how many turns the holder started holding it, so how many times the bonus paid) and attacks while a runaway leader is ahead (dominance at least 0.25), with the share at the leader and, for comparison, the share of the attacker's possible targets that were the leader's. `play_game` takes `watchers` for this.
    - **`DEFAULT_V1`** in `bots/heuristic_bot.py` keeps the step 2 weights, with every new feature at 0 and `continent_holdable` as the old `continent_progress`; it plays exactly the old games. Tournaments call it `heuristic_v1`.
    - **Bots round big stacks when they work out odds** (my decision, 2026-12-08). Long stalemates grow stacks of 2,000 to 5,000 that change every turn, so nearly every battle a bot weighs up needs a new exact table, 10 to 30 ms each: one such game spent 97% of its time building them, and a tuning table of 600 games ran for over 12 minutes without finishing. Now `bots/odds.py` (`blitz_stats`, `win_chance`, used by every bot and by `Memory`) looks up a stack of 256 or more as if it were rounded to a grid: multiples of 4 from 256 to 511, 8 from 512 to 1,023, and so on (`odds_size`), never more than 0.8% away. Each side is rounded on its own, because half the time went on lopsided battles like 3,700 against 5. Troop counts are scaled back to the real stacks. Below 256 nothing changes, so the stored fingerprints still match. Every real battle uses the exact table for the real numbers, and the page shows exact win chances.
    - **The exact table stops once every battle has ended.** In a lopsided battle the chance of the longest outcomes underflows to exactly 0 after a few hundred rounds, and the loop used to copy zeros down to line 1. `_true_random_table` now stops when both lines still to come are empty (checked every 16 lines). The tables are bit-for-bit the same (tested against the full loop), and 3,700 against 5 takes 6 ms instead of 15. Together with the rounding, the stalemate game above plays all 200 rounds in 21 s; before, it was only at round 130 after 30 s.
    - **Retuned `DEFAULT`** (by hand, on tuning seeds 10000 and up, 600 games a table): `bonus_truce` −1.5, `feeds_leader` −12, `contain_leader` 2, `leaves_prey` −1.5, `bonus_retaliation` −0.4; every other weight as before, `continent_income` 0. What the tuning showed:
      - The **bonus truce** is the one feature that clearly hurts TurtleBot: raising it from −1 to −2 with nothing else changed took TurtleBot from 13.7% to 6.0%, but turned 12–20% of games into 200-round draws (stacks in the thousands). −1.5 is the compromise. It costs nothing against GreedyBots, whose results didn't change at all.
      - `feeds_leader` at −20 on its own raised the share of attacks on a runaway leader by about 5 points, but cost too many wins against GreedyBots in combination (55.6%), so −12.
      - `bonus_retaliation` at −1 cut TurtleBot to 8.7% but HeuristicBot v GreedyBots to 47%; at −0.4 to −0.5 it costs nothing there.
      - `leaves_prey` and `contain_leader` changed little. Valuing big bonuses (`continent_income` 3) made TurtleBot win more, so it stays 0.
    - **Before and after** (seeds 0–999, 6,000 games each; before is `heuristic_v1`, which plays exactly the old games, and reproduced the old 58.1% and 16.1% exactly):

      | | Before | After |
      |---|---|---|
      | TurtleBot v 5 HeuristicBots: TurtleBot's win rate | 12.3% (11.5–13.1%) | 9.1% (8.4–9.8%) |
      | TurtleBot's finishing position | 3.43 | 3.71 |
      | HeuristicBot v 5 GreedyBots: win rate | 58.1% (56.8–59.3%) | 55.7% (54.4–56.9%) |
      | Six HeuristicBots: bonus breaks a game | 68.0 (15.4 per 10 rounds) | 58.3 (11.0 per 10 rounds) |
      | Turns a continent hold pays | 1.06 (13% pay 3+) | 2.06 (22% pay 3+) |
      | Attacks on a runaway leader | 64.8% (50.0% by chance) | 62.7% (48.6% by chance) |
      | Rounds a game; draws | 44.1; 0 | 53.0; 41 (0.7%) |
      | At TurtleBot's table: bonus breaks per 10 rounds | 13.0 | 9.4 |
      | Turns a hold pays | 1.37 | 2.63 |
      | Attacks on a runaway leader | 64.1% (52.2% by chance) | 65.3% (51.9% by chance) |
      | Rounds a game; draws | 41.4; 0 | 55.3; 197 (3.3%) |

      The share of attacks on a runaway leader stays about 14 points above chance; it didn't rise. Also measured: HeuristicBot v 5 RandomBots 99.9%; TurtleBot v 5 GreedyBots 8.0% and v 5 RandomBots 89.6%. Results are in `runs/tournament-m4s3-*.json`.
    - **Speed:** six HeuristicBots with the new `DEFAULT` play 3.3 games/s on one core (was 6.7) and 17.0 on 6 cores: games are longer (53 rounds, about 2,100 moves) and a move costs about 140 µs instead of 75. The new features cost about a quarter more per move even with the old weights (5.5 games/s, 93 µs a move), and bigger stacks need more new odds tables. Speeding it up is left for later.
    - **Tournaments and tuning use at most 6 worker processes** (my instruction, 2026-12-08): `--workers 6`.
    - **Checked (2026-12-08):** 934 tests pass, and `check_browser.py --bots random|greedy|heuristic` passes for deal 0: the same game, log and SHA-256 as Python, the log replays, the continent outlines match what Python works out (all six outlines), and normal play starts with no errors for every kind of bot.
    - **Fingerprints:** `tests/test_reproducible.py` keeps the old HeuristicBot fingerprints under `heuristic_v1` (they still match) and adds the new `DEFAULT` (v GreedyBots seeds 0–5, mirror 0–1) and TurtleBot (v HeuristicBots and v GreedyBots, seeds 0–1).
    - **The page outlines held continents:** a padded shape round the continent's markers (a disc round each marker, joined by a thick line between neighbours in the continent), in the holder's colour, with a label like "+5 Bot 4". If the shape would reach another continent's marker, that continent gets thick rings on its markers instead; `check_browser.py` works out in Python which continents get which, from `map.json`, the image size and the constants in `app.js`, and checks the page agrees. With the private map all six get outlines. The player panel lists the continents with bonus, holder and the round they took it (`continents` in the bridge's view).
  - **M4 step 4: five personalities, style numbers and a league.**
    - **Personalities** (`bots/personalities.py`): each is `DEFAULT` with a few weights changed, said in one line (`about`). The full weight sets ship as JSON in `models/personalities/<name>.json` (the weights format, plus notes: `label`, `about` and `changed_from_default`), and the bots read those files, in the browser too. A test checks the files match `DEFAULT` plus the changes; `python -m bots.personalities` rewrites them. `HeuristicBot` has an optional `name` (the label, e.g. "Turtle") that changes nothing about its play.
      - Aggressive: `attack` −1.1, `expected_losses` −3, `thin_after` −0.5.
      - Turtle: `attack` −1.8, `expected_losses` −8, `thin_after` −1.5, `stack` 2, `defend_continent` 6, `border_exposure` −0.8.
      - Good neighbour: `truce_partner` −1.2, `bonus_truce` −2.5, `hit_back` 0.6, `grudge` 0.6, `ongoing_war` 0.3.
      - Leader-basher: `leader_gap` 2, `target_closeness` 1.5, `join_in` 1, `kingmaking` −1.5.
      - Opportunist: `prey` 3, `knockout` 1.5, `knockout_cards` 3, `leaves_prey` 0, `kingmaking` 0.
    - **Names:** `eval/tournament.py`, the league and the bridge call them `heuristic_aggressive`, `heuristic_turtle` and so on, because `turtle` is already TurtleBot. Reports call them "HeuristicBot (Turtle)".
    - **Chosen on tuning seeds 10000 to 10079** (about 22 minutes of games), against five DEFAULT bots: each had to show its style clearly in the style numbers. What tuning showed:
      - **Aggression has a cliff:** every Aggressive that lowered the bar for attacking (`attack` −0.8 to −1.4, alone or with other changes) won 0% to 3%, because DEFAULT bots hit back and hold grudges. Less fear of losses or thin borders alone cost little but barely changed the style. Kept a clearly aggressive, weak version.
      - **Careful play is much stronger than DEFAULT:** Turtle variants won 32% to 59%. The most cautious (`attack` −2.0) drew 13% of games and was slow; −2.4 drew 26%. −1.8 draws 3–4%.
      - The first Good neighbour and Leader-basher (twice as strong) won 1% to 5%; the milder ones shown here win more and still show their style.
    - **Style numbers** (`eval/style.py`, `StyleStats`): a watcher that counts, for every seat, attacks per turn (once per territory per turn, as in `bots/memory.py`), the blitz win chance of each with the troops committed (`bots/odds.py`; all but one for a single roll), armies lost per territory taken, the leader ratio (share of attacks made while another player led, by any margin, that went at the leader, over the leader's share of its targets; also for a runaway leader in the JSON), the share of attacks on truce partners (4 quiet turns at the start of its turn, from its own `Memory`, public information only), hitting back (players who attacked it since its last turn and still border it, attacked in its next turn), bonus breaks, turns started holding a continent and knockouts. `eval/tournament.py` records the candidate's numbers in every game, `eval/league.py` every seat's, and `python eval/style.py --field heuristic` prints the style table.
    - **League** (`eval/league.py`): a pool of nine (random, greedy, turtle, heuristic and the five personalities). Seed `s` plays lineup `s % 84` of `itertools.combinations(pool, 6)`, so 84 seeds in a row seat every bot 56 times and every pair together 35 times. Each seed gives six games: in rotation `r` the lineup's `i`-th bot sits in seat `(i + r) % 6`, the engine's rng is `default_rng(seed)` and seat `p` gets child `6r + p` of `SeedSequence(seed).spawn(36)`, the same seeding as a tournament. The **rating** is Bradley–Terry, fitted by MM iteration (Hunter 2004) to who finished above whom (15 pairs a game), with half a win each way for every pair as a prior, on the Elo scale with DEFAULT at 1500; 95% intervals from 1,000 bootstrap resamples of the seeds with a fixed rng. numpy only.
    - **The page's "Mixed personalities"** (`?bots=mixed`): the five personalities, one in each bot seat, in an order from child 6 of `SeedSequence(seed)` (`personality_order`), so the deal and the bots' rngs are unchanged. Bots are named "Bot 2 (Turtle)" in the panel, the game log and the events; the turn order line and continent labels use the short "Bot 2". The view gives each player `short`, `bot` ("HeuristicBot (Turtle)") and `style`, and `bots` gives `plural` and `autoplay`. "Let a bot play my seat" uses a DEFAULT HeuristicBot. The game log names each seat's bot in `players` ("HeuristicBot (Turtle)"); the layout is unchanged, so logs stay version 2. `TABLE_KINDS` in `web/bridge.py` is what the menu offers; `check_browser.py` and `seed_result.py` take `--bots mixed`.
    - **Six worker processes by default** (my instruction, 2026-12-08: the Mac gets too hot on all 10): `DEFAULT_WORKERS` in `eval/tournament.py`, used by the league and `eval/style.py`, and `scripts/random_games.py`; `--workers` changes it. `play_all` hands games out one at a time, so a long stalemate can't hold up the end of a run. Results don't depend on the number of workers (tested).
    - **Results** (seeds from 0; 19 minutes on 6 workers: 4.4 against GreedyBots, 8.2 against DEFAULT, 6.8 for the league; results in `runs/style-m4s4-*.json` and `runs/league-m4s4.json`):
      - Against five DEFAULT bots (seeds 0–149, 900 games each): Aggressive 0.7% (0.3–1.4%), Turtle 45.6% (42.3–48.8%), Good neighbour 8.8% (7.1–10.8%), Leader-basher 5.6% (4.2–7.2%), Opportunist 16.3% (14.1–18.9%); DEFAULT itself 14.2% (12.1–16.7%).
      - Against five GreedyBots (seeds 0–499, 3,000 games each): Aggressive 39.4%, Turtle 47.1%, Good neighbour 42.3%, Leader-basher 48.7%, Opportunist 53.3%; DEFAULT 56.1% (54.4–57.9%).
      - Style against DEFAULT: Aggressive 3.16 attacks a turn (DEFAULT 2.87), Turtle 2.28 at 99% odds and 35.8 rounds holding a continent a game (DEFAULT 17.7), Good neighbour 4.0% of attacks on truce partners (DEFAULT 7.7%), hits back 71% (65%), 5.3 bonus breaks a game (10.2), Leader-basher leader ratio 1.59 (1.25), Opportunist 1.11 knockouts a game (0.81).
      - League (seeds 0–503, 3,024 games, 7.0% draws): ratings Turtle 1604, TurtleBot 1547, Opportunist 1510, DEFAULT 1500, Good neighbour 1414, Leader-basher 1385, Aggressive 1261, GreedyBot 1200, RandomBot 929. TurtleBot has the second-best finishing position (2.48) but wins only 16.3%. Draws: 12.8% of games with both turtles at the table, 0.4% with neither.
    - **Watchers cost time:** table stats and style numbers in every tournament game cost about 11% in HeuristicBot games and a third in GreedyBot games (six GreedyBots: 48 games/s on one core in a tournament, 82 before). `play_game` with no watchers is unchanged.
    - **Checked (2026-12-08):** 984 tests pass, and `check_browser.py` (RandomBots) and `check_browser.py --bots mixed` pass: the same game, log and SHA-256 as Python, the log replays, and normal play starts with no errors for all four menu choices.
  - **A change of direction: one champion, judged by the placement score** (my decision, 2026-12-08). The AI is one `HeuristicBot`, the champion, whose weights `DEFAULT` are tuned (by hand now, by evolution later in M5) for the best placement score at any table (sections 1, 6, 7). The personalities, TurtleBot and GreedyBot are only sparring partners and test tables, and aren't developed further: a good-neighbour style only works when the table cooperates, so the champion must also hold up against aggressive and turtling players.
    - **Placement score:** 1st +12, 2nd +4, 3rd +1, 4th −2, 5th −5, 6th −10, so chance is 0. `PLACEMENT_POINTS` in `eval/scoring.py` is the only copy. It's reported with a 95% interval (mean ± 1.96 standard errors) before the win rate and average position in `eval/tournament.py`, `eval/league.py` and the README. Every game in a tournament records its `points`. `python eval/scoring.py runs/*.json` works it out for saved tournament, style and league runs without replaying them; the README's older tables were filled in that way. It's only defined for 6 players (`None` otherwise).
    - **The M4 weights are frozen as `DEFAULT_M4`** (`heuristic_m4` in tournaments and the league, "HeuristicBot (M4 weights)"), and the personalities are built on `DEFAULT_M4`, not `DEFAULT`, so they play exactly as before. The M4 fingerprints in `tests/test_reproducible.py` moved to `heuristic_m4` and still match.
    - **The champion's test tables:** `SPARRING` in `eval/league.py` (GreedyBot, TurtleBot, `heuristic_m4` and the five personalities). `eval/league.py --candidate <bot>` puts the candidate at every table with five of the eight: seed `s` plays lineup `s % 56`, so 56 seeds in a row are every lineup once, each rotated through all six seats as before. The candidate's seat is labelled `candidate:<name>`, so it can also be one of the sparring partners and is reported apart from that copy. Ratings are anchored on `heuristic` (or the candidate when that's it); if neither is there, the average is 1500.
    - **`weights:<path>`** as a bot name in `eval/tournament.py` and `eval/league.py` plays a HeuristicBot with the weights in that JSON file, so tuning can try weight sets on 6 workers without editing code.
  - **M5 step 1: trade or wait, and knockouts.**
    - **What a bot knows of the deck** (`bots/deck.py`): the deck's make-up (14 of each symbol and 2 wild cards) minus the cards it can see, its own hand and every set traded since the pile was last drawn down. Traded cards go to the bottom of the pile, and the pile's size is public (the deck less every hand's card count), so `Memory.pile_known` keeps the traded cards in order and drops the oldest when a card is drawn from a pile that holds nothing else. Never another player's cards: the unseen cards are the pile and every other hand together. `next_card_odds` gives the chance of each symbol for the next card (certain once the pile is all known cards).
    - **Four trade-or-wait features** (group "cards"), each roughly 0 to 1, scored on trading (skipping scores 0): `wait_for_ten`, the chance the next card makes a 10 or is a wild × (10 − what the set pays now) ÷ 10, with fixed cards and a set worth less than 10; `forced_next_turn`, holding 4 or more, so a fifth card forces a trade next turn anyway; `trade_defends`, how much the trade's armies lower the chance of losing a guarded continent's border next turn (the best over my front-line territories in continents I hold, as `defend_continent` scores it); `trade_knockout`, how much the armies raise the best knockout chance (below) against a player holding cards. What the set pays now (`trade_armies`, armies ÷ 10) and the risk that holding cards makes me prey (`my_knockout_risk`) were already features. GreedyBot still trades at once.
    - **The knockout planner** (`bots/knockout.py`, Python and numpy only): for each opponent with at most 4 territories (`KO_MAX`), every order of their territories and every stack of mine that can reach each, with blitzes of all but one troop. After a capture it moves in all the survivors, the fewest, or half, as the targets left need. A plan's chance is the product of its steps' exact blitz win chances, each from the troops expected to survive the step before (rounded), and its cost the troops it expects to lose. Best chance first, lower cost on a tie; steps worse than the best plan so far are skipped. It can put extra armies (still to place, or from a trade) on a stack first, and look for a second knockout on the board after the first. A 4-territory plan takes about 1.5 ms.
    - **Four knockout features** (group "knockout chains"), on every attack on a player with at most 4 territories, × the chance of the best plan that starts with that attack: `kill_chance`; `kill_cards`, 1 if their cards and mine make 5 (a trade straight away), else their cards ÷ 5; `kill_armies`, the armies the forced trades would pay ÷ 10 (expected over their unseen card types); `kill_chain`, the chance of a second knockout with those armies. Placing armies sees them too, through the best attack after each placement.
    - **Skippable features:** the eight new features aren't worked out when their weight is 0, so `DEFAULT_M4`, `DEFAULT_V1` and the personalities play exactly as before and cost no more.
    - **New style numbers** (`eval/style.py`): the share of optional trades it waited on (a set held, fewer than 5 cards, not after a knockout), the share of trades paying 10 (the set's value with fixed cards, +2 not counted), and **missed kills**: ending attacks while the planner gives a 90% (`KILL_ON`) or better chance of knocking out a player holding cards, also counted with 3 or more cards. This is broader than "a player with 1 or 2 territories": it counts plans from several stacks and up to 4 territories (in 40 M4 games, 122 missed kills against 40 by the narrower count).
    - **"Infantry, cavalry, cavalry with 3 cards" isn't a set**, so there is nothing to trade or wait on. The test checks its chance of a 10 next card (16/41 with nothing traded yet) and uses infantry and three cavalry (4 cards, a set paying 6) for the decision.
    - **The M4 weights never waited:** 0 of 2,404 optional trades in 40 tuning games, because trading always added armies and nothing said what waiting was worth.
    - **Tuning `DEFAULT`** (by hand, tuning seeds 10000 and up: 56 seeds at the sparring tables, 336 games, and 100 seeds against five GreedyBots, 600 games, per weight set; runs in `runs/tune-m5/`). Starting point: the M4 weights scored +2.13 at the sparring tables and +5.82 against GreedyBots, the Turtle personality +5.29 and +5.52, so the champion starts from the Turtle. Six settings of the eight new weights: the five that kept the Turtle's caution scored +6.2 to +6.7 against GreedyBots and +5.3 to +5.6 at the sparring tables (within each other's intervals, about ±0.7); the Turtle's caution with the M4 bar for attacking (`attack` −1.6) scored +7.09 against GreedyBots but +4.07 at the sparring tables. Kept the best at the sparring tables: the Turtle's weights plus `trade` −0.5, `wait_for_ten` −3, `forced_next_turn` −0.4, `trade_defends` 2, `trade_knockout` 2, `kill_chance` 2, `kill_cards` 2, `kill_armies` 1.5, `kill_chain` 1 (+5.57 and +6.62 on the tuning seeds). Tuning took 15:40 on 6 workers.
    - **Results** (seeds from 0, 2026-12-08; `runs/league-m5s1-*.json`, `runs/tournament-m5s1-*-greedy.json`). Sparring tables, seeds 0–167 (1,008 games): before (`heuristic_m4`) +2.04 (+1.63 to +2.46), 23.2% wins (20.7–25.9%), position 3.01; after +5.58 (+5.18 to +5.97), 42.1% (39.1–45.1%), position 2.19. Against five GreedyBots, seeds 0–499 (3,000 games): before +5.88 (+5.61 to +6.15), 56.1%, 2.27; after +6.43 (+6.19 to +6.67), 55.2% (53.4–57.0%), 2.09. Optional trades waited 0% → 23% (25% against GreedyBots); trades paying 10 59% → 66% (60% → 67%); missed kills a game 1.60 → 0.22 (0.39 → 0.02); knockouts a game 1.12 → 2.31 (2.12 → 2.84); draws at the sparring tables 4.6% → 6.7%. The Turtle personality scored +5.16 against GreedyBots on the same games in M4 step 4, so trading and knockouts add about a point there. The before-against-GreedyBots run reproduces M4 step 4's DEFAULT row exactly. These runs took 8:48 on 6 workers.
    - **Speed** (120 mirror games on one core, seeds 0–19): the M4 weights 3.6 games/s, 53.9 rounds, no draws, 131 µs a move; the champion 0.3 games/s, 104.2 rounds, 22 draws (18%), 617 µs a move in games that finish and 3.6 ms in draws. 80–95% of the champion's time goes on building exact odds tables (`engine/battle.py`'s `_true_random_table`, via `take_chance` and the best next attack); the planner took about 13% of a finished game. This took 7:18, so the step's batch runs came to about 32 minutes in all, over the 30 I'd asked for. Against GreedyBots the champion plays 59 games/s on 6 workers (M4 weights 133); the sparring tables 3.7 (5.5).
    - **`scripts/serve_local.py` queues up to 128 waiting connections** (`LocalServer`), up from Python's 5. The page fetches its 24 Python files at once and Chrome opens 6 connections together; in repeated page loads 2 of 8 failed with "Failed to fetch", and with 128 none of 28 did. A rare failed load can still come from the network (once, Pyodide couldn't fetch numpy from the CDN).
    - **Checked (2026-12-08):** 1,030 tests pass, and `check_browser.py` passes with `--bots random`, `heuristic` (the champion; deal 0: player 2 wins after 53 rounds and 1,385 moves, the same game, log and SHA-256 as Python) and `mixed`, with normal play starting cleanly for every menu choice. `tests/test_reproducible.py` adds 10 fingerprints for the champion (v GreedyBots seeds 0–5, mirror 0–1, TurtleBot v champions 0–1), 36 in all. The every-feature test allows `kill_chain`, `trade_knockout` and `kingmaking` to stay 0 in its three games; hand-made boards test them.

- **2026-12-09:**
  - **M5 step 2: how strong players play, a precomputed odds table, and evolution.** I was asleep and asked Claude Code not to ask me anything, so these choices were made without me; they're here to check.
    - **My notes** from playing are in section 6 ("How strong players play"). They're tendencies, not rules: the bot gets them as features and candidate moves, its starting weights lean that way, and evolution is free to find its own way.
    - **19 new features, 68 in all** (`FEATURES` in `bots/features.py`), each roughly 0 to 1, in a new group "balance" and the old ones:
      - **Continents** (board): `continent_hold`, the capture's continent progress counted by `HOLD_VALUE`, what a continent earns (bonus + territories ÷ 3) over how hard it is to hold (entry territories × territories ÷ 4), scaled so Australia is 1: South America 0.5, North America 0.36, Africa 0.33, Europe 0.31, Asia 0.22.
      - **Cards:** `card_grab` (below), `armies_lost` (expected losses in armies, counting at most 10, ÷ 10: `expected_losses` is a share of all my troops, so with big stacks it hardly saw what a card costs) and `trade_below_ten` ((10 − what the set pays) ÷ 10 on an optional trade).
      - **Moving in and stacks** (board): `moved_share` (0 for the fewest, 1 for all but one), `guard_left` (how much the troops left behind cut the chance that the strongest enemy stack next door takes the source, if it's in a continent I hold or am building), `second_push` (the lower of the two territories' best blitz chances afterwards: attacking two ways), `chokepoint` (armies on the entry territories of continents I hold whole that face an enemy), `trusted_border` (armies on territories that face only truce partners, × the weakest truce) and `small_stacks` (front-line stacks from 2 armies up to a tenth of my troops, at least 6). The last three score placing, moving in and fortifying.
      - **Balance of power** (balance): a player's power is the average of their shares of income and troops, where income counts half the bonus of each continent they hold all but one territory of. They're out-earning the table when power × players left passes 1 + 0.15 × (players left − 1) (`SLACK`): 1.75 fair shares with six left, 1.6 with five, 1.3 with three. The runaway excess is how far beyond that (0 up to it, 1 at twice it). `runaway_target` (× W), `cuts_runaway` (excess × the income the capture cuts ÷ 7), `truce_runaway` (my truce with them × their excess: a truce is worth keeping only while the partner isn't pulling ahead) and `outearns_table` (how much the capture raises my own excess: don't become the table's target, taking Asia say).
      - **Survival** (balance): `early_fight` (1 in round 1 falling to 0 by round 11, attacking outside the continents I'm building) and `death_risk` (the change in (strongest neighbour's troops and income ÷ mine − 1) ÷ 4 from the troops I expect to lose).
      - **The trap** (balance): `trap_grind` (how weak the defender is, 1 − its power × players left, × how willing a partner looks: within 2/3 of my power, a quiet border with me and attacking the defender lately) and `trap_betray` (how much the defender looks like such a partner × the weakness of the weakest player bordering us both). Not × W for grind: bleeding the weak player counts too.
      - **Kill timing** (knockout): `kill_strength`, the knockout chance × (my troops − its cost + what the forced trades pay) ÷ (the strongest player left's troops and income) − 1, from −1 to 1. It uses the knockout planner's chance and expected cost for the plan that opens with the attack (`Planner.opening`).
    - **New candidates.** A **card grab**: before the turn's first capture, against a territory that needs at most 12 troops, the fewest troops that give a 90% blitz chance (`min_attackers`), from any territory with that many to spare, then moving in the fewest. Scored as that attack plus `card_grab` × the win chance. The bot remembers its grab and moves in the fewest. **Move-in amounts** besides the fewest, half and all but one: enough in the target for an 80% blitz on each enemy next to it, enough left on the source for one on each enemy next to that (two pushes), and the fewest left that hold the source with at most a 30% chance of it falling (a guard). Like splits, grabs and these amounts are moves `step()` accepts that `legal_actions` doesn't list (`tests/positions.py`'s `is_legal` now accepts them).
    - **Older weights play exactly as before:** the new features aren't worked out when their weight is 0, and the new candidates come only with them (`HeuristicBot.m5s2`). The M5 step 1 champion is frozen as `DEFAULT_M5S1` (`heuristic_m5s1` in tournaments and the league), and its 10 fingerprints, first made for `heuristic`, still match under that name; 10 new ones are for the new champion (46 in all). The personalities' JSON files were rewritten to list the new features at 0; their play is unchanged.
    - **The style numbers** (`eval/style.py`) add the share of turns ending with a capture (so with a card), big move-ins (a blitz with every troop that could attack, then 20 or more able to move in) moving most (75% or more) or about half (35–65%), small front-line stacks a turn (as `small_stacks` counts them) and rounds holding Asia a game. A card grab moves in the fewest on purpose, so its move-ins aren't counted.
    - **Starting weights** (`DEFAULT`, chosen by hand on tuning seeds 10000 and up; runs in `runs/tune-m5s2/`, about 21 minutes of games on 6 workers). First 56 seeds at the sparring tables (336 games) and 56 against five GreedyBots, with each group of new weights added alone to the M5 step 1 weights (+5.57 sparring, +6.77 against GreedyBots). Move-ins (+5.89, +6.54), stacks (+5.98, +6.19) and continents (+5.57, +6.32, less time in Asia) helped or cost little. Card grabs at weight 2 (with `armies_lost` −0.5) cost more than a point at both (+4.47, +4.34): the bot grabbed cards it couldn't afford. `trade_below_ten` −2 cost about a point against GreedyBots. The balance (+5.57, +4.92), survival (+5.42, +4.61) and trap features (+5.32, +5.51) at their first weights cost a little at the sparring tables and a point or more against GreedyBots; `kill_strength` changed little. Those intervals are about ±0.7. Then combinations, and one change at a time on 168 seeds (1,008 games each way, about ±0.4, the same seeds for all): the step 1 weights scored +5.76 and +6.75 there. The first combination (move-ins, stacks, continents, card grabs at 0.7 with `armies_lost` −0.2, `trade_below_ten` −0.25, and the balance, survival, trap and kill-timing weights at a quarter) scored +5.90 and +5.20. Halving the stack weights gave +6.35 and +5.38; keeping the step 1 champion's `continent_holdable` 5 (instead of 2) with `continent_hold` 2 (instead of 4) gave +5.84 and +5.98; both together +5.49 and +6.12; dropping the quarter-weight features +6.09 and +5.35. **Kept the best average of the new sets**: the first combination with `continent_holdable` 5 and `continent_hold` 2. None beat the step 1 weights' average on these seeds; the new weights lose about half a point against GreedyBots and gain a little at the sparring tables, and they show every leaning (results below). The hand-made positions in `tests/test_strong_play.py` (a three-player trap, kill timing, one bonus each at a five-player table, a runaway at a three-player table) make the calls my notes describe with these weights.
    - **A precomputed odds table** for the bots (`bots/odds.py`, `scripts/build_odds.py`). Bots look up odds on a grid (exact up to 255, then 64 sizes for each doubling: multiples of 4 up to 511, of 8 up to 1,023, and so on, as since M4 step 3), and `scripts/build_odds.py` works out what they need (win chance, expected losses each side, expected survivors) for every pair of grid sizes up to 4,064: 511 × 511 pairs, in 5 minutes 12 seconds on 6 workers, an 8.4 MB file in `runs/odds/balanced.npz` (git-ignored; rebuild it on another computer). It's a cache: the same code works out the numbers, so a bot decides exactly the same with or without it (tested bit for bit on a small table and spot-checked on the real file; the step 1 champion's results below reproduce step 1's exactly), and pairs it doesn't cover, or sizes that aren't on its grid, are worked out as before. `eval/tournament.py`'s `play_all` (tournaments, the league, style runs) and `training/evolve.py` load it in every worker when it's there. The browser doesn't load it. Found by the new tests and fixed before any run relied on it: a size between grid points (290, which only a test asks for) read its neighbour's numbers (288).
    - **Speed** (120 mirror games on one core, seeds 0–19, as in step 1): the step 1 champion plays the very same games (104.2 rounds, 22 draws) at **2.5 games/s, up from 0.3**. The new champion plays 1.8 games/s (93.0 rounds, 2 draws): just short of the 2 I asked for. A profile puts the exact tables at about 5% of its time now; the rest is plain-Python feature scoring with no single hot spot. At 6 workers: sparring tables 23 games/s (3.7 in step 1), against GreedyBots 95–109 (59).
    - **CMA-ES comes from the `cma` package, 4.0.0** (conda-forge, already installed), in `environment.yml` as a training-only dependency: `training/evolve.py` imports it, never `engine/` or `bots/`. It warns that matplotlib is missing, which only its plotting needs, so that one warning is silenced.
    - **Evolution** (`training/evolve.py`, its docstring has the details): CMA-ES over all 68 weights, in steps scaled by each weight's starting size (max(|w|, 0.5)), from the new `DEFAULT`, step size 0.2 (below). Every candidate in a generation plays the same games (seeds from 1,000,000, so never a held-out or tuning seed, seeded as in tournaments) at a repeating mix of 8 tables: 4 sparring, 2 self-play (five copies of the current best, the search's mean), 1 hall of fame (the starting weights, the M5 step 1 champion and the best at every held-out check) and 1 against five GreedyBots. The candidate's seat moves on after each round of 8, and the sparring lineup goes up by one each sparring game, so every kind of table meets every seat and every lineup comes round (a first version only ever seated each kind of table in odd or even seats, and met half the lineups; fixed before any run). Fitness is the mean placement score. Every few generations the current best plays held-out tables from seed 0 (the sparring tables as `eval/league.py --candidate`, and five GreedyBots), saved with 95% intervals, and the chart (`progress.svg`, plain SVG) is redrawn. Checkpoints after every generation (CMA-ES's state and numpy's random state, which CMA-ES samples from) make `--resume` play exactly the games a straight run would (tested, as is a tiny run being the same for its seed and the weights' round trip between vector and JSON). It stops itself once 6 hours have passed, finishing the generation in hand, or when a `STOP` file appears, then measures the final weights on the held-out tables and writes `SUMMARY.md` and `best-weights.json` (the held-out check with the best average of its two scores). One pool of 6 worker processes for the whole run. Nothing from a run is promoted or committed until I've reviewed it.
    - **Population, games and step size, from a pilot** (2 generations, 8 candidates × 96 games, `runs/evolve-pilot/`, 2 minutes): training games play at about 15 a second on 6 workers, about 80 rounds a game with 9–16% draws (candidates stall more than the champion), and a held-out check of 112 + 100 seeds takes under a minute. So **16 candidates** (CMA-ES's own default for 68 weights, 4 + 3 ln 68) × **576 games** each (12 rounds of the 8-table mix from all six seats; about ±0.5 on a candidate's score, and every candidate plays the same games, so their differences are surer than that) make 9,216 games, about **10–11 minutes a generation**, so about 30 generations in 6 hours. A held-out check (112 sparring seeds, 672 games, and 100 against GreedyBots, 600 games) every 3 generations. **Step size 0.2**, not 0.3: at 0.3 the pilot's candidates averaged +1.8 at the training tables, while the weights they were drawn around scored +5.6 at the same sparring and GreedyBot tables, so steps that big mostly broke the bot; the candidates' scores still spread over several points, well above the noise. CMA-ES adapts the step size as it goes.
    - **The overnight run** started at 01:32 on 2026-12-09: `nohup caffeinate -i -s python training/evolve.py --name overnight --hours 6 > runs/evolve-overnight/log.txt 2>&1 &`. Nothing from it is promoted or committed.
    - **Results** (seeds from 0, 2026-12-09; `runs/league-m5s2-*.json`, `runs/tournament-m5s2-*.json`; before is the step 1 champion, `heuristic_m5s1`, which reproduced step 1's numbers exactly). Sparring tables, seeds 0–167 (1,008 games): before +5.58 (+5.18 to +5.97), 42.1% wins, position 2.19, 68 draws, 51.8 rounds; after **+5.87** (+5.49 to +6.25), 44.4% (41.4–47.5%), 2.10, **33 draws**, 47.3 rounds. Against five GreedyBots, seeds 0–499 (3,000 games): before +6.43 (+6.19 to +6.67), 55.2%, 2.09; after **+5.98** (+5.73 to +6.22), 51.8% (50.0–53.6%), 2.18. Mirror on one core (120 games): before 22 draws (18%), 104.2 rounds; after **2 draws (1.7%)**, 93.0 rounds. The leanings (at the sparring tables; against GreedyBots; mirror, before → after): turns with a card 75% → 88%; 92% → 95%; 49% → 81%. Big move-ins moving most 25% → 56%; 15% → 53%; 27% → 59%, and about half 65% → 29%; 80% → 34%; 66% → 28% (the step 1 champion never grabs, so its big move-ins count the same either way). Small front-line stacks a turn 2.18 → 2.02; 2.45 → 2.09; 1.64 → 1.78. Rounds holding Asia a game 3.97 → 1.43; 0.68 → 0.50; 3.40 → 1.94. Knockouts a game 2.31 → 2.30 at the sparring tables, missed kills 0.22 → 0.17. These runs took 7 minutes 17 seconds on 6 workers (and one core for the mirrors).
    - **Checked (2026-12-09):** 1,084 tests pass, and `check_browser.py` passes with `--bots random`, `heuristic` (the new champion; deal 0: player 2 wins after 42 rounds and 1,284 moves, the same game, log and SHA-256 as Python) and `mixed`, with normal play starting cleanly for every menu choice.
  - **M5 step 3: gen-0018 of the overnight run is the champion** (my decision, 2026-12-09, after the chat project checked it on fresh seeds).
    - **The run:** 34 generations in 6.17 hours, 313,344 training games (population 16, 576 games per candidate a generation, step size 0.2 at the start, 6 workers), from the hand-set step 2 weights. Its held-out score peaked at generation 18 (+7.29 at the sparring tables and +8.26 against GreedyBots, against +5.62 and +5.83 for the start) and drifted down after (gen-0034: +6.60 and +7.00). The run's `progress.svg` is `docs/evolution-overnight.svg`, shown in the README.
    - **Fresh seeds**, never used in training or its checks (placement score with 95% CI, win rate). Sparring tables, seeds 2000–2167: start +5.85 (+5.44 to +6.26), 46.3%; gen-0018 +7.05 (+6.66 to +7.44), 55.3%; gen-0034 +6.86 (+6.48 to +7.23), 51.4%. Against five GreedyBots, seeds 2000–2199: start +5.92 (+5.53 to +6.30), 51.1%; gen-0018 +8.16 (+7.81 to +8.50), 68.2%; gen-0034 +7.30 (+6.94 to +7.66), 60.7%. Head to head, seeds 3000–3039: gen-0018 v 5 start −0.41 (−1.29 to +0.47), 15.0%; start v 5 gen-0018 −0.73 (−1.61 to +0.16), 10.8%, with 17% draws at 200 rounds. Most of the gain is against weaker bots.
    - **Where it lives:** `models/champion.json` is the run's `best-weights.json`, unchanged, and `DEFAULT` in `bots/heuristic_bot.py` is read from it (`CHAMPION_FILE`), so `heuristic` in tournaments, the league, `HumanGame` and the page plays it; the browser gets the file through `build_web.py`, like the personalities. `heuristic` reproduces the fresh-seed GreedyBot result exactly on the Mac (+8.16, 68.2%). The page calls them "HeuristicBots with the champion's evolved weights". Promoting other weights means replacing that file and the champion's fingerprints.
    - **The hand-set step 2 weights are frozen as `DEFAULT_M5S2`** (`heuristic_m5s2`, "HeuristicBot (M5 step 2 hand-set)"). Their 10 fingerprints, first made for `heuristic`, still match under that name, and 10 new ones are for the champion (56 in all); both of the champion's mirror fingerprint games are draws at 200 rounds.
    - **Evolution still starts from `DEFAULT_M5S2`**, so `training/evolve.py` sets up a run exactly as before (a resumed run takes its start from its checkpoint anyway). Whether the next run starts from the champion is left for later.
    - **Tests that described the hand-set weights now name them.** The card-grab test: evolution took `card_grab` to −0.03, and in that position the champion attacks with all 39 troops instead of grabbing with 3. The Memory pile test: six champions can sit out 200 rounds, so the pile never comes round. The every-feature test: the champions alternate with the step 2 weights, because six champions never leave anyone weak enough to knock out. The evolved champion still makes the call my notes describe in every hand-made position in `tests/test_strong_play.py`: the trap, kill timing, one bonus each, the runaway.
    - **The strong tables** (`eval/tournament.py --candidate <bot> --strong`, `STRONG`): a bot against five champions and against five of the champion before it (`heuristic_m5s2`), one tournament each, reported and saved like any other (`runs/tournament-<name>-vs-<field>.json`). When a new champion is promoted, the old one gets a name of its own and takes the second place. Default file names are now made safe, so `weights:<path>` bots no longer make folders in `runs/`.
    - **Strong-table results** (seeds 0–99, 600 games each; 4 minutes 12 seconds on 6 workers): champion v 5 champions +0.06 (−0.51 to +0.62), 11.3%, 212 draws (35.3%), 121.7 rounds; champion v 5 step 2 hand-set −0.06 (−0.63 to +0.51), 17.3%, 12 draws (2.0%); step 2 hand-set v 5 champions −1.92 (−2.43 to −1.42), 5.7%, 86 draws (14.3%); step 2 hand-set mirror −0.06 (−0.63 to +0.51), 17.0%, 17 draws (2.8%). In its mirror the champion attacks 0.57 times a turn and takes a card on 24% of its turns (hand-set mirror: 1.85 and 82%). So among strong bots the champion is only average, a table of champions is hard for an outsider, and champions stall each other (known gaps, section 6).
    - **Speed** (120 mirror games on one core, seeds 0–19): 1.5 games/s, 128.5 rounds, 50 draws (42%), 246 µs a move; the step 2 hand-set weights 1.8 games/s over 93.0 rounds. Slower per game, faster per round, because it attacks less.
    - **Checked (2026-12-09):** 1,104 tests pass, and `check_browser.py` passes with `--bots random`, `heuristic` (the evolved champion; deal 0: player 1 wins after 83 rounds and 1,816 moves, the same game, log and SHA-256 as Python) and `mixed`, with normal play starting cleanly for every menu choice.

## 11. Things for me to check

The one running list. Claude adds items here and ticks them off once I've answered. Answers go into section 4.6 and the decisions log.

### Decisions waiting on me

- [x] **Which machine-learning approach:** option A, social rule-based bots + evolution, for now (section 6).
- [x] **How the AI and human players communicate:** answered for now (2026-12-08): **moves only**, like "no-press" Diplomacy. An alliance system like the online game's comes in a later version. (The other options were simple signals on the web page, such as offering a truce, or real chat through a language model, which needs a server.)
- [x] **Balanced Blitz and SMG's licence:** SMG has given permission (section 4.7).
- [ ] **Keep SMG's permission in writing:** a short email or message from SMG saying the repo may use the Balanced Blitz method, saved somewhere safe, since the repo is public.
- [x] **What the draw limit counts:** full rounds. `max_turns` is replaced by `max_rounds` (default 200), where a round is one turn for every player still in the game (section 4.4).
- [x] **How we work:** in Claude Code inside VS Code (section 9). Connecting GitHub to Claude in claude.ai settings is optional.

### Things to check in the web page

- [x] **Play a full game in the browser** (M3): done 2026-12-07; the downloaded log replayed fine. My one request, to always show my hand and its sets, is done.
- [ ] **Play a game against the champion** (M5 step 1, and again after step 2): choose HeuristicBot in the Bots menu (`?bots=heuristic`); it's now the champion. Does it trade and finish off weak players the way a strong human would? Does it wait for better sets at sensible moments? Is it too passive? Since step 2: does it take a card most turns, move most troops in, leave Asia alone, keep a truce while nobody runs away, and grind a weak player with a partner?
- [x] **Review the overnight evolution run** (M5 step 2): answered 2026-12-09. The chat project checked the start, gen-0018 and gen-0034 on fresh seeds, and gen-0018 became the champion (M5 step 3, decisions log).
- [ ] **Check the step 2 choices made while I slept** (decisions log, 2026-12-09, M5 step 2).
- [ ] **Play a game against the evolved champion** (M5 step 3): choose HeuristicBot in the Bots menu (`?bots=heuristic`); since step 3 it plays the evolved weights. Is it harder to beat than the hand-set champion? Is it too passive (it gave up card grabs, and six of them stall)? Do its bonus breaks and grudges make sense? Does it still finish off weak players and leave Asia alone?
- [ ] **Play a game against mixed personalities** (M4 step 4): choose "Mixed personalities" in the Bots menu. Does each bot play like its label (Aggressive, Turtle, Good neighbour, Leader-basher, Opportunist)? Which one is hardest to play against, and does any of them play in a way a human wouldn't?
- [x] **Play a game against HeuristicBots** (M4 step 2): done 2026-12-08. I won in round 18 by sitting in Australia (held for 12 rounds, never attacking) while the bots broke each other's continent bonuses 17 times in 16 rounds; no bot held Europe or North America for more than a round or two. From round 10 the bots' own `board_stats` often ranked me the leader (dominance up to 0.49), but in rounds 13–16 they made 42 attacks and only 1 on me, because my borders were stacked; their troops fell from 141 to 82 while mine rose from 61 to 89. Then I swept with a stack of 51, knocking out two weak bots for 6 cards. What the bots learned from it is M4 step 3 (decisions log, 2026-12-08).

### Things to check in the app

- [ ] **Starting armies in 6-player FFA:** start a 6-player Classic game with auto setup and add up your troops (we assume 20 each, the board-game number). Optionally the same for 1v1 (we assume 40).
- [ ] **Turn order:** is it random, and do later players get anything extra (for example more troops)? We assume random order and no compensation. With 4 or 5 players, 42 territories don't split evenly: who gets the extra one? We deal in turn order, so the first two players get it.
- [ ] **Talking in FFA:** what can players say to each other in the app (chat, emotes, preset messages)? How do good players signal a truce?
- [ ] **+2 territory bonus with fixed cards:** trade a set showing a territory you own. Do 2 extra troops appear there? (We assume yes.)
- [ ] **Wild cards:** how many are in the deck? (We assume 2.)
- [ ] **Sets with a wild, fixed cards:** for example infantry + cavalry + wild. Does the app pay 10 (one of each) or something else? (We assume the best value.)
- [ ] **Opponent's cards:** can you see how many cards your opponent holds, and which types? (This decides what the AI is allowed to see.)
- [ ] **New Guinea's name:** "Papua New Guinea" or "New Guinea"? (We assume Papua New Guinea.)

---

## Appendix A: setup commands (M0)

What was actually run on 2026-12-07:

```bash
mkdir -p ~/Code/risk-ai && cd ~/Code/risk-ai
/opt/anaconda3/bin/conda create -n risk -c conda-forge --override-channels python=3.12 numpy pytest -y
git init -b main
git config user.name "jchatburn23"
git config user.email "366172452+jchatburn23@users.noreply.github.com"
```

On another machine, clone the repo and run `conda env create -f environment.yml` instead.

Then in VS Code:

1. File → Open Folder → `risk-ai`. (The `code .` command usually needs admin rights to install.)
2. Python: `.vscode/settings.json` already points at `/opt/anaconda3/envs/risk/bin/python`. If not, press Cmd+Shift+P, choose "Python: Select Interpreter", then pick `risk`.
3. Open the Source Control panel and choose **Publish Branch** → **public**. This creates the GitHub repo and handles signing in. Don't call the repo "Risk" (ground rule 8).

## Appendix B: first prompt for Claude Code (M0–M1)

> Read CLAUDE.md. Create the folder layout from section 5, with empty modules that have docstrings. Add a `.gitignore` covering `assets/private/`, `runs/`, `web/py/`, `__pycache__/`, `.DS_Store`, `*.pt` and `*.npz` except under `models/`. Write `engine/map_classic.py` with the territories, continents, bonuses and borders from section 4.1. Write `tests/test_map.py` checking for 42 territories, 83 borders that work both ways, each territory in exactly one continent, bonuses adding up to 24, and 14 borders between continents. Run pytest and show me the result. Then suggest a commit message.
