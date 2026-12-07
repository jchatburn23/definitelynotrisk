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
2. **An AI that gets better over time** by playing itself and other bots, and that plays FFA the way strong humans do: "good neighbour" truces, not being too greedy, remembering how each opponent has treated it, reacting to threats and to the leader. The machine-learning approach is being chosen (section 11).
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
5. **Draw a card** if you captured at least one territory this turn. Maximum one card per turn.

### 4.3 Cards

- **Deck:** 42 territory cards, with 14 each of infantry, cavalry and artillery, plus 2 wild cards (44 in total). Exactly which territory has which symbol differs between editions. Spread them evenly unless I give the app's list.
- **A valid set:** three of the same symbol, one of each symbol, or any two cards plus a wild.
- **Value of a set** (`card_mode`):
  - `progressive` (classic): 4, 6, 8, 10, 12, 15, then +5 for each set after that. One counter is shared by all players.
  - `fixed` (**default**, the mode we copy from the app): 3 infantry = 4, 3 cavalry = 6, 3 artillery = 8, one of each = 10. Confirmed by SMG's help pages.
  - `none`
- **Territory bonus:** if a traded card shows a territory you own, you get +2 armies on that territory. This happens at most once per trade.
- **Elimination** (multiplayer only): you take the eliminated player's cards. If you then hold 6 or more, you must trade straight away until you hold 4 or fewer. In 1v1, eliminating the other player ends the game.

### 4.4 Setup and end of game

- **Setup** (`setup_mode`): the default is `random`. The territories are dealt randomly (7 each with 6 players, 21 each in 1v1), and each player's starting armies are spread randomly across their own territories. `starting_armies` is configurable, with a default of 40 each in 1v1 until it's checked in the app. The classic board-game values are 40 / 35 / 30 / 25 / 20 for 2–6 players. Classic 2-player rules also add a **neutral** third army (`neutral_player`), but the app has none in 1v1, so it's off by default.
- **Win:** the other player has no territories left.
- **Turn limit:** stop at `max_turns` (default 500) and record a draw. Track how often this happens, because it can reveal bugs or bots that never attack.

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
- [x] **Cards:** fixed values 4 / 6 / 8 / 10 are confirmed by SMG. You must trade when you hold 5 cards. Traded cards go back into the bottom of the deck, so it never runs out. A set with a wild counts as the best-paying set it can make (our choice; the app doesn't say).
- [ ] **Territory bonus with fixed cards:** SMG describes the +2 armies for owning a territory on a traded card only in its progressive-cards paragraph. Kept as a setting, `territory_card_bonus`, on by default (classic rules) until checked in the app.
- [ ] **Wild cards:** SMG says there's one card per territory (42) plus jokers, without saying how many jokers. We use 2 (classic) until checked.
- [x] **Fortify:** `connected`, along a chain of your own territories, once per turn. Confirmed in the app.
- [x] **Neutral player:** none in 1v1. Confirmed in the app.
- [ ] **Starting armies:** not published anywhere. Defaults are the classic numbers, 20 each with 6 players and 40 each in 1v1, until checked in the app (section 11).
- [x] **Setup:** the app has auto setup (random territories and troops) and manual placement. We use auto setup: territories are dealt at random, 21 each, and starting armies are spread at random (`setup_mode = "random"`, section 4.4). Confirmed by me.
- [ ] **Territory names:** the app uses the section 4.1 names, except that it appears to call New Guinea "Papua New Guinea". The only list built from the app (a JetPunk quiz) says so, and SMG's pages don't list names. The display name is changed; the id stays `new_guinea`.
- [x] **Draft:** at least 3 armies, `territories // 3`, plus bonuses for continents owned at the start of the turn, plus cards. Matches section 4.2 (SMG "WIKI - Draft").
- [x] **Blitz:** I want **Balanced Blitz** (default), with true random as an option. SMG published the app's dice code, Balanced Blitz included, at github.com/smgstudio/risk-dice (as of app version 3.3). Its v3.20 update (Steam news, April 2025) only changed how very large battles (over 2,000 troops) are estimated, "nothing to do with the balancing algorithm itself", so for real games the published method is exact. An independent Python version reproduced every published number we checked: SMG's README examples (3 v 2 round odds; 49 attackers needed for an 80% balanced win against 50), and the fan wiki's 1 attacker v 1 (41.7% true random, 36.5% balanced) and 3 v 1 (91.6% true random, 100% balanced). SMG's licence lets us read that code but not reproduce or publish any part of it, so how we include it in the public repo is waiting on me (section 11).
- [x] **Blitz details:** the app's slider for how many troops to commit is our blitz stop limit. After a blitz capture with 3 or more attacking troops, at least 3 move in, which matches section 4.2. Manual rolls always use true-random dice, even in Balanced Blitz games.
- [x] **Fog of war:** off.

When a rule is still unclear, check this list and ask me. Don't guess.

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
│   └── game.py               ← new_game(rules, rng), step(state, action, rng)
├── bots/                     ← random, greedy, heuristic (evolved), neural
├── training/                 ← evolution and RL scripts (any library)
├── eval/                     ← tournaments, win rates with confidence intervals
├── tests/
├── web/                      ← static site: HTML, CSS, JS and Pyodide
│   ├── index.html            ← the game
│   ├── calibrate.html        ← click each territory to record its position
│   ├── app.js
│   └── map.json              ← territory label positions on the map image
├── scripts/build_web.py      ← copies engine/, bots/, models/ into web/py/
├── models/                   ← small final models to ship (e.g. weights JSON)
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

- **A static site with no server.** `web/index.html` loads Pyodide from a CDN, loads the Python files from `web/py/`, and calls the engine and bots from JavaScript.
- **The map:** a background image with a clickable marker on each territory showing its owner's colour and army count, positioned from `map.json`. Dashed lines show the sea links.
- **Calibration tool:** `web/calibrate.html` shows the map image and asks me to click each territory in order, then saves `map.json`. This is how the board lines up with a screenshot.
- **Map images:**
  - Locally I use a private screenshot from the app: `assets/private/map.png`, which Git ignores.
  - The public site uses an **original** map image with the same `map.json` positions, for example an SVG drawn by Claude Code or a freely licensed world map.
- **Running it locally:** run `python scripts/build_web.py`, then `python -m http.server 8000` from inside `web/`, then open http://localhost:8000.
- **Going public:** a GitHub Actions workflow runs `scripts/build_web.py` and publishes `web/` to **GitHub Pages**, which is free for public repos, on every push to `main`.
- **AI in the browser:**
  - Evolved bots ship as a weights JSON file.
  - Neural bots ship as weights in a `.npz` file, run with numpy only. PyTorch can't run in the browser.
- **Game logs:** the page has a "Download game log (JSON)" button. A proper backend for collecting human games can come later.

## 6. AI roadmap

### Stage 0: baselines

- `RandomBot` plays a random legal move.
- `GreedyBot` follows simple fixed rules, such as reinforcing borders, attacking when it has at least 1.5 times the defender's armies, and going for the easiest continent.

These are the yardstick for everything that follows.

### Stage 1: evolution (the bot that improves step by step)

- `HeuristicBot(weights)` scores each possible move with a weighted sum of about 10–30 features. Examples:
  - Progress towards owning each continent
  - How exposed its borders are
  - The army ratio for an attack
  - How many cards each player holds
  - Threats to the opponent's continents
- **Evolve the weights:**
  - Start with a population of 32–64 weight sets.
  - Each generation, play many 1v1 games. Dice are noisy, so use the same seeds for both sides, swap who goes first, and play 100 or more games per pairing.
  - Fitness is the win rate against a mix of:
    - The current population
    - A **hall of fame** of past champions (this stops the bots going round in circles)
    - The fixed baselines
  - Keep the best, then mutate and recombine the rest. CMA-ES (the `cma` package) is a strong default for tuning numeric weights. A simple genetic algorithm is a fine alternative.
- **Show the progress:** play each generation's champion against the fixed baselines (win rate with 95% confidence interval) and keep an Elo ladder across generations. That produces the "it gets better over time" chart for the write-up.
- **Use every CPU core** for games (`multiprocessing`). The same code scales to the HPC cluster later.

### Stage 2: neural networks and self-play

- **Option A:** PPO self-play that's told which moves are illegal. Use CleanRL's single-file PPO, or MaskablePPO from sb3-contrib, behind a Gymnasium or PettingZoo wrapper.
- **Option B:** neuroevolution, which evolves a small neural network's weights with evolution strategies. It follows naturally from Stage 1 and runs well on many CPUs.
- **Opponent pool:** train against saved past versions as well as the current one, so the AI doesn't forget earlier strategies or go round in circles.
- **Network inputs:**
  - For each territory: who owns it, how many armies, and which continent it's in.
  - For the whole game: the turn phase, cards held, and the progressive set counter.
- **Network size:** a small MLP is enough for the fixed classic map. Consider a graph network only if more maps are added.
- **Training on the Mac:** PyTorch can use the Mac's built-in GPU (`device="mps"`).

### Stage 3: humans and more players

- Play-testing with volunteers who know they're playing an AI.
- Support for 3–6 players later. Expect alliances and ganging up on the leader to make this much harder.

## 7. Evaluation: how we know it's better

- Always report the **win rate, its 95% confidence interval, and the number of games**. In 6-player FFA, chance is 1 in 6 (16.7%); in 1v1 it's 50%. Rotate seats so every bot plays from every seat.
- 6-player games needed to show a bot really beats 16.7% (two-sided 5% significance, 80% power): a true win rate of 20% needs ~1,025 games, 25% needs ~173, 30% needs ~71 and 35% needs ~39.
- Make matches fair: use the same seeds for both sides and swap who goes first.
- Rough number of 1v1 games needed to show a bot really beats 50% (two-sided 5% significance, 80% power):

| True win rate | Games needed |
|---|---|
| 55% | ~780 |
| 60% | ~190 |
| 65% | ~85 |
| 70% | ~50 |

## 8. Milestones

- [x] **M0 Setup:** `~/Code/risk-ai`, the conda env `risk`, `git init`, this file as `CLAUDE.md`, `.gitignore`, and published to GitHub from VS Code (Source Control → Publish to GitHub). Repo: https://github.com/jchatburn23/definitelynotrisk
- [x] **M1 Map:** `engine/map_classic.py` and `tests/test_map.py` pass.
> Sections 6–8 were written for 1v1. They'll be rewritten for 6-player FFA once I've chosen the machine-learning approach (section 11).

- [ ] **M2 Rules:** the full rules for 2–6 players with tests (reinforcements, dice odds, blitz, cards, fortify, winning). 10,000 random-vs-random games finish with no errors, and games/sec is recorded.
- [ ] **M3 Play locally:** the web page works locally on the private screenshot map (calibration done). I can play a full game against `RandomBot`.
- [ ] **M4 Baselines and evaluation:** `GreedyBot`, plus a tournament script that reports win rates with confidence intervals.
- [ ] **M5 Evolution:** `HeuristicBot` with evolutionary training, a progress chart, and saved champion weights.
- [ ] **M6 Public demo:** GitHub Pages with original map art and the evolved bot.
- [ ] **M7 Neural:** PPO or neuroevolution that beats the evolved bot by a statistically significant margin.
- [ ] **M8 Humans and write-up:** play-testing with volunteers and a README or blog post with results and charts.

## 9. How Claude should work with me

- Work on **one milestone at a time**, in small steps I can test. Before writing code, give the plan in 3–5 bullet points.
- In the **chat project** (not Claude Code), give me **copy-paste prompts for Claude Code** and exact terminal commands, and explain in plain English what they do.
- In **Claude Code**, run `pytest` after each change, and fix failures before saying something works.
- **Run every Python command in the `risk` environment.** Claude Code's shell doesn't use the interpreter picked in VS Code, so run tests as `conda run -n risk python -m pytest` (if `conda` isn't found, use `/opt/anaconda3/bin/conda`, or call `/opt/anaconda3/envs/risk/bin/python` directly). Install packages only into `risk`, with `-c conda-forge --override-channels`, and only after asking.
- **Ask before adding a dependency.** Never add one to `engine/` beyond numpy.
- **Don't** hard-code map data in the web page, **don't** commit anything in `assets/private/` or `runs/` or any file over 50 MB, and **don't** add server-side code unless we decide to.
- Suggest a git commit with a clear message at the end of each working step.
- **Measure** speed and win rates instead of guessing them.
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
  - Each territory has a stable `snake_case` id that never changes, a separate display name, and a fixed index from 0 to 41. Display names can follow the app later (section 4.6) without breaking anything. The engine works with indices and numpy arrays (`NEIGHBOURS`, `ADJACENCY`, `CONTINENT_MASK` in `engine/map_classic.py`).

## 11. Things for me to check

The one running list. Claude adds items here and ticks them off once I've answered. Answers go into section 4.6 and the decisions log.

### Decisions waiting on me

- [ ] **Which machine-learning approach** for the 6-player FFA AI (options proposed in chat on 2026-12-07). The answer rewrites sections 6–8.
- [ ] **How the AI and human players communicate:** moves only (no talking, like "no-press" Diplomacy), simple signals on the web page (offer or accept a truce, warn someone), or real chat through a language model (needs a server, so it would break the no-server rule).
- [ ] **Balanced Blitz and SMG's licence:** (a) we write our own Python version of the method and credit SMG, (b) I email SMG first to ask permission, or (c) public site uses true random only, and Balanced Blitz stays in private/local training.
- [ ] **Connect GitHub to Claude** (claude.ai → Settings → Connectors → GitHub), so Claude can commit and push from chat and I only click Sync in VS Code.

### Things to check in the app

- [ ] **Starting armies in 6-player FFA:** start a 6-player Classic game with auto setup and add up your troops (we assume 20 each, the board-game number). Optionally the same for 1v1 (we assume 40).
- [ ] **Turn order:** is it random, and do later players get anything extra (for example more troops)? We assume random order and no compensation.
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
