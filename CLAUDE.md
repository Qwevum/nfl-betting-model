# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
python3 -m pip install -r requirements.txt   # fresh containers lack numpy/pandas; also installs polymarket-us
python3 -m unittest discover tests           # full suite (~15 s, no network)
python3 -m unittest tests.test_polymarket    # one module
python3 -m unittest tests.test_store.Chain.test_append_and_verify   # one test
python3 run.py verify-log                    # check every hash-chained log
```

There is no linter or build step. Python 3.11+ is required (`tomllib`); `nflmodel/__init__.py` enforces it.
Tests put the repo root on `sys.path` themselves and use mocked or fixture data only (`tests/fixtures/`).

Main CLI: `run.py` (see its docstring and the README command list). Things to know:
- `python run.py forecast --week N` is free (nflverse data only). `predict` and `collect` spend
  The Odds API credits (key in `ODDS_API_KEY` or `.env`; never print it, see `nflmodel/apikey.py`).
  Don't run them unless asked.
- Without `--week`, `forecast` picks the lowest week with an unplayed game. That can be a week whose
  remaining game has already kicked off: it then forecasts nothing but still writes an empty snapshot and report.
- `--no-refresh` reuses the cached nflverse data in `data/` (gitignored). The first full download
  of play-by-play takes minutes.
- `--now <UTC ISO>` replays a run at a simulated time. Simulated runs record nothing.

Polymarket US paper trading: `python -m polymarket.run paper [--week N] [--dry-run] | settle`.
LIVE trading (real money): `python -m polymarket.run live [--week N]` plans only; `--mode live` places orders
after every gate (polymarket/live.py). Never run `--mode live`, `live-cancel` or `live-reset` yourself: the user
runs live mode by hand, and it is never scheduled. In-game price recorder (read-only): `python -m polymarket.run record
[--week N] [--game ID] [--start-now --max-minutes M --out DIR --log FILE]` and `ticks`. For trial
runs pass `--out`/`--log` pointing outside the repo so nothing lands in the real log.
PM-MOVE paper strategy (polymarket/move.py; never orders): `python -m polymarket.run move-forecast [--dry-run] |
move-scan [--week N] [--dry-run] | move-exit [--dry-run] | move-settle`, scheduled as `nfl-move` (tools/move_task.cmd).
It needs a `forecast` run that recorded `own_line` (code from 2026-12-03 on). `move-forecast` (run first by the task)
records `run.py forecast` for weeks missing one, from committed code only. Don't run it without `--dry-run` on
`polymarket-live`. Dry runs only: `--all`, `--forecast-dir`, `move-exit --game`. Fees: markets list
`feeCoefficient` 0.11 vs the 0.0695 used for edges; it is unconfirmed, so it is recorded and reported, not assumed.

## Architecture

**Data → ratings → model → probability → decision.** `data.py` downloads nflverse files and records
their provenance (`SOURCES`). `ratings.py` replays games in date order to build leak-free,
opponent-adjusted team and QB features. `model.py` fits ridge regressions for margin and total and builds
key-number outcome distributions. The probability used for decisions is **market-anchored**:
`sigmoid(logit(market reference) + c·edge)`. The reference comes from `market.py` (multi-book, built
without the priced book) or falls back to the untimed nflverse consensus. `c` is fit out-of-sample;
it is about 0 for spreads and totals. `decide.py` applies the BET / BET IF CONFIRMED /
BET IF PRICE AVAILABLE / NO BET rules. docs/SPORTSBOOK_MODEL.md "How the probability is calculated" and
"Bet / no-bet rules" are the authoritative descriptions. Polymarket detail: docs/POLYMARKET.md.

**Forecasts are separate from betting.** `forecast.py` produces one predictive distribution per game
(`p_home`, `p_away`, `p_tie`, margin/total intervals). Bootstrap uncertainty comes from
`uncertainty.py` (docs/UNCERTAINTY.md). `pricing.py`, `odds.py` and `decide.py` handle priced sides
and bets.

**Recording discipline (`store.py`).** Every log in `logs/*.jsonl` is append-only and hash-chained
(`store.append` / `store.verify`). `append` refuses a broken chain. Never edit, rewrite or reorder
these files, and add any new log to `log_paths()` in `polymarket/integrity.py`. A recorded run also writes
`snapshots/<run_id>/` with its exact inputs: `schedule_rows.csv` holds the consensus moneylines,
which are *not* in `game_forecasts.jsonl`. A run is recorded only for live games, without `--now`, and
when `track.model_version()` shows no uncommitted changes under `nflmodel/` or `run.py`. So commit
code before a run that is meant to record. `logs/`, `snapshots/` and `reports/` are tracked in git.

Logs:
- `forecasts.jsonl`: every priced side
- `game_forecasts.jsonl`: one record per game
- `ledger.jsonl`: wagers actually placed
- `collections.jsonl`: scheduled odds/injury snapshots
- `experiments.jsonl`: ablation runs
- `weather_forecasts.jsonl`: archived weather forecasts
- `paper_forecasts.jsonl`: the OL1-paper experiment
- `polymarket_paper.jsonl`: Polymarket paper trading, kept separate from OL1-paper
- `polymarket_live.jsonl`: LIVE orders: intents (written before sending), previews, orders, fills, cancels,
  reconciliations, errors, lockouts, settlements
- `polymarket_ticks.jsonl`: one record per finished in-game tick file (`ticks/<run_id>/<game_id>.jsonl.gz`)
  with its SHA-256; `verify-log` also re-hashes the files
- `polymarket_move.jsonl`: the PM-MOVE paper strategy: runs, price observations, entries, maker fills, exits,
  forecast-prep checks

Polymarket rate limits (measured 2026-12-01, one IP, no keys): `/book` returns 429 above about
20 requests a minute; `/events` handled 2 a second. Pace any new polling code accordingly.

**Settings.** `nflmodel/config.py` holds a validated frozen dataclass. A repo-root `settings.toml`
overrides it, and unknown keys are errors. Its `[polymarket]` table is skipped there and validated by
`polymarket/config.py`. TOML puts every key after a table header inside that table, so top-level keys
must come before `[polymarket]`.

**Time and inputs.** Everything is UTC via `timeutil.py`; naive timestamps raise errors.
User inputs (`qb_overrides.csv`, `weather_manual.csv`, `odds_manual.csv`) are keyed by
`game_id` + `kickoff_utc`, never by team names. Team codes are nflverse's: `LA` for the Rams, `JAX`, `LV`, `WAS`.

**Evaluation protocols are pre-registered.** docs/EXPERIMENTS.md defines dev seasons 2015–2021 and
holdout seasons 2022–2026. `experiment --holdout` refuses a second holdout run per group. docs/CHANGES.md
logs each measured change: problem, files, verification, effect. Follow these rather than ad-hoc
comparisons on holdout data. Exception: PM-ROI (Polymarket strategy search, `tools/pm_roi_*.py`) uses an
amended split, selection 2015–2019 / test 2020–2023 / holdout 2024 through 2026 week 12, recorded before
its re-run. Any split change must be written into docs/EXPERIMENTS.md and committed before running.

**`polymarket/`** works only with Polymarket US: `gateway.polymarket.us` (public) and
`api.polymarket.us`, through the `polymarket-us` SDK. Never use the international CLOB/Gamma API. It
reads the latest recorded `forecast` run and the snapshot moneylines.

Market structure:
- Each game has one market, and LONG = the away team. Buying the home team = selling at the bid.
- A tie settles at $0.50. Postponements settle at the last fair market price.
- The price tick is 0.0025.
- Depth comes from `/book`: BBO `bidDepth` counts price levels, not contracts.

Edge and trading rules:
- Edge = `p_win + 0.5·p_tie − price − 0.0695·p(1−p)`. Fees use banker's rounding to the cent.
- Matching never guesses. Unmatched games are logged.
- No paper trade without a consensus line.
- Live orders: limit, post-only, good-till kickoff minus `live_cancel_minutes_before_kickoff`, away side only
  (`SHORT_SIDE_VERIFIED` in live.py). A deterministic key per (season, week, game, side) lives in the live
  ledger (the API has no client order ID); a failed create is never retried, only reconciled.
- Live limits: `live_*` keys in `[polymarket]`; the ceilings are code (`LIVE_HARD_MAX` in polymarket/config.py)
  and settings can only lower them. `KILL` in the repo root stops all new orders.
- The list of logs for verify-log is `polymarket/integrity.py` (live mode checks the same list).

## Branches and where things run

- **Work happens on `polymarket-live`.** `main` is the stable branch and changes only when the user asks.
- **Only the main checkout records.** Scheduled tasks (`nfl-collect`, `nfl-record`) and the user's manual
  recorded runs (`forecast`, `collect`, `polymarket.run paper`, `settle`, `live --mode live`) run in the
  separate worktree of `main` at `C:\Users\jared\dev\VS Code\nfl-betting-model-main`, and their data is
  committed there, on `main`. On `polymarket-live`, never append to a log: use `paper --dry-run`,
  `live` plan mode, `forecast --now ...`, or `record --out/--log` pointing outside the repo.
  Two writers fork the hash chains (that is how `logs/archive/spread-improvements/` came about).
- **Promotion** (only when asked): commit any recorded data in the main folder first; merge `main` into
  `polymarket-live` (clean, because logs only grow on main); run the tests and `verify-log`; then fast-forward
  from the main folder, where `main` is checked out: `git -C ..\nfl-betting-model-main merge --ff-only
  polymarket-live` (`git fetch . polymarket-live:main` is refused while a worktree has `main` checked out).
- **`logs/archive/<branch>/`** holds frozen chains imported from retired branches (see its `SOURCE.md`).
  `store.append` refuses them; `verify-log` checks each; OL1-paper grading reads archived OL1-paper logs.
- Retired branches are kept as `archive/<branch>` tags.

## Conventions

- Commit messages must not name AI models.
- Never commit to `main` directly, except recorded data in the main checkout. Don't merge or push without
  being asked.
