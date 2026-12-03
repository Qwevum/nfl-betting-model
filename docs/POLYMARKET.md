# Polymarket US: paper trading, in-game recording, live trading

Moved from the README on 2026-12-02, unchanged in substance. Where the forecasts come from:
[SPORTSBOOK_MODEL.md](SPORTSBOOK_MODEL.md).

## Overview (`polymarket/`)

It compares `python run.py forecast` output with **Polymarket US** (the
CFTC-regulated exchange: `gateway.polymarket.us` / `api.polymarket.us`, via the
official `polymarket-us` SDK). It never uses the international Polymarket
CLOB/Gamma API. Paper mode places no orders. Real orders exist only in live
mode, run by hand: see [Live trading](#live-trading-real-money-python--m-polymarketrun-live---mode-live).

### Setup

```bash
python3 -m pip install -r requirements.txt   # includes polymarket-us==2.4.1
python run.py forecast                       # free (no Odds API credits); records the week's game forecasts
python -m polymarket.run paper --dry-run     # look first; records nothing
python -m polymarket.run paper               # record the decisions in logs/polymarket_paper.jsonl
python -m polymarket.run settle              # after the games: settlements, P&L and scores
```

* Use `forecast`, not `predict` (which spends Odds API credits). `paper` reads the
  latest **recorded** run from `logs/game_forecasts.jsonl`, plus the nflverse
  consensus moneylines from that run's `snapshots/<run_id>/schedule_rows.csv`.
  A simulated `--now` run, or a run from uncommitted model code, records
  nothing, so `paper` has nothing new to read. `--snapshot snapshots/<run_id>`
  reads a snapshot folder directly. Forecasts older than
  `max_forecast_age_hours` (96) are refused.
* Paper mode calls only public endpoints, so no keys are needed. For later
  authenticated use, put `POLYMARKET_KEY_ID` and `POLYMARKET_PRIVATE_KEY` (the
  base64 Ed25519 key, passed to the SDK as `secret_key`) in the environment or
  in `.env` (gitignored). They are never printed, logged or committed.
* Settings: a `[polymarket]` table in `settings.toml`. TOML puts every key after
  a table header inside that table, so keep the model's own top-level settings
  above it:

```toml
min_edge = 0.02            # the model's sportsbook settings stay above the table

[polymarket]
bankroll = 1000.0          # paper bankroll in $ before settled paper P&L
kelly_fraction = 0.25
max_trade_fraction = 0.02          # one trade's cost <= 2% of bankroll
max_week_exposure_fraction = 0.10  # open cost in one NFL week <= 10%
min_edge = 0.03            # $ per $1 contract, after the taker fee
max_spread = 0.03          # best ask - best bid
min_depth = 100            # contracts resting at the price we would take
daily_loss_limit_fraction = 0.05   # settled paper loss today >= 5%: no new trades
taker_fee_coefficient = 0.0695     # API taker fee coefficient
require_consensus = true   # no paper trade without the sportsbook consensus moneyline
```

`require_consensus` matters. When nflverse has no consensus line for a game,
the forecast's basis is "team ratings only": it is not anchored to the market,
and the consensus column can't be checked. Those games are always PASS.

### How the markets work (checked against live data, 2026-12-01)

* One event per game (`nfl-jax-chi-2026-12-06`, tagged `nfl-week-13`), with one
  moneyline market (`aec-nfl-jax-chi-2026-12-06`). The market is a single
  instrument: **LONG = the away team**. Buying the home team means selling the
  instrument at the best bid, at a cost of `1 - bid` per contract.
* A team contract pays $1 for a win, **$0.50 for a tie**, $0 for a loss. If a
  game is postponed more than 48 h, the market settles at the "last fair market
  price" instead. `settle` uses the exchange's settlement value and flags any
  disagreement with the nflverse result.
* Prices move in $0.0025 steps. The depth check uses the order book
  (`/book`): the BBO endpoint's `bidDepth`/`askDepth` count price *levels*,
  not contracts.
* API taker fee: `0.0695 x contracts x p x (1 - p)`, rounded to the cent with
  banker's rounding. Makers pay no fee. The 70% API taker rebate (through
  2026-12-31, paid weekly) is ignored in the edge math.
* **Fee coefficient not confirmed.** Every NFL game market lists `feeCoefficient: 0.11`
  in `/events`. docs.polymarket.us/fees gives 0.0695 as the flat API taker coefficient,
  and 0.11 as the app's tier-1 taker coefficient.
  * The difference is about 1 cent per contract per taker trade at p = 0.5.
  * `paper`, `live` (plan and live) and `move-scan` print a `FEE UNCONFIRMED` line
    whenever the listed value differs from `taker_fee_coefficient`.
  * Paper and live runs record the listed values. Live intents and preview mismatches
    record every fee field of the order preview (`preview_fees`), so the first real
    order shows what is charged.
  * Live edges assume a 0 maker fee, and each preview must confirm that, or the order is
    aborted.
* Team codes match the repo's except the Rams (`lar` becomes `LA`). A game is
  used only if away, home and kickoff (within 90 min) all match. Everything else
  is listed under "Not matched / not used" and logged as `unmatched`.
* Rate limit: documented as 25 requests/s per IP, but measured on 2026-12-01
  (one IP, no keys) `/book` refused requests (429, Cloudflare) above about **20 a
  minute**, while `/events` took 2 a second for a minute without a refusal.
  A `paper` run makes 1 events call plus 1
  book call per game. The SDK retries 429/5xx. If a book request still fails,
  that game is listed as not evaluated. If the events request fails, nothing
  is recorded.

### How to read the `paper` table

| Column | Meaning |
|---|---|
| Side | The team with the larger edge, which is the side a trade would buy |
| Model prob | Model `P(win) + 0.5 P(tie)`: the contract's expected payout |
| Book consensus | No-vig probability from the nflverse consensus moneyline. A US moneyline refunds ties, so this is `P(win \| no tie)` |
| Polymarket | Price to buy that team now: the best ask for the away team, `1 - best bid` for the home team |
| Edge | Model prob − price − taker fee, in $ per $1 contract. **`*`** = the sportsbook consensus alone shows this edge too |
| Suggested size | Contracts @ price = cost (price + rounded fee): 0.25 Kelly, capped at 2% of bankroll per trade, the weekly 10% room (best edges first) and the contracts resting at that price |
| Action | `PAPER BUY <team>` or `PASS (reasons)` |

Read the `*` and the consensus column first. The model is anchored to the
sportsbook consensus and has **no demonstrated edge over the closing
moneyline**. An "edge" that the consensus also shows is a disagreement between
sportsbooks and Polymarket, not evidence of model skill, and it often closes by
kickoff. Paper fills are optimistic: the limit order at the best price is
assumed to fill at once, in full, up to the contracts resting there, paying
the taker fee.

### `settle` output and the ledger

* **`logs/polymarket_paper.jsonl`** is append-only and hash-chained, and is
  checked by `python run.py verify-log`. It is separate from OL1-paper's
  `logs/paper_forecasts.jsonl`. Record kinds:
  * `run`: forecast provenance and settings
  * `evaluation`: one per matched game per run, traded or passed, with the book, prices and reasons
  * `unmatched`
  * `settlement`: exchange value plus the game result
* A market already held is not traded again. The bankroll is the configured
  bankroll plus settled paper P&L.
* `settle` reports, over settled trades:
  * P&L
  * ROI (P&L / cost including fees)
  * hit rate (ties excluded)
* It also scores every evaluated game, traded or not, using its last
  evaluation before kickoff:
  * Brier score (away side; lower is better) for the model, the Polymarket mid
    and the sportsbook consensus
  * a calibration table (probability bins: mean forecast vs observed)
* With fewer than 50 scored games it says the numbers are noise. Treat them
  that way.

### Recording in-game prices (`python -m polymarket.run record`)

Read-only data collection for a later in-game study: no model, no decisions, no
orders. For each game it records from 30 min before kickoff until the market
stops trading (at most 4.5 h after kickoff):

* **Best bid/ask and market status every 2 s** for every game at once: one
  `/events` request per NFL week returns them all. Written when they change, and
  at least once a minute.
* **The order book** (contracts at the best prices plus 5 levels a side), one
  `/book` request every 4 s rotating over the games in progress. With 8 games
  live, each game's depth is refreshed about every 32 s. This is set by the
  `/book` rate limit above. The SDK's market websocket would be faster but needs
  API keys.
* Failed requests are written as `error` rows and the loop backs off. The SDK's
  own retries are off.

```bash
python -m polymarket.run record                  # games in the next 24 h; waits between them, then exits
python -m polymarket.run record --week 13 --game 2026_13_KC_LA
python -m polymarket.run record --week 13 --start-now --max-minutes 3 --out /tmp/t --log /tmp/t.jsonl   # trial
python -m polymarket.run ticks                   # list recorded files, check their hashes
```

Files:
* `ticks/<run_id>/<game_id>.jsonl.gz`: one JSON row per line, times UTC with
  milliseconds, prices for LONG = the away team. Row kinds: `top`, `book`, `error`
  (see the `polymarket/record.py` docstring).
* `logs/polymarket_ticks.jsonl`: hash-chained, one `tick_file` record per
  finished file with its SHA-256, row counts, errors, largest gap and why it
  ended. `python run.py verify-log` checks the chain **and** re-hashes every file.
* A crash leaves a raw `.jsonl`. The next start finishes it and records it as
  incomplete.

Matching never guesses: a market is recorded only when away team, home team and
start time (within 90 min) match exactly one nflverse schedule row, which
supplies the `game_id`. Game state (score, clock, down) is not recorded live.
nflverse play-by-play has each play's wall-clock time (`time_of_day`), so the
prices can be lined up with plays after the game.

Run it on a schedule with the commands in [Quick start](../README.md#quick-start-copy-paste-commands-windows-powershell),
step 2 (not installed for you). The task starts daily at 08:00 local, records
everything kicking off in the next 24 h, and exits; output goes to
`logs/record_task.log` (gitignored). `-MultipleInstances IgnoreNew` stops two
recorders from running at once, and `-StartWhenAvailable` runs a missed start as
soon as the PC is back on. The computer must stay awake through the games.

### PM-MOVE paper strategy (`move-forecast`, `move-scan`, `move-exit`, `move-settle`)

**Paper only.** It reads public prices and never places, previews or cancels an order.
Protocol, pre-registered: [EXPERIMENTS.md, PM-MOVE](EXPERIMENTS.md#pm-move-early-polymarket-line-toward-the-model-closed-before-kickoff-protocol-written-2026-12-03-before-any-pm-move-run).
84–168 h before kickoff, compare the model's ratings-only own line with the line implied by
the Polymarket mid. If they differ by at least 4 points, take the model's side (1 contract),
then sell at the best bid 30 min before kickoff. Two entries are scored side by side: a
maker bid at the best bid, filled only if the price later trades through it, and a taker
buy at the ask plus fee. A random-side baseline takes the same games.

```powershell
python -m polymarket.run move-forecast --dry-run # which weeks need a forecast with own_line; runs nothing
python -m polymarket.run move-scan --dry-run     # signal table for games in the window; records nothing
python -m polymarket.run move-scan               # records observations, entries and maker fills
python -m polymarket.run move-exit               # closes positions due now (waits up to 110 min for the next ones)
python -m polymarket.run move-settle             # mean P&L per variant, 95% CI, fill rate, baseline, decision
```

* **Needs a forecast run with `own_line`.** Forecast runs record it from 2026-12-03 on.
  The scheduled task runs `move-forecast` first. That records
  `python run.py forecast --season S --week W` for any week with a game whose window is
  open or opens within 24 h and that lacks a usable recorded forecast.
  * It is free (nflverse only) and runs only from committed code.
  * It defers while an exit is due within 30 min.
  * Each check that finds such a game is recorded as a `prep` record.

  A game still lacking a forecast at scan time is listed as "not evaluated", never
  guessed.
* **Fees:** P&L is recorded and reported under the protocol's 0.0695 and under the
  market's listed `feeCoefficient` (0.11) until an order preview confirms which applies.
  See the fee note above and the PM-MOVE amendment in EXPERIMENTS.md.
* **Dry-run-only options:**
  * `move-scan --week N --all` evaluates every upcoming game of the week, also outside the window.
  * `--forecast-dir DIR` reads a scratch forecast folder.
  * `move-exit --game ID` previews an exit now, for both sides, with no position.
* **Scheduled** as `nfl-move` (`tools/move_task.cmd`), every 2 hours at :30 past, from the
  main checkout: `move-forecast`, `move-scan`, then `move-exit --started <task start>` (its
  wait ends 110 min after the task started). Output goes to `logs/move_task.log` (gitignored).
* **Pacing:** one `/events` request per NFL week, and at most one `/bbo` request every 3.5 s.
* **Log:** `logs/polymarket_move.jsonl` (hash-chained; `verify-log` checks it).

### Live trading (real money: `python -m polymarket.run live --mode live`)

**Real orders with real money.** Run by hand only; nothing schedules it. The
model has **no demonstrated edge** over the market (OL1 failed; every paper
run so far passed), so treat live mode as a small, capped experiment.

**One-time setup.** Create API keys in your Polymarket US account and put them
in `.env` in the repo folder (gitignored; never committed, printed or logged):

```
POLYMARKET_KEY_ID=...
POLYMARKET_PRIVATE_KEY=...      # the base64 Ed25519 private key
```

**Each time** (after `python run.py forecast --week N`):

```powershell
python -m polymarket.run live --week 14                 # plan: shows the orders, sends nothing (no keys needed)
python -m polymarket.run live --week 14 --mode live     # REAL ORDERS, after every gate below
python -m polymarket.run live-cancel                    # cancel all of your resting live orders now
python -m polymarket.run settle                         # fills, settlements; paper and live side by side
```

**The orders**
* Limit, **post-only**: each order joins the best bid of the team it buys, so it
  never takes liquidity and pays the maker fee (0; the taker fee does not apply).
  It may fill partly or not at all.
* Each order expires on the exchange `live_cancel_minutes_before_kickoff` (30)
  minutes before kickoff, and every live run also cancels any of your orders
  still resting inside that window.
* `orders.preview` runs right before every order. The order is aborted if the
  previewed market, side, price, quantity, time in force or expiry differ from
  the request, or if the previewed maker fee is not 0 (or is not reported).
* **Away team only for now.** Buying the home team is a `BUY_SHORT` order, and the
  price convention for short orders has not been checked against a real order.
  Home-side edges are listed as passed until that is verified (`SHORT_SIDE_VERIFIED`
  in `polymarket/live.py`, a reviewed code change).
* **No double orders.** The API has no client order ID, so each order gets a
  deterministic key (season, week, game, side) that is written to the ledger
  *before* the order is sent. A key is never sent twice. A failed send is never
  retried: the next run checks the exchange's open orders and positions first.
  A market where the exchange shows any order or position is not traded again.

**Gates for `--mode live`, in order**: no `KILL` file; no loss-limit lockout; API
keys present; `verify-log` passes; reconciliation with the exchange; buying
power covers the total; then the full order list and total $ at risk, and you
must type the exact phrase shown (for example `PLACE 2 ORDERS $3.40`).

**Limits** (`[polymarket]` in `settings.toml`; the ceilings below are code, so
settings can only lower them):

```toml
[polymarket]
live_bankroll = 100.0                  # $, separate from the paper bankroll (ceiling 100)
live_kelly_fraction = 0.25             # ceiling 0.25
live_max_trade_fraction = 0.02         # one order <= 2% of the bankroll (ceiling)
live_max_week_exposure_fraction = 0.10 # open exposure per NFL week <= 10% (ceiling)
live_daily_loss_limit_fraction = 0.05  # settled loss in the last 24 h >= 5%: lockout (ceiling)
live_weekly_loss_limit_fraction = 0.10 # settled loss in the last 7 days >= 10%: lockout (ceiling)
live_max_orders_per_run = 5            # ceiling 5
live_cancel_minutes_before_kickoff = 30   # at least 5
```

* **Lockout:** when a loss limit is reached, every new order is refused until
  you review and run `python -m polymarket.run live-reset` (type `RESET LOCKOUT`).
  The same losses do not lock again; a new loss over the limit does.
* **Kill switch:** create a file named `KILL` in the repo folder
  (`New-Item KILL`) to stop all new orders, including in the middle of a run.
  Delete it to trade again. It is gitignored.

**Ledger:** `logs/polymarket_live.jsonl`, hash-chained and checked by
`verify-log`. It records every intent, preview problem, order, fill (including
partial fills), cancel, reconciliation, error, lockout and settlement. Paper
trades stay in `logs/polymarket_paper.jsonl`; `settle` reports both side by side.

Bet only what you can afford to lose.
