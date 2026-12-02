# NFL betting model: Polymarket US

Forecasts every NFL game and trades the game-winner markets on **Polymarket US**,
the CFTC-regulated exchange:

* **Paper trading** (`python -m polymarket.run paper`): compares each forecast with
  the live Polymarket price, after fees, and records every decision, traded or not.
* **Live trading** (`python -m polymarket.run live --mode live`): real-money,
  post-only limit orders, run by hand only, behind hard limits, a kill switch and a
  typed confirmation. See [Live trading](#live-trading-real-money-python--m-polymarketrun-live---mode-live).
* **In-game price recording** (`python -m polymarket.run record`): each game's
  Polymarket prices from 30 minutes before kickoff to the end, for later study.
* **Settlement** (`python -m polymarket.run settle`): paper and live results side
  by side.

The model has **no demonstrated edge** over the market: its probability is anchored
to the sportsbook consensus, and every strategy search so far has failed out of
sample (docs/EXPERIMENTS.md, OL1 and PM-ROI). Treat live trading as a small, capped
experiment.

The forecasts come from the sportsbook pricing engine this project started as,
which still works on its own. It prices NFL spreads, moneylines and totals,
compares them with sportsbook prices, and returns **BET / NO BET with the
evidence**: verified facts with their sources and timestamps, assumptions, missing
information, EV at the actual price, and how EV changes if the model is wrong.
Every prediction, including passes, is logged before kickoff and graded afterwards.

## Setup

```bash
pip install -r requirements.txt       # requires Python 3.11+ (uses tomllib)
python -m unittest discover tests     # regression tests
```

## Quick start: copy-paste commands (Windows PowerShell)

Run everything from the repo folder (in VS Code: Terminal → New Terminal). None of these
commands spend Odds API credits. Only the optional live step at the end places real
Polymarket orders, and only with `--mode live` and your typed confirmation.

**1. Once, to set up**

```powershell
python -m pip install -r requirements.txt     # Python 3.11+
python -m unittest discover tests             # should end with "OK"
python run.py verify-log                      # every line should say OK
```

**2. Once, to record every game automatically** (a daily 08:00 task; it records the games
kicking off in the next 24 h, then exits; see [Recording in-game prices](#recording-in-game-prices-python--m-polymarketrun-record))

```powershell
$action   = New-ScheduledTaskAction -Execute "$PWD\tools\record_task.cmd"
$trigger  = New-ScheduledTaskTrigger -Daily -At 8:00am
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Hours 23)
Register-ScheduledTask -TaskName "nfl-record" -Action $action -Trigger $trigger -Settings $settings
```

Check, test or remove it:

```powershell
Get-ScheduledTask -TaskName "nfl-record"                       # State: Ready (or Running on game days)
Start-ScheduledTask -TaskName "nfl-record"                     # run it now (exits at once if no game is within 24 h)
Get-Content logs\record_task.log -Tail 30                      # what the last run did
Unregister-ScheduledTask -TaskName "nfl-record" -Confirm:$false   # remove it
```

The PC must be on and signed in, and set not to sleep during games ("Sleep: Never" while
plugged in). `-WakeToRun` wakes it for the 08:00 start only.

**3. Each week, after Monday night's game** (replace `14` with the coming week)

```powershell
python run.py forecast --week 14                       # game forecasts (free); records them
python -m polymarket.run paper --week 14 --dry-run     # Polymarket decisions; records nothing
python -m polymarket.run paper --week 14               # same, recorded to the paper ledger
```

A forecast is recorded only when the code under `nflmodel/` and `run.py` is committed.
nflverse posts the consensus lines a few days before the games. Until then the forecasts
say "team ratings only" and every Polymarket decision is PASS.

**4. On game days, without the scheduled task** (leave the terminal open until it exits)

```powershell
python -m polymarket.run record                                  # every game in the next 24 h
python -m polymarket.run record --week 14 --game 2026_14_MIN_NE  # one game
```

Stop it at any time with Ctrl+C. Files written so far are kept and marked incomplete.

**5. After the games**

```powershell
python -m polymarket.run settle      # settle paper trades: P&L, ROI, Brier, calibration
python -m polymarket.run ticks       # recorded games: rows, errors, gaps, hashes
python run.py verify-log             # all logs and tick files intact
git add logs snapshots reports; if (Test-Path ticks) { git add ticks }
git commit -m "Record week 14 forecasts, paper trades and in-game prices"
```

Commit on a working branch (`git branch --show-current`), never on `main`.

**Optional: live trading (real money, by hand only).** See
[Live trading](#live-trading-real-money-python--m-polymarketrun-live---mode-live) first.

```powershell
python -m polymarket.run live --week 14                 # plan: what would be sent; sends nothing
python -m polymarket.run live --week 14 --mode live     # real orders after every check and your typed confirmation
New-Item KILL                                           # emergency stop for new orders (delete KILL to resume)
python -m polymarket.run live-cancel                    # cancel all resting live orders
```

## Weekly workflow (all commands)

```bash
python run.py check-live              # is the live odds feed configured and usable? (writes nothing)
python run.py collect                 # snapshot quotes + injury reports (run on a schedule)
python run.py predict                 # GAME FORECASTS + BETTING OPPORTUNITIES for the upcoming week; records both
python run.py forecast                # game forecasts only, from nflverse consensus lines (no odds requests, free)
python run.py recommend               # compact table for the next game day
python run.py place --forecast ID --stake 1   # record a wager you actually placed
python run.py coverage --season 2026 --weeks 5-8   # which slate games have horizon-eligible forecasts
python run.py grade --season 2026 --weeks 5-8      # forecasts, recommendations and wagers, graded separately
python run.py verify-log              # integrity check of all hash-chained logs
python -m polymarket.run paper        # Polymarket US paper decisions for this week (see below)
python -m polymarket.run settle       # settle paper and live trades; side by side, plus Brier and calibration
python -m polymarket.run live         # live order plan (sends nothing); --mode live = REAL ORDERS, by hand only
python -m polymarket.run live-cancel  # cancel all resting live orders; live-reset clears a loss-limit lockout
python -m polymarket.run record       # record in-game Polymarket prices for games in the next 24 h (read-only)
python -m polymarket.run ticks        # list recorded in-game price files, check their hashes
python run.py validate                # out-of-sample validation (about 6 minutes)
python run.py compare-models          # legacy vs model vs market-only probabilities, dev seasons
python run.py validate-forecasts      # out-of-sample check of forecasts and their intervals (dev seasons)
python run.py simulate-intervals      # known-truth simulation of the probability intervals (~45 min)
python run.py clv-backtest            # opening lines vs close and CLV (needs data/historical_lines.*; see below)
python run.py experiment --group G5   # pre-registered experiments G1-G6 (docs/EXPERIMENTS.md)
# predict / forecast / recommend take --uncertainty fast (default, 100 replicates, cached) | deep (1000) | off
```

**Latest report: [reports/LATEST.md](reports/LATEST.md).** Old pick files are kept in
`picks/archive/` and are not current.

Every report starts with three sections:
* **Actionable recommendations**: only sides meeting *every* requirement. Often empty;
  that is a valid result.
* **Watchlist (conditional, NOT recommendations)**: the closest candidates, why
  each fails, and the worst price at the *same line* that would clear the
  threshold *if the probability estimate stays the same*. A later quote at that
  price still needs a fresh run.
* **Why these decisions**: each side is categorised as negative estimated value,
  small positive value below threshold, blocked by rule, or insufficient
  information. Then come the overlapping reasons, a sequential filter funnel and
  the EV distribution by market.

`predict` writes `reports/<season>_week<NN>.md`, with one section per game:

* **Verified facts**: kickoff, stadium, roof, rest, projected starting QBs, the
  official injury report (or that game statuses are not issued yet), each tagged
  with its source and retrieval time.
* **Model estimate**: market line, the model's own line, the calibrated fair
  line, the home win probability (the same final probability as the moneyline
  rows, next to the raw market), and the inputs that moved the model's line most.
* **Per market and side**: best price found, implied (break-even) probability, and
  three separately labelled probabilities: the **raw market** (no-vig, without the
  priced book), the **calibrated market-only** probability, and the **final**
  probability used for EV. Then EV, EV if the line is 0.5 pt worse, EV at the raw
  market, and the status.
* **Decisions** with reasons, minimum acceptable price, sensitivity, and why the
  bet could be wrong.
* **Assumptions** and **missing or stale information**, listed separately.

## Game forecasts and their uncertainty (details: docs/UNCERTAINTY.md)

Every report now has two separate parts:
* **GAME FORECASTS.** These cover every game with enough data, whether or not there is a bet:
  * the predicted winner, and each team's win and tie probability
  * the projected home-minus-away margin and the projected total
  * the basis (market-informed, or team ratings only), data times, model version and missing inputs
* **BETTING OPPORTUNITIES.** For each market, the best side's book, line and odds, then:
  * P(win), P(push) and P(lose)
  * EV, with an EV range
  * the existing decision and its reasons

A team can be the predicted winner while every bet on its game is NO BET.

Two kinds of interval, computed separately:
* **Win probability ± interval.** This shows how much the *estimated* probability moves
  when the model is refit on re-weighted history. The method is a season-blocked
  Bayesian bootstrap of the whole fit, including calibration. Ratings and market
  quotes are held fixed, so the interval is conditional on the market snapshot.
  * A 90% interval is **not** a 90% chance of winning.
  * It is narrow (about ±1 point) because the forecast stays close to the market.
* **Margin / total prediction interval.** The range of the actual final score,
  from the full predictive distribution (game-to-game variation and key numbers
  such as 3 and 7). Out of sample, 90% intervals contained the actual margin in
  91.2–91.4% of games and the actual total in 90.5–91.1%.

**EV range.** Each replicate re-prices the side at the same fixed price and
reference, using its own joint win/push probabilities.
* The range does not change any decision.
* An experimental rule that also requires the EV lower bound to be above 0
  (`experimental_ev_lower_bound_rule`) is **off** by default.

Validation results:
* **Win probability:** the forecast scores the same as the closing moneyline
  (Brier difference −0.0002; the CI includes 0 in development and in the holdout).

Runtime and caching:
* **Fast run:** 100 replicates, about 40 s on 7 cores the first time; then cached
  per training cutoff in `data/cache/uncertainty/`.
* **`--uncertainty deep`:** 1,000 replicates.

## Your inputs (all optional)

Every row names its game by `game_id` and `kickoff_utc`, never by team names.
`python run.py templates` writes those rows for the next week into `templates/`.
Rows for unknown games, or whose kickoff doesn't match the schedule (for
example a rescheduled game), are rejected and listed in the output.

| file | use |
|---|---|
| `odds_manual.csv` | quotes from your sportsbook apps, with `odds_time_utc` (ISO-8601 UTC) |
| `qb_overrides.csv` | a starting QB you have confirmed for one game, with `confirmed_utc` |
| `weather_manual.csv` | wind/temperature forecast with `forecast_utc`; required to bet an outdoor total |
| `.env` file or `ODDS_API_KEY` env var | your the-odds-api.com key: every US book with per-book update times. Put `ODDS_API_KEY=...` in `.env` (gitignored, never commit it); `python run.py check-live` verifies it and prints remaining credits |
| `odds_api_regions` setting | regions per request (default `us`). Each request costs 3 credits per region (h2h, spreads, totals), so one `predict` or `check-live` costs 3 credits on the default |
| `settings.toml` | overrides for `nflmodel/config.py`, e.g. `max_odds_age_minutes = 20` |

Bookmaker quotes are validated **before** the best price is chosen. A quote is
rejected if:
* its timestamp is missing, naive (no timezone) or in the future
* it is older than `max_odds_age_minutes` (default 30)
* it was quoted at or after kickoff, or the run itself is at or after kickoff
* its price, line or market/side is invalid

Games that have started are skipped.

**Market reference.** The market's probability for each bet is built from the
validated quotes in four steps:
1. **Pairing.** Each book's two sides must be at the same line and quoted within
   5 minutes of each other.
2. **Vig removal.** Proportional: the two sides are scaled to sum to 100%.
3. **Different lines.** Each book's probability at its own line is converted
   into an implied mean margin or total using the key-number outcome
   distribution, so +3 and +3.5 quotes become comparable.
4. **Median across books.** The reference is the median, and the evaluated
   book is left out of its own reference.

At least `min_reference_books` (default 2) *other* books are needed. Otherwise
the bet can only be "BET IF PRICE AVAILABLE", and the untimed nflverse
consensus is used as a fallback. `--now 2026-10-11T15:00:00Z` replays a run
at a fixed time; such runs, and runs from uncommitted code, write to `reports/dev/`
and are never logged.

**Completion check.** When predictions finish, **all** quotes are revalidated:
the selected offers and every quote inside each market reference, on both
sides of each pair.
* If any quote has expired, the slate is re-priced from the quotes still valid.
  References are rebuilt with the same pairing and leave-one-book-out rules,
  and probabilities, EV, sensitivity, decisions and stakes are recomputed, up
  to 2 times.
* If fewer than `min_reference_books` other books remain, the bet becomes
  "BET IF PRICE AVAILABLE" with the reason stated.
* A final safeguard downgrades any executable bet whose selected or reference
  quote is still stale, and drops games that have kicked off. If re-pricing
  can't settle, the result is conservative, never a stale-reference BET.
* The report, recorded forecasts and snapshot use the final pricing. The
  snapshot also keeps `references_at_collection.csv` for audit.

## Weather

* **Not a model input.** Wind and temperature are not features: observed
  game-time weather was removed because it is postgame knowledge, and no
  historical forecasts exist to train on.
* **What a forecast does.** A valid row in `weather_manual.csv` only permits
  betting the total of an outdoor or unknown-roof game. The model's total is
  identical with or without it.
* **Validation.** Forecasts are checked against the decision time and kickoff
  (issued at most `weather_max_age_minutes` = 12 h earlier; valid-for time
  within 3 h of kickoff; wind ≥ 0; plausible temperature).
* **Archive.** Accepted forecasts are archived in `logs/weather_forecasts.jsonl`
  with issue time, retrieval time, valid-for time, kickoff and source. A future
  weather feature can then be evaluated on forecasts that really existed before
  each game.

## Data sources

All from the [nflverse](https://github.com/nflverse) project. Each run records
URL, retrieval time and server Last-Modified in `data/sources.json` and in the report.

| data | used for | limits |
|---|---|---|
| schedule/results (`games.csv`) | scores, consensus closing lines, rest, roof, projected starting QBs | lines have no per-book timestamp; projected QBs are not official |
| play-by-play | EPA, success rate, QB EPA per dropback | updated nightly |
| injury reports | game status and practice participation | game statuses usually appear Friday (Wednesday for Thursday games) |

Not available here, so reported as missing instead of guessed: weather forecasts,
travel distance, confirmed inactives, and timestamped book prices unless you supply them.

## How the probability is calculated

1. **Ratings** (`nflmodel/ratings.py`). Games are replayed in date order. Each
   team has opponent-adjusted ratings for points margin, EPA/play, success rate
   and pass EPA (offense and defense), plus pace and points. Only games before
   kickoff are used, and 60% of each rating carries into the next season.
2. **QB change**. Each QB has an opponent-adjusted EPA/dropback rating, shrunk
   toward the measured level of inexperienced QBs. A team's pass ratings already
   reflect its usual QB, so the feature is only *starter rating minus the QB play
   the team ratings reflect*. A team with its usual starter gets about 0, so the
   QB is not counted twice.
3. **Model line** (`nflmodel/model.py`). Ridge regression on those features gives
   the model's own margin and total. A second regression adds the market line.
4. **Market-anchored probability** (`probability_model = "model"`, the default).
   The market reference comes first: the live multi-book reference built without
   the offer's own book, or the untimed nflverse consensus as a labelled fallback.
   It gives an implied mean margin/total. A key-number outcome distribution (3, 7,
   10, ... happen more than a bell curve says) turns that mean into the market's
   probability at the **exact line being priced**, with push chances. This is what
   makes +7.5 vs +7 worth paying for. The model then moves it by
   `sigmoid(logit(market) + c·edge)`:
   * the market's log-odds keep weight 1, with no intercept;
   * `edge` is the blend's margin/total minus the reference line, with the blend
     recomputed at the line built without the priced book;
   * `c` (the value of one point of edge) is fit only on past seasons'
     out-of-sample predictions. It is about 0 for spreads and totals, and about
     0.03 per point for moneylines.
5. **Comparison arms.** `probability_model = "market"` uses the reference alone
   (pure price shopping). `"legacy"` is the previous calibration
   `sigmoid(a + b·logit(market) + c·edge)` with a free intercept and slope; it is
   kept only as a baseline (see "Probability audit" below).
6. **EV** = `p_win × (decimal − 1) − p_lose` at the actual price; pushes return the stake.

## Bet / no-bet rules (`nflmodel/decide.py`)

**NO BET** if any of these hold:
* EV ≤ 2% (`--min-edge`)
* EV ≤ 0 if the true line is 0.5 pt worse (too sensitive)
* the projected starting QB is Out, Doubtful or Questionable, did not practice
  with no status issued yet, or is unknown
* the model's own line is `gap_points` (default 4) or more from the market (unexplained)
* the bet is a total for an outdoor or unknown-roof game with no forecast

There are three passing tiers:
* **BET** (executable): a validated, timestamped book price; a live reference
  built without that book; and nothing left to confirm.
* **BET IF CONFIRMED** (conditional): an executable price, but something must
  be confirmed first. The usual case is a starter whose availability is
  unknown: the injury feed failed, the team's report for the week isn't out,
  or game statuses aren't issued yet. Missing injury data is never read as
  "healthy". A confirmed starter in `qb_overrides.csv` settles it.
* **BET IF PRICE AVAILABLE** (conditional): the price is unverified, either an
  untimed consensus price or no live reference without that book. The report
  gives the worst price that is still +EV.

Stakes are `kelly_fraction` × full Kelly (default 0.25), capped at `max_stake_units` (default 2;
1u = 1% of bankroll). Every report prints the settings it actually used.

**Your sportsbooks.** In `settings.toml`, set `actionable_books = "draftkings,fanduel"`
(Odds API bookmaker keys). Every book still feeds the market references, but a
bet is chosen only among your books. A side whose best price is only at other
books is NO BET ("best price only at books you don't use"). If unset, every book
counts as actionable and the report says so. `check-live` shows each game's lines
and prices across books, marking reference-only books.

## Probability audit (2026-10, details in docs/CHANGES.md §20)

* The legacy calibration moved probabilities 1.5–2.4 points from the market on
  average (development seasons). This did not significantly improve log loss.
* In live use it was applied at the stale consensus line. A 1.5-point line move
  created about 6 points of spurious probability in the regression test.
* The shared model inputs (the blend's market line) included the priced book's
  own quote.
* All three are fixed. On 2015–2021, the corrected model's log loss is not
  significantly different from legacy on any target
  ([reports/probability_models.md](reports/probability_models.md)). Bet counts
  and historical ROI were reported but **not** used to decide.

## Validation (`python run.py validate`, full tables in `reports/validation.md`)

**What is validated, and what isn't:**
* Each season is predicted by a model whose ratings, regressions and
  calibration use only earlier seasons.
* Live forecasts target **kickoff − 60 minutes** (`horizon_minutes`), but the
  only historical market prices available are nflverse **closing** consensus
  lines, which come later than that.
* So model and market are compared at the closing information set, on exactly
  the same games. That is the market's best case.
* Observed weather is not used. Injury reports are not used historically,
  because the feed has no publish times.
* Starters are the actual starters. Inactives are normally public by the
  horizon.
* Nothing is backfilled: `python run.py collect` and every recorded `predict`
  snapshot the inputs available at the time, building horizon-matched history
  from now on.

Latest run, 2015 to week 5 of 2026, 3,082 games scored identically (live
`probability_model = model`):

| target | model Brier | closing market | model − market (95% CI, game bootstrap) |
|---|---|---|---|
| winner | 0.2128 | 0.2127 | +0.0001 (−0.00039 to +0.00049) |
| home covers | 0.2500 | 0.2499 | +0.0001 (−0.00013 to +0.00030) |
| over hits | 0.2501 | 0.2500 | +0.0001 (−0.00022 to +0.00045) |

The model is **not** better than the closing market on any target, and
season-by-season differences go both ways.

**Value of the model's edge.** The live probability is
`sigmoid(logit p_market + c × edge)`, where edge is the model's line minus the
market line. Its 95% CI on `c` (game bootstrap, per walk-forward season):
* **spreads:** includes 0 in **12 of 12** seasons
* **totals:** includes 0 in **12 of 12** seasons
* **moneylines:** includes 0 in **11 of 12** seasons

So the model's disagreement with the closing line is not distinguishable from
no information. (Each season's model uses all earlier seasons, so these
intervals overlap rather than being independent.)

**Historical betting replay.** The replay places one side per market at the
closing consensus price. It applies only the EV, 0.5-point robustness and gap
rules. It cannot apply the live-only rules (quote freshness, the multi-book
reference, starter availability, weather), so these are not live results.

| prices | bets (games) | flat ROI | 95% CI (game-clustered) | max drawdown |
|---|---|---|---|---|
| recorded consensus | 76 (72) | +1.1% | −26.0% to +31.3% | 13.5u |
| standard retail juice (4.76%) | 13 (13) | +23.7% | −41.7% to +93.2% | 3.0u |

With the live calibration the replay almost never bets. Every bet falls in
2015–2021, when the recorded prices carried about **2.4% overround**; from
2023 they carry about **4.7%** and the replay places none. Both ROI intervals
include 0. (The previous report, 1,264 bets, predates the live calibration.)

**Additional data** (`python run.py experiment --group G1..G4`, protocol and
results in `docs/EXPERIMENTS.md`):
* G1 rushing efficiency, G2 neutral-situation pace, G3 snap-weighted player
  availability and G4 offensive-line continuity were each tested against the
  unchanged baseline under a pre-registered protocol.
* None improved out-of-sample probabilities on the 2015–2021 development
  seasons. None was evaluated on the holdout, and none is used live.
* **G5, informed preseason prior.** At a team's first game of a new season, a
  change of starting QB moves the team's rating. It **did not pass**:
  * every log-loss CI includes 0
  * own-line MAE got slightly worse, 10.212 → 10.248
  * the preseason win-total variant (G5a) needs `data/preseason_win_totals.csv` and was not run
* **G6, ratings hyperparameter search.** 13 configurations were tried, and all are
  recorded. The best changed k_margin 0.05, a_eff 0.07, carry 0.70, qb_shrink 100
  and qb_decay 0.985. It **did not pass**:
  * own-line MAE 10.212 → 10.183
  * log loss −0.00048 (winner), −0.00022 (home covers), −0.00031 (over), with
    every CI including 0
  * picking the best of 13 configurations on these same seasons favors it
* No holdout runs for G5 or G6. Both remain available as ratings parameters,
  0 / current by default, through `experiment --group`; neither is live.

## Spreads: calibration, opening lines and closing-line value

**Calibration diagnosis** (`reports/spread_calibration_diagnosis.md`, read-only).
The legacy calibration `sigmoid(a + b·logit p + c·edge)` is kept only as a baseline:
* **Fitted values** on the inner out-of-sample rows: b = 0.36 (95% CI −0.50 to
  +1.19) and c ≈ 0 (−0.055 to +0.047).
* **What drives its "edges".** On the 2026 week 5 slate, its shifts from the
  no-vig price average 0.95 points. Of that:
  * the market remapping (a, b) contributes up to 2.35 points
  * the model (c × edge) contributes 0.02 points
* **The live calibration** keeps a = 0, b = 1 and fits only c. It moves cover
  probabilities by at most 0.12 points on that slate.
* **Head to head:** on home covers, development seasons, the two calibrations are
  indistinguishable (log loss difference +0.0003, 95% CI −0.0024 to +0.0028).

**Opening lines and CLV** (`python run.py clv-backtest`). nflverse has closing lines only.
* **What to supply:** a historical open/close file such as the AusSportsBetting
  NFL spreadsheet, saved as `data/historical_lines.csv`, or as `.xlsx` with
  `pip install openpyxl`.
* **How it's read:**
  * columns are inferred, or set by `data/historical_lines.mapping.json`
  * teams are mapped per season, and decimal odds are detected
  * the line sign is checked against nflverse
  * unmatched rows are listed
* **What it reports:**
  * whether the closing line moves toward the model (the slope of close − open
    on model − open, with a CI)
  * the result of betting at the open when EV exceeds `min_edge`: CLV in
    points and in no-vig probability, plus ROI at the opening price and at −110
* **Result, development seasons 2015–2021** (AusSportsBetting file; 1,889 games,
  all matched; `reports/clv_backtest.md`):
  * **The close moves toward the model.** Regressing close − open on own line − open
    gives a slope of **0.17 (95% CI 0.14 to 0.21)**, so about a sixth of the model's
    disagreement with the opener is gone by kickoff.
  * **It survives removing QB hindsight.** The backtest uses the actual starter, which
    may not be known at the open. On games where both teams started their usual QB
    (622), the slope is still 0.15 (0.09 to 0.21).
  * **Large disagreements move most.** When the model and the opener differed by 3+
    points (118 of those games), the line moved 0.61 points toward the model on
    average: toward it 51% of the time, away 26%.
  * **The live rule bets almost never.** "Bet at the open when EV > 2%" placed only
    6 bets (6-0; CLV +0.58 pts, CI −0.50 to +1.67). The live calibration `c` is fit
    against CLOSING lines and is about 0, so it gives the model almost no weight
    at the open. Six bets show nothing either way.
  * **Tested as a betting rule: OL1** (`python run.py open-line`, pre-registered in
    docs/EXPERIMENTS.md). Bet the opener toward the model when the two differ by
    T points or more.
    * **Fails on development seasons.** At the chosen T = 4 (237 bets), ROI is
      +4.8% at −110 (95% CI −6.9% to +16.5%) and +7.2% at −105 (−4.8% to +19.1%).
    * **The movement is real but too small.** Realized CLV was +0.92 points
      (+0.65 to +1.17). That predicts a 53.2% cover rate; the actual was 55.0%,
      against 52.4% needed at −110.
    * No holdout run; nothing changes live.

**Early decision horizon** (live). Forecasts issued between `early_horizon_max_hours`
(168) and `early_horizon_min_hours` (84) before kickoff are tagged `early`.
* For a Sunday game, that window runs from roughly Sunday night to Wednesday.
* Kickoff − 60 forecasts are tagged `kickoff-60`.
* Both are recorded, and `grade` evaluates each window separately.

**CLV in `grade`.** For each selected forecast, at both horizons, and for each
wager, `grade` reports CLV against the last valid pre-kickoff market reference.
* That reference is rebuilt from the latest snapshot of validated quotes before
  kickoff, using at least `min_reference_books` books.
* It reports points and no-vig probability, with game-clustered 95% CIs.
* It needs `collect` runs with live quotes, scheduled below.

### Collecting quotes on a schedule (not installed for you)

CLV, the early horizon and OL1-paper all need snapshots from Sunday night until kickoff.
* **Cost:** every `collect` makes one Odds API request for all upcoming games, costing
  3 credits with region `us`.
* **Check your plan:** `python run.py quota` shows the credits used and remaining. It
  calls the free `/sports` endpoint, so it spends 0 credits. It also shows the monthly
  usage of each schedule.

On the **500-credit plan** (in season, about 4.3 weeks a month):

| schedule | credits / month | fits 500? |
|---|---|---|
| every 4 h | ~546 | no |
| every 6 h | ~364 | yes, leaving ~136 (about 45 `predict` / `check-live` requests) |
| every 6 h + hourly on game days | ~754 | no |
| every 8 h | ~273 | yes |

**Recommended:** every 6 hours (00:00, 06:00, 12:00, 18:00 local). One request covers
every game in the next 7 days, so this captures:
* each game's early window (84–168 h before kickoff) four times a day
* the last pre-kickoff reference within 6 hours of kickoff

Windows (Task Scheduler), from the repo folder:

```powershell
schtasks /Create /TN "nfl-collect" /SC HOURLY /MO 6 /ST 00:00 `
  /TR "cmd /c cd /d \"C:\path\to\nfl-betting-model\" && python run.py collect >> logs\collect_task.log 2>&1"
schtasks /Query /TN "nfl-collect"     # check;  schtasks /Delete /TN "nfl-collect" /F  to remove
```

macOS / Linux (cron, `crontab -e`):

```
0 */6 * * *  cd /path/to/nfl-betting-model && python run.py collect >> logs/collect_task.log 2>&1
```

### OL1-paper (prospective, no stakes)

When a `collect` run finds a game 84–168 h before kickoff where the ratings-only own
line differs from the multi-book reference by **4 or more points**, it records an
`OL1-paper` forecast in `logs/paper_forecasts.jsonl`. Each record has the real quote
timestamps and the best price across books.
* **Independent of live decisions:** it never changes a BET / NO BET, and the live
  rules, including `gap_points`, never suppress it.
* **Graded in `grade`, section 5:** only the earliest forecast per game counts, scored
  on CLV against the last valid pre-kickoff reference (no-vig probability and points),
  with a running 95% CI.
* **Decision rule** (pre-registered in docs/EXPERIMENTS.md), with formal looks at 50 and
  100 graded forecasts:
  * CI above 0 at a look: small real stakes may be considered, only at −105 or better
  * CI including 0 at 100: retire OL1

## Coverage of an explicit slate

`python run.py coverage` (and the first section of `grade`) compares the forecast
history with **every scheduled game** in a slate.
* Choose the slate with `--season` plus `--weeks 5` or `--weeks 5-8`, or with
  `--from YYYY-MM-DD --to YYYY-MM-DD`; choose markets with
  `--markets spread,ml,total`.
* Each game gets exactly one status:
  * eligible: a run was issued inside the horizon window
  * forecasts exist, none qualify: with the reason
  * no forecast recorded
  * window not closed: not counted as missed
  * unknown kickoff
* Percentages use a stated denominator: the games whose window has closed.
* Within eligible games, the report lists markets with no forecast or no market
  reference.
* It works with an empty history, writes nothing, and never creates or backfills
  forecasts. `--list` prints every game's status.

## Forecast history, snapshots and the bet ledger

* **`logs/forecasts.jsonl`**: every side of every market priced by a live run
  from committed code, recorded before kickoff. Passes are included, and each
  record carries its tier: executable, conditional or pass. The file is
  append-only and hash-chained, so `python run.py verify-log` detects any edit,
  deletion or reordering.
* **`snapshots/<run_id>/`**: the exact inputs of each recorded run: schedule
  rows, raw/rejected/valid quotes, references, predictions, the injury file,
  source timestamps and your input files, plus a manifest of hashes.
* **`logs/ledger.jsonl`**: only wagers you actually placed, recorded with
  `python run.py place --forecast <id> --stake <units> [--price ...]`. The id
  is printed by `predict`. `void` records cancellations.
* **`python run.py grade`** reports three things separately:
  1. forecast quality at the horizon. Only forecasts **issued** inside
     `[kickoff − horizon − tolerance, kickoff − horizon]` count (default 75–60
     min). Issued means the later of recording and prediction completion, so a
     late-finishing run can't qualify. The latest eligible run is used for all
     of a game's sides (never mixed), and the report lists eligible and
     excluded games with reasons and the actual lead times. Model and market
     are scored on identical rows, by market and model version
  2. hypothetical recommendations by tier (not wagers)
  3. actual wagers: ROI, drawdown and CLV

`logs/predictions.csv` holds the original Oct 7 log; its rows were imported
into the history and flagged `legacy`.

## Polymarket US paper trading (`polymarket/`)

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

Run it on a schedule with the commands in [Quick start](#quick-start-copy-paste-commands-windows-powershell),
step 2 (not installed for you). The task starts daily at 08:00 local, records
everything kicking off in the next 24 h, and exits; output goes to
`logs/record_task.log` (gitignored). `-MultipleInstances IgnoreNew` stops two
recorders from running at once, and `-StartWhenAvailable` runs a missed start as
soon as the PC is back on. The computer must stay awake through the games.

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
