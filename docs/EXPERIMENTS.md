# Feature experiments: protocol (written before any experiment was run)

## Periods
* **Development:** walk-forward test seasons 2015–2021. All comparisons and any
  decision to continue use only these seasons.
* **Holdout:** test seasons 2022–2026 (to date). It is evaluated **once** per
  feature group, and only for groups that pass the development criteria.
  `run.py experiment --holdout` refuses a second holdout run for the same group;
  every run is recorded in the hash-chained `logs/experiments.jsonl`.
* Caveat: earlier work in this repo (before this protocol) looked at 2015–2025
  results, so the holdout is not pristine for the baseline model itself. It is
  fresh for the new feature groups.

## Method
* One feature group at a time is added to the unchanged baseline. Both arms use:
  * identical training rows
  * the same walk-forward fitting and inner calibration
  * the same ridge penalty
* No hyperparameters are tuned for the new features: they use the same
  smoothing (EWMA step, season carry-over) as the existing ratings.
* Seasons without coverage for a group (for example snap counts before 2013)
  get the neutral value 0 in **both** arms' feature tables. The baseline
  ignores the column.

## Metrics
All are computed on identical rows for both arms:
* log loss and Brier of the final (market-anchored) probability for winner,
  home covers and over hits
* the model's own-line MAE, a signal check that does not affect decisions
* a paired, game-level bootstrap 95% CI of the log-loss difference
  (experiment − baseline)
* the number of development seasons where the experiment's log loss is lower

## Acceptance criteria (development)
A group passes only if **all** of these hold:
1. for at least one target, the pooled log-loss difference is < 0 and its 95%
   CI excludes 0
2. for no target is the difference > 0 with a CI excluding 0
3. the improving target improves in at least 5 of the 7 development seasons

A group that passes is evaluated once on the holdout. It becomes a default
feature only if the holdout log-loss difference for the same target is ≤ 0.
Otherwise it stays experimental: available via `--features`, off by default.

## Feature groups

| id | group | source | timing |
|---|---|---|---|
| G1 | separate rushing efficiency (opp.-adjusted rush EPA/play, offense & defense; passing already in the model) | play-by-play | prior games only |
| G2 | neutral-situation pace (seconds per play, Q1–Q3, score within 7) | play-by-play | prior games only |
| G3 | snap-weighted availability: expected snap share (prior 4 games) of players listed Out/Doubtful, non-QB | injury reports + snap counts | the final injury report precedes kickoff by NFL rule, but the feed has **no publish timestamps**; labelled as inferred timing |
| G4 | offensive-line continuity: share of last game's OL snaps taken by the team's top-5 OL of the prior 4 games | snap counts | prior games only |

## Results: development period (2015–2021), run once each at commit `266d256`

Recorded in `logs/experiments.jsonl`. Differences are experiment − baseline
log loss, with a paired game-level bootstrap 95% CI. Negative means the
experiment is better. Own-line MAE is a signal check only.

| group | winner | home covers | over hits | own-line MAE (margin / total) | verdict |
|---|---|---|---|---|---|
| G1 rushing efficiency | −0.00008 (−0.00042, +0.00028), 3/7 | +0.00001 (−0.00021, +0.00023), 5/7 | −0.00000 (−0.00032, +0.00030), 3/7 | 10.212→10.224 / 10.831→10.836 | fail |
| G2 neutral pace | 0 (totals-only group) | 0 | +0.00034 (−0.00021, +0.00090), 4/7 | — / 10.831→10.819 | fail |
| G3 snap-weighted availability | +0.00024 (−0.00033, +0.00085), 2/7 | +0.00003 (−0.00040, +0.00042), 3/7 | +0.00002 (−0.00030, +0.00035), 2/7 | 10.212→10.206 / 10.831→10.837 | fail |
| G4 OL continuity | −0.00001 (−0.00040, +0.00037), 4/7 | +0.00002 (−0.00030, +0.00036), 2/7 | +0.00023 (−0.00055, +0.00107), 3/7 | 10.212→10.209 / 10.831→10.834 | fail |

No group meets the criteria, so **no holdout evaluation was run** and all four
stay experimental. They are available to `validate.run(features=...,
total_features=...)` and `run.py experiment`, but are off in live predictions.

How to read this:
* G2 (pace) and G3 (availability) slightly reduce the model's *own-line* error.
  That shows they carry some signal about scores.
* But once anchored to the market, they don't improve the final probability:
  the market already prices that information.
* These are null results on 1,843–1,881 games. They do not show the data is
  useless. They show it adds nothing measurable beyond closing prices.

## CAL: probability model comparison (protocol written 2026-10-09, before the recorded run)

**Why.** An audit of the 2026 week 5 run found the legacy calibration
`sigmoid(a + b*logit(p_market) + c*edge)`:
* has a free intercept and slope on the market's log-odds that move every
  probability by about 1–2.4 points (mean, development seasons) with no
  significant log-loss gain, and a spread slope whose sign changes across seasons;
* in live use, is applied at the stale consensus line to references that moved,
  an input range it was never fit on (up to 6 points of spurious probability in the
  regression test);
* measures the model's edge against a line that includes the evaluated book.

**Disclosure.** Before writing this protocol, the development-period log loss of
the raw market vs the legacy calibration was looked at during the audit (scratch
analysis, not recorded). The holdout (2022+) was not looked at and is not used.

**Arms** (identical walk-forward fits, games, prices and Settings except
`probability_model`):
* `legacy`: the baseline, unchanged
* `model`: offset calibration: the market's log-odds kept with weight 1, no
  intercept; only `c` (value of one point of model edge) is fit out of sample;
  probabilities anchored at the exact line priced
* `market`: the market reference alone (`c = 0`)

**Metrics** on identical development rows (2015–2021): log loss, Brier, ECE per
target; paired game-clustered bootstrap CIs of log-loss differences; bet
frequency, flat ROI with game-clustered CIs and max drawdown at closing consensus
prices and at a fixed −110/−110 juice; market coverage.

**Decision rule.** `model` is a correctness fix and stays the default unless it is
significantly worse than `legacy` (paired log-loss CI entirely above 0) on any
target. Bet counts and ROI are reported but are NOT a criterion: more bets or a
higher historical ROI are not evidence of improvement, and the single consensus
price per side cannot test price shopping (the `market` arm cannot bet on it by
construction). No thresholds are tuned on these results.


## G5 and G6: preseason prior and ratings hyperparameters (protocol written 2026-10-09, before any G5/G6 run)

Both groups change how the ratings are BUILT (ratings.py), not which features the
regressions use. Each arm rebuilds the full feature table in date order with its own
ratings settings; both arms then use the same features list, the same walk-forward fits
and calibration, and are scored on identical games. Development seasons 2015–2021 only;
the general method, metrics and acceptance criteria above apply unchanged (paired
game-level bootstrap of log-loss differences, criteria 1–3, holdout once and only after a
development pass).

**Disclosure.** Before writing this, the spread calibration was diagnosed on the current
model (reports/spread_calibration_diagnosis.md): the offset c is about 0 with a CI that
includes 0. No G5/G6 configuration was run or looked at.

### G5: informed preseason prior

Currently every team rating keeps `carry` = 60% at a new season and regresses to 0.
* **G5b (runnable now): prior-season rating adjusted for a change of starting QB.** At a
  team's first game of a new season, if the starter differs from the QB who played most of
  the team's last game of the previous season, the points rating moves by
  `preseason_qb_pts` x (new QB rating - previous QB rating), and the team's QB baseline is
  reset to the new QB, so `f_qb` does not count the same change again. In-season QB changes
  are unchanged. `preseason_qb_pts = 35` (about 35 dropbacks per game x EPA per dropback =
  points per game), fixed in advance and not tuned.
* **G5a (needs data): preseason win totals.** `data/preseason_win_totals.csv` with season,
  team, win_total, odds, retrieved_utc. Rows retrieved at or after the season's first
  kickoff are rejected (they could contain information from the season). A win total
  becomes a prior margin `13.5 * Phi^-1(win_total / games)`, centered on the league each
  season, and the new-season points rating is `(1 - w) * carry * rating + w * prior` with
  `w = 0.5`, fixed in advance. Not run unless the file is supplied.

### G6: ratings hyperparameter search

Search space (one parameter moved at a time from the current values; 12 configurations):

| parameter | current | tried |
|---|---|---|
| k_margin | 0.07 | 0.05, 0.09 |
| a_eff | 0.10 | 0.07, 0.13 |
| carry | 0.60 | 0.50, 0.70 |
| qb_shrink | 150 | 100, 250 |
| qb_decay | 0.97 | 0.95, 0.985 |
| a_pace | 0.10 | 0.07, 0.13 |

Then one combined configuration: every single-parameter move that lowered the score,
applied together (if two moves of the same parameter lowered it, the lower one). That
makes at most 13 configurations besides the current one. Nothing else is tried.

**Score** of a configuration, development seasons 2015–2021, walk-forward: the
ratings-only own-line MAE of the margin (primary) and the home-covers log loss of the
live probability (reported). Every configuration and its scores are recorded in
logs/experiments.jsonl (group `G6-search`).

**Selection.** The configuration with the lowest own-line MAE is compared with the current
values under the general criteria (group `G6`). Selecting the best of several
configurations on the development seasons and then testing it on the same seasons favors
it; the holdout is the guard: run once, only if the development criteria pass.


### G5 / G6 results (appended 2026-10-09; protocol above unchanged)

Recorded in `logs/experiments.jsonl`, development seasons 2015–2021, commit `6455057`.
Differences are experiment minus current log loss, with paired game-bootstrap 95% CIs.

| group | winner | home covers | over hits | own-line MAE (margin / total) | verdict |
|---|---|---|---|---|---|
| G5b (QB change at a new season, 35 pts per EPA/dropback) | +0.00015 (−0.00066, +0.00098), 3/7 | +0.00010 (−0.00052, +0.00072), 3/7 | 0.00000 (0, 0), 0/7 | 10.212 → 10.248 / 10.831 → 10.831 | fails: no CI below 0 |
| G6 best of 13 (k_margin 0.05, a_eff 0.07, carry 0.70, qb_shrink 100, qb_decay 0.985) | −0.00048 (−0.00106, +0.00007), 5/7 | −0.00022 (−0.00067, +0.00024), 6/7 | −0.00031 (−0.00076, +0.00020), 4/7 | 10.212 → 10.183 / 10.831 → 10.840 | fails: no CI below 0 |

G6 search, own-line MAE (margin) per configuration:

| configuration | MAE |
|---|---|
| current | 10.2121 |
| k_margin 0.05 / 0.09 | 10.1972 / 10.2336 |
| a_eff 0.07 / 0.13 | 10.2019 / 10.2203 |
| carry 0.50 / 0.70 | 10.2273 / 10.2067 |
| qb_shrink 100 / 250 | 10.2114 / 10.2138 |
| qb_decay 0.95 / 0.985 | 10.2165 / 10.2120 |
| a_pace 0.07 / 0.13 | 10.2121 / 10.2121 (a_pace only affects totals) |
| combined (all improving moves) | 10.1825 |

* **Neither group passed, so neither was evaluated on the holdout.** Live
  defaults are unchanged.
* **G6's best configuration is an optimistic estimate.** It was chosen on the
  same seasons it was scored on.
* **The changes are small next to the gap to the market.** The best own-line
  MAE gain is 0.03 points. In 2015–2021 the closing line's MAE is 0.15–0.36
  points lower than the model's own line, about 0.24 on average
  (reports/validation.md).
* **G5a (win totals) was not run.** It needs `data/preseason_win_totals.csv`.


## OL1: bet the opening spread toward the model (protocol written 2026-10-09, before any OL1 run)

**Why.** The opening-line backtest found that the closing line moves toward the model's
ratings-only line. OL1 tests whether betting the opener in that direction is profitable
after juice. It is a historical test only. **Nothing changes live predictions or
decisions, whatever the result.**

**Disclosure: development results seen before writing this protocol.**
* The slope of (close − open) on (own line − open): 0.17 (95% CI 0.14 to 0.21). For
  the blend at the open line: 0.18 (0.12 to 0.24).
* The same slope on games where both teams started their usual QB: 0.15 (0.09 to 0.21).
* For those usual-QB games with |own line − open| ≥ 3 (118 games): an average move of
  +0.61 points toward the model. The line moved toward the model in 51% of them and
  away in 26%.
* The live rule (bet the open when EV > 2%) placed 6 bets and went 6–0.
* **Not seen:** the cover rate, ROI or CLV of any threshold rule, and anything from
  2022 onward.

**Data.**
* The AusSportsBetting spreadsheet, loaded by `nflmodel/histlines.py`. Every row
  matches a schedule game.
* Each era's lines come from **one bookmaker**: Pinnacle from 2014 to Feb 2018,
  bet365 from Sep 2018 to Feb 2025, and betr from Sep 2025.
* **When the "open" was recorded is not documented,** and the file has no timestamps.
  So it cannot be confirmed to fall inside the live early window (168–84 h before
  kickoff). If it was posted earlier (look-ahead lines), the model would hold more
  information than the opener did, which would flatter OL1. This mismatch is flagged
  in every report.
* Excluded: games without an opening line, and games marked "Data supply issue this
  week".

**Signal.** g = own line − open (points; positive = the model rates the home team
better).
* The own line is the ratings-only margin from the walk-forward model for that
  season, fit on earlier seasons only.
* The QB in the ratings is the actual starter, which may not have been known at the
  open. Results on games where both teams started their usual QB are reported as a
  check.

**Rule.** If |g| ≥ T, bet the side the model favors at the opening line: home when
g > 0, away otherwise. At most one bet per game.
* T is one of **2, 3 or 4 points**.
* **T is chosen on the development seasons (2015–2021) only:** the highest flat ROI at
  −110 among thresholds with at least 100 bets. A tie goes to the larger T.
* Choosing the best of three on the same seasons flatters the chosen T. The holdout
  is the guard.

**Scoring** (one bet per game, so the bootstrap resamples bets/games, 2000 resamples):
* **Prices:** flat 1u at **−110** (the main price; break-even 52.4%) and at **−105**
  (break-even 51.2%), each with a 95% CI. ROI at the file's own opening price is
  reported but is not a criterion.
* **Cover rate:** wins / (wins + losses), with a 95% CI, plus the number of pushes.
* **Realized CLV:** close − open in the bet's direction (points), with a CI.

**Expected move and predicted cover rate.**
* **Expected move:** a + β·g. The slope β is fit by OLS of (close − open) on g over
  the **earlier** seasons' games only, an expanding window starting with 2014.
  2014 is predicted by a model fit on 2011–2013, the minimum three seasons that
  `validate` uses.
* **Expected close** = open + expected move.
* **Predicted cover probability:** the season's key-number margin distribution
  (`model.margin_dist`) is centered so that P(margin > expected close | no push) = 0.5.
  That is, the expected close is treated as fair. The predicted P(cover | no push)
  and P(push) for the bet at the open line follow from it.
* **Reported:** mean predicted vs actual cover rate (with a CI), overall and in each
  subgroup below.

**Key-number subgroups.** A bet's expected move crosses a key number if a value k in
{−7, −3, 3, 7} satisfies open < k ≤ expected close, or expected close ≤ k < open. All
metrics are reported separately for crossing and not-crossing bets. The split is
descriptive, not a criterion.

**Also reported (not criteria):**
* by season
* by source era: Pinnacle 2015–2017, bet365 2018–2021
* the usual-QB subset

**Development pass.** At the chosen T, the 95% CI of the flat ROI at −110 is entirely
above 0.

**Holdout** (2022 to the latest completed game, run **once** and only after a
development pass): the holdout **confirms** if the flat ROI at −110, at the same T, is
above 0. The CI is reported either way.

**Either way:** OL1 is reported in `reports/open_line_experiment_*.md` and
`logs/experiments.jsonl` (group `OL1`). No setting, default or live decision changes.
A positive result would justify collecting timestamped early-week quotes (the live
`early` horizon) to test the rule prospectively. It would not justify betting it.

**OL1 amendment (2026-10-09, before any OL1 run; no OL1 result has been seen).** The model
needs at least four training seasons (three for its inner walk-forward plus one), so 2014
cannot be predicted from 2011–2013 as written above.
* **What changes:** the first season with walk-forward rows is 2015 (fit on 2011–2014),
  and 2015 has no earlier rows for the expected move (a, b).
* **2015 bets are still placed and graded.** The rule uses only |g| ≥ T, so the
  development criterion (ROI at −110, 2015–2021) is unchanged.
* **Only the descriptive metrics lose 2015.** Expected move, predicted cover and the
  key-number split cover 2016 onward.

### OL1 results (appended 2026-10-09; protocol and amendment above unchanged)

Recorded in `logs/experiments.jsonl` (group `OL1`); report `reports/open_line_experiment_dev.md`.
Development seasons 2015–2021, model `c9f56b5`, 1,889 games with an opening line.

| T | bets | cover (95% CI) | predicted cover | ROI at −110 (95% CI) | ROI at −105 (95% CI) | realized CLV, pts (95% CI) |
|---|---|---|---|---|---|---|
| 2 | 786 | 52.3% (48.6–55.8) | 52.2% | −0.2% (−6.7 to +6.2) | +2.0% (−4.6 to +8.6) | +0.54 (+0.41 to +0.68) |
| 3 | 439 | 54.3% (49.4–59.0) | 52.7% | +3.6% (−5.3 to +12.3) | +5.9% (−3.2 to +14.8) | +0.77 (+0.58 to +0.95) |
| **4 (chosen)** | 237 | 55.0% (48.5–61.5) | 53.2% | **+4.8% (−6.9 to +16.5)** | +7.2% (−4.8 to +19.1) | +0.92 (+0.65 to +1.17) |

**Verdict: fails the development criterion** (the ROI CI at −110 includes 0), so there
is no holdout run, and nothing changes.

* **The line movement is real, and the expected move predicts it.** At T = 4 the
  expected move was 0.93 points and the realized CLV was 0.92.
* **The cover rates match their predictions.** Turning that CLV into a cover
  probability with the key-number distribution gives 53.2%; the actual rate was
  55.0%. Both are just above the 52.4% break-even at −110.
* **Too small to tell from zero.** An edge of about one point from the open is worth
  roughly 1–3 points of ROI. With about 34 bets a season, that cannot be separated
  from 0. It also gets eaten by any juice above −110 or any delay in getting the
  opening number.
* **Key numbers:** only 17 bets crossed 3 or 7 (52.9%, predicted 56.7%), too few to
  read.
* **Eras:** Pinnacle 2015–2017: 58.5% (96 bets). bet365 2018–2021: 52.6% (141 bets).
* **Usual QBs on both sides:** 61.2% (50 bets). All of these splits are descriptive.
* **The timing of "open" in the file is unknown** (flag above). A live test would need
  timestamped quotes in the early window, which `collect` and the early horizon now
  record.

## OL1-paper: prospective paper tracking of OL1 (protocol written 2026-10-10, before any paper forecast)

**What it is.** Each OL1 signal is recorded at real early-week quotes and graded later on
closing-line value. **No stakes.** OL1-paper forecasts are a separate record type, in
`logs/paper_forecasts.jsonl` with kind `OL1-paper`. They never change a live BET / NO BET
decision. Conversely, the live rules, including the `gap_points` NO BET rule, do not
suppress them.

**When a forecast is made.** At every `collect` run, for every game whose kickoff is
84–168 hours away (the live early window, `early_horizon_*`):
* **Reference:** the multi-book spread reference from that run's validated quotes:
  the median line of at least `min_reference_books` books, and the no-vig P(home
  covers) at that line, with the newest quote's real timestamp.
* **Model:** the ratings-only own line, from the live model fit on every completed
  game before the run, with projected starters.
* **Signal:** g = own line − reference line. If |g| ≥ 4.0, an OL1-paper forecast is
  recorded for the side the model favors. The 4.0 is the T chosen in OL1 and is fixed.
* **What each record holds:**
  * the reference line, its probability, its books and timestamps
  * the best price available across books for that side: the best line, then the
    best price at that line, with the book and the quote's own timestamp
  * the no-vig probability of the side at the bet line
  * the own line, g and the lead time
  * the model version, run id and snapshot id

**Which forecast counts.** For each game, only the EARLIEST qualifying OL1-paper
forecast is graded. It's the closest to the opener the schedule captured. Later
records for the same game are kept, but are never graded, so the best-looking
snapshot cannot be picked afterwards.

**Grading** (`python run.py grade`, section 5):
* **CLV** against the last valid pre-kickoff multi-book reference in the snapshots
  (`closing.py`).
* **Primary metric:** mean CLV in no-vig probability (the closing no-vig probability of
  the side at the line bet, minus the no-vig probability when it was recorded). CLV in
  points is also reported.
* **CI:** a 95% bootstrap CI over games, recomputed after every graded forecast (the
  running CI).
* **Also reported, descriptively:** W/L/P and ROI at the recorded best price.

**Decision rule** (decisions are yours; nothing here places or sizes a bet).
Formal looks at **n = 50** and **n = 100** graded forecasts only. The running CI between
looks is for information and does not trigger a decision.

| at | 95% CI of mean CLV (no-vig probability) | decision |
|---|---|---|
| n = 50 | entirely above 0 | small real stakes may be considered, **only at −105 or better**, logged in the ledger; paper tracking continues |
| n = 50 | includes 0 | continue to n = 100 |
| n = 100 | includes 0 | **retire OL1** |
| n = 100 | entirely above 0 (and not already eligible) | small stakes may be considered, on the same terms |
| either look | entirely below 0 | retire OL1 (added for completeness: a significantly negative CLV) |

A CI above 0 shows that the rule beats the closing line on average. It does not show
that it beats the juice: OL1's development backtest put the expected margin over −110
at about one point of cover rate. That is why any real stake is limited to −105 or
better.

## PM-ROI: Polymarket strategy ROI search (exploratory, run 2026-12-02; NOT pre-registered)

**Why.** Requested: find the live Polymarket settings with the highest ROI. This was an
open search, not a pre-registered test, so its results can support "no change" but
cannot by themselves justify a change. **Disclosure:** the holdout (2022+) was not read;
the prediction script asserts no season after 2021.

**Data.** Walk-forward out-of-sample win probabilities from `validate.run` (code at commit
`d6a9713`, cached nflverse data) for the 1,888 development games of 2015–2021 with a
consensus moneyline: the final market-anchored probability (`p_model`, what live uses),
the ratings-only probability (`p_ratings_only`) and the no-vig closing consensus
(`p_market`). The model's live probability correlates 0.997 with the market.

**Price proxy.** Polymarket has no NFL price history before 2026. The no-vig closing
consensus stands in for its mid (week 13 of 2026: Polymarket within 1–3 points of the
consensus, books one tick wide). Venues:
* **PM taker:** consensus + half a tick (0.00125), on the 0.0025 grid, plus the taker fee
  `0.0695·p(1−p)`
* **PM maker (all fill):** consensus − half a tick, no fee, every order assumed to fill. An
  upper bound: real resting orders fill more often when the price moves against them.
* **Book close:** the actual closing consensus moneyline, with its vig

A tie pays $0.50; a $1 stake buys `1/cost` contracts.

**Search.** 1,512 configurations:
* probability source: live (anchored), raw ratings, and logit blends of raw and market
  with raw weight 0.1, 0.2, 0.3, 0.5, 0.7
* venue: the three above
* minimum edge: 0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10
* side: either team, or away only (live's current restriction)
* price band: all, underdogs < 0.5, favorites ≥ 0.5, 0.2–0.8

Configurations were **chosen on 2015–2018** (at least 50 bets) and **tested on 2019–2021**.
"Excess" is the ROI of the model's selected bets minus the ROI of every bet in the same
venue, side and price band with no model, with a paired game-level bootstrap 95% CI
(2,000 resamples).

**Reproduce:** `python tools/pm_roi_preds.py` (a few minutes; writes
`reports/dev/pm_roi_dev_preds.csv`), then `python tools/pm_roi_search.py` (writes
`reports/dev/pm_roi/`, gitignored). Since the amendment below, the defaults are the
new split and both refuse any season from 2024; this first run is
`python tools/pm_roi_search.py --train 2015-2018 --test 2019-2021`.

### PM-ROI results

| | 2015–2018 (selection) | 2019–2021 (test) |
|---|---|---|
| configurations with ROI > 0 (737 with ≥ 50 bets) | 98% | 26% |
| top 15 by selection ROI: ROI | +38% to +47% | −20% to +29%; every 95% CI includes 0 |
| top 15: excess over the no-model pool | about +45%; every CI excludes 0 | mean +1.3%; 10 of 15 above 0; no CI excludes 0 |
| current live settings (anchored, maker, edge ≥ 0.03, away only), 42 bets | ROI +19.7%, excess +20.1% (CI −22% to +66%) | ROI +16.0%, excess +8.5% (CI −42% to +61%) |

Rank correlation of selection ROI and test ROI across configurations: 0.27.

Market-only baselines, betting at the fair consensus price with no model:

| | away teams' win rate (priced) | every away underdog: ROI |
|---|---|---|
| 2015–2018 | 42.7% (42.9%) | −1.0% (698 bets) |
| 2019–2021 | 48.7% (45.1%) | +11.4% (499 bets) |

**Reading.**
* All of the top 15 bet away underdogs. In 2015–2018 that pool lost 1% without the model,
  so the +40% selection ROIs are the search fitting four seasons of noise. In the test
  seasons the model's selection adds nothing measurable (mean excess +1.3%).
* 2019–2021 favored away teams by 3.6 points of win rate over their price, including 2020,
  played largely without crowds. Any away-heavy rule profits there without skill, which
  is why raw test ROIs look positive.
* The current live settings show no significant excess: 42 bets, intervals about ±50
  points wide, and maker fills assumed.

**Decision.** No settings change: no configuration shows an edge that survives the test
seasons, and choosing the highest historical ROI would bet on noise. No holdout run,
since nothing passed on development data. A real improvement needs information the
market does not already price, tested as a new feature group under the protocol at the
top of this file; a different threshold will not supply it.

### PM-ROI amendment: new split (written 2026-12-02, before the re-run)

**Change, requested by the project owner.** For PM-ROI only, the periods become:
* **selection:** 2015–2019 (5 seasons), where configurations are ranked
* **test:** 2020–2023 (4 seasons), where the selection is checked
* **holdout:** 2024, 2025 and 2026 through week 12. Not read by the re-run;
  `tools/pm_roi_preds.py` and `tools/pm_roi_search.py` refuse any season from 2024.

The other experiments in this file keep their 2022–2026 holdout.

**Disclosure.** 2022–2023 move from holdout to test. These seasons, and 2024–2026,
were already scored once for forecast accuracy (`reports/forecast_validation_holdout.md`:
model vs market log loss and intervals); no strategy ROI was computed on them. The
first PM-ROI run (above) chose on 2015–2018 and found no configuration that survived
2019–2021, and that result is known while writing this amendment.

**Holdout rule (fixed now).** A configuration is evaluated on the holdout only if, in
the test period, its excess over the no-model pool is above 0 with a 95% CI entirely
above 0, on at least 50 test bets. At most the three such configurations with the
highest selection-period ROI are evaluated, once each. If none qualifies, there is no
holdout evaluation. A holdout result counts as confirmation only if its excess CI is
entirely above 0. Bet counts and raw ROI are reported, but are not criteria.

### PM-ROI re-run on the amended split (2026-12-02)

Same search, code and price proxy as the first run; 2,457 games with a consensus
moneyline, 2015–2023. Selection 2015–2019, test 2020–2023. Holdout not read.

| | 2015–2019 (selection) | 2020–2023 (test) |
|---|---|---|
| configurations with ROI > 0 (780 with ≥ 50 bets) | 92% | 4% |
| top 15 by selection ROI: ROI | +33% to +43% | −15% to +9% |
| top 15: excess over the no-model pool | +30% to +41%; 12 of 15 CIs exclude 0 | mean +0.6%; 6 of 15 above 0; no CI excludes 0 |
| current live settings | 36 bets: ROI +17.1%, excess +15.3% (CI −20% to +54%) | 10 bets: ROI −10.2%, excess −11.0% (CI −71% to +51%) |

Rank correlation of selection ROI and test ROI across configurations: 0.10 (first run: 0.27).

Market-only baselines at the fair consensus price, no model:

| | away teams' win rate (priced) | every away underdog: ROI |
|---|---|---|
| 2015–2019 | 43.7% (43.2%) | +2.5% (864 bets) |
| 2020–2023 | 46.2% (45.0%) | −0.2% (688 bets) |

**Reading.** The longer test period removes the away-team tailwind that flattered the
first run's test seasons, and the result is clearer: selection-period ROIs of +33% to
+43% become −15% to +9% out of sample, only 4% of configurations stay profitable, and
selection rank barely predicts test rank. Every top configuration again bets away
underdogs, the pattern the search fits in whichever seasons it is shown.

**Holdout rule.** No configuration has a test excess CI entirely above 0, so none
qualifies: **no holdout evaluation**, and 2024 through 2026 week 12 stay unread for
PM-ROI. No settings change.

## PM-MOVE: early Polymarket line toward the model, closed before kickoff (protocol written 2026-12-03, before any PM-MOVE run)

**What it is.** OL1's signal applied to Polymarket US prices, as an automated **paper**
strategy: when the early-week Polymarket price implies a line at least 4 points away
from the model's own line, take the model's side, and close the position shortly
before kickoff. The test is whether the price moves toward the model between entry and
exit. **No stakes and no live orders.** PM-MOVE never calls the live trading code and
nothing in it changes a live setting, whatever the result. Records go to their own
hash-chained log, `logs/polymarket_move.jsonl` (checked by `verify-log`).

**Inputs.**
* **Own line:** the ratings-only margin (home minus away, `own_line`) from the latest
  recorded `python run.py forecast` run that covers the game's week. Forecast runs
  record `own_line` and the model's margin distribution from commit of this protocol
  on; an older run, or a `predict` run, is not used (the game is logged as not
  evaluated). No age limit: ratings change only weekly, and the run id and completion
  time are stored with every observation.
* **Polymarket price:** best bid and best ask of the game's market (LONG = away team),
  its last trade price and cumulative contracts traded, from the public `/bbo`
  endpoint; markets are matched to forecasts by teams and kickoff (within 90 min), never
  guessed, and unmatched games are logged.

**Polymarket-implied line.** mid = (best bid + best ask) / 2, the away team's price.
The home team's expected payout price is 1 − mid; a tie pays 0.5 to both sides. The
implied line is the mean margin μ at which the model's key-number margin distribution
gives P(margin > 0) + 0.5·P(margin = 0) = 1 − mid. The distribution is the one the
forecast uses to turn a market probability into a mean margin (`OutcomeDist`: a normal
with the market-informed residual sd, reweighted by key-number frequencies, on integer
margins −80…80), stored per forecast run in its snapshot's `meta.json`
(`margin_dist`). μ is found by bisection on [−60, 60]. A price outside the range that
reaches is clipped to the end of the range and flagged. No line is computed without
both a bid and an ask, with a crossed or locked book, or when the market is not open.

**Signal and entry.**
* **Window:** 84 to 168 hours before kickoff, both ends included.
* **Signal:** g = own line − Polymarket-implied line. If |g| ≥ 4.0, take the side the
  model favors: home if g > 0, away if g < 0. 4.0 is OL1's T, fixed, not tuned.
* **One position per game; only the EARLIEST qualifying observation counts.** Later
  observations of the same game are logged (with their g) but never open another
  position or replace the first.
* **Size:** flat 1 contract. Sizing is not under test.
* **Entry prices**, both recorded on every entry and scored side by side. "Our side's"
  prices are the side team's: for the away team the instrument's bid and ask; for the
  home team 1 − ask and 1 − bid.
  * **(a) maker:** a bid posted at our side's best bid at the entry observation, no fee.
    It counts as **filled** only if a LATER observation, up to and including the exit
    observation, shows the price trading THROUGH our level: our side's last trade below
    our bid with more contracts traded than at entry, or our side's best ask below our
    bid. A trade at our level (touch) does not count. Otherwise it is **unfilled**, is
    cancelled at the exit time and has no P&L. Observations are only taken at scheduled
    scans and at exit, so a trade-through between them that reverts is missed: the fill
    rate is a lower bound.
  * **(b) taker:** buy at our side's best ask, plus the taker fee 0.0695·p·(1−p) per
    contract (unrounded; one contract).

**Exit.** Sell at our side's best bid at kickoff minus `live_cancel_minutes_before_kickoff`
(30 min in settings now; the value in force is stored with every exit). Selling at the bid
takes liquidity, so the same taker fee 0.0695·p·(1−p) is charged on the exit price, in
both variants. Positions are never held into the game:
* if the scheduled run reaches the exit late but before kickoff, the first observation
  after the exit time is used and its lateness is stored;
* an exit at or after kickoff is **missed**: excluded from the metric, counted and
  reported;
* an exit with no bid on our side is excluded the same way.

**Metric** (`python -m polymarket.run move-settle`), per variant:
* **Primary:** mean (exit value − entry cost) in probability points per contract, net of
  fees: maker = (bid at exit − exit fee) − entry bid; taker = (bid at exit − exit fee) −
  (ask at entry + entry fee). Maker counts filled positions only.
* **CI:** a game-bootstrap 95% CI (one position per game; 2,000 resamples), recomputed
  as positions close (the running CI).
* **Also reported:** maker fill rate; the number of missed or no-bid exits; the same
  metrics for a **no-model baseline**: the same games, entered at the same observation,
  on a random side (the first byte of SHA-256(game_id), even = home), with the same
  maker and taker rules.

**Decision rule** (same structure as OL1-paper). Formal looks at **n = 50** and
**n = 100** filled trades of a variant, counted in kickoff order. The running CI
between looks is information only.

| at | 95% CI of the mean | decision |
|---|---|---|
| n = 50 | entirely above 0 | a live version may be *proposed*, as a separate, reviewed change; paper continues |
| n = 50 | includes 0 | continue to n = 100 |
| n = 100 | includes 0 | retire that variant |
| n = 100 | entirely above 0 (and not already eligible) | as at n = 50 |
| either look | entirely below 0 | retire that variant |

Nothing changes live settings either way.

**Schedule.** `tools/move_task.cmd` runs `move-scan` then `move-exit` every 2 hours at
:30 past the hour, from the main checkout. `move-exit` waits (up to 110 min) for exits
due before the next run. Requests are paced for the measured limits: one `/events`
request per NFL week and at most one `/bbo` request every 3.5 s.

**Amendment 1 (2026-12-03, written and committed before any PM-MOVE record).**
* **Fee coefficient.** Every Polymarket NFL game market lists `feeCoefficient: 0.11` in
  the `/events` payload. docs.polymarket.us/fees gives 0.0695 as the flat API taker
  coefficient and 0.11 as the app's tier-1 taker coefficient. Which one applies to our
  fills is not confirmed until a real order preview or fill shows the fee charged.
  Until then:
  * every observation records the market's listed coefficient (`listed_fee_coefficient`;
    move-exit reads `/events` for it before its `/bbo` read);
  * entries and exits record P&L under 0.0695, as above, and also under the listed
    coefficient (`*_listed` fields). The taker entry's fee uses the coefficient listed at
    entry, and the exit fee the one listed at exit. If either is unknown, the listed
    P&L is missing for that trade. It is never assumed.
  * `move-settle` reports both versions of each variant: maker and taker at 0.0695, and
    maker and taker at the listed coefficient. The decision table is applied to each.
    A result counts toward proposing a live version only if it holds under both
    coefficients. Retirement under 0.0695 retires the variant (the listed coefficient
    is the higher one).
  * Once a preview or fill confirms the coefficient, a recorded change names the version
    that applies. Nothing already recorded is altered.
* **Forecast preparation.** Before `move-scan`, the task runs `move-forecast`. It records
  `python run.py forecast --season S --week W` for any week that has a game whose entry
  window is open, or opens within 24 h, and lacks a usable recorded forecast (no run,
  no `own_line` or no `margin_dist`).
  * It runs only when `track.model_version()` shows committed code; otherwise
    `forecast` would not record.
  * It defers while a PM-MOVE exit is due within 30 min.
  * Each check that finds such a game is logged as a `prep` record with what was run
    and whether it resolved the gap.
  * `move-exit`'s wait now ends 110 min after the task started, not after move-exit
    started.

  This changes only when forecasts get recorded, not the entry or exit rules. Inputs
  are still the latest recorded `forecast` run.
