# NFL 2026 Week 13 - game forecasts

Market input: nflverse consensus lines (untimed); no bookmaker quotes were requested. QB overrides applied where valid; injury reports listed as missing inputs only

## GAME FORECASTS

Forecasts are made for every game, whether or not there is a bet. A team can be the predicted winner while every bet on the game is NO BET: the forecast is about the game, a bet is about the price.

How to read the numbers:

- **Win probability (interval)**: the model's estimated probability, with a 90% interval for that ESTIMATE. The interval shows how much the estimate moves when the model is refit on re-weighted history (time-blocked Bayesian bootstrap of the fitting stage). It is NOT a range of outcomes, and a 90% interval is not a 90% chance that anyone wins. It is conditional on the market snapshot shown and on the team ratings as computed, and does not cover model or market misspecification. It is narrow when the forecast stays close to the market; that does not mean the game is predictable: the favorite still loses as often as its probability says.
- **Projected margin / total (PI)**: the mean of the full predictive distribution (game-to-game variability and key numbers such as 3 and 7, mixed over the bootstrap replicates when computed). The 90% prediction interval (PI) is the range that contains the actual final margin/total with about 90% probability under that distribution; its historical coverage is reported in `reports/forecast_validation_dev.md`. Margin = home minus away points.
- **Win probability source**: the margin distribution, anchored to the spread market when there is one. Moneyline betting rows are anchored to the moneyline market instead, built without the priced book and excluding ties, so they can differ by a point or two; each game section states the difference.
- **Basis**: *market-informed* = book-independent market reference moved by the model's calibrated edge; *team ratings only* = no market line was available (wider intervals); *market reference only* = ratings were incomplete, so the model added nothing.

Uncertainty: **ok (fast)**; method `ubb-1`, scheme `season`, 100 replicates, seed 20261009, level 90%, training rows `4350d882fa564d08`, 28s. Model version `a32278e`. Data: schedule and consensus lines retrieved 2026-12-01T16:24:02Z; prediction completed 2026-12-01T16:24:40Z (UTC).

| Game | Kickoff | Basis | Predicted winner | Home win (CI) | Away win (CI) | Tie | Margin, home - away (90% PI) | Total (90% PI) | Missing inputs |
|---|---|---|---|---|---|---|---|---|---|
| KC @ LA | Fri 12/04 01:15Z | market-informed (spread); nflverse consensus line (untimed) | **KC** 54.4% | 45.0% (44.3%-45.6%) | 54.4% (53.8%-55.0%) | 0.6% | -1.5 (-23 to +20) | 43.7 (23 to 66) | 4 |
| BUF @ NE | Sun 12/06 21:25Z | market-informed (spread); nflverse consensus line (untimed) | **BUF** 79.1% | 20.5% (19.4%-21.6%) | 79.1% (78.0%-80.1%) | 0.5% | -10.6 (-32 to +10) | 43.2 (22 to 65) | 4 |
| CAR @ MIN | Sun 12/06 21:25Z | market-informed (spread); nflverse consensus line (untimed) | **MIN** 71.2% | 71.2% (70.3%-72.1%) | 28.2% (27.3%-29.1%) | 0.5% | +7.4 (-14 to +29) | 43.7 (23 to 66) | 4 |
| CIN @ CLE | Sun 12/06 18:00Z | market-informed (spread); nflverse consensus line (untimed) | **CIN** 74.0% | 25.5% (24.4%-26.6%) | 74.0% (72.8%-75.2%) | 0.5% | -8.4 (-30 to +12) | 43.2 (22 to 65) | 4 |
| DET @ ATL | Sun 12/06 18:00Z | market-informed (spread); nflverse consensus line (untimed) | **DET** 67.2% | 32.2% (31.4%-33.0%) | 67.2% (66.4%-68.0%) | 0.6% | -5.8 (-28 to +15) | 53.1 (31 to 76) | 4 |
| GB @ NO | Sun 12/06 18:00Z | market-informed (spread); nflverse consensus line (untimed) | **GB** 73.2% | 26.3% (25.3%-27.3%) | 73.2% (72.2%-74.2%) | 0.5% | -8.1 (-30 to +12) | 44.5 (23 to 67) | 4 |
| HOU @ PIT | Mon 12/07 01:20Z | market-informed (spread); nflverse consensus line (untimed) | **HOU** 57.8% | 41.6% (41.1%-42.1%) | 57.8% (57.3%-58.2%) | 0.6% | -2.6 (-24 to +18) | 40.6 (20 to 63) | 4 |
| JAX @ CHI | Sun 12/06 18:00Z | market-informed (spread); nflverse consensus line (untimed) | **CHI** 62.3% | 62.3% (61.5%-63.1%) | 37.1% (36.3%-37.9%) | 0.6% | +4.1 (-17 to +26) | 47.4 (26 to 70) | 4 |
| LAC @ TB | Sun 12/06 18:00Z | market-informed (spread); nflverse consensus line (untimed) | **TB** 73.7% | 73.7% (72.6%-74.8%) | 25.8% (24.7%-26.8%) | 0.5% | +8.3 (-12 to +30) | 40.8 (20 to 63) | 4 |
| MIA @ DEN | Sun 12/06 21:05Z | market-informed (spread); nflverse consensus line (untimed) | **DEN** 86.9% | 86.9% (86.1%-87.8%) | 12.7% (11.9%-13.6%) | 0.3% | +14.8 (-6 to +36) | 36.0 (15 to 57) | 4 |
| PHI @ ARI | Sun 12/06 21:05Z | market-informed (spread); nflverse consensus line (untimed) | **PHI** 66.1% | 33.3% (32.6%-34.0%) | 66.1% (65.4%-66.8%) | 0.6% | -5.5 (-27 to +15) | 38.5 (18 to 60) | 4 |
| SF @ NYG | Sun 12/06 18:00Z | market-informed (spread); nflverse consensus line (untimed) | **SF** 70.6% | 28.8% (28.0%-29.6%) | 70.6% (69.8%-71.4%) | 0.5% | -7.1 (-29 to +14) | 46.4 (26 to 69) | 4 |
| WAS @ TEN | Sun 12/06 18:00Z | market-informed (spread); nflverse consensus line (untimed) | **WAS** 67.7% | 31.7% (30.9%-32.6%) | 67.7% (66.9%-68.5%) | 0.6% | -6.0 (-28 to +14) | 47.9 (27 to 70) | 4 |
| DAL @ SEA | Tue 12/08 01:15Z | market-informed (spread); nflverse consensus line (untimed) | **SEA** 72.2% | 72.2% (71.3%-73.0%) | 27.3% (26.5%-28.1%) | 0.5% | +7.7 (-13 to +30) | 52.5 (31 to 75) | 4 |

Missing inputs (the forecast does not use them; the betting rules may):

- KC @ LA: Patrick Mahomes (KC) availability unknown: no week 13 injury report for KC in the feed yet; Matthew Stafford (LA) availability unknown: no week 13 injury report for LA in the feed yet; KC week 13 injury report not yet in data; LA week 13 injury report not yet in data
- BUF @ NE: Josh Allen (BUF) availability unknown: no week 13 injury report for BUF in the feed yet; Drake Maye (NE) availability unknown: no week 13 injury report for NE in the feed yet; BUF week 13 injury report not yet in data; NE week 13 injury report not yet in data
- CAR @ MIN: Bryce Young (CAR) availability unknown: no week 13 injury report for CAR in the feed yet; Kirk Cousins (MIN) availability unknown: no week 13 injury report for MIN in the feed yet; CAR week 13 injury report not yet in data; MIN week 13 injury report not yet in data
- CIN @ CLE: Joe Burrow (CIN) availability unknown: no week 13 injury report for CIN in the feed yet; Shedeur Sanders (CLE) availability unknown: no week 13 injury report for CLE in the feed yet; CIN week 13 injury report not yet in data; CLE week 13 injury report not yet in data
- DET @ ATL: Jared Goff (DET) availability unknown: no week 13 injury report for DET in the feed yet; Michael Penix Jr. (ATL) availability unknown: no week 13 injury report for ATL in the feed yet; DET week 13 injury report not yet in data; ATL week 13 injury report not yet in data
- GB @ NO: Jordan Love (GB) availability unknown: no week 13 injury report for GB in the feed yet; Tyler Shough (NO) availability unknown: no week 13 injury report for NO in the feed yet; GB week 13 injury report not yet in data; NO week 13 injury report not yet in data
- HOU @ PIT: C.J. Stroud (HOU) availability unknown: no week 13 injury report for HOU in the feed yet; Mason Rudolph (PIT) availability unknown: no week 13 injury report for PIT in the feed yet; HOU week 13 injury report not yet in data; PIT week 13 injury report not yet in data
- JAX @ CHI: Trevor Lawrence (JAX) availability unknown: no week 13 injury report for JAX in the feed yet; Caleb Williams (CHI) availability unknown: no week 13 injury report for CHI in the feed yet; JAX week 13 injury report not yet in data; CHI week 13 injury report not yet in data
- LAC @ TB: DJ Uiagalelei (LAC) availability unknown: no week 13 injury report for LAC in the feed yet; Baker Mayfield (TB) availability unknown: no week 13 injury report for TB in the feed yet; LAC week 13 injury report not yet in data; TB week 13 injury report not yet in data
- MIA @ DEN: Kyle McCord (MIA) availability unknown: no week 13 injury report for MIA in the feed yet; Bo Nix (DEN) availability unknown: no week 13 injury report for DEN in the feed yet; MIA week 13 injury report not yet in data; DEN week 13 injury report not yet in data
- PHI @ ARI: Joe Milton III (PHI) availability unknown: no week 13 injury report for PHI in the feed yet; Carson Beck (ARI) availability unknown: no week 13 injury report for ARI in the feed yet; PHI week 13 injury report not yet in data; ARI week 13 injury report not yet in data
- SF @ NYG: Brock Purdy (SF) availability unknown: no week 13 injury report for SF in the feed yet; J.J. McCarthy (NYG) availability unknown: no week 13 injury report for NYG in the feed yet; SF week 13 injury report not yet in data; NYG week 13 injury report not yet in data
- WAS @ TEN: Jayden Daniels (WAS) availability unknown: no week 13 injury report for WAS in the feed yet; Cam Ward (TEN) availability unknown: no week 13 injury report for TEN in the feed yet; WAS week 13 injury report not yet in data; TEN week 13 injury report not yet in data
- DAL @ SEA: Dak Prescott (DAL) availability unknown: no week 13 injury report for DAL in the feed yet; Sam Darnold (SEA) availability unknown: no week 13 injury report for SEA in the feed yet; DAL week 13 injury report not yet in data; SEA week 13 injury report not yet in data

