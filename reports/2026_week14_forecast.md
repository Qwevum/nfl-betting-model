# NFL 2026 Week 14 - game forecasts

Market input: nflverse consensus lines (untimed); no bookmaker quotes were requested. QB overrides applied where valid; injury reports listed as missing inputs only

## GAME FORECASTS

Forecasts are made for every game, whether or not there is a bet. A team can be the predicted winner while every bet on the game is NO BET: the forecast is about the game, a bet is about the price.

How to read the numbers:

- **Win probability (interval)**: the model's estimated probability, with a 90% interval for that ESTIMATE. The interval shows how much the estimate moves when the model is refit on re-weighted history (time-blocked Bayesian bootstrap of the fitting stage). It is NOT a range of outcomes, and a 90% interval is not a 90% chance that anyone wins. It is conditional on the market snapshot shown and on the team ratings as computed, and does not cover model or market misspecification. It is narrow when the forecast stays close to the market; that does not mean the game is predictable: the favorite still loses as often as its probability says.
- **Projected margin / total (PI)**: the mean of the full predictive distribution (game-to-game variability and key numbers such as 3 and 7, mixed over the bootstrap replicates when computed). The 90% prediction interval (PI) is the range that contains the actual final margin/total with about 90% probability under that distribution; its historical coverage is reported in `reports/forecast_validation_dev.md`. Margin = home minus away points.
- **Win probability source**: the margin distribution, anchored to the spread market when there is one. Moneyline betting rows are anchored to the moneyline market instead, built without the priced book and excluding ties, so they can differ by a point or two; each game section states the difference.
- **Basis**: *market-informed* = book-independent market reference moved by the model's calibrated edge; *team ratings only* = no market line was available (wider intervals); *market reference only* = ratings were incomplete, so the model added nothing.

Uncertainty: **ok (fast)**; method `ubb-1`, scheme `season`, 100 replicates, seed 20261009, level 90%, training rows `4350d882fa564d08`, 0s (cached). Model version `a32278e`. Data: schedule and consensus lines retrieved 2026-12-01T16:38:31Z; prediction completed 2026-12-01T16:38:36Z (UTC).

| Game | Kickoff | Basis | Predicted winner | Home win (CI) | Away win (CI) | Tie | Margin, home - away (90% PI) | Total (90% PI) | Missing inputs |
|---|---|---|---|---|---|---|---|---|---|
| MIN @ NE | Fri 12/11 01:15Z | team ratings only; no market line | **NE** 56.4% | 56.4% (55.3%-57.5%) | 43.0% (41.8%-44.1%) | 0.6% | +2.2 (-19 to +24) | 39.9 (19 to 62) | 4 |
| ATL @ CLE | Sun 12/13 18:00Z | team ratings only; no market line | **CLE** 56.4% | 56.4% (54.5%-58.3%) | 43.0% (41.1%-44.8%) | 0.6% | +2.2 (-19 to +24) | 39.3 (18 to 62) | 4 |
| BUF @ GB | Mon 12/14 01:20Z | team ratings only; no market line | **BUF** 66.1% | 33.3% (30.9%-35.8%) | 66.1% (63.6%-68.5%) | 0.6% | -5.6 (-28 to +16) | 45.0 (23 to 68) | 4 |
| CHI @ MIA | Sun 12/13 18:00Z | team ratings only; no market line | **CHI** 77.0% | 22.5% (20.2%-24.9%) | 77.0% (74.6%-79.3%) | 0.5% | -9.9 (-32 to +10) | 43.0 (22 to 65) | 4 |
| DEN @ NYJ | Sun 12/13 18:00Z | team ratings only; no market line | **DEN** 62.0% | 37.4% (33.8%-41.2%) | 62.0% (58.2%-65.6%) | 0.6% | -4.1 (-26 to +17) | 42.6 (21 to 65) | 4 |
| HOU @ WAS | Sun 12/13 18:00Z | team ratings only; no market line | **HOU** 57.8% | 41.6% (39.4%-43.7%) | 57.8% (55.6%-60.0%) | 0.6% | -2.7 (-25 to +19) | 44.2 (23 to 67) | 4 |
| IND @ PHI | Sun 12/13 18:00Z | team ratings only; no market line | **PHI** 56.0% | 56.0% (52.9%-59.1%) | 43.3% (40.3%-46.5%) | 0.6% | +2.1 (-20 to +24) | 41.5 (20 to 64) | 4 |
| KC @ CIN | Sun 12/13 21:25Z | team ratings only; no market line | **CIN** 51.1% | 51.1% (49.1%-53.2%) | 48.2% (46.2%-50.3%) | 0.6% | +0.5 (-21 to +23) | 46.7 (25 to 69) | 4 |
| LAC @ LV | Sun 12/13 21:05Z | team ratings only; no market line | **LV** 62.9% | 62.9% (59.2%-66.5%) | 36.5% (32.9%-40.2%) | 0.6% | +4.4 (-17 to +27) | 45.5 (24 to 68) | 4 |
| LA @ SF | Sun 12/13 21:25Z | team ratings only; no market line | **SF** 53.4% | 53.4% (51.1%-55.7%) | 46.0% (43.7%-48.3%) | 0.6% | +1.2 (-21 to +23) | 49.6 (28 to 73) | 4 |
| NO @ CAR | Sun 12/13 18:00Z | team ratings only; no market line | **CAR** 62.3% | 62.3% (59.8%-64.8%) | 37.1% (34.6%-39.6%) | 0.6% | +4.2 (-17 to +26) | 44.7 (23 to 67) | 4 |
| NYG @ SEA | Sun 12/13 21:25Z | team ratings only; no market line | **SEA** 73.8% | 73.8% (72.4%-75.2%) | 25.7% (24.3%-27.1%) | 0.5% | +8.5 (-12 to +31) | 42.2 (21 to 65) | 4 |
| TB @ BAL | Sun 12/13 18:00Z | team ratings only; no market line | **BAL** 55.3% | 55.3% (51.8%-58.8%) | 44.1% (40.6%-47.6%) | 0.6% | +1.9 (-20 to +24) | 44.6 (23 to 67) | 4 |
| TEN @ DET | Sun 12/13 18:00Z | team ratings only; no market line | **DET** 87.1% | 87.1% (86.2%-87.9%) | 12.6% (11.7%-13.5%) | 0.3% | +15.2 (-6 to +37) | 53.8 (32 to 77) | 4 |
| PIT @ JAX | Tue 12/15 01:15Z | team ratings only; no market line | **JAX** 71.9% | 71.9% (70.8%-72.9%) | 27.6% (26.6%-28.7%) | 0.5% | +7.7 (-14 to +30) | 43.8 (22 to 66) | 4 |

Missing inputs (the forecast does not use them; the betting rules may):

- MIN @ NE: MIN projected starting QB not listed; NE projected starting QB not listed; MIN week 14 injury report not yet in data; NE week 14 injury report not yet in data
- ATL @ CLE: ATL projected starting QB not listed; CLE projected starting QB not listed; ATL week 14 injury report not yet in data; CLE week 14 injury report not yet in data
- BUF @ GB: BUF projected starting QB not listed; GB projected starting QB not listed; BUF week 14 injury report not yet in data; GB week 14 injury report not yet in data
- CHI @ MIA: CHI projected starting QB not listed; MIA projected starting QB not listed; CHI week 14 injury report not yet in data; MIA week 14 injury report not yet in data
- DEN @ NYJ: DEN projected starting QB not listed; NYJ projected starting QB not listed; DEN week 14 injury report not yet in data; NYJ week 14 injury report not yet in data
- HOU @ WAS: HOU projected starting QB not listed; WAS projected starting QB not listed; HOU week 14 injury report not yet in data; WAS week 14 injury report not yet in data
- IND @ PHI: IND projected starting QB not listed; PHI projected starting QB not listed; IND week 14 injury report not yet in data; PHI week 14 injury report not yet in data
- KC @ CIN: KC projected starting QB not listed; CIN projected starting QB not listed; KC week 14 injury report not yet in data; CIN week 14 injury report not yet in data
- LAC @ LV: LAC projected starting QB not listed; LV projected starting QB not listed; LAC week 14 injury report not yet in data; LV week 14 injury report not yet in data
- LA @ SF: LA projected starting QB not listed; SF projected starting QB not listed; LA week 14 injury report not yet in data; SF week 14 injury report not yet in data
- NO @ CAR: NO projected starting QB not listed; CAR projected starting QB not listed; NO week 14 injury report not yet in data; CAR week 14 injury report not yet in data
- NYG @ SEA: NYG projected starting QB not listed; SEA projected starting QB not listed; NYG week 14 injury report not yet in data; SEA week 14 injury report not yet in data
- TB @ BAL: TB projected starting QB not listed; BAL projected starting QB not listed; TB week 14 injury report not yet in data; BAL week 14 injury report not yet in data
- TEN @ DET: TEN projected starting QB not listed; DET projected starting QB not listed; TEN week 14 injury report not yet in data; DET week 14 injury report not yet in data
- PIT @ JAX: PIT projected starting QB not listed; JAX projected starting QB not listed; PIT week 14 injury report not yet in data; JAX week 14 injury report not yet in data

