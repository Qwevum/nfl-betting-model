# NFL betting model: Polymarket US

**What it does.** Forecasts every NFL game (win, tie and loss probabilities, margin and total) and
compares each forecast with the **Polymarket US** price, after fees. It paper-trades every game,
records in-game Polymarket prices, and can place small real-money orders when you run live mode by
hand. The model has **no demonstrated edge** over the market: its probability is anchored to the
sportsbook consensus, and every strategy search so far has failed out of sample
([docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), OL1 and PM-ROI). Treat live trading as a small, capped
experiment.

**Weekly routine** (commands in the [Quick start](#quick-start-copy-paste-commands-windows-powershell)):
1. After Monday night's game: `python run.py forecast --week N`, then `python -m polymarket.run paper --week N`.
2. Game days: the scheduled recorder captures in-game prices.
3. After the games: `python -m polymarket.run settle`, then `python run.py verify-log`, then commit.
4. Optional, by hand only: `python -m polymarket.run live --week N --mode live`.

**Scheduled tasks** (Windows Task Scheduler, running in the checkout of `main`; see CLAUDE.md):
* `nfl-collect` every 6 h: sportsbook odds and injury snapshots (`tools/collect_task.cmd`; spends Odds API credits)
* `nfl-record` daily at 08:00: in-game Polymarket prices (`tools/record_task.cmd`; free, read-only)
* `nfl-move` every 2 h at :30: the PM-MOVE paper strategy (`tools/move_task.cmd`; free, paper only)

**Where results are:**
* `reports/<season>_week<NN>_forecast.md`: each week's game forecasts
* `python -m polymarket.run settle`: paper and live P&L side by side
* `logs/*.jsonl`: every forecast, paper decision, live order, collection and recording, hash-chained
  (`python run.py verify-log` checks them); `snapshots/<run_id>/`: each run's exact inputs
* `ticks/`: recorded in-game prices; `docs/EXPERIMENTS.md`: every experiment and its result

**More detail:** [docs/POLYMARKET.md](docs/POLYMARKET.md) (paper, recording, live trading, limits),
[docs/SPORTSBOOK_MODEL.md](docs/SPORTSBOOK_MODEL.md) (how the forecasts and probabilities are made,
validation, sportsbook betting), [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md),
[docs/UNCERTAINTY.md](docs/UNCERTAINTY.md), [docs/CHANGES.md](docs/CHANGES.md).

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
kicking off in the next 24 h, then exits; see [Recording in-game prices](docs/POLYMARKET.md#recording-in-game-prices-python--m-polymarketrun-record))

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
[Live trading](docs/POLYMARKET.md#live-trading-real-money-python--m-polymarketrun-live---mode-live) first.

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
python -m polymarket.run paper        # Polymarket US paper decisions for this week
python -m polymarket.run settle       # settle paper and live trades; side by side, plus Brier and calibration
python -m polymarket.run live         # live order plan (sends nothing); --mode live = REAL ORDERS, by hand only
python -m polymarket.run live-cancel  # cancel all resting live orders; live-reset clears a loss-limit lockout
python -m polymarket.run record       # record in-game Polymarket prices for games in the next 24 h (read-only)
python -m polymarket.run ticks        # list recorded in-game price files, check their hashes
python -m polymarket.run move-forecast  # PM-MOVE: record forecasts for weeks entering the window (--dry-run)
python -m polymarket.run move-scan    # PM-MOVE paper: enter early toward the model (--dry-run: table only)
python -m polymarket.run move-exit    # PM-MOVE paper: close positions 30 min before kickoff
python -m polymarket.run move-settle  # PM-MOVE paper: P&L per variant, CI, fill rate, baseline
python run.py validate                # out-of-sample validation (about 6 minutes)
python run.py compare-models          # legacy vs model vs market-only probabilities, dev seasons
python run.py validate-forecasts      # out-of-sample check of forecasts and their intervals (dev seasons)
python run.py simulate-intervals      # known-truth simulation of the probability intervals (~45 min)
python run.py clv-backtest            # opening lines vs close and CLV (needs data/historical_lines.*)
python run.py experiment --group G5   # pre-registered experiments G1-G6 (docs/EXPERIMENTS.md)
# predict / forecast / recommend take --uncertainty fast (default, 100 replicates, cached) | deep (1000) | off
```

Bet only what you can afford to lose.
