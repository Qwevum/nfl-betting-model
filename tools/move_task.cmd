@echo off
rem Scheduled PM-MOVE paper strategy (docs/POLYMARKET.md, "PM-MOVE"). Runs from the repo folder (the main
rem checkout); output appended to logs\move_task.log. Paper only: public prices, never places an order.
rem 1) move-forecast: if a game enters its entry window within 24 h without a recorded forecast that has
rem    own_line, run `python run.py forecast` for that week (free: nflverse only, no Odds API; only from
rem    committed code; the check is recorded in logs\polymarket_move.jsonl).
rem 2) move-scan logs signals, entries and price observations.
rem 3) move-exit closes positions due now or before the next run; its wait ends 110 min after this task
rem    started (--started), so a slow forecast never pushes it past the task's time limit.
cd /d "%~dp0.."
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "START="
for /f %%t in ('%PY% -c "import time; print(int(time.time()))"') do set "START=%%t"
echo ===== %DATE% %TIME% (python: %PY%, start %START%) ===== >> logs\move_task.log
"%PY%" -m polymarket.run move-forecast >> logs\move_task.log 2>&1
echo move-forecast exit code %ERRORLEVEL% >> logs\move_task.log
"%PY%" -m polymarket.run move-scan >> logs\move_task.log 2>&1
echo move-scan exit code %ERRORLEVEL% >> logs\move_task.log
if defined START (
    "%PY%" -m polymarket.run move-exit --started %START% >> logs\move_task.log 2>&1
) else (
    "%PY%" -m polymarket.run move-exit >> logs\move_task.log 2>&1
)
echo move-exit exit code %ERRORLEVEL% >> logs\move_task.log
