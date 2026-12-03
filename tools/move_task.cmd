@echo off
rem Scheduled PM-MOVE paper strategy (docs/POLYMARKET.md, "PM-MOVE"). Runs from the repo folder (the main
rem checkout); output appended to logs\move_task.log. Paper only: public prices, never places an order.
rem move-scan logs signals, entries and price observations; move-exit then closes positions due now or
rem before the next run (it waits up to 110 min for them).
cd /d "%~dp0.."
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
echo ===== %DATE% %TIME% (python: %PY%) ===== >> logs\move_task.log
"%PY%" -m polymarket.run move-scan >> logs\move_task.log 2>&1
echo move-scan exit code %ERRORLEVEL% >> logs\move_task.log
"%PY%" -m polymarket.run move-exit >> logs\move_task.log 2>&1
echo move-exit exit code %ERRORLEVEL% >> logs\move_task.log
