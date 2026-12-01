@echo off
rem Scheduled in-game recorder (README: "Recording in-game prices"). Runs from the repo folder; output appended to logs\record_task.log.
rem Records every game kicking off in the next 24 h, waiting between games, then exits. Read-only: never trades.
cd /d "%~dp0.."
echo ===== %DATE% %TIME% ===== >> logs\record_task.log
python -m polymarket.run record >> logs\record_task.log 2>&1
echo exit code %ERRORLEVEL% >> logs\record_task.log
