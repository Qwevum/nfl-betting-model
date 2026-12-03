"""Every hash-chained log in the repo, checked in one place.

`python run.py verify-log` prints this; live trading (polymarket/live.py) refuses to start unless
it passes. Add any new log to `log_paths()`.
"""
from __future__ import annotations

from pathlib import Path

from nflmodel import store

ROOT = Path(__file__).resolve().parent.parent


def log_paths() -> list[Path]:
    from nflmodel import experiment, paper
    from . import live, move, paper as pm_paper, record
    return [store.FORECASTS, store.GAME_FORECASTS, store.LEDGER, store.COLLECTIONS, experiment.LOG,
            store.WEATHER_ARCHIVE, paper.STORE, pm_paper.STORE, record.STORE, live.STORE,
            move.STORE] + store.archived_logs()


def verify_all() -> tuple[bool, list[str]]:
    """(all ok, one line per check)."""
    from . import record
    ok_all, lines = True, []
    for path in log_paths():
        ok, msg = store.verify(path)
        ok_all &= ok
        name = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        lines.append(f"{name}: {'OK' if ok else 'FAILED'} - {msg}")
    ok, msg = record.verify_files()
    ok_all &= ok
    lines.append(f"ticks/ (files in {record.STORE.name}): {'OK' if ok else 'FAILED'} - {msg}")
    return ok_all, lines
