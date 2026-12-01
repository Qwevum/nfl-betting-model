"""Polymarket paper-trading settings.

Defaults live here; a `[polymarket]` table in the repo's `settings.toml` overrides any of them:

    [polymarket]
    bankroll = 1000.0
    min_edge = 0.03

Validated on creation like nflmodel/config.py: wrong types, non-finite numbers and values
outside their sensible range raise SettingsError, so a typo cannot silently change sizing.
Units: money in US dollars; prices and edges in dollars per contract (a contract pays $1).
"""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path

from nflmodel.config import SettingsError

ROOT = Path(__file__).resolve().parent.parent
TABLE = "polymarket"


@dataclass(frozen=True)
class PolymarketSettings:
    # Paper bankroll before any settled paper P&L (dollars).
    bankroll: float = 1000.0
    # Sizing
    kelly_fraction: float = 0.25           # share of full Kelly
    max_trade_fraction: float = 0.02       # cost of one trade (price + fee) <= 2% of bankroll
    max_week_exposure_fraction: float = 0.10   # open cost across one NFL week <= 10% of bankroll
    # Filters
    min_edge: float = 0.03                 # $ per contract after the taker fee
    max_spread: float = 0.03               # best ask - best bid, $ per contract
    min_depth: float = 100.0               # contracts resting at the best price we would take
    daily_loss_limit_fraction: float = 0.05    # settled paper loss today >= this x bankroll: no new trades
    # Fees: API taker fee = coefficient x C x p x (1 - p), rounded to the cent (half to even).
    # The temporary 70% API taker rebate (through 2026-12-31) is deliberately ignored.
    taker_fee_coefficient: float = 0.0695
    # Inputs
    max_forecast_age_hours: float = 96.0   # game forecast older than this: not used
    min_minutes_to_kickoff: float = 15.0   # no paper trades this close to (or after) kickoff
    kickoff_match_minutes: float = 90.0    # market start time vs forecast kickoff tolerance
    # No paper trade without the sportsbook consensus moneyline: without it the model's probability
    # is not market-anchored (e.g. "team ratings only") and the consensus column cannot be checked.
    require_consensus: bool = True

    def __post_init__(self):
        validate(self)


# (name, lower, lower_inclusive, upper, upper_inclusive)
_RULES = [
    ("bankroll", 0, False, 1e9, True),
    ("kelly_fraction", 0, False, 1, True),
    ("max_trade_fraction", 0, False, 1, True),
    ("max_week_exposure_fraction", 0, False, 1, True),
    ("min_edge", 0, True, 1, False),
    ("max_spread", 0, False, 1, False),
    ("min_depth", 0, True, 1e9, True),
    ("daily_loss_limit_fraction", 0, False, 1, True),
    ("taker_fee_coefficient", 0, True, 1, False),
    ("max_forecast_age_hours", 0, False, 24 * 30, True),
    ("min_minutes_to_kickoff", 0, True, 7 * 24 * 60, True),
    ("kickoff_match_minutes", 0, True, 24 * 60, True),
]


def validate(s: PolymarketSettings) -> None:
    errors = []
    for name, lo, lo_inc, hi, hi_inc in _RULES:
        v = getattr(s, name)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            errors.append(f"polymarket.{name} must be a number, got {v!r}")
            continue
        if not math.isfinite(v):
            errors.append(f"polymarket.{name} must be finite, got {v!r}")
            continue
        if (v < lo) or (v == lo and not lo_inc) or (v > hi) or (v == hi and not hi_inc):
            rng = f"{'[' if lo_inc else '('}{lo:g}, {hi:g}{']' if hi_inc else ')'}"
            errors.append(f"polymarket.{name}={v!r} outside {rng}")
    if not isinstance(s.require_consensus, bool):
        errors.append(f"polymarket.require_consensus must be true or false, got {s.require_consensus!r}")
    if not errors and s.max_trade_fraction > s.max_week_exposure_fraction:
        errors.append("polymarket.max_trade_fraction must not exceed max_week_exposure_fraction")
    if errors:
        raise SettingsError("invalid settings: " + "; ".join(errors))


def load(path: Path | None = None, **overrides) -> PolymarketSettings:
    path = path or ROOT / "settings.toml"
    data = {}
    if path.exists():
        table = tomllib.loads(path.read_text()).get(TABLE, {})
        if not isinstance(table, dict):
            raise SettingsError(f"[{TABLE}] in {path.name} must be a table")
        unknown = set(table) - {f.name for f in fields(PolymarketSettings)}
        if unknown:
            raise SettingsError(f"unknown [{TABLE}] settings in {path.name}: {sorted(unknown)}")
        data.update(table)
    data.update({k: v for k, v in overrides.items() if v is not None})
    return replace(PolymarketSettings(), **data)
