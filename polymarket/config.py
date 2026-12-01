"""Polymarket paper-trading settings.

Defaults live here; a `[polymarket]` table in the repo's `settings.toml` overrides any of them:

    [polymarket]
    bankroll = 1000.0
    min_edge = 0.03

Validated on creation like nflmodel/config.py: wrong types, non-finite numbers and values
outside their sensible range raise SettingsError, so a typo cannot silently change sizing.
The live_* settings (real money) also have ceilings in code, LIVE_HARD_MAX / LIVE_HARD_MIN:
settings.toml can tighten them, never loosen them.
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
    # ---- LIVE trading (real money; polymarket/live.py). Each value can only be tightened below
    # the ceilings in LIVE_HARD_MAX / LIVE_HARD_MIN, which are code, not configuration.
    live_bankroll: float = 100.0                   # $; separate from the paper bankroll
    live_kelly_fraction: float = 0.25
    live_max_trade_fraction: float = 0.02          # one order's cost <= 2% of the live bankroll
    live_max_week_exposure_fraction: float = 0.10  # open cost in one NFL week <= 10%
    live_daily_loss_limit_fraction: float = 0.05   # settled loss over the last 24 h >= this: lockout
    live_weekly_loss_limit_fraction: float = 0.10  # settled loss over the last 7 days >= this: lockout
    live_max_orders_per_run: int = 5
    live_cancel_minutes_before_kickoff: float = 30.0   # resting orders expire/cancel this long before kickoff

    def __post_init__(self):
        validate(self)


# Ceilings for the live settings. settings.toml may set lower values, never higher; raising one
# is a code change that goes through review.
LIVE_HARD_MAX = {
    "live_bankroll": 100.0,
    "live_kelly_fraction": 0.25,
    "live_max_trade_fraction": 0.02,
    "live_max_week_exposure_fraction": 0.10,
    "live_daily_loss_limit_fraction": 0.05,
    "live_weekly_loss_limit_fraction": 0.10,
    "live_max_orders_per_run": 5,
}
LIVE_HARD_MIN = {"live_cancel_minutes_before_kickoff": 5.0}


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
    ("live_bankroll", 0, False, 1e9, True),
    ("live_kelly_fraction", 0, False, 1, True),
    ("live_max_trade_fraction", 0, False, 1, True),
    ("live_max_week_exposure_fraction", 0, False, 1, True),
    ("live_daily_loss_limit_fraction", 0, False, 1, True),
    ("live_weekly_loss_limit_fraction", 0, False, 1, True),
    ("live_max_orders_per_run", 0, False, 1000, True),
    ("live_cancel_minutes_before_kickoff", 0, False, 24 * 60, True),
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
    errors += live_limit_errors(s)
    if errors:
        raise SettingsError("invalid settings: " + "; ".join(errors))


def live_limit_errors(s) -> list[str]:
    """Violations of the hard live ceilings. Also called by polymarket/live.py before every order."""
    errors = []
    for name, cap in LIVE_HARD_MAX.items():
        v = getattr(s, name, None)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v > cap:
            errors.append(f"polymarket.{name}={v!r} exceeds the hard limit {cap:g} (a code constant)")
    v = getattr(s, "live_max_orders_per_run", None)
    if not isinstance(v, int) or isinstance(v, bool):
        errors.append(f"polymarket.live_max_orders_per_run must be a whole number, got {v!r}")
    for name, floor in LIVE_HARD_MIN.items():
        v = getattr(s, name, None)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < floor:
            errors.append(f"polymarket.{name}={v!r} is below the hard minimum {floor:g} (a code constant)")
    return errors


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
