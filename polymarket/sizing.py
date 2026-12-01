"""Position size for one paper trade: fractional Kelly, then hard caps.

Kelly for a contract costing c all-in (price + taker fee per contract) that pays $1 with
probability q (we use q = expected payout = p_win + 0.5 p_tie; ties are ~0.3% of NFL games):
    f* = (q - c) / (1 - c)      share of bankroll spent on contracts
Stake = kelly_fraction x f* x bankroll, then capped by
    * max_trade_fraction x bankroll                 (one trade),
    * weekly room = max_week_exposure_fraction x bankroll - open cost this NFL week,
    * the contracts resting at the best price (a limit order at that price, never walking the book).
Contracts are whole numbers, rounded down.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import edge


@dataclass(frozen=True)
class Size:
    contracts: int
    cost: float           # contracts x price + rounded taker fee
    fee: float
    kelly_full: float     # f*
    binding: str          # which limit set the size


def kelly_full(q: float, all_in_cost: float) -> float:
    if not 0 < all_in_cost < 1:
        return 0.0
    return max(0.0, (q - all_in_cost) / (1.0 - all_in_cost))


def size_trade(q: float, price: float, depth: float, bankroll: float, week_open_cost: float, s) -> Size:
    c = price + s.taker_fee_coefficient * price * (1 - price)
    f = kelly_full(q, c)
    limits = {"kelly": s.kelly_fraction * f * bankroll,
              "per-trade cap": s.max_trade_fraction * bankroll,
              "weekly exposure cap": max(0.0, s.max_week_exposure_fraction * bankroll - week_open_cost)}
    binding = min(limits, key=limits.get)
    budget = limits[binding]
    n = math.floor(budget / c + 1e-9) if c > 0 else 0
    if n > depth:
        n, binding = math.floor(depth), "depth at best price"
    # The rounded fee can exceed the unrounded estimate by up to half a cent: shrink until it fits.
    while n > 0 and n * price + edge.taker_fee(n, price, s.taker_fee_coefficient) > budget + 1e-9:
        n -= 1
    fee = edge.taker_fee(n, price, s.taker_fee_coefficient) if n > 0 else 0.0
    return Size(int(n), round(n * price + fee, 6), fee, f, binding)
