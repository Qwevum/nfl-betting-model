"""Edge per contract on a Polymarket US NFL game market.

A team contract pays $1 if the team wins, $0.50 on a tie, $0 otherwise, so its expected payout is
    E = p_win + 0.5 x p_tie.
Buying at price p as a taker costs p + fee, with the API taker fee (docs.polymarket.us/fees)
    fee = coefficient x C x p x (1 - p), rounded to the cent with banker's rounding.
Edge per contract = E - p - fee/C. The temporary API taker rebate is ignored on purpose.
"""
from __future__ import annotations

import math
from decimal import ROUND_HALF_EVEN, Decimal


def expected_payout(p_win: float, p_tie: float) -> float:
    return p_win + 0.5 * p_tie


def fee_exact(contracts: float, price: float, coefficient: float) -> float:
    return coefficient * contracts * price * (1.0 - price)


def taker_fee(contracts: float, price: float, coefficient: float) -> float:
    """Fee charged on one fill, rounded to $0.01 half-to-even (as the exchange does)."""
    exact = Decimal(repr(coefficient)) * Decimal(repr(contracts)) * Decimal(repr(price)) * \
        (Decimal(1) - Decimal(repr(price)))
    return float(exact.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))


MAKER_FEE_BPS = 0   # makers pay no fee (docs.polymarket.us/fees); live.py aborts if a preview disagrees


def maker_fee(contracts: float, price: float) -> float:
    """Fee on a post-only (maker) fill: zero. The live preview check compares this assumption with
    the exchange's previewed maker commission and aborts the order if they differ."""
    return 0.0


def fee_flag(listed: list[float], assumed: float) -> str | None:
    """A warning when the markets' listed `feeCoefficient` differs from the taker coefficient the edge
    math uses (None: they agree). docs.polymarket.us/fees: API taker trades pay a flat 0.0695; 0.11 is
    the app's tier-1 taker rate. Unconfirmed until a real order preview or fill shows the fee charged."""
    other = [x for x in listed if abs(x - assumed) > 1e-12]
    if not other:
        return None
    return (f"FEE UNCONFIRMED: these markets list feeCoefficient {', '.join(f'{x:g}' for x in other)}; the taker "
            f"edge math uses {assumed:g} (docs.polymarket.us/fees: API taker rate; 0.11 is the app's tier-1 rate). "
            f"At p = 0.5 the difference is {abs(max(other, key=lambda x: abs(x - assumed)) - assumed) * 0.25 * 100:.2f}"
            " cents per contract per taker trade. Not confirmed by an order preview yet.")


def edge_per_contract(payout: float, price: float, coefficient: float, contracts: float | None = None) -> float:
    """E - p - fee per contract. Without `contracts` the unrounded fee rate is used (screening);
    with it, the rounded fee for that order size (final check)."""
    if contracts is None:
        return payout - price - coefficient * price * (1.0 - price)
    return payout - price - taker_fee(contracts, price, coefficient) / contracts


def american_to_prob(odds) -> float | None:
    """Implied probability (with vig) of an American price; None if missing or invalid."""
    try:
        a = float(odds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(a) or -100 < a < 100:
        return None
    return -a / (-a + 100) if a < 0 else 100 / (a + 100)


def novig(away_ml, home_ml) -> tuple[float | None, float | None]:
    """No-vig (multiplicative) probabilities from the two consensus moneylines.

    A US two-way moneyline refunds ties, so these are P(win | no tie), and comparable to a
    Polymarket price only up to the tie probability (~0.3% for an NFL game)."""
    a, h = american_to_prob(away_ml), american_to_prob(home_ml)
    if a is None or h is None:
        return None, None
    return a / (a + h), h / (a + h)


def on_tick(price: float, tick: float) -> bool:
    return abs(price / tick - round(price / tick)) < 1e-6
