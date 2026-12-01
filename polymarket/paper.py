"""Paper trading on Polymarket US: decisions, the hash-chained ledger, settlement and scoring.

Ledger: logs/polymarket_paper.jsonl, written only through nflmodel/store.append (append-only,
hash-chained; `python run.py verify-log` checks it). It is separate from the OL1-paper
experiment's logs/paper_forecasts.jsonl. Record kinds:
  run         one per `paper` run: forecast provenance, settings, counts
  evaluation  one per matched game per run, traded or not (scoring uses every game, not just trades)
  unmatched   a market or forecast that could not be paired, with the reason
  settlement  one per market once the exchange has settled it, with the game result

Paper fill assumption (optimistic): a limit order at the best price fills immediately, in full,
for at most the contracts resting at that price, and pays the taker fee.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

from nflmodel import store
from nflmodel.timeutil import parse_utc

from . import edge, sizing
from .markets import GameMarket, Top

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "logs" / "polymarket_paper.jsonl"


def _store(path):
    return path or STORE   # resolved at call time so tests can redirect STORE


def records(path: Path | None = None, kind: str | None = None) -> list[dict]:
    recs = store.read(_store(path))
    return [r for r in recs if kind is None or r["kind"] == kind]


# ---------------------------------------------------------------- accounting from the ledger

def settlements(path: Path | None = None) -> dict[str, dict]:
    return {r["data"]["market_slug"]: r for r in records(path, "settlement")}


def trade_pnl(ev: dict, settle_long: float) -> float:
    per = settle_long if ev["side"] == "away" else 1.0 - settle_long
    return ev["contracts"] * per - ev["cost"]


def book_state(path: Path | None = None, today: str | None = None) -> dict:
    """Open positions, open cost per (season, week), settled P&L and today's settled P&L."""
    settled = settlements(path)
    open_pos, week_cost, pnl, pnl_today = {}, defaultdict(float), 0.0, 0.0
    for r in records(path, "evaluation"):
        d = r["data"]
        if not d.get("contracts"):
            continue
        s = settled.get(d["market_slug"])
        if s is None:
            open_pos[d["market_slug"]] = d
            week_cost[(d["season"], d["week"])] += d["cost"]
        else:
            p = trade_pnl(d, s["data"]["settlement_long"])
            pnl += p
            if today and s["recorded_utc"][:10] == today:
                pnl_today += p
    return {"open": open_pos, "week_cost": dict(week_cost), "pnl": pnl, "pnl_today": pnl_today}


# ---------------------------------------------------------------- one decision

def evaluate(fc: dict, mkt: GameMarket, top: Top, s, *, now: pd.Timestamp, bankroll: float,
             week_open_cost: float, already_open: bool, loss_limit_hit: bool) -> dict:
    """The paper decision for one matched game. Returns the evaluation record (not written)."""
    p_home, p_away, p_tie = (float(fc[k]) for k in ("p_home", "p_away", "p_tie"))
    pay = {"away": edge.expected_payout(p_away, p_tie), "home": edge.expected_payout(p_home, p_tie)}
    cons_away, cons_home = edge.novig(fc.get("away_moneyline"), fc.get("home_moneyline"))
    px = {sd: top.side(sd) for sd in ("away", "home")}
    edges = {sd: (None if px[sd][0] is None else edge.edge_per_contract(pay[sd], px[sd][0], s.taker_fee_coefficient))
             for sd in ("away", "home")}
    valid = {sd: e for sd, e in edges.items() if e is not None}
    side = max(valid, key=valid.get) if valid else None
    reasons = []
    kick = parse_utc(fc["kickoff_utc"])
    if not mkt.tradable or top.state != "MARKET_STATE_OPEN":
        reasons.append(f"market not open ({top.state or mkt.status})")
    if (kick - now).total_seconds() / 60 < s.min_minutes_to_kickoff:
        reasons.append(f"kickoff within {s.min_minutes_to_kickoff:g} min")
    spread = top.spread
    if spread is None:
        reasons.append("one side of the book is empty")
    elif spread <= 0:
        reasons.append("crossed or locked book")
    elif spread > s.max_spread + 1e-9:
        reasons.append(f"spread {spread:.4f} > {s.max_spread:g}")
    price, depth = px[side] if side else (None, 0.0)
    e = edges.get(side) if side else None
    if price is not None and not edge.on_tick(price, mkt.tick):
        reasons.append(f"price {price} is off the {mkt.tick:g} grid")
    if e is not None and e < s.min_edge:
        reasons.append(f"edge {e:+.4f} < {s.min_edge:g}")
    if side and depth < s.min_depth:
        reasons.append(f"depth {depth:g} < {s.min_depth:g} contracts at best price")
    if s.require_consensus and (cons_away is None or cons_home is None):
        reasons.append("no sportsbook consensus moneyline (model not market-anchored)")
    if already_open:
        reasons.append("already holding a paper position in this market")
    if loss_limit_hit:
        reasons.append("daily loss limit reached")
    size = sizing.Size(0, 0.0, 0.0, 0.0, "")
    if not reasons and side:
        size = sizing.size_trade(pay[side], price, depth, bankroll, week_open_cost, s)
        if size.contracts < 1:
            reasons.append(f"size rounds to 0 contracts ({size.binding})")
        else:
            e_final = edge.edge_per_contract(pay[side], price, s.taker_fee_coefficient, size.contracts)
            if e_final < s.min_edge:
                reasons.append(f"edge after rounded fee {e_final:+.4f} < {s.min_edge:g}")
                size = sizing.Size(0, 0.0, 0.0, size.kelly_full, size.binding)
    if reasons:
        size = sizing.Size(0, 0.0, 0.0, size.kelly_full, size.binding)
    team = fc["away_team"] if side == "away" else fc["home_team"] if side == "home" else None
    return {
        "game_id": fc["game_id"], "season": int(fc["season"]), "week": int(fc["week"]),
        "kickoff_utc": fc["kickoff_utc"], "away_team": fc["away_team"], "home_team": fc["home_team"],
        "event_slug": mkt.event_slug, "market_slug": mkt.market_slug,
        "forecast_run_id": fc.get("run_id"), "forecast_hash": fc.get("hash"),
        "forecast_recorded_utc": fc.get("recorded_utc"),
        "p_home": p_home, "p_away": p_away, "p_tie": p_tie, "margin_basis": fc.get("margin_basis"),
        "payout_away": pay["away"], "payout_home": pay["home"],
        "consensus_away": cons_away, "consensus_home": cons_home,
        "away_moneyline": fc.get("away_moneyline"), "home_moneyline": fc.get("home_moneyline"),
        "best_bid": top.best_bid, "bid_qty": top.bid_qty, "best_ask": top.best_ask, "ask_qty": top.ask_qty,
        "spread": spread, "mid": top.mid, "tick": mkt.tick, "book_state": top.state,
        "edge_away": edges["away"], "edge_home": edges["home"],
        "side": side, "team": team, "price": price, "depth": depth, "edge": e,
        # instrument order a live version would send: buy the away instrument at the ask, or
        # sell it at the bid to buy the home team (limit orders only)
        "order": None if not side else ("buy" if side == "away" else "sell"),
        "limit_price": None if not side else (top.best_ask if side == "away" else top.best_bid),
        "contracts": size.contracts, "fee": size.fee, "cost": size.cost,
        "kelly_full": size.kelly_full, "binding": size.binding,
        "action": f"PAPER BUY {team}" if size.contracts else "PASS",
        "reasons": "; ".join(reasons),
    }


# ---------------------------------------------------------------- settlement and scoring

def outcome_from_result(result) -> float | None:
    """Away-side outcome from nflverse `result` (home score - away score): 1, 0.5 or 0."""
    if result is None or (isinstance(result, float) and math.isnan(result)):
        return None
    return 0.5 if result == 0 else (1.0 if result < 0 else 0.0)


def settlement_record(ev: dict, settle_long: float, result) -> dict:
    expected = outcome_from_result(result)
    if expected is None:
        check = "no game result yet"
    elif abs(expected - settle_long) < 1e-9:
        check = "ok"
    else:
        check = "MISMATCH: exchange settlement differs from the game result (postponed/LFMP?)"
    return {"market_slug": ev["market_slug"], "game_id": ev["game_id"], "season": ev["season"],
            "week": ev["week"], "settlement_long": settle_long, "result": result,
            "outcome_away": expected, "check": check}


def _latest_pre_kick(evals: list[dict]) -> dict[str, dict]:
    """The last evaluation of each market made before kickoff (the one we would have acted on)."""
    out = {}
    for r in evals:
        d = r["data"]
        if parse_utc(r["recorded_utc"]) < parse_utc(d["kickoff_utc"]):
            out[d["market_slug"]] = {**d, "recorded_utc": r["recorded_utc"]}
    return out


def brier(p, y) -> float | None:
    pairs = [(a, b) for a, b in zip(p, y) if a is not None and b is not None]
    return sum((a - b) ** 2 for a, b in pairs) / len(pairs) if pairs else None


def calibration(p, y, bins: int = 5) -> list[dict]:
    rows = defaultdict(list)
    for a, b in zip(p, y):
        if a is not None and b is not None:
            rows[min(int(a * bins), bins - 1)].append((a, b))
    return [{"bin": f"{k / bins:.1f}-{(k + 1) / bins:.1f}", "n": len(v),
             "mean_prob": sum(a for a, _ in v) / len(v), "observed": sum(b for _, b in v) / len(v)}
            for k, v in sorted(rows.items())]


def score(path: Path | None = None) -> dict:
    """Trading results and probability scores from the ledger (settled markets only)."""
    settled = settlements(path)
    evals = records(path, "evaluation")
    trades = []
    for r in evals:
        d = r["data"]
        if d.get("contracts") and d["market_slug"] in settled:
            sd = settled[d["market_slug"]]["data"]
            per = sd["settlement_long"] if d["side"] == "away" else 1 - sd["settlement_long"]
            trades.append({**d, "settle": per, "pnl": trade_pnl(d, sd["settlement_long"])})
    cost = sum(t["cost"] for t in trades)
    pnl = sum(t["pnl"] for t in trades)
    wins = sum(1 for t in trades if t["settle"] == 1)
    ties = sum(1 for t in trades if t["settle"] == 0.5)
    games = [g for slug, g in _latest_pre_kick(evals).items()
             if slug in settled and settled[slug]["data"]["outcome_away"] is not None]
    y = [settled[g["market_slug"]]["data"]["outcome_away"] for g in games]
    probs = {"model": [g["payout_away"] for g in games],
             "polymarket": [g["mid"] for g in games],
             "consensus": [g["consensus_away"] for g in games]}
    return {"trades": trades, "n_trades": len(trades), "cost": cost, "pnl": pnl,
            "roi": pnl / cost if cost else None,
            "hit_rate": wins / (len(trades) - ties) if len(trades) - ties > 0 else None, "ties": ties,
            "n_games": len(games), "brier": {k: brier(v, y) for k, v in probs.items()},
            "calibration": {k: calibration(v, y) for k, v in probs.items() if k != "consensus"},
            "mismatches": [s["data"] for s in settled.values() if s["data"]["check"].startswith("MISMATCH")]}
