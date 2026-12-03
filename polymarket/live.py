"""LIVE trading on Polymarket US: real orders, real money. Run by hand only; never scheduled.

    python -m polymarket.run live [--week N]                 plan only: what would be sent (no keys needed)
    python -m polymarket.run live --week N --mode live       place orders, after every gate below
    python -m polymarket.run live-cancel                     cancel every resting order this ledger placed
    python -m polymarket.run live-reset                      clear a loss-limit lockout (typed confirmation)

Orders
  * Limit, post-only (`participateDontInitiate`), joining the best bid of the side we buy, so a fill
    pays the maker fee, which edge.py assumes is 0. Good-till-date: each order expires on the
    exchange `live_cancel_minutes_before_kickoff` before kickoff, and every live run also cancels
    any of our orders still resting inside that window (`live-cancel` does it on demand).
  * `orders.preview` runs immediately before every order. The order is aborted if the previewed
    market, intent, price, quantity, time in force or expiry differ from the request, or if the
    previewed maker commission is not the 0 bps edge.py assumed (or is not reported at all).
  * Away team only for now: buying the home team is a BUY_SHORT order, and the exchange's price
    convention for short intents (long or short price) has not been verified against a real
    order. SHORT_SIDE_VERIFIED below unlocks it after that check, as a reviewed code change.

Idempotency (the API has no client order ID or idempotency key)
  * Each order has a deterministic key, sha256(season|week|game_id|side). An `intent` record with
    the key and the exact request is appended to the ledger BEFORE the request is sent. A key
    that has an intent is never sent again, unless reconciliation proved nothing was placed.
  * A failed `create` is never retried: its outcome is unknown. The next live run reconciles it
    against the exchange's open orders and positions for that market before anything else.
  * A market where the exchange shows any open order or position is never traded again.

Risk limits (settings.toml `[polymarket]` live_* keys; ceilings are code: polymarket/config.py)
  * live_bankroll ($100, separate from paper), 0.25 Kelly, <= 2% per order, <= 10% open exposure
    per NFL week, at most live_max_orders_per_run orders per run. Re-checked before every order.
  * Loss limits: when settled live P&L over the last 24 h (daily) or 7 days (weekly) reaches the
    limit, a `lockout` record is written and every new order is refused until `live-reset`.
  * Kill switch: a file named KILL in the repo root stops all new orders (checked before each).

Gates for --mode live, in order: no KILL file; no active lockout; API keys present; verify-log
passes; reconciliation and sync succeed; buying power covers the total; a typed confirmation of
the full order list and total $ at risk (an interactive terminal is required).

Ledger: logs/polymarket_live.jsonl, hash-chained, in verify-log. Every intent, preview problem,
order, order update (fills, partial fills), cancel, reconciliation, error, lockout and
settlement. Text is passed through client.redact() before it is written, so keys never reach it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pandas as pd

from nflmodel import store
from nflmodel.timeutil import fmt, parse_utc

from . import client as pm, config, edge, sizing
from .markets import Top

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "logs" / "polymarket_live.jsonl"
KILL_FILE = ROOT / "KILL"

SHORT_SIDE_VERIFIED = False      # see module docstring; flip only after a verified real BUY_SHORT order
INTENT = {"away": "ORDER_INTENT_BUY_LONG", "home": "ORDER_INTENT_BUY_SHORT"}
OPEN_STATUS = "MARKET_STATUS_OPEN"
RESTING = {"ORDER_STATE_NEW", "ORDER_STATE_PENDING_NEW", "ORDER_STATE_PARTIALLY_FILLED",
           "ORDER_STATE_PENDING_REPLACE", "ORDER_STATE_PENDING_RISK", "ORDER_STATE_PENDING_CANCEL"}
TERMINAL = {"ORDER_STATE_FILLED", "ORDER_STATE_CANCELED", "ORDER_STATE_REJECTED", "ORDER_STATE_EXPIRED",
            "ORDER_STATE_REPLACED"}
DAY_H, WEEK_H = 24, 24 * 7


class LiveRefused(RuntimeError):
    """A gate or limit refused the run; nothing (more) is sent."""


def _store(path):
    return path or STORE


def _kill(path):
    return path or KILL_FILE


# ---------------------------------------------------------------- ledger writes (always redacted)

def _scrub(v, creds):
    if isinstance(v, str):
        return pm.redact(v, creds)
    if isinstance(v, dict):
        return {k: _scrub(x, creds) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_scrub(x, creds) for x in v]
    return v


def write(path, kind: str, rows: list[dict], creds) -> list[dict]:
    return store.append(_store(path), kind, [_scrub(r, creds) for r in rows])


def order_key(season: int, week: int, game_id: str, side: str) -> str:
    """Deterministic per (season, week, game, side): a rerun computes the same key."""
    h = hashlib.sha256(f"{int(season)}|{int(week)}|{game_id}|{side}".encode()).hexdigest()
    return f"pmlive-{h[:20]}"


# ---------------------------------------------------------------- ledger state

def _amt(a) -> float | None:
    try:
        return float((a or {}).get("value")) if isinstance(a, dict) else (None if a is None else float(a))
    except (TypeError, ValueError):
        return None


def snapshot(order: dict) -> dict:
    """The fields of an exchange order we track (from create/retrieve/preview responses)."""
    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    return {"order_id": order.get("id"), "state": order.get("state"),
            "cum_qty": num(order.get("cumQuantity")) or 0.0, "leaves_qty": num(order.get("leavesQuantity")),
            "avg_px": _amt(order.get("avgPx")), "fees": _amt(order.get("commissionNotionalTotalCollected")) or 0.0}


@dataclass
class Position:
    """One order key, rebuilt from the ledger."""
    key: str
    intent: dict
    order_id: str | None = None
    state: str | None = None
    cum_qty: float = 0.0
    leaves_qty: float | None = None
    avg_px: float | None = None
    fees: float = 0.0
    unknown: bool = False          # create failed; outcome not yet reconciled
    absent: bool = False           # reconciliation proved nothing was placed
    settled: dict | None = None

    @property
    def filled_cost(self) -> float:
        px = self.avg_px if self.avg_px is not None else self.intent["price"]
        return self.cum_qty * px + self.fees

    @property
    def resting(self) -> bool:
        return self.order_id is not None and self.state in RESTING

    @property
    def exposure(self) -> float:
        """$ at risk now: filled cost plus resting notional; the whole intent while unknown."""
        if self.settled or self.absent:
            return 0.0
        if self.unknown or self.state is None:
            return float(self.intent["cost"])
        leaves = self.leaves_qty if self.leaves_qty is not None else self.intent["quantity"] - self.cum_qty
        return self.filled_cost + (max(0.0, leaves) * self.intent["price"] if self.resting else 0.0)

    @property
    def blocks_key(self) -> bool:
        return not self.absent


@dataclass
class LedgerState:
    positions: dict[str, Position] = field(default_factory=dict)
    lockouts: list[dict] = field(default_factory=list)     # records (with seq)
    reset_seqs: set = field(default_factory=set)
    settlements: list[dict] = field(default_factory=list)  # records (with seq)

    @property
    def active_lockouts(self) -> list[dict]:
        return [r for r in self.lockouts if r["seq"] not in self.reset_seqs]

    def market_used(self, slug: str) -> bool:
        return any(p.intent["market_slug"] == slug and p.blocks_key for p in self.positions.values())

    def week_exposure(self, season: int, week: int) -> float:
        return sum(p.exposure for p in self.positions.values()
                   if (p.intent["season"], p.intent["week"]) == (season, week))

    def realized(self, now: pd.Timestamp | None = None, hours: float | None = None) -> float:
        out = 0.0
        for r in self.settlements:
            d = r["data"]
            if hours is not None and not (now - pd.Timedelta(hours=hours) <= parse_utc(d["kickoff_utc"]) <= now):
                continue
            out += d["pnl"]
        return out


def ledger_state(path: Path | None = None) -> LedgerState:
    st = LedgerState()
    for r in store.read(_store(path)):
        k, d = r["kind"], r["data"]
        p = st.positions.get(d.get("key")) if isinstance(d, dict) else None
        if k == "intent":
            st.positions[d["key"]] = Position(d["key"], d)
        elif k in ("order", "order_update") and p is not None:
            p.order_id = d.get("order_id") or p.order_id
            p.state = d.get("state") or p.state
            p.cum_qty = d.get("cum_qty") or 0.0
            p.leaves_qty = d.get("leaves_qty")
            p.avg_px = d.get("avg_px") if d.get("avg_px") is not None else p.avg_px
            p.fees = d.get("fees") or 0.0
            p.unknown = False
        elif k == "error" and p is not None and d.get("stage") == "create":
            p.unknown = True
        elif k == "reconcile" and p is not None:
            p.unknown = False
            if d["found"] == "absent":
                p.absent, p.state = True, "ABSENT"
            elif d["found"] == "open_order":
                p.order_id, p.state = d.get("order_id"), d.get("state")
                p.cum_qty, p.leaves_qty = d.get("cum_qty") or 0.0, d.get("leaves_qty")
            elif d["found"] == "position":
                p.state = "POSITION"
                p.cum_qty, p.avg_px, p.fees = d.get("cum_qty") or 0.0, d.get("avg_px"), d.get("fees") or 0.0
        elif k == "settlement" and p is not None:
            p.settled = d
            st.settlements.append(r)
        elif k == "lockout":
            st.lockouts.append(r)
        elif k == "lockout_reset":
            st.reset_seqs.update(d.get("lockout_seqs") or [])
    return st


# ---------------------------------------------------------------- loss limits

def check_loss_limits(s, now: pd.Timestamp, path=None, creds=None) -> list[dict]:
    """Write a lockout when the daily or weekly settled loss reaches its limit. A breach caused by
    the same settlements as an already-recorded (and possibly reset) lockout does not relock."""
    st = ledger_state(path)
    new = []
    for kind, hours, frac_name in (("daily", DAY_H, "live_daily_loss_limit_fraction"),
                                   ("weekly", WEEK_H, "live_weekly_loss_limit_fraction")):
        frac = min(getattr(s, frac_name), config.LIVE_HARD_MAX[frac_name])
        window = [r for r in st.settlements
                  if now - pd.Timedelta(hours=hours) <= parse_utc(r["data"]["kickoff_utc"]) <= now]
        loss = -sum(r["data"]["pnl"] for r in window)
        limit = frac * s.live_bankroll
        if not window or loss < limit - 1e-9:
            continue
        last = max(r["seq"] for r in window)
        if any(lk["data"]["kind"] == kind and lk["data"]["last_settlement_seq"] >= last for lk in st.lockouts):
            continue
        new.append({"kind": kind, "loss": round(loss, 2), "limit": round(limit, 2), "window_hours": hours,
                    "last_settlement_seq": last, "as_of_utc": fmt(now)})
    return write(path, "lockout", new, creds) if new else []


def reset_lockouts(path=None, creds=None) -> dict | None:
    st = ledger_state(path)
    seqs = [r["seq"] for r in st.active_lockouts]
    if not seqs:
        return None
    return write(path, "lockout_reset", [{"lockout_seqs": seqs, "by": "manual (live-reset)"}], creds)[0]


# ---------------------------------------------------------------- planning

@dataclass
class Planned:
    key: str
    fc: dict
    market_slug: str
    side: str
    team: str
    price: float
    quantity: int
    cost: float
    payout: float
    edge: float
    kelly_full: float
    binding: str
    good_till: str
    request: dict

    def intent_record(self, run_id: str) -> dict:
        f = self.fc
        return {"run_id": run_id, "key": self.key, "game_id": f["game_id"], "season": int(f["season"]),
                "week": int(f["week"]), "kickoff_utc": f["kickoff_utc"], "market_slug": self.market_slug,
                "side": self.side, "team": self.team, "intent": self.request["intent"], "price": self.price,
                "quantity": self.quantity, "cost": self.cost, "expected_fee": 0.0, "payout": self.payout,
                "edge": self.edge, "kelly_full": self.kelly_full, "binding": self.binding,
                "good_till_utc": self.good_till, "post_only": True, "request": self.request,
                "forecast_run_id": f.get("run_id"), "forecast_hash": f.get("hash")}


def maker_price(top: Top, side: str) -> float | None:
    """Post-only price for buying `side`: join the best bid on that side of the book."""
    if side == "away":
        return top.best_bid
    return None if top.best_ask is None else round(1.0 - top.best_ask, 6)


def _live_sizing(s) -> SimpleNamespace:
    h = config.LIVE_HARD_MAX
    return SimpleNamespace(kelly_fraction=min(s.live_kelly_fraction, h["live_kelly_fraction"]),
                           max_trade_fraction=min(s.live_max_trade_fraction, h["live_max_trade_fraction"]),
                           max_week_exposure_fraction=min(s.live_max_week_exposure_fraction,
                                                          h["live_max_week_exposure_fraction"]),
                           taker_fee_coefficient=0.0)           # maker: edge.maker_fee() == 0


def bankroll(s, st: LedgerState) -> float:
    return min(s.live_bankroll, config.LIVE_HARD_MAX["live_bankroll"]) + st.realized()


def request_for(slug: str, side: str, price: float, quantity: int, good_till: str) -> dict:
    return {"marketSlug": slug, "intent": INTENT[side], "type": "ORDER_TYPE_LIMIT",
            "price": {"value": f"{price:.4f}", "currency": "USD"}, "quantity": int(quantity),
            "tif": "TIME_IN_FORCE_GOOD_TILL_DATE", "goodTillTime": good_till, "participateDontInitiate": True}


def plan(pairs: list[tuple[dict, object]], tops: dict[str, Top], s, st: LedgerState, *, now: pd.Timestamp
         ) -> tuple[list[Planned], list[dict]]:
    """Orders to send (best edge first, within every cap) and the games passed with reasons."""
    ns = _live_sizing(s)
    bank = bankroll(s, st)
    cancel_min = s.live_cancel_minutes_before_kickoff
    max_orders = min(s.live_max_orders_per_run, config.LIVE_HARD_MAX["live_max_orders_per_run"])
    cands, passes = [], []
    for fc, m in pairs:
        top = tops.get(m.market_slug)
        pay = {"away": edge.expected_payout(float(fc["p_away"]), float(fc["p_tie"])),
               "home": edge.expected_payout(float(fc["p_home"]), float(fc["p_tie"]))}
        prices = {sd: (maker_price(top, sd) if top else None) for sd in ("away", "home")}
        edges = {sd: pay[sd] - p - edge.maker_fee(1, p) for sd, p in prices.items() if p is not None}
        side = max(edges, key=edges.get) if edges else None
        reasons = []
        kick = parse_utc(fc["kickoff_utc"])
        if top is None or top.state != OPEN_STATUS or not m.tradable:
            reasons.append(f"market not open ({top.state if top else 'no quote'})")
        if (kick - now).total_seconds() / 60 < cancel_min + s.min_minutes_to_kickoff:
            reasons.append(f"kickoff within {cancel_min + s.min_minutes_to_kickoff:g} min")
        if top is not None:
            if top.spread is None:
                reasons.append("one side of the book is empty")
            elif top.spread <= 0:
                reasons.append("crossed or locked book")
            elif top.spread > s.max_spread + 1e-9:
                reasons.append(f"spread {top.spread:.4f} > {s.max_spread:g}")
        if side is not None:
            if edges[side] < s.min_edge:
                reasons.append(f"edge {edges[side]:+.4f} < {s.min_edge:g}")
            if not edge.on_tick(prices[side], m.tick):
                reasons.append(f"price {prices[side]} is off the {m.tick:g} grid")
            if side == "home" and not SHORT_SIDE_VERIFIED:
                reasons.append("home side needs BUY_SHORT, whose price convention is not verified yet")
        if s.require_consensus and None in edge.novig(fc.get("away_moneyline"), fc.get("home_moneyline")):
            reasons.append("no sportsbook consensus moneyline (model not market-anchored)")
        key = order_key(fc["season"], fc["week"], fc["game_id"], side or "none")
        if st.market_used(m.market_slug):
            reasons.append("this ledger already has an order in this market")
        if reasons or side is None:
            passes.append({"game_id": fc["game_id"], "side": side, "edge": edges.get(side) if side else None,
                           "reasons": "; ".join(reasons) or "no price"})
            continue
        cands.append((edges[side], fc, m, side, prices[side], pay[side], key))
    out = []
    week_cost: dict[tuple[int, int], float] = {}
    for e, fc, m, side, price, q, key in sorted(cands, key=lambda c: -c[0]):
        wk = (int(fc["season"]), int(fc["week"]))
        used = week_cost.setdefault(wk, st.week_exposure(*wk))
        size = sizing.size_trade(q, price, 1e12, bank, used, ns)
        if size.contracts < 1:
            passes.append({"game_id": fc["game_id"], "side": side, "edge": e,
                           "reasons": f"size rounds to 0 contracts ({size.binding})"})
            continue
        if len(out) >= max_orders:
            passes.append({"game_id": fc["game_id"], "side": side, "edge": e,
                           "reasons": f"max {max_orders} orders per run"})
            continue
        week_cost[wk] = used + size.cost
        team = fc["away_team"] if side == "away" else fc["home_team"]
        good_till = fmt(parse_utc(fc["kickoff_utc"]) - pd.Timedelta(minutes=s.live_cancel_minutes_before_kickoff))
        out.append(Planned(key, fc, m.market_slug, side, team, price, size.contracts, round(size.cost, 6), q, e,
                           size.kelly_full, size.binding, good_till,
                           request_for(m.market_slug, side, price, size.contracts, good_till)))
    return out, passes


# ---------------------------------------------------------------- per-order hard checks

def limit_problems(o: Planned, s, st: LedgerState, *, placed_this_run: int) -> list[str]:
    """Independent re-check of every limit right before an order (not trusting plan())."""
    errs = config.live_limit_errors(s)
    h = config.LIVE_HARD_MAX
    bank = bankroll(s, st)
    if placed_this_run >= min(s.live_max_orders_per_run, h["live_max_orders_per_run"]):
        errs.append("max orders per run reached")
    if not isinstance(o.quantity, int) or o.quantity < 1:
        errs.append(f"quantity {o.quantity!r} is not a positive whole number")
    if not 0 < o.price < 1:
        errs.append(f"price {o.price} outside (0, 1)")
    if abs(o.cost - o.quantity * o.price) > 1e-6:
        errs.append(f"cost {o.cost} != quantity x price (maker fee is 0)")
    trade_cap = min(s.live_max_trade_fraction, h["live_max_trade_fraction"]) * bank
    if o.cost > trade_cap + 1e-9:
        errs.append(f"cost ${o.cost:.2f} > per-order cap ${trade_cap:.2f}")
    week_cap = min(s.live_max_week_exposure_fraction, h["live_max_week_exposure_fraction"]) * bank
    week_now = st.week_exposure(int(o.fc["season"]), int(o.fc["week"]))
    if week_now + o.cost > week_cap + 1e-9:
        errs.append(f"week exposure ${week_now:.2f} + ${o.cost:.2f} > cap ${week_cap:.2f}")
    kelly_cap = min(s.live_kelly_fraction, h["live_kelly_fraction"]) * sizing.kelly_full(o.payout, o.price) * bank
    if o.cost > kelly_cap + 1e-9:
        errs.append(f"cost ${o.cost:.2f} > Kelly stake ${kelly_cap:.2f}")
    if o.request["intent"] == INTENT["home"] and not SHORT_SIDE_VERIFIED:
        errs.append("BUY_SHORT is not verified")
    if not o.request.get("participateDontInitiate"):
        errs.append("order is not post-only")
    if st.active_lockouts:
        errs.append("loss-limit lockout active")
    return errs


def preview_fees(pv: dict) -> dict:
    """Every fee or commission field of a preview, verbatim: the evidence for which fee coefficient the
    exchange applies to our orders (edge.fee_flag). Informational only; preview_problems decides."""
    return {k: v for k, v in (pv or {}).items() if "fee" in k.lower() or "commission" in k.lower()}


def preview_problems(req: dict, pv: dict) -> list[str]:
    """Differences between the request (what edge.py priced) and the exchange's preview."""
    if not pv:
        return ["empty preview response"]
    errs = []
    if pv.get("marketSlug") not in (None, req["marketSlug"]):
        errs.append(f"market {pv.get('marketSlug')} != {req['marketSlug']}")
    if pv.get("intent") not in (None, req["intent"]):
        errs.append(f"intent {pv.get('intent')} != {req['intent']}")
    p = _amt(pv.get("price"))
    if p is None or abs(p - float(req["price"]["value"])) > 1e-9:
        errs.append(f"previewed price {p} != {req['price']['value']}")
    try:
        qty = float(pv.get("quantity"))
    except (TypeError, ValueError):
        qty = None
    if qty is None or abs(qty - req["quantity"]) > 1e-9:
        errs.append(f"previewed quantity {pv.get('quantity')} != {req['quantity']}")
    if pv.get("tif") not in (None, req["tif"]):
        errs.append(f"time in force {pv.get('tif')} != {req['tif']}")
    if pv.get("goodTillTime"):
        try:
            if parse_utc(pv["goodTillTime"]) != parse_utc(req["goodTillTime"]):
                errs.append(f"expiry {pv['goodTillTime']} != {req['goodTillTime']}")
        except ValueError:
            errs.append(f"unreadable previewed expiry {pv['goodTillTime']!r}")
    bps = pv.get("makerCommissionsBasisPoints")
    if bps in (None, ""):
        errs.append("preview reports no maker commission: cannot confirm the 0 fee edge.py assumed")
    else:
        try:
            if float(bps) != edge.MAKER_FEE_BPS:
                errs.append(f"previewed maker fee {bps} bps != {edge.MAKER_FEE_BPS} bps assumed by edge.py")
        except (TypeError, ValueError):
            errs.append(f"unreadable previewed maker fee {bps!r}")
    return errs


# ---------------------------------------------------------------- exchange sync

def reconcile(client, st: LedgerState, path=None, creds=None) -> list[dict]:
    """Resolve every create whose outcome is unknown, from open orders and positions."""
    out = []
    for p in st.positions.values():
        if not p.unknown:
            continue
        slug = p.intent["market_slug"]
        opens = pm.open_orders(client, [slug])
        pos = pm.positions(client, slug).get(slug) or {}
        try:
            net = abs(float(pos.get("netPosition") or 0))
        except (TypeError, ValueError):
            net = 0.0
        if opens:
            o = snapshot(opens[0])
            rec = {"key": p.key, "found": "open_order", **o, "open_orders": len(opens)}
        elif net > 0:
            rec = {"key": p.key, "found": "position", "cum_qty": net, "avg_px": _amt(pos.get("avgPx")),
                   "fees": _amt(pos.get("fees")) or 0.0}
        else:
            rec = {"key": p.key, "found": "absent"}
        out.append(rec)
    return write(path, "reconcile", out, creds) if out else []


def sync(client, st: LedgerState, path=None, creds=None) -> list[dict]:
    """Record every change (fills, partial fills, cancels, expiry) of our non-terminal orders."""
    out = []
    for p in st.positions.values():
        if not p.order_id or p.state in TERMINAL or p.absent:
            continue
        try:
            o = snapshot(pm.get_order(client, p.order_id))
        except Exception as e:      # noqa: BLE001 - logged; sync continues
            write(path, "error", [{"key": p.key, "stage": "sync", "msg": pm.short_error(e)}], creds)
            continue
        if (o["state"], o["cum_qty"], o["leaves_qty"]) != (p.state, p.cum_qty, p.leaves_qty):
            out.append({"key": p.key, **o})
    return write(path, "order_update", out, creds) if out else []


def cancel_due(client, st: LedgerState, s, now: pd.Timestamp, path=None, creds=None, everything=False) -> list[dict]:
    """Cancel our resting orders inside the pre-kickoff window (or all of them)."""
    done = []
    for p in st.positions.values():
        if not p.resting:
            continue
        due = now >= parse_utc(p.intent["kickoff_utc"]) - pd.Timedelta(minutes=s.live_cancel_minutes_before_kickoff)
        if not (everything or due):
            continue
        try:
            pm.cancel_order(client, p.order_id, p.intent["market_slug"])
            done += write(path, "cancel", [{"key": p.key, "order_id": p.order_id,
                                            "reason": "live-cancel" if everything else "pre-kickoff window"}], creds)
        except Exception as e:      # noqa: BLE001
            write(path, "error", [{"key": p.key, "stage": "cancel", "msg": pm.short_error(e)}], creds)
    return done


# ---------------------------------------------------------------- settlement and score

def settle(client, now: pd.Timestamp, results: dict, path=None, creds=None) -> tuple[list[dict], list[str]]:
    from .paper import outcome_from_result
    st = ledger_state(path)
    new, pending = [], []
    for p in st.positions.values():
        if p.settled or p.cum_qty <= 0 or parse_utc(p.intent["kickoff_utc"]) > now:
            continue
        slug = p.intent["market_slug"]
        try:
            v = pm.settlement(client, slug)
        except pm.NotSettled:
            pending.append(slug)
            continue
        except pm.APIUnavailable as e:
            pending.append(f"{slug} ({e})")
            continue
        per = v if p.intent["side"] == "away" else 1.0 - v
        res = results.get(p.intent["game_id"])
        exp = outcome_from_result(res)
        new.append({"key": p.key, "market_slug": slug, "game_id": p.intent["game_id"],
                    "season": p.intent["season"], "week": p.intent["week"], "kickoff_utc": p.intent["kickoff_utc"],
                    "side": p.intent["side"], "team": p.intent["team"], "contracts": p.cum_qty,
                    "cost": round(p.filled_cost, 6), "settlement_long": v, "settle": per,
                    "pnl": round(p.cum_qty * per - p.filled_cost, 6), "result": res,
                    "check": "no game result yet" if exp is None else "ok" if abs(exp - v) < 1e-9 else
                    "MISMATCH: exchange settlement differs from the game result"})
    return (write(path, "settlement", new, creds) if new else []), pending


def score(path=None) -> dict:
    st = ledger_state(path)
    sett = [r["data"] for r in st.settlements]
    cost = sum(d["cost"] for d in sett)
    pnl = sum(d["pnl"] for d in sett)
    wins = sum(1 for d in sett if d["settle"] == 1)
    ties = sum(1 for d in sett if d["settle"] == 0.5)
    open_ = [p for p in st.positions.values() if not p.settled and p.exposure > 0]
    return {"n_trades": len(sett), "contracts": sum(d["contracts"] for d in sett), "cost": cost, "pnl": pnl,
            "roi": pnl / cost if cost else None,
            "hit_rate": wins / (len(sett) - ties) if len(sett) - ties > 0 else None, "ties": ties,
            "open_positions": len(open_), "open_exposure": sum(p.exposure for p in open_),
            "resting_orders": sum(1 for p in st.positions.values() if p.resting),
            "active_lockouts": [r["data"] for r in st.active_lockouts],
            "mismatches": [d for d in sett if d["check"].startswith("MISMATCH")]}


# ---------------------------------------------------------------- the live run

@dataclass
class Env:
    """Everything the live run touches, injectable for tests."""
    settings: object
    now: pd.Timestamp
    creds: pm.Credentials
    make_client: Callable[[], object]            # authenticated, max_retries=0
    verify_logs: Callable[[], tuple[bool, list[str]]]
    input_fn: Callable[[str], str] = input
    isatty: Callable[[], bool] = lambda: False
    path: Path | None = None
    kill_file: Path | None = None
    out: Callable[[str], None] = print


def gate(env: Env) -> None:
    """The pre-flight gates that need nothing from the exchange. Raises LiveRefused."""
    if _kill(env.kill_file).exists():
        raise LiveRefused(f"kill switch present ({_kill(env.kill_file).name}); delete it to trade")
    errs = config.live_limit_errors(env.settings)
    if errs:
        raise LiveRefused("; ".join(errs))
    st = ledger_state(env.path)
    if st.active_lockouts:
        raise LiveRefused("loss-limit lockout active: " + "; ".join(
            f"{r['data']['kind']} loss ${r['data']['loss']:.2f} >= ${r['data']['limit']:.2f}" for r in st.active_lockouts)
            + ". Review, then `python -m polymarket.run live-reset`.")
    if not env.creds.complete:
        raise LiveRefused(f"API keys missing: set {pm.KEY_ID_VAR} and {pm.PRIVATE_KEY_VAR} in .env")
    ok, lines = env.verify_logs()
    if not ok:
        raise LiveRefused("verify-log failed: " + "; ".join(x for x in lines if "FAILED" in x))


def prepare(env: Env, client) -> LedgerState:
    """Bring the ledger up to date with the exchange: reconcile, sync, cancel due, loss limits."""
    st = ledger_state(env.path)
    for r in reconcile(client, st, env.path, env.creds):
        env.out(f"  reconciled {r['data']['key']}: {r['data']['found']}")
    sync(client, ledger_state(env.path), env.path, env.creds)
    for r in cancel_due(client, ledger_state(env.path), env.settings, env.now, env.path, env.creds):
        env.out(f"  cancelled {r['data']['order_id']} ({r['data']['reason']})")
    sync(client, ledger_state(env.path), env.path, env.creds)
    for r in check_loss_limits(env.settings, env.now, env.path, env.creds):
        env.out(f"  ! LOCKOUT: {r['data']['kind']} loss ${r['data']['loss']:.2f} >= ${r['data']['limit']:.2f}")
    st = ledger_state(env.path)
    if st.active_lockouts:
        raise LiveRefused("loss-limit lockout active; no orders. Review, then `python -m polymarket.run live-reset`.")
    return st


def confirm(env: Env, orders: list[Planned]) -> bool:
    total = sum(o.cost for o in orders)
    phrase = f"PLACE {len(orders)} ORDERS ${total:.2f}"
    if not env.isatty():
        raise LiveRefused("live mode needs an interactive terminal for the typed confirmation")
    env.out(f"\nREAL MONEY. {len(orders)} post-only limit order(s), total at risk ${total:.2f}.")
    typed = env.input_fn(f"Type exactly  {phrase}  to send them (anything else cancels): ")
    return typed.strip() == phrase


def execute(env: Env, client, orders: list[Planned], run_id: str) -> list[dict]:
    """Send the confirmed orders one by one, re-checking everything before each. No retries."""
    s, results, sent = env.settings, [], 0
    for o in orders:
        label = f"{o.fc['game_id']} {o.team} {o.quantity} @ {o.price:.4f}"
        if _kill(env.kill_file).exists():
            write(env.path, "abort", [{"run_id": run_id, "reason": "kill switch", "remaining": len(orders) - sent}],
                  env.creds)
            env.out(f"  KILL switch found: stopped before {label}")
            break
        st = ledger_state(env.path)
        if o.key in st.positions and st.positions[o.key].blocks_key:
            env.out(f"  skip {label}: key {o.key} already used (idempotency)")
            continue
        errs = limit_problems(o, s, st, placed_this_run=sent)
        if errs:
            write(env.path, "error", [{"run_id": run_id, "key": o.key, "stage": "limits", "msg": "; ".join(errs)}],
                  env.creds)
            env.out(f"  refuse {label}: {'; '.join(errs)}")
            if "loss-limit lockout active" in errs or "max orders per run reached" in errs:
                break
            continue
        try:
            busy = pm.open_orders(client, [o.market_slug]) or pm.positions(client, o.market_slug).get(o.market_slug)
        except Exception as e:      # noqa: BLE001 - cannot rule out an existing order: do not send
            write(env.path, "error", [{"run_id": run_id, "key": o.key, "stage": "precheck",
                                       "msg": pm.short_error(e)}], env.creds)
            env.out(f"  refuse {label}: could not check existing orders ({pm.short_error(e)})")
            continue
        if busy:
            write(env.path, "error", [{"run_id": run_id, "key": o.key, "stage": "precheck",
                                       "msg": "exchange shows an open order or position in this market"}], env.creds)
            env.out(f"  skip {label}: exchange already has an order or position in {o.market_slug}")
            continue
        try:
            pv = pm.preview_order(client, o.request)
        except Exception as e:      # noqa: BLE001
            write(env.path, "error", [{"run_id": run_id, "key": o.key, "stage": "preview",
                                       "msg": pm.short_error(e)}], env.creds)
            env.out(f"  refuse {label}: preview failed ({pm.short_error(e)})")
            continue
        bad = preview_problems(o.request, pv)
        if bad:
            write(env.path, "preview_mismatch", [{"run_id": run_id, "key": o.key, "problems": bad,
                                                  "preview": snapshot(pv) | {"price": _amt(pv.get("price")),
                                                  "maker_bps": pv.get("makerCommissionsBasisPoints")},
                                                  "preview_fees": preview_fees(pv)}], env.creds)
            env.out(f"  ABORT {label}: preview differs: {'; '.join(bad)}")
            continue
        write(env.path, "intent", [o.intent_record(run_id) | {"preview_fees": preview_fees(pv)}], env.creds)
        sent += 1
        try:
            resp = pm.create_order(client, o.request)
        except Exception as e:      # noqa: BLE001 - outcome unknown: never retried, reconciled next run
            write(env.path, "error", [{"run_id": run_id, "key": o.key, "stage": "create",
                                       "msg": pm.short_error(e), "outcome": "unknown"}], env.creds)
            env.out(f"  ERROR {label}: {pm.short_error(e)}. NOT retried; the next run reconciles it.")
            continue
        oid = resp.get("id")
        rec = {"run_id": run_id, "key": o.key, "order_id": oid, "state": "ORDER_STATE_PENDING_NEW",
               "cum_qty": 0.0, "leaves_qty": float(o.quantity), "avg_px": None, "fees": 0.0,
               "executions": len(resp.get("executions") or [])}
        write(env.path, "order", [rec], env.creds)
        env.out(f"  SENT {label}: order {oid}")
        results.append(rec)
    sync(client, ledger_state(env.path), env.path, env.creds)
    return results


__all__ = ["STORE", "KILL_FILE", "LiveRefused", "Env", "order_key", "ledger_state", "plan", "limit_problems",
           "preview_fees", "preview_problems", "reconcile", "sync", "cancel_due", "check_loss_limits", "reset_lockouts",
           "settle", "score", "gate", "prepare", "confirm", "execute"]
