"""PM-MOVE: early Polymarket line toward the model, closed before kickoff. PAPER ONLY.

Protocol (pre-registered): docs/EXPERIMENTS.md, "PM-MOVE". In short: 84-168 h before kickoff,
g = own line (ratings-only, latest recorded `forecast` run) - the line implied by the Polymarket
mid. If |g| >= 4, take the model's side, 1 contract, earliest qualifying observation only, one
position per game. Two entry variants are scored side by side: (a) maker at our side's best bid,
filled only when a later observation shows the price trading through it; (b) taker at the ask
plus the taker fee. Exit at our side's best bid (less the taker fee) at kickoff minus
`live_cancel_minutes_before_kickoff`. A no-model baseline takes a random side of the same games.

Fee coefficient (amendment of 2026-12-03, before any PM-MOVE record): the protocol's taker fee is
0.0695 p(1-p), but the markets list `feeCoefficient` 0.11. Every observation records the listed value;
entries and exits carry P&L under both (the `*_listed` fields), and move-settle reports both until a
real order preview or fill confirms which applies.

Commands (polymarket/run.py): move-forecast, move-scan, move-exit, move-settle.

This module never places, previews or cancels an order: it reads only the public `/events` and
`/bbo` endpoints, and it does not import polymarket/live.py.

Log: logs/polymarket_move.jsonl, written only through nflmodel/store.append (append-only,
hash-chained; `python run.py verify-log` checks it). Record kinds:
  run          one per scan or exit run: command, time, the fixed rule values, settings used
  observation  one per game per fetch: bid, ask, last trade, contracts traded, state, the market's
               listed fee coefficient, and for games in the window the own line, implied line and g
  entry        one per arm (model, baseline) per game, at the earliest qualifying observation
  fill         the maker order of one arm counted as filled, with the observation that showed it
  exit         one per arm: exit observation, status, P&L per variant
  unmatched    a game in the window (or with a position) that could not be evaluated, and why
  prep         move-forecast: games entering the window without a usable forecast, and what was run
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nflmodel import store
from nflmodel.model import _norm_cdf
from nflmodel.report import table
from nflmodel.timeutil import fmt, now_utc, parse_utc

from . import client as pm, config, edge, markets

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "logs" / "polymarket_move.jsonl"

# Fixed by the protocol (not settings: a settings edit must not change the experiment).
GAP = 4.0                      # |g| threshold in points (OL1's T)
WINDOW_HOURS = (84.0, 168.0)   # entry window, hours before kickoff, both ends included
TAKER_FEE = 0.0695             # fee per contract = TAKER_FEE * p * (1 - p), entry (taker) and exit
LINE_RANGE = (-60.0, 60.0)     # implied-line search range (forecast.LIMITS["spread"])
LOOKS = (50, 100)
# P&L variants: maker / taker at the protocol's 0.0695, and the same under the market's listed coefficient
VARIANTS = ("maker", "taker", "maker_listed", "taker_listed")
PNL_FIELD = {"maker": "maker_pnl", "taker": "taker_pnl", "maker_listed": "maker_pnl_listed",
             "taker_listed": "taker_pnl_listed"}      # the exit record's field for each variant
VARIANT_LABEL = {"maker": f"maker ({TAKER_FEE:g})", "taker": f"taker ({TAKER_FEE:g})",
                 "maker_listed": "maker (listed)", "taker_listed": "taker (listed)"}
ARMS = ("model", "baseline")
ON_TIME_MINUTES = 10.0         # an exit observed within this long after the due time is "ok", later "late"
# Pacing: /events handled 2 requests a second; /book returned 429 above ~20 a minute (CLAUDE.md).
# /bbo is treated like /book.
EVENTS_PAUSE = 1.0
BBO_PAUSE = 3.5
EXIT_WAIT_MINUTES = 110.0      # move-exit waits for exits due before the next 2-hourly run
# move-forecast (run by tools/move_task.cmd before move-scan)
PREP_LOOKAHEAD_HOURS = 24.0    # games whose entry window is open or opens within this many hours
PREP_EXIT_GUARD_MINUTES = 30.0  # no forecast run while a PM-MOVE exit is due this soon (it would delay the exit)
FORECAST_TIMEOUT_MINUTES = 45.0
OPEN = "MARKET_STATE_OPEN"
EPS = 1e-9


def _store(path):
    return path or STORE      # resolved at call time so tests can redirect STORE


# ---------------------------------------------------------------- the implied line

@dataclass(frozen=True)
class Dist:
    """The model's key-number margin distribution (home minus away), as stored in a forecast
    snapshot's meta.json under `margin_dist`; same pmf as nflmodel.model.OutcomeDist."""
    sd: float
    support: tuple
    w: tuple

    @classmethod
    def from_record(cls, d: dict) -> "Dist":
        sd, support, w = float(d["sd"]), tuple(int(x) for x in d["support"]), tuple(float(x) for x in d["w"])
        if not (math.isfinite(sd) and sd > 0) or len(support) != len(w) or not support:
            raise ValueError("invalid margin distribution")
        return cls(sd, support, w)

    def pmf(self, mu: float) -> np.ndarray:
        s = np.asarray(self.support, float)
        edges = np.append(s - 0.5, s[-1] + 0.5)
        p = np.diff(_norm_cdf((edges - mu) / self.sd)) * np.asarray(self.w, float)
        return p / p.sum()

    def home_value(self, mu: float) -> float:
        """Expected payout of the home team's contract: P(margin > 0) + 0.5 P(margin = 0)."""
        p, s = self.pmf(mu), np.asarray(self.support)
        return float(p[s > 0].sum() + 0.5 * p[s == 0].sum())


def implied_line(mid_away: float, dist: Dist, lo: float = LINE_RANGE[0], hi: float = LINE_RANGE[1]
                 ) -> tuple[float, bool]:
    """(mean home margin mu with home_value(mu) = 1 - mid_away, clipped?). Bisection; a price the
    range cannot reach is clipped to the end of the range and flagged."""
    target = 1.0 - float(mid_away)
    if target <= dist.home_value(lo):
        return lo, True
    if target >= dist.home_value(hi):
        return hi, True
    a, b = lo, hi
    for _ in range(60):
        m = (a + b) / 2
        if dist.home_value(m) < target:
            a = m
        else:
            b = m
    return (a + b) / 2, False


# ---------------------------------------------------------------- prices

def fee(p: float, coef: float = TAKER_FEE) -> float:
    return coef * p * (1.0 - p)


def listed_fee(p: float | None, coef: float | None) -> float | None:
    """The taker fee under the market's listed coefficient (None if either is unknown)."""
    return None if p is None or coef is None else fee(p, coef)


def side_prices(obs: dict, side: str) -> dict:
    """Bid, ask and last trade of `side`'s contract. The instrument is LONG = away; the home
    team's bid is 1 - instrument ask, its ask 1 - instrument bid."""
    bid, ask, last = obs.get("bid"), obs.get("ask"), obs.get("last")
    if side == "away":
        return {"bid": bid, "ask": ask, "last": last}
    inv = (lambda x: None if x is None else round(1.0 - x, 10))
    return {"bid": inv(ask), "ask": inv(bid), "last": inv(last)}


def baseline_side(game_id: str) -> str:
    """The no-model baseline's random side: first byte of SHA-256(game_id), even = home."""
    return "home" if hashlib.sha256(game_id.encode()).digest()[0] % 2 == 0 else "away"


def in_window(lead_hours: float) -> bool:
    return WINDOW_HOURS[0] <= lead_hours <= WINDOW_HOURS[1]


def exit_due(kickoff: pd.Timestamp, cancel_minutes: float) -> pd.Timestamp:
    return kickoff - pd.Timedelta(minutes=cancel_minutes)


def _px(x) -> float | None:
    try:
        v = float((x or {}).get("value"))
    except (TypeError, ValueError, AttributeError):
        return None
    return v if 0 < v < 1 else None


def observation_from_bbo(market_data: dict, game_id: str, slug: str, when: pd.Timestamp) -> dict:
    try:
        traded = float(market_data.get("sharesTraded"))
    except (TypeError, ValueError):
        traded = None
    return {"game_id": game_id, "market_slug": slug, "observed_utc": fmt(when),
            "state": str(market_data.get("state") or ""), "bid": _px(market_data.get("bestBid")),
            "ask": _px(market_data.get("bestAsk")), "last": _px(market_data.get("lastTradePx")),
            "traded": traded}


def usable(obs: dict) -> str | None:
    """Why no line can be computed from this observation (None: usable)."""
    if obs.get("error"):
        return f"price unavailable ({obs['error']})"
    if obs.get("state") != OPEN:
        return f"market not open ({obs.get('state') or 'unknown'})"
    if obs.get("bid") is None or obs.get("ask") is None:
        return "one side of the book is empty"
    if obs["ask"] <= obs["bid"]:
        return "crossed or locked book"
    return None


def signal(obs: dict, own_line: float, dist: Dist) -> dict:
    """Mid, implied line and g for a usable observation."""
    mid = (obs["bid"] + obs["ask"]) / 2
    line, clipped = implied_line(mid, dist)
    g = float(own_line) - line
    return {"mid": mid, "own_line": float(own_line), "pm_line": line, "line_clipped": clipped, "g": g,
            "signal_side": ("home" if g > 0 else "away") if abs(g) >= GAP - EPS else None}


def through(obs: dict, entry: dict) -> str | None:
    """How `obs` shows the price trading THROUGH the entry's maker bid (None: it does not).
    A trade or quote AT the level (touch) is not enough; `obs` must be later than the entry."""
    level = entry.get("maker_level")
    if level is None or parse_utc(obs["observed_utc"]) <= parse_utc(entry["observed_utc"]) or usable_prices(obs):
        return None
    sp = side_prices(obs, entry["side"])
    if sp["ask"] is not None and sp["ask"] < level - EPS:
        return f"our side's best ask {sp['ask']:.4f} below our bid {level:.4f}"
    t0, t1 = entry.get("traded"), obs.get("traded")
    if sp["last"] is not None and t0 is not None and t1 is not None and t1 > t0 + EPS and sp["last"] < level - EPS:
        return f"trade at {sp['last']:.4f} below our bid {level:.4f} ({t1 - t0:g} contracts traded since entry)"
    return None


def usable_prices(obs: dict) -> str | None:
    """For fill checks: the observation must have succeeded (a closed or empty book is still read)."""
    return f"price unavailable ({obs['error']})" if obs.get("error") else None


# ---------------------------------------------------------------- records

def make_entry(arm: str, side: str, obs: dict, sig: dict, fc: dict, lead_hours: float, cancel_minutes: float,
               forecast_meta: dict) -> dict:
    sp = side_prices(obs, side)
    kick = parse_utc(fc["kickoff_utc"])
    ask = sp["ask"]
    return {
        "game_id": fc["game_id"], "arm": arm, "side": side,
        "team": fc["home_team"] if side == "home" else fc["away_team"],
        "season": int(fc["season"]), "week": int(fc["week"]), "away_team": fc["away_team"],
        "home_team": fc["home_team"], "kickoff_utc": fmt(kick), "market_slug": obs["market_slug"],
        "observed_utc": obs["observed_utc"], "lead_hours": round(lead_hours, 3),
        "bid": obs["bid"], "ask": obs["ask"], "last": obs["last"], "traded": obs["traded"], **sig,
        "maker_level": sp["bid"], "taker_price": ask, "taker_fee": None if ask is None else fee(ask),
        "taker_cost": None if ask is None else ask + fee(ask),
        "listed_fee_coefficient": obs.get("listed_fee_coefficient"),
        "taker_fee_listed": listed_fee(ask, obs.get("listed_fee_coefficient")),
        "taker_cost_listed": None if listed_fee(ask, obs.get("listed_fee_coefficient")) is None
        else ask + listed_fee(ask, obs.get("listed_fee_coefficient")),
        "exit_due_utc": fmt(exit_due(kick, cancel_minutes)), "cancel_minutes": cancel_minutes,
        "forecast_run_id": forecast_meta.get("run_id"),
        "forecast_completed_utc": forecast_meta.get("prediction_completed_utc"),
    }


def make_exit(entry: dict, obs: dict | None, filled: bool, now: pd.Timestamp) -> dict:
    """The exit of one arm. obs None: no pre-kickoff observation (missed)."""
    kick, due = parse_utc(entry["kickoff_utc"]), parse_utc(entry["exit_due_utc"])
    out = {"game_id": entry["game_id"], "arm": entry["arm"], "side": entry["side"],
           "kickoff_utc": entry["kickoff_utc"], "exit_due_utc": entry["exit_due_utc"],
           "observed_utc": obs["observed_utc"] if obs else fmt(now), "exit_bid": None, "exit_fee": None,
           "exit_value": None, "maker_filled": bool(filled), "maker_pnl": None, "taker_pnl": None,
           "late_minutes": None, "listed_fee_coefficient": obs.get("listed_fee_coefficient") if obs else None,
           "exit_fee_listed": None, "exit_value_listed": None, "maker_pnl_listed": None, "taker_pnl_listed": None}
    t = parse_utc(out["observed_utc"])
    if obs is None or t >= kick:
        return {**out, "status": "missed", "reason": "no observation before kickoff"}
    if obs.get("error"):
        return {**out, "status": "no bid", "reason": f"price unavailable ({obs['error']})"}
    bid = side_prices(obs, entry["side"])["bid"]
    late = max(0.0, (t - due).total_seconds() / 60)
    if bid is None:
        return {**out, "status": "no bid", "reason": "no bid on our side at exit", "late_minutes": round(late, 2)}
    value = bid - fee(bid)
    maker_ok = filled and entry.get("maker_level") is not None
    # listed-coefficient variant: the exit fee at the coefficient listed now, the taker entry's at the one
    # listed at entry (the maker entry pays no fee either way); unknown coefficient -> None, never assumed
    xf = listed_fee(bid, out["listed_fee_coefficient"])
    v_l = None if xf is None else bid - xf
    return {**out, "status": "ok" if late <= ON_TIME_MINUTES else "late", "reason": "",
            "exit_bid": bid, "exit_fee": fee(bid), "exit_value": value, "late_minutes": round(late, 2),
            "maker_pnl": (value - entry["maker_level"]) if maker_ok else None,
            "taker_pnl": (value - entry["taker_cost"]) if entry.get("taker_cost") is not None else None,
            "exit_fee_listed": xf, "exit_value_listed": v_l,
            "maker_pnl_listed": (v_l - entry["maker_level"]) if maker_ok and v_l is not None else None,
            "taker_pnl_listed": (v_l - entry["taker_cost_listed"])
            if v_l is not None and entry.get("taker_cost_listed") is not None else None}


@dataclass
class State:
    entries: dict = field(default_factory=dict)    # (game_id, arm) -> entry data
    fills: dict = field(default_factory=dict)      # (game_id, arm) -> fill data
    exits: dict = field(default_factory=dict)      # (game_id, arm) -> exit data

    def entered(self, game_id: str) -> bool:
        return any(g == game_id for g, _ in self.entries)

    def open_positions(self) -> dict:
        return {k: e for k, e in self.entries.items() if k not in self.exits}


def ledger_state(path: Path | None = None) -> State:
    st = State()
    for r in store.read(_store(path)):
        d, k = r["data"], r["kind"]
        key = (d.get("game_id"), d.get("arm"))
        if k == "entry":
            st.entries.setdefault(key, d)       # the earliest entry is the only one
        elif k == "fill":
            st.fills.setdefault(key, d)
        elif k == "exit":
            st.exits.setdefault(key, d)
    return st


def write(path: Path | None, run: dict, kinds: list[tuple[str, list[dict]]]) -> None:
    """Append the run record, then each kind's records, all stamped with one write time."""
    p = _store(path)
    when = fmt(now_utc())
    store.append(p, "run", [run], recorded_utc=when)
    for kind, rows in kinds:
        if rows:
            store.append(p, kind, rows, recorded_utc=when)


def run_record(command: str, run_id: str, now: pd.Timestamp, s, dry: bool, **extra) -> dict:
    return {"run_id": run_id, "command": command, "now_utc": fmt(now), "gap": GAP, "window_hours": list(WINDOW_HOURS),
            "taker_fee": TAKER_FEE, "fee_variants": [TAKER_FEE, "listed"], "cancel_minutes": s.live_cancel_minutes_before_kickoff,
            "kickoff_match_minutes": s.kickoff_match_minutes, "dry_run": dry, **extra}


# ---------------------------------------------------------------- forecasts

def forecast_runs(path: Path | None = None, snapshots: Path | None = None) -> dict:
    """{(season, week): (rows of the latest recorded `forecast` run covering that week, meta)}.
    meta carries the run's margin distribution (None when its snapshot has none)."""
    path = path or store.GAME_FORECASTS
    ok, msg = store.verify(path)
    if not ok:
        raise SystemExit(f"{path.name} failed verification ({msg}); refusing to use it")
    recs = [r for r in store.read(path) if r["kind"] == "game_forecast" and r["data"].get("command") == "forecast"]
    if not recs:
        return {}
    df = pd.DataFrame([{**r["data"], "seq": r["seq"]} for r in recs])
    out = {}
    for (season, week), grp in df.groupby(["season", "week"]):
        run_id = grp.loc[grp["seq"].idxmax(), "run_id"]
        rows = grp[grp["run_id"] == run_id]
        out[(int(season), int(week))] = (rows, load_meta(run_id, rows, snapshots))
    return out


def load_meta(run_id: str, rows: pd.DataFrame, snapshots: Path | None = None) -> dict:
    meta = {"run_id": run_id, "prediction_completed_utc": rows["prediction_completed_utc"].iloc[0]
            if "prediction_completed_utc" in rows else None, "dist": None}
    mp = (snapshots or store.SNAPSHOTS) / run_id / "meta.json"
    if mp.exists():
        md = json.loads(mp.read_text()).get("margin_dist")
        if md:
            meta["dist"] = Dist.from_record(md)
    return meta


def forecast_dir(directory: Path) -> dict:
    """A forecast folder (game_forecasts.csv with own_line, meta.json with margin_dist and
    prediction_completed_utc): DRY RUNS ONLY, e.g. a scratch forecast from the current code."""
    rows = pd.read_csv(directory / "game_forecasts.csv")
    meta_raw = json.loads((directory / "meta.json").read_text())
    rows["run_id"] = directory.name
    rows["prediction_completed_utc"] = meta_raw.get("prediction_completed_utc")
    meta = {"run_id": directory.name, "prediction_completed_utc": meta_raw.get("prediction_completed_utc"),
            "dist": Dist.from_record(meta_raw["margin_dist"]) if meta_raw.get("margin_dist") else None}
    return {(int(s), int(w)): (g, meta) for (s, w), g in rows.groupby(["season", "week"])}


# ---------------------------------------------------------------- market access (public, read-only)

def fetch_markets(client, weeks: list[int], sleep) -> tuple[list[markets.GameMarket], list[markets.Problem]]:
    mk, bad = [], []
    for i, wk in enumerate(sorted(set(weeks))):
        if i:
            sleep(EVENTS_PAUSE)
        try:
            ms, b = markets.parse_events(pm.week_events(client, wk))
        except pm.APIUnavailable as e:
            bad.append(markets.Problem(f"week {wk}", f"events unavailable ({e})"))
            continue
        mk += ms
        bad += b
    return mk, bad


def observe(client, game_id: str, slug: str, now_fn, listed: float | None = None) -> dict:
    """One /bbo read, stamped with the market's listed fee coefficient (from /events; None: unknown).
    A failure is returned as an observation with `error` (never retried here)."""
    try:
        md = pm._call(client.markets.bbo, slug) or {}
        obs = observation_from_bbo(md.get("marketData") or {}, game_id, slug, now_fn())
    except Exception as e:   # noqa: BLE001 - any failure is recorded, never guessed around
        obs = {"game_id": game_id, "market_slug": slug, "observed_utc": fmt(now_fn()), "state": "",
               "bid": None, "ask": None, "last": None, "traded": None, "error": pm.short_error(e)}
    obs["listed_fee_coefficient"] = listed
    return obs


def listed_by_slug(client, week: int, sleep) -> tuple[dict, str | None]:
    """{market slug: listed fee coefficient} for one week, from one /events request (and why not)."""
    mk, bad = fetch_markets(client, [week], sleep)
    why = next((p.reason for p in bad if p.what == f"week {week}"), None)
    return {m.market_slug: m.fee_coefficient for m in mk}, why


# ---------------------------------------------------------------- scan

def _f(x, spec="+.1f"):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def scan(client, *, now: pd.Timestamp, s, runs: dict, path: Path | None = None, week: int | None = None,
         all_games: bool = False, dry_run: bool = False, sleep=time.sleep, now_fn=None) -> dict:
    """One move-scan pass. Returns {"rows": table rows, "records": [(kind, rows)], "problems": [...]}"""
    now_fn = now_fn or (lambda: now)
    st = ledger_state(path)
    cancel = s.live_cancel_minutes_before_kickoff
    targets, problems = {}, []      # game_id -> (forecast row, meta, lead, in window)
    for (season, wk), (rows, meta) in runs.items():
        if week is not None and wk != week:
            continue
        for r in rows.to_dict("records"):
            lead = (parse_utc(r["kickoff_utc"]) - now).total_seconds() / 3600
            win = in_window(lead) or (all_games and lead > 0)
            if win and not st.entered(r["game_id"]):
                targets[r["game_id"]] = (r, meta, lead, True)
    for (gid, arm), e in st.open_positions().items():      # positions waiting for a fill or exit
        if gid in targets or parse_utc(e["kickoff_utc"]) <= now or (week is not None and e["week"] != week):
            continue
        targets[gid] = ({k: e[k] for k in ("game_id", "season", "week", "away_team", "home_team", "kickoff_utc")},
                        {}, (parse_utc(e["kickoff_utc"]) - now).total_seconds() / 3600, False)
    if not targets:
        return {"rows": [], "records": [], "problems": problems, "observations": []}

    mk, bad = fetch_markets(client, [t[0]["week"] for t in targets.values()], sleep)
    problems += [p for p in bad if not p.what.startswith(("aec-", "nfl-"))]
    fc_df = pd.DataFrame([t[0] for t in targets.values()])[["game_id", "away_team", "home_team", "kickoff_utc"]]
    pairs, unmatched = markets.match(fc_df, mk, s.kickoff_match_minutes)
    problems += [p for p in unmatched if p.what in targets]
    slug_of = {r["game_id"]: m.market_slug for r, m in pairs}
    listed_of = {r["game_id"]: m.fee_coefficient for r, m in pairs}

    obs_recs, entries, fills, rows = [], [], [], []
    for i, gid in enumerate(sorted(slug_of, key=lambda g: (targets[g][0]["kickoff_utc"], g))):
        r, meta, lead, window_game = targets[gid]
        if i:
            sleep(BBO_PAUSE)
        obs = observe(client, gid, slug_of[gid], now_fn, listed_of[gid])
        obs.update(purpose="scan", lead_hours=round(lead, 3))
        # 1) fill checks for resting maker bids of this game
        for arm in ARMS:
            e = st.entries.get((gid, arm))
            if e and (gid, arm) not in st.fills and (gid, arm) not in st.exits \
                    and parse_utc(obs["observed_utc"]) <= parse_utc(e["exit_due_utc"]):   # cancelled at the exit time
                how = through(obs, e)
                if how:
                    fills.append({"game_id": gid, "arm": arm, "side": e["side"], "maker_level": e["maker_level"],
                                  "observed_utc": obs["observed_utc"], "how": how})
        # 2) the signal, for games in the window without a position
        action, sig = "", None
        if window_game:
            why = usable(obs)
            own, dist = r.get("own_line"), meta.get("dist")
            if own is None or (isinstance(own, float) and math.isnan(own)):
                why = why or (f"forecast run {meta.get('run_id')} has no own_line (recorded before PM-MOVE): "
                              f"run `python run.py forecast --week {r['week']}`")
            elif dist is None:
                why = why or f"forecast run {meta.get('run_id')} has no margin_dist in its snapshot"
            if why:
                action = f"no line: {why}"
                problems.append(markets.Problem(gid, why))
            else:
                sig = signal(obs, own, dist)
                obs.update(sig, forecast_run_id=meta.get("run_id"))
                if sig["signal_side"] is None:
                    action = f"no signal (|g| < {GAP:g})"
                elif not in_window(lead):
                    action = f"signal {sig['signal_side']} (outside the window: shown only, --all)"
                else:
                    side = sig["signal_side"]
                    for arm, sd in (("model", side), ("baseline", baseline_side(gid))):
                        entries.append(make_entry(arm, sd, obs, sig, r, lead, cancel, meta))
                    action = f"ENTER {r['home_team'] if side == 'home' else r['away_team']} ({side})"
        else:
            e = st.entries.get((gid, "model"))
            action = "position open: " + ("maker filled" if (gid, "model") in st.fills or
                                          any(f["game_id"] == gid and f["arm"] == "model" for f in fills)
                                          else "maker resting") + f"; exit due {e['exit_due_utc'] if e else '?'}"
        obs_recs.append(obs)
        side = sig["signal_side"] if sig and sig["signal_side"] else None
        sp = side_prices(obs, side) if side else {"bid": None, "ask": None}
        rows.append([gid, r["kickoff_utc"][5:16].replace("T", " "), f"{lead:.0f}",
                     _f(sig["own_line"] if sig else r.get("own_line")), _f(sig["pm_line"]) if sig else "",
                     _f(sig["g"]) if sig else "", side or "",
                     "" if obs.get("bid") is None else f"{obs['bid']:.4f}",
                     "" if obs.get("ask") is None else f"{obs['ask']:.4f}",
                     "" if sp["bid"] is None else f"{sp['bid']:.4f}",
                     "" if sp["ask"] is None else f"{sp['ask']:.4f} + {fee(sp['ask']):.4f}",
                     "" if sp["ask"] is None or listed_of[gid] is None
                     else f"{listed_of[gid]:g}: {fee(sp['ask'], listed_of[gid]):.4f}", action])
    unmatched = [{"game_id": p.what, "reason": p.reason} for p in problems]
    records = [("observation", obs_recs), ("fill", fills), ("entry", entries), ("unmatched", unmatched)]
    return {"rows": rows, "records": records, "problems": problems, "observations": obs_recs,
            "entries": entries, "fills": fills, "listed": markets.listed_coefficients([m for _, m in pairs])}


SCAN_HEADER = ["Game", "Kickoff (UTC)", "Lead h", "Own line", "PM line", "g", "Side", "Away bid", "Away ask",
               "Maker bid (side)", "Taker ask + fee (side)", "Listed coef: fee", "Action"]


def cmd_scan(args, client=None, now=None, path: Path | None = None, runs: dict | None = None, settings=None,
             sleep=time.sleep, now_fn=None) -> dict:
    s = settings or config.load()
    now = now or now_utc()
    if getattr(args, "all", False) and not args.dry_run:
        raise SystemExit("--all evaluates games outside the entry window: dry runs only (add --dry-run)")
    if getattr(args, "forecast_dir", None):
        if not args.dry_run:
            raise SystemExit("--forecast-dir is for dry runs only (add --dry-run)")
        runs = forecast_dir(Path(args.forecast_dir))
    runs = runs if runs is not None else forecast_runs()
    client = client or pm.make_client(max_retries=0)
    res = scan(client, now=now, s=s, runs=runs, path=path, week=args.week, all_games=getattr(args, "all", False),
               dry_run=args.dry_run, sleep=sleep, now_fn=now_fn)
    print(f"\n=== PM-MOVE scan (paper) {fmt(now)} ===  window {WINDOW_HOURS[0]:g}-{WINDOW_HOURS[1]:g} h before "
          f"kickoff, |g| >= {GAP:g}, exit {s.live_cancel_minutes_before_kickoff:g} min before kickoff\n")
    if res["rows"]:
        print(table(res["rows"], SCAN_HEADER, "llrrrrlrrrrrl"))
        print("\nLines are home minus away (positive = home favored). PM line: the margin implied by the "
              "Polymarket mid through the model's key-number distribution (tie = 0.5). g = own - PM; |g| >= "
              f"{GAP:g} enters the model's side. Side prices are for the Side team (home: 1 - away ask / bid).")
    else:
        print("No game in the entry window and no open position.")
    for p in res["problems"]:
        print(f"  not evaluated: {p.what}: {p.reason}")
    flag = edge.fee_flag(res.get("listed", []), TAKER_FEE)
    if flag:
        print(f"  ! {flag} PM-MOVE records the listed value and reports taker P&L under both.")
    for f_ in res.get("fills", []):
        print(f"  maker fill: {f_['game_id']} ({f_['arm']}): {f_['how']}")
    if args.dry_run:
        print("\nDry run: nothing recorded.")
        return res
    if res["rows"] or res["problems"]:
        run_id = fmt(now_utc()).replace(":", "").replace("-", "") + "_move_scan"
        write(path, run_record("move-scan", run_id, now, s, False, games=len(res["rows"]),
                               entries=len(res.get("entries", [])), fills=len(res.get("fills", []))),
              [(k, [{"run_id": run_id, **x} for x in v]) for k, v in res["records"]])
        print(f"\nRecorded {len(res['observations'])} observation(s), {len(res.get('entries', []))} entr(ies), "
              f"{len(res.get('fills', []))} fill(s) to {_rel(_store(path))}")
    return res


def _rel(p: Path):
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


# ---------------------------------------------------------------- exit

def due_positions(st: State, now: pd.Timestamp, wait_minutes: float) -> tuple[dict, dict, dict]:
    """(due now, due within the wait, missed) as {game_id: [entries]}; later ones are left alone."""
    now_due, soon, missed = {}, {}, {}
    for (gid, arm), e in st.open_positions().items():
        due, kick = parse_utc(e["exit_due_utc"]), parse_utc(e["kickoff_utc"])
        if now >= kick:
            missed.setdefault(gid, []).append(e)
        elif due <= now:
            now_due.setdefault(gid, []).append(e)
        elif due <= now + pd.Timedelta(minutes=wait_minutes):
            soon.setdefault(gid, []).append(e)
    return now_due, soon, missed


def close(client, st: State, gid: str, entries: list[dict], now_fn, sleep=time.sleep) -> tuple[dict, list, list]:
    """Observe one game at its exit time (/events for the listed fee coefficient, then /bbo); fill
    checks on that observation, then one exit per arm."""
    slug = entries[0]["market_slug"]
    listed, why = listed_by_slug(client, int(entries[0]["week"]), sleep)
    obs = observe(client, gid, slug, now_fn, listed.get(slug))
    obs["purpose"] = "exit"
    if why or slug not in listed:
        obs["listed_fee_note"] = why or "market not in this week's events"

    fills, exits = [], []
    for e in entries:
        key = (gid, e["arm"])
        filled = key in st.fills
        if not filled:
            how = through(obs, e)
            if how:
                fills.append({"game_id": gid, "arm": e["arm"], "side": e["side"], "maker_level": e["maker_level"],
                              "observed_utc": obs["observed_utc"], "how": how})
                filled = True
        exits.append(make_exit(e, obs, filled, parse_utc(obs["observed_utc"])))
    return obs, fills, exits


def exit_pass(client, *, now: pd.Timestamp, path: Path | None = None, wait_minutes: float = EXIT_WAIT_MINUTES,
              dry_run: bool = False, sleep=time.sleep, now_fn=None) -> dict:
    now_fn = now_fn or now_utc
    st = ledger_state(path)
    now_due, soon, missed = due_positions(st, now, wait_minutes)
    obs_recs, fills, exits, notes = [], [], [], []
    for gid, es in missed.items():
        exits += [make_exit(e, None, (gid, e["arm"]) in st.fills, now) for e in es]
        notes.append(f"{gid}: exit MISSED (kickoff {es[0]['kickoff_utc']} passed before any exit observation)")
    fetched = 0

    def do_close(gid, es):
        nonlocal fetched
        if fetched:
            sleep(BBO_PAUSE)
        fetched += 1
        o, f_, x = close(client, st, gid, es, now_fn, sleep)
        obs_recs.append(o)
        fills.extend(f_)
        exits.extend(x)

    for gid in sorted(now_due):
        if dry_run:
            notes.append(f"{gid}: exit due {now_due[gid][0]['exit_due_utc']}: would close now")
        else:
            do_close(gid, now_due[gid])
    for gid in sorted(soon, key=lambda g: soon[g][0]["exit_due_utc"]):
        due = parse_utc(soon[gid][0]["exit_due_utc"])
        if dry_run:
            notes.append(f"{gid}: exit due {fmt(due)}: would wait {(due - now).total_seconds() / 60:.0f} min, then close")
            continue
        wait = (due - now_fn()).total_seconds()
        if wait > 0:
            print(f"  waiting {wait / 60:.0f} min for {gid} (exit due {fmt(due)})", flush=True)
            sleep(wait)
        do_close(gid, soon[gid])
    return {"observations": obs_recs, "fills": fills, "exits": exits, "notes": notes,
            "open_later": len(st.open_positions()) - sum(len(v) for v in (*now_due.values(), *soon.values(),
                                                                          *missed.values()))}


def preview_exit(client, gid: str, runs: dict, s, now: pd.Timestamp, sleep=time.sleep) -> list[list]:
    """DRY RUN: what an exit of `gid` would observe now, for both sides (no position needed)."""
    hit = [(r, meta) for (season, wk), (rows, meta) in runs.items() for r in rows.to_dict("records")
           if r["game_id"] == gid]
    if not hit:
        raise SystemExit(f"{gid} is not in any recorded forecast run; cannot match its market")
    r, _ = hit[-1]
    mk, bad = fetch_markets(client, [int(r["week"])], sleep)
    pairs, unmatched = markets.match(pd.DataFrame([r])[["game_id", "away_team", "home_team", "kickoff_utc"]],
                                     mk, s.kickoff_match_minutes)
    if not pairs:
        why = "; ".join(p.reason for p in unmatched if p.what == gid) or "no open market"
        raise SystemExit(f"{gid}: market not matched ({why})")
    slug, listed = pairs[0][1].market_slug, pairs[0][1].fee_coefficient
    obs = observe(client, gid, slug, lambda: now, listed)
    kick = parse_utc(r["kickoff_utc"])
    out = []
    for side in ("away", "home"):
        e = {"game_id": gid, "arm": "preview", "side": side, "kickoff_utc": fmt(kick),
             "exit_due_utc": fmt(exit_due(kick, s.live_cancel_minutes_before_kickoff)), "maker_level": None,
             "taker_cost": None, "market_slug": slug}
        x = make_exit(e, obs, False, now)
        out.append([gid, slug, side, r["away_team"] if side == "away" else r["home_team"], x["exit_due_utc"],
                    obs.get("state", ""), _f(x["exit_bid"], ".4f"), _f(x["exit_fee"], ".4f"),
                    _f(x["exit_value"], ".4f"), "" if listed is None else f"{listed:g}",
                    _f(x["exit_fee_listed"], ".4f"), _f(x["exit_value_listed"], ".4f"), x["status"] + (f" ({x['reason']})" if x["reason"] else "")])
    return out


def exit_wait(args, now: pd.Timestamp) -> float:
    """Minutes move-exit may wait. With --started (the task's start, epoch seconds) the wait ends
    EXIT_WAIT_MINUTES after the task started, so time spent on move-forecast and move-scan counts."""
    wait = float(args.wait_minutes)
    started = getattr(args, "started", None)
    if started is not None:
        used = (now - pd.Timestamp(float(started), unit="s", tz="UTC")).total_seconds() / 60
        wait = max(0.0, min(wait, EXIT_WAIT_MINUTES - used))
    return wait


def cmd_exit(args, client=None, now=None, path: Path | None = None, runs: dict | None = None, settings=None,
             sleep=time.sleep, now_fn=None) -> dict:
    s = settings or config.load()
    now = now or now_utc()
    client = client or pm.make_client(max_retries=0)
    if getattr(args, "game", None):
        if not args.dry_run:
            raise SystemExit("--game previews an exit without a position: dry runs only (add --dry-run)")
        rows = preview_exit(client, args.game, runs if runs is not None else forecast_runs(), s, now, sleep)
        print(f"\n=== PM-MOVE exit preview (dry run, no position) {fmt(now)} ===\n")
        print(table(rows, ["Game", "Market", "Side", "Team", "Exit due (UTC)", "State", "Side bid", "Exit fee",
                           "Exit value", "Listed coef", "Fee @listed", "Value @listed", "Status if closed now"],
                    "lllllllrrrrrrl"))
        print(f"\nExit value = our side's best bid - taker fee {TAKER_FEE:g} p(1-p); @listed: the same with the "
              "market's listed feeCoefficient (unconfirmed which applies). Dry run: nothing recorded.")
        return {"preview": rows}
    res = exit_pass(client, now=now, path=path, wait_minutes=exit_wait(args, now), dry_run=args.dry_run,
                    sleep=sleep, now_fn=now_fn)
    print(f"\n=== PM-MOVE exit (paper) {fmt(now)} ===")
    for n in res["notes"]:
        print(f"  {n}")
    for x in res["exits"]:
        print(f"  closed {x['game_id']} ({x['arm']}, {x['side']}): {x['status']}"
              + (f", bid {x['exit_bid']:.4f}, taker {_f(x['taker_pnl'], '+.4f')}, maker "
                 f"{_f(x['maker_pnl'], '+.4f') if x['maker_filled'] else 'unfilled'}" if x["exit_bid"] is not None else
                 f" ({x['reason']})"))
    print(f"  {res['open_later']} open position(s) due later.")
    if args.dry_run:
        print("Dry run: nothing recorded.")
        return res
    if res["exits"] or res["observations"]:
        run_id = fmt(now_utc()).replace(":", "").replace("-", "") + "_move_exit"
        write(path, run_record("move-exit", run_id, now, s, False, exits=len(res["exits"])),
              [("observation", [{"run_id": run_id, **o} for o in res["observations"]]),
               ("fill", [{"run_id": run_id, **f_} for f_ in res["fills"]]),
               ("exit", [{"run_id": run_id, **x} for x in res["exits"]])])
        print(f"Recorded {len(res['exits'])} exit(s) to {_rel(_store(path))}")
    return res


# ---------------------------------------------------------------- forecast prep (move-forecast)

def schedule(refresh: bool = True) -> tuple[pd.DataFrame, str | None]:
    """Unplayed games with their UTC kickoff, from the nflverse schedule (and a note if the cache was used)."""
    from nflmodel.data import load_games
    from nflmodel.timeutil import kickoff_utc
    note = None
    try:
        g = load_games(refresh=refresh)
    except Exception as e:   # noqa: BLE001 - fall back to the cached schedule, and say so
        if not refresh:
            raise
        g = load_games(refresh=False)
        note = f"schedule refresh failed ({type(e).__name__}: {e}); cached schedule used"
    g = g[g["result"].isna()].copy()

    def kick(d, t):
        try:
            return kickoff_utc(d, t)
        except ValueError:
            return pd.NaT
    g["kickoff_utc"] = [kick(d, t) for d, t in zip(g["gameday"], g["gametime"])]
    return g[["game_id", "season", "week", "away_team", "home_team", "kickoff_utc"]], note


def prep_needs(games: pd.DataFrame, runs: dict, now: pd.Timestamp,
               lookahead_hours: float = PREP_LOOKAHEAD_HOURS) -> list[dict]:
    """Games whose entry window is open now or opens within `lookahead_hours`, without a recorded
    forecast that move-scan can use (latest `forecast` run of the week with own_line and margin_dist)."""
    out = []
    for r in games.to_dict("records"):
        kick = r["kickoff_utc"]
        if kick is None or pd.isna(kick):
            continue
        opens, closes = kick - pd.Timedelta(hours=WINDOW_HOURS[1]), kick - pd.Timedelta(hours=WINDOW_HOURS[0])
        if opens > now + pd.Timedelta(hours=lookahead_hours) or closes < now:
            continue
        hit = runs.get((int(r["season"]), int(r["week"])))
        why = None
        if hit is None:
            why = "no recorded forecast run for this week"
        else:
            rows, meta = hit
            row = rows[rows["game_id"] == r["game_id"]]
            own = None if row.empty or "own_line" not in row else row["own_line"].iloc[0]
            if row.empty:
                why = f"latest forecast run {meta.get('run_id')} does not include this game"
            elif own is None or pd.isna(own):
                why = f"latest forecast run {meta.get('run_id')} has no own_line (recorded before PM-MOVE)"
            elif meta.get("dist") is None:
                why = f"latest forecast run {meta.get('run_id')} has no margin_dist in its snapshot"
        if why:
            out.append({"game_id": r["game_id"], "season": int(r["season"]), "week": int(r["week"]),
                        "kickoff_utc": fmt(kick), "window_opens_utc": fmt(opens), "reason": why})
    return out


def run_forecast(season: int, week: int, timeout_minutes: float = FORECAST_TIMEOUT_MINUTES) -> int | None:
    """`python run.py forecast --season S --week W` in this checkout (free: nflverse data only, no
    Odds API). Its output goes to ours (the task log). Exit code; None on timeout."""
    cmd = [sys.executable, str(ROOT / "run.py"), "forecast", "--season", str(season), "--week", str(week)]
    print(f"  running: python run.py forecast --season {season} --week {week}", flush=True)
    try:
        return subprocess.run(cmd, cwd=ROOT, timeout=timeout_minutes * 60).returncode
    except subprocess.TimeoutExpired:
        return None


def exit_soon(st: State, now: pd.Timestamp, minutes: float = PREP_EXIT_GUARD_MINUTES) -> dict | None:
    """An open position whose exit is due within `minutes` (or overdue, before kickoff)."""
    for e in sorted(st.open_positions().values(), key=lambda e: e["exit_due_utc"]):
        if parse_utc(e["exit_due_utc"]) <= now + pd.Timedelta(minutes=minutes) and parse_utc(e["kickoff_utc"]) > now:
            return e
    return None


def cmd_prep(args, now=None, path: Path | None = None, games: pd.DataFrame | None = None, runs: dict | None = None,
             forecast_fn=run_forecast, version_fn=None, runs_fn=None) -> dict:
    """move-forecast: before move-scan, record a forecast for any week with a game entering its entry
    window in the next 24 h that has no usable recorded forecast. Only from committed code (otherwise
    `forecast` would not record anyway). Never with simulated time; dry run: report only."""
    from nflmodel import track
    now = now or now_utc()
    runs_fn = runs_fn or forecast_runs
    version_fn = version_fn or track.model_version
    note = None
    if games is None:
        games, note = schedule(refresh=not getattr(args, "no_refresh", False))
    runs = runs if runs is not None else runs_fn()
    needs = prep_needs(games, runs, now)
    print(f"\n=== PM-MOVE forecast check {fmt(now)} ===  games whose entry window is open or opens within "
          f"{PREP_LOOKAHEAD_HOURS:g} h")
    if note:
        print(f"  ! {note}")
    if not needs:
        print("  every such game has a recorded forecast with own_line: nothing to run")
        return {"needs": [], "actions": []}
    for n in needs:
        print(f"  {n['game_id']} (window opens {n['window_opens_utc']}): {n['reason']}")
    version = version_fn()
    soon = exit_soon(ledger_state(path), now)
    actions = []
    for season, week in sorted({(n["season"], n["week"]) for n in needs}):
        a = {"season": season, "week": week, "games": [n["game_id"] for n in needs if (n["season"], n["week"]) ==
                                                         (season, week)]}
        if args.dry_run:
            a["action"] = f"dry run: would run python run.py forecast --season {season} --week {week}"
        elif version == "unknown" or version.endswith("-modified"):
            a["action"] = (f"skipped: model version {version} (uncommitted changes under nflmodel/ or run.py); "
                           "a forecast would not be recorded")
        elif soon is not None:
            a["action"] = (f"deferred: PM-MOVE exit of {soon['game_id']} is due {soon['exit_due_utc']}; "
                           "the next run forecasts")
        else:
            t0 = time.monotonic()
            code = forecast_fn(season, week)
            fresh = runs_fn()
            left = [n for n in prep_needs(games, fresh, now) if (n["season"], n["week"]) == (season, week)]
            hit = fresh.get((season, week))
            a.update(action="ran forecast", exit_code=code, minutes=round((time.monotonic() - t0) / 60, 2),
                     forecast_run_id=hit[1].get("run_id") if hit else None,
                     resolved=not left, still_missing=[n["game_id"] for n in left])
            runs = fresh
        actions.append(a)
        print(f"  {season} week {week}: {a['action']}" + (
            "" if a["action"] != "ran forecast" else
            f" (exit code {a['exit_code']}, {a['minutes']:g} min, run {a['forecast_run_id']}, "
            f"{'resolved' if a['resolved'] else 'still missing: ' + ', '.join(a['still_missing'])})"))
    if args.dry_run:
        print("Dry run: nothing run, nothing recorded.")
        return {"needs": needs, "actions": actions}
    run_id = fmt(now_utc()).replace(":", "").replace("-", "") + "_move_prep"
    store.append(_store(path), "prep", [{"run_id": run_id, "now_utc": fmt(now), "model_version": version,
                                         "schedule_note": note, "needs": needs, "actions": actions}],
                 recorded_utc=fmt(now_utc()))
    print(f"Recorded the check to {_rel(_store(path))}")
    return {"needs": needs, "actions": actions}


# ---------------------------------------------------------------- settle (metrics)

def _ci(x) -> tuple[float, float, float]:
    from nflmodel.paper import _ci as boot
    return boot(np.asarray(x, float)) if len(x) else (np.nan, np.nan, np.nan)


def decision(n: int, lo: float, hi: float) -> str:
    """Pre-registered looks at n = 50 and 100 filled trades (docs/EXPERIMENTS.md, PM-MOVE)."""
    if n < LOOKS[0]:
        return f"collecting ({n}/{LOOKS[0]} filled trades); no conclusion before the first look"
    look = LOOKS[1] if n >= LOOKS[1] else LOOKS[0]
    if np.isfinite(hi) and hi < 0:
        return f"look at n={look}: CI entirely below 0 -> retire this variant"
    if np.isfinite(lo) and lo > 0:
        return f"look at n={look}: CI above 0 -> a live version may be proposed as a separate reviewed change"
    if look == LOOKS[1]:
        return f"look at n={look}: CI includes 0 -> retire this variant"
    return f"look at n={look}: CI includes 0 -> continue to n={LOOKS[1]}"


def score(path: Path | None = None) -> dict:
    st = ledger_state(path)
    out = {"arms": {}, "open": len(st.open_positions()), "entries": len(st.entries) // len(ARMS)}
    for arm in ARMS:
        xs = sorted((x for (g, a), x in st.exits.items() if a == arm), key=lambda x: (x["kickoff_utc"], x["game_id"]))
        closed = [x for x in xs if x["status"] in ("ok", "late")]
        res = {"closed": len(closed), "missed": sum(x["status"] == "missed" for x in xs),
               "no_bid": sum(x["status"] == "no bid" for x in xs), "late": sum(x["status"] == "late" for x in xs)}
        for var in VARIANTS:
            vals = [x[PNL_FIELD[var]] for x in closed if x.get(PNL_FIELD[var]) is not None]
            look_n = LOOKS[1] if len(vals) >= LOOKS[1] else (LOOKS[0] if len(vals) >= LOOKS[0] else len(vals))
            m, lo, hi = _ci(vals)
            _, llo, lhi = _ci(vals[:look_n])
            res[var] = {"n": len(vals), "mean": m, "lo": lo, "hi": hi,
                        "decision": decision(len(vals) if len(vals) < LOOKS[0] else look_n, llo, lhi)}
        res["fill_rate"] = res["maker"]["n"] / len(closed) if closed else None
        res["trades"] = xs
        out["arms"][arm] = res
    out["listed"] = sorted({x["listed_fee_coefficient"] for x in st.exits.values()
                            if x.get("listed_fee_coefficient") is not None})
    return out


def cmd_settle(args, path: Path | None = None) -> dict:
    sc = score(path)
    pts = (lambda v: "" if v is None or not np.isfinite(v) else f"{v * 100:+.2f}")
    rows = []
    for arm in ARMS:
        a = sc["arms"][arm]
        for var in VARIANTS:
            v = a[var]
            rows.append([arm, VARIANT_LABEL[var], str(a["closed"]), str(v["n"]),
                         "" if not var.startswith("maker") or a["fill_rate"] is None else f"{a['fill_rate']:.0%}",
                         pts(v["mean"]), f"{pts(v['lo'])} to {pts(v['hi'])}" if np.isfinite(v["lo"]) else "",
                         v["decision"] if arm == "model" else "(baseline: comparison only)"])
    print(f"\n=== PM-MOVE (paper): {sc['entries']} game(s) entered, {sc['open']} position(s) open ===\n")
    print(table(rows, ["Arm", "Variant", "Closed", "Filled", "Fill rate", "Mean (prob. pts)", "95% CI",
                       "Decision (pre-registered looks)"], "llrrrrrl"))
    m = sc["arms"]["model"]
    print(f"\nExits: {m['closed']} closed ({m['late']} late), {m['missed']} missed (kickoff passed), "
          f"{m['no_bid']} with no bid: missed and no-bid exits are excluded from the means.")
    print(f"Fees: the protocol charges the taker fee {TAKER_FEE:g} p(1-p) (taker entry; every exit). The markets "
          f"list feeCoefficient {', '.join(f'{x:g}' for x in sc['listed']) or 'n/a'}; '(listed)' rows use it. Until "
          "an order preview or fill confirms the coefficient, a result counts toward going live only if it "
          "holds in both rows (docs/EXPERIMENTS.md, PM-MOVE amendment).")
    trades = [x for x in m["trades"]]
    if trades:
        print(table([[x["game_id"], x["side"], x["status"], _f(x["exit_bid"], ".4f"),
                      _f(None if x["taker_pnl"] is None else x["taker_pnl"] * 100, "+.2f"),
                      _f(None if x.get("taker_pnl_listed") is None else x["taker_pnl_listed"] * 100, "+.2f"),
                      ("unfilled" if not x["maker_filled"] else _f(None if x["maker_pnl"] is None
                                                                  else x["maker_pnl"] * 100, "+.2f"))]
                     for x in trades], ["Game", "Side", "Exit", "Exit bid", "Taker (pts)", "Taker @listed (pts)",
                                        "Maker (pts)"], "lllrrrr"))
    print("\nprob. pts = cents per $1 contract, net of fees. Fewer than 50 filled trades: noise, not evidence.")
    return sc
