"""NFL game markets on Polymarket US: parsing, matching to the model's forecasts, order books.

Structure (checked against live data, 2026-12-01):
  * one event per game, slug `nfl-{away}-{home}-{local date}`, tagged `nfl-week-{N}`;
  * one moneyline market per event, slug `aec-nfl-{away}-{home}-{date}`,
    sportsMarketType `football_team_full_game_winner`;
  * the market is a single instrument. Its `long: true` side is the AWAY team. Buying the home
    team = selling the instrument at the best bid (cost 1 - bid per contract);
  * a tie settles at $0.50; `/settlement` reports the LONG (away) value;
  * price grid `orderPriceMinTickSize` (0.0025 for NFL games);
  * `feeCoefficient` (0.11 on every NFL game market, 2026-12-03). docs.polymarket.us/fees gives 0.0695
    for API taker trades and 0.11 as the app's tier-1 taker rate; which one applies to our fills is not
    yet confirmed by an order preview, so the listed value is recorded and reported, not used for edges.

Matching never guesses: a market is used only when away team, home team and kickoff all agree
with a forecast row. Everything else is reported with a reason.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from nflmodel.timeutil import parse_utc

GAME_WINNER = "football_team_full_game_winner"
# The repo's team codes (nflverse). Polymarket uses lowercase codes; only the Rams differ.
REPO_TEAMS = {"ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND",
              "JAX", "KC", "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF",
              "TB", "TEN", "WAS"}
POLY_TO_REPO = {"lar": "LA", "jac": "JAX", "wsh": "WAS"}


def repo_team(abbr) -> str | None:
    """Polymarket team abbreviation -> repo code, or None if it is not a known NFL team."""
    if not isinstance(abbr, str) or not abbr.strip():
        return None
    a = abbr.strip().lower()
    code = POLY_TO_REPO.get(a, a.upper())
    return code if code in REPO_TEAMS else None


@dataclass(frozen=True)
class GameMarket:
    event_slug: str
    market_slug: str
    away: str
    home: str
    start_utc: pd.Timestamp
    tick: float
    tradable: bool
    status: str
    fee_coefficient: float | None = None    # the market's listed `feeCoefficient` (None: absent or unreadable)


def listed_coefficient(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and 0 <= v < 1 else None


def listed_coefficients(mk) -> list[float]:
    """The distinct listed fee coefficients of these markets (sorted; absent ones left out)."""
    return sorted({m.fee_coefficient for m in mk if m.fee_coefficient is not None})


@dataclass(frozen=True)
class Problem:
    """A market or forecast that could not be used, and why."""
    what: str      # event/market slug or game_id
    reason: str


def parse_events(events: list[dict]) -> tuple[list[GameMarket], list[Problem]]:
    """Game-winner markets from `/v1/events` payloads. Anything ambiguous becomes a Problem."""
    out, bad = [], []
    for e in events:
        slug = e.get("slug") or e.get("ticker") or f"event {e.get('id')}"
        mkts = [m for m in (e.get("markets") or []) if m.get("sportsMarketType") == GAME_WINNER]
        if len(mkts) != 1:
            bad.append(Problem(slug, f"expected one game-winner market, found {len(mkts)}"))
            continue
        m = mkts[0]
        sides = m.get("marketSides") or []
        longs = [s for s in sides if s.get("long") is True]
        shorts = [s for s in sides if s.get("long") is False]
        if len(sides) != 2 or len(longs) != 1 or len(shorts) != 1:
            bad.append(Problem(m.get("slug", slug), "market does not have exactly one long and one short side"))
            continue
        lt, st = longs[0].get("team") or {}, shorts[0].get("team") or {}
        if lt.get("ordering") != "away" or st.get("ordering") != "home":
            bad.append(Problem(m.get("slug", slug), f"long side is not the away team (orderings "
                                                     f"{lt.get('ordering')!r}/{st.get('ordering')!r})"))
            continue
        away, home = repo_team(lt.get("abbreviation")), repo_team(st.get("abbreviation"))
        if not away or not home:
            bad.append(Problem(m.get("slug", slug), f"unknown team code(s) {lt.get('abbreviation')!r}, "
                                                     f"{st.get('abbreviation')!r}"))
            continue
        start = m.get("gameStartTime") or e.get("startTime")
        try:
            start_ts = parse_utc(start)
        except Exception:
            bad.append(Problem(m.get("slug", slug), f"unreadable start time {start!r}"))
            continue
        try:
            tick = float(m.get("orderPriceMinTickSize"))
        except (TypeError, ValueError):
            bad.append(Problem(m.get("slug", slug), "missing price tick size"))
            continue
        tradable = bool(m.get("active")) and not m.get("closed") and \
            all(s.get("tradable", True) for s in sides)
        out.append(GameMarket(slug, m["slug"], away, home, start_ts, tick, tradable, str(m.get("status", "")),
                              listed_coefficient(m.get("feeCoefficient"))))
    return out, bad


def match(forecasts: pd.DataFrame, markets: list[GameMarket], kickoff_minutes: float
          ) -> tuple[list[tuple[dict, GameMarket]], list[Problem]]:
    """Pair forecast rows with markets on exact (away, home) and kickoff within tolerance."""
    pairs, bad = [], []
    by_teams: dict[tuple[str, str], list[GameMarket]] = {}
    for m in markets:
        by_teams.setdefault((m.away, m.home), []).append(m)
    used = set()
    for r in forecasts.to_dict("records"):
        gid = r["game_id"]
        cands = by_teams.get((r["away_team"], r["home_team"]), [])
        kick = parse_utc(r["kickoff_utc"])
        close = [m for m in cands if abs((m.start_utc - kick).total_seconds()) <= kickoff_minutes * 60]
        if len(close) == 1:
            pairs.append((r, close[0]))
            used.add(close[0].market_slug)
            continue
        if len(close) > 1:
            bad.append(Problem(gid, f"{len(close)} markets match; refusing to choose"))
        elif cands:
            bad.append(Problem(gid, "market start time differs from the forecast kickoff by more than "
                                    f"{kickoff_minutes:g} min ({', '.join(m.market_slug for m in cands)})"))
        elif by_teams.get((r["home_team"], r["away_team"])):
            bad.append(Problem(gid, "a market exists with home and away reversed; not used"))
        else:
            bad.append(Problem(gid, "no Polymarket market for this game"))
    for m in markets:
        if m.market_slug not in used:
            bad.append(Problem(m.market_slug, "market has no matching forecast"))
    return pairs, bad


@dataclass(frozen=True)
class Top:
    """Top of book for the instrument (LONG = away team), sizes in contracts at the best price."""
    best_bid: float | None
    bid_qty: float
    best_ask: float | None
    ask_qty: float
    state: str

    @property
    def spread(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    @property
    def mid(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2

    def side(self, side: str) -> tuple[float | None, float]:
        """(price per contract, contracts available at that price) to BUY `side` ('away'/'home')."""
        if side == "away":
            return self.best_ask, self.ask_qty
        return (None if self.best_bid is None else 1.0 - self.best_bid), self.bid_qty


def _levels(entries) -> dict[float, float]:
    out: dict[float, float] = {}
    for x in entries or []:
        try:
            px, qty = float((x.get("px") or {}).get("value")), float(x.get("qty"))
        except (TypeError, ValueError, AttributeError):
            continue
        if 0 < px < 1 and qty > 0:
            out[px] = out.get(px, 0.0) + qty
    return out


def top_of_book(market_data: dict) -> Top:
    """Best bid/ask and the contracts resting AT those prices, from `/v1/markets/{slug}/book`.

    The BBO endpoint is not enough: its bidDepth/askDepth count price levels and
    bidShares/askShares sum the whole side (rounded to 2 significant figures)."""
    bids, asks = _levels(market_data.get("bids")), _levels(market_data.get("offers"))
    bb = max(bids) if bids else None
    ba = min(asks) if asks else None
    return Top(bb, bids.get(bb, 0.0) if bb is not None else 0.0,
               ba, asks.get(ba, 0.0) if ba is not None else 0.0, str(market_data.get("state", "")))
