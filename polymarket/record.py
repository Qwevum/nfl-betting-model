"""In-game price recorder for Polymarket US NFL game markets. Read-only: it never trades.

From shortly before kickoff until each market stops trading it records, per game:
  * "top" rows: best bid, best ask and market status. One public `/v1/events` request per NFL
    week returns these for every game at once, so all games are sampled every `interval`
    seconds (default 2 s) for one request per week per cycle;
  * "book" rows: the order book (contracts at the best prices and the next levels) from
    `/v1/markets/{slug}/book`, one request every `book_every` seconds (default 4 s) rotating over
    the games in progress, so with 8 games each game's depth is refreshed about every 32 s.
Top rows are written when they change and at least once a `heartbeat` (60 s); book rows every time.

Rate limits (public gateway, measured 2026-12-01 from one IP, no keys): `/book` started refusing
(429) above about 20 requests a minute; `/events` took 2 requests a second for a minute without
a refusal, and the events quote matched the book's best prices in every spot check. The SDK's
own retries are turned off; failed requests are written as error rows and the loop backs off.
The SDK's market websocket would be faster but requires API keys.

Files and provenance:
  ticks/<run_id>/<game_id>.jsonl      written while recording, flushed after every row
  ticks/<run_id>/<game_id>.jsonl.gz   the finished file (the .jsonl is removed)
  logs/polymarket_ticks.jsonl         hash-chained: one `tick_file` record per finished file with
                                      its SHA-256, row counts, first/last time, errors and gaps
A file left as .jsonl by a crash is finished on the next start and recorded as incomplete.
`verify_files` re-hashes every recorded file; `python run.py verify-log` calls it.

Matching never guesses: a market is recorded only when its away team, home team and start time
agree with exactly one nflverse schedule row (which supplies the game_id). Everything else is
reported with a reason and not recorded.

Rows (one JSON object per line; times UTC with milliseconds; prices for LONG = the away team):
  {"t", "kind": "top",  "state", "bid", "ask"}                       state: market status, or MISSING
  {"t", "kind": "book", "state", "bid", "bid_qty", "ask", "ask_qty", "bids": [[px, qty]...], "asks": [...]}
  {"t", "kind": "error", "source": "events"|"book", "msg"}
"""
from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from nflmodel import store
from nflmodel.timeutil import fmt, kickoff_utc

from . import client as pm
from .markets import GAME_WINNER, GameMarket, Problem, _levels

ROOT = Path(__file__).resolve().parent.parent
TICKS = ROOT / "ticks"
STORE = ROOT / "logs" / "polymarket_ticks.jsonl"
KIND = "tick_file"
OPEN = "MARKET_STATUS_OPEN"
MISSING = "MISSING"

# Defaults (each can be overridden on the command line).
INTERVAL = 2.0            # seconds between /events requests (top of book for every game)
BOOK_EVERY = 4.0          # seconds between /book requests (depth, rotating over live games)
HEARTBEAT = 60.0          # write an unchanged top row at least this often (seconds)
PRE_MINUTES = 30.0        # start this long before kickoff
MAX_GAME_HOURS = 4.5      # stop this long after kickoff whatever happens
MIN_GAME_HOURS = 2.5      # before kickoff + this, a non-open market is a pause, not the end
CLOSED_GRACE = 10.0       # minutes a market must stay non-open (after MIN_GAME_HOURS) to count as finished
LEVELS = 5                # price levels kept on each side of a book row
MAX_BACKOFF = 60.0        # seconds; cap for the extra pause after failed requests
KICKOFF_MATCH_MINUTES = 90.0


def _store(path):
    return path or STORE      # resolved at call time so tests can redirect STORE


def stamp(ts: pd.Timestamp) -> str:
    """UTC ISO-8601 with milliseconds."""
    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ---------------------------------------------------------------- planning

@dataclass(frozen=True)
class Target:
    game_id: str
    week: int
    market: GameMarket
    kickoff: pd.Timestamp          # the market's start time
    start: pd.Timestamp            # recording window
    end: pd.Timestamp


def weeks_near(games: pd.DataFrame, now: pd.Timestamp, horizon_hours: float, max_game_hours: float = MAX_GAME_HOURS
               ) -> list[tuple[int, int]]:
    """(season, week) pairs with a scheduled kickoff between now - max_game_hours and now + horizon."""
    out = set()
    lo, hi = now - pd.Timedelta(hours=max_game_hours), now + pd.Timedelta(hours=horizon_hours)
    for g in games.itertuples(index=False):
        try:
            k = kickoff_utc(g.gameday, g.gametime)
        except (ValueError, TypeError):
            continue
        if lo <= k <= hi:
            out.add((int(g.season), int(g.week)))
    return sorted(out)


def plan(games: pd.DataFrame, markets: list[GameMarket], now: pd.Timestamp, *, horizon_hours: float = 24.0,
         pre_minutes: float = PRE_MINUTES, max_game_hours: float = MAX_GAME_HOURS,
         kickoff_minutes: float = KICKOFF_MATCH_MINUTES, start_now: bool = False,
         only: set[str] | None = None) -> tuple[list[Target], list[Problem]]:
    """Markets to record now or within the horizon, each matched to exactly one schedule row.

    start_now: begin recording immediately instead of `pre_minutes` before kickoff (trial runs)."""
    rows = []
    for g in games.itertuples(index=False):
        try:
            rows.append((g.game_id, int(g.week), g.away_team, g.home_team, kickoff_utc(g.gameday, g.gametime)))
        except (ValueError, TypeError):
            continue
    targets, bad = [], []
    for m in markets:
        cands = [r for r in rows if r[2] == m.away and r[3] == m.home
                 and abs((r[4] - m.start_utc).total_seconds()) <= kickoff_minutes * 60]
        if len(cands) != 1:
            bad.append(Problem(m.market_slug, "no schedule row matches teams and kickoff" if not cands
                               else f"{len(cands)} schedule rows match; refusing to choose"))
            continue
        gid, week = cands[0][0], cands[0][1]
        if only and gid not in only:
            continue
        end = m.start_utc + pd.Timedelta(hours=max_game_hours)
        start = now if start_now else m.start_utc - pd.Timedelta(minutes=pre_minutes)
        if end <= now:
            continue                                  # already over
        if start > now + pd.Timedelta(hours=horizon_hours):
            continue                                  # not within the horizon
        targets.append(Target(gid, week, m, m.start_utc, start, end))
    return sorted(targets, key=lambda t: (t.start, t.game_id)), bad


# ---------------------------------------------------------------- rows

def _px(q) -> float | None:
    try:
        v = float((q or {}).get("value"))
    except (TypeError, ValueError, AttributeError):
        return None
    return v if 0 < v < 1 else None


def game_markets_by_slug(events: list[dict]) -> dict[str, dict]:
    """Raw game-winner market payloads from `/v1/events`, keyed by market slug."""
    out = {}
    for e in events:
        for m in e.get("markets") or []:
            if m.get("sportsMarketType") == GAME_WINNER and m.get("slug"):
                out[m["slug"]] = m
    return out


def top_row(market: dict | None) -> dict:
    """Best bid/ask and status of one market from an `/v1/events` payload (None: not listed)."""
    if market is None:
        return {"kind": "top", "state": MISSING, "bid": None, "ask": None}
    state = str(market.get("status") or "")
    if market.get("closed"):
        state = state or "closed"
    return {"kind": "top", "state": state, "bid": _px(market.get("bestBidQuote")),
            "ask": _px(market.get("bestAskQuote"))}


def book_row(market_data: dict, levels: int = LEVELS) -> dict:
    """State, best prices with their contracts and `levels` levels per side from `/book`."""
    bids, asks = _levels(market_data.get("bids")), _levels(market_data.get("offers"))
    b = sorted(bids.items(), reverse=True)[:levels]
    a = sorted(asks.items())[:levels]
    return {"kind": "book", "state": str(market_data.get("state", "")),
            "bid": b[0][0] if b else None, "bid_qty": b[0][1] if b else 0.0,
            "ask": a[0][0] if a else None, "ask_qty": a[0][1] if a else 0.0,
            "bids": [[p, q] for p, q in b], "asks": [[p, q] for p, q in a]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- files

@dataclass
class GameFile:
    """One game's tick file while it is being written."""
    target: Target
    path: Path
    rows: int = 0
    tops: int = 0
    books: int = 0
    errors: int = 0
    first: str | None = None
    last: str | None = None
    last_top: dict | None = None
    last_top_write: pd.Timestamp | None = None
    last_ok: pd.Timestamp | None = None
    last_book_at: pd.Timestamp | None = None
    max_gap_s: float = 0.0
    not_open_since: pd.Timestamp | None = None
    done: bool = False
    _fh: object = field(default=None, repr=False)

    def write(self, now: pd.Timestamp, row: dict) -> None:
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")
        t = stamp(now)
        self._fh.write(json.dumps({"t": t, **row}, separators=(",", ":")) + "\n")
        self._fh.flush()
        self.rows += 1
        self.first = self.first or t
        self.last = t

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def finish_file(raw: Path, info: dict, store_path: Path | None = None) -> dict:
    """Compress a raw .jsonl tick file, hash it and append its record to the chained log."""
    gz = raw.with_name(raw.name + ".gz")
    with raw.open("rb") as src, gzip.GzipFile(filename=gz, mode="wb", mtime=0) as dst:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            dst.write(chunk)
    raw.unlink()
    rel = gz.relative_to(ROOT).as_posix() if gz.is_relative_to(ROOT) else str(gz)
    data = {**info, "file": rel, "sha256": sha256(gz), "bytes": gz.stat().st_size}
    return store.append(_store(store_path), KIND, [data])[0]


def finish_orphans(out_dir: Path | None = None, store_path: Path | None = None) -> list[dict]:
    """Finish raw files left by an interrupted run; they are recorded as incomplete."""
    out_dir = out_dir or TICKS
    done = []
    for raw in sorted(out_dir.glob("*/*.jsonl")) if out_dir.exists() else []:
        lines = [ln for ln in raw.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ts = []
        for ln in lines:
            try:
                ts.append(json.loads(ln)["t"])
            except (ValueError, KeyError, TypeError):
                pass
        info = {"run_id": raw.parent.name, "game_id": raw.stem, "market_slug": None, "rows": len(lines),
                "first_utc": ts[0] if ts else None, "last_utc": ts[-1] if ts else None,
                "complete": False, "end_reason": "interrupted run (finished on a later start)"}
        done.append(finish_file(raw, info, store_path))
    return done


def verify_files(store_path: Path | None = None, root: Path | None = None) -> tuple[bool, str]:
    """Every recorded tick file exists and still has its recorded SHA-256."""
    root = root or ROOT
    recs = [r for r in store.read(_store(store_path)) if r.get("kind") == KIND]
    for r in recs:
        p = Path(r["data"]["file"])
        p = p if p.is_absolute() else root / p
        if not p.exists():
            return False, f"{r['data']['file']} is missing"
        if sha256(p) != r["data"]["sha256"]:
            return False, f"{r['data']['file']} does not match its recorded hash"
    return True, f"{len(recs)} tick files, hashes match"


# ---------------------------------------------------------------- recording loop

def _not_found(e: Exception) -> bool:
    return type(e).__name__ == "NotFoundError" or getattr(e, "status_code", None) == 404


def record(client, targets: list[Target], *, run_id: str, now_fn: Callable[[], pd.Timestamp],
           sleep: Callable[[float], None], out_dir: Path | None = None, store_path: Path | None = None,
           interval: float = INTERVAL, book_every: float = BOOK_EVERY, heartbeat: float = HEARTBEAT,
           levels: int = LEVELS, min_game_hours: float = MIN_GAME_HOURS, closed_grace: float = CLOSED_GRACE,
           stop_at: pd.Timestamp | None = None, log: Callable[[str], None] = print) -> list[dict]:
    """Record every target inside its window until all are finished; returns the log records.

    A game is finished when its window ends, or when its market has been non-open (or no longer
    listed) for `closed_grace` minutes at least `min_game_hours` after kickoff. `stop_at` ends
    everything early (trial runs); files are then recorded as incomplete. book_every <= 0 turns
    depth off. Files are always finished, also after an exception or Ctrl+C."""
    out_dir = out_dir or TICKS
    files = {t.game_id: GameFile(t, out_dir / run_id / f"{t.game_id}.jsonl") for t in targets}
    recs: list[dict] = []
    backoff = book_backoff = 0.0
    next_book = None

    def finish(gf: GameFile, complete: bool, reason: str) -> None:
        gf.done = True
        gf.close()
        if not gf.path.exists():
            log(f"  {gf.target.game_id}: nothing recorded ({reason})")
            return
        info = {"run_id": run_id, "game_id": gf.target.game_id, "market_slug": gf.target.market.market_slug,
                "kickoff_utc": fmt(gf.target.kickoff), "rows": gf.rows, "top_rows": gf.tops, "book_rows": gf.books,
                "errors": gf.errors, "max_gap_s": round(gf.max_gap_s, 1), "first_utc": gf.first,
                "last_utc": gf.last, "interval_s": interval, "book_every_s": book_every, "levels": levels,
                "complete": complete, "end_reason": reason}
        recs.append(finish_file(gf.path, info, store_path))
        log(f"  {gf.target.game_id}: {gf.tops} top + {gf.books} book rows, {gf.errors} errors, "
            f"max gap {gf.max_gap_s:.0f}s ({reason})")

    try:
        while True:
            now = now_fn()
            if stop_at is not None and now >= stop_at:
                for gf in files.values():
                    if not gf.done:
                        finish(gf, False, "stopped early (--max-minutes)")
                break
            for gf in files.values():
                if not gf.done and now >= gf.target.end:
                    finish(gf, gf.rows > 0, "recording window ended")
            live = [gf for gf in files.values() if not gf.done and gf.target.start <= now]
            waiting = [gf for gf in files.values() if not gf.done and gf.target.start > now]
            if not live and not waiting:
                break
            if not live:
                nxt = min(gf.target.start for gf in waiting)
                if stop_at is not None:
                    nxt = min(nxt, stop_at)
                sleep(max(1.0, min(60.0, (nxt - now).total_seconds())))
                continue
            cycle_start = now

            # 1) top of book for every live game: one /events request per week
            failed_weeks: set[int] = set()
            listed: dict[str, dict] = {}
            for wk in sorted({gf.target.week for gf in live}):
                try:
                    listed.update(game_markets_by_slug(pm.week_events(client, wk)))
                except Exception as e:      # noqa: BLE001 - logged in every live game's file
                    failed_weeks.add(wk)
                    msg = str(e) if isinstance(e, pm.APIUnavailable) else pm.short_error(e)
                    now = now_fn()
                    for gf in live:
                        if gf.target.week == wk:
                            gf.errors += 1
                            gf.write(now, {"kind": "error", "source": "events", "msg": msg})
            failed = bool(failed_weeks)
            now = now_fn()
            for gf in live:
                if gf.target.week in failed_weeks:
                    continue                       # this week's request failed: no information
                row = top_row(listed.get(gf.target.market.market_slug))
                if gf.last_ok is not None:
                    gf.max_gap_s = max(gf.max_gap_s, (now - gf.last_ok).total_seconds())
                gf.last_ok = now
                stale = gf.last_top_write is None or (now - gf.last_top_write).total_seconds() >= heartbeat
                if row != gf.last_top or stale:
                    gf.write(now, row)
                    gf.tops += 1
                    gf.last_top, gf.last_top_write = row, now
                if row["state"] == OPEN:
                    gf.not_open_since = None
                else:
                    gf.not_open_since = gf.not_open_since or now
                    over = now >= gf.target.kickoff + pd.Timedelta(hours=min_game_hours)
                    if over and now - gf.not_open_since >= pd.Timedelta(minutes=closed_grace):
                        finish(gf, True, f"market {row['state']} after the game")

            # 2) depth for one live game, rotating (the game whose book is oldest)
            live = [gf for gf in live if not gf.done]
            if book_every > 0 and live and (next_book is None or now >= next_book):
                gf = min(live, key=lambda g: (g.last_book_at is not None, g.last_book_at or now, g.target.game_id))
                now = now_fn()
                gf.last_book_at = now
                try:
                    row = book_row(pm.book(client, gf.target.market.market_slug), levels)
                    gf.write(now, row)
                    gf.books += 1
                    book_backoff = book_backoff / 2 if book_backoff > 1 else 0.0
                except Exception as e:      # noqa: BLE001 - a 404 is recorded as such; all errors are logged
                    if _not_found(e):
                        gf.write(now, {"kind": "book", "state": "NOT_FOUND", "bid": None, "bid_qty": 0.0,
                                       "ask": None, "ask_qty": 0.0, "bids": [], "asks": []})
                        gf.books += 1
                    else:
                        gf.errors += 1
                        msg = str(e) if isinstance(e, pm.APIUnavailable) else pm.short_error(e)
                        gf.write(now, {"kind": "error", "source": "book", "msg": msg})
                        book_backoff = min(MAX_BACKOFF, max(book_every, book_backoff * 2))
                next_book = now + pd.Timedelta(seconds=book_every + book_backoff)

            # 3) pace the cycle; back off after a failed /events request, recover gradually
            backoff = min(MAX_BACKOFF, max(interval, backoff * 2)) if failed else backoff / 2 if backoff > 1 else 0.0
            elapsed = (now_fn() - cycle_start).total_seconds()
            sleep(max(0.0, interval - elapsed) + backoff)
    finally:
        for gf in files.values():
            if not gf.done:
                finish(gf, False, "interrupted")
    return recs


def summary(store_path: Path | None = None) -> pd.DataFrame:
    recs = [r["data"] for r in store.read(_store(store_path)) if r.get("kind") == KIND]
    return pd.DataFrame(recs)


def read_ticks(path: Path) -> pd.DataFrame:
    """A finished tick file as a DataFrame (t parsed to UTC)."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        df = pd.DataFrame([json.loads(ln) for ln in f if ln.strip()])
    if not df.empty:
        df["t"] = pd.to_datetime(df["t"], utc=True)
    return df


__all__ = ["Target", "plan", "weeks_near", "top_row", "book_row", "game_markets_by_slug", "record",
           "finish_orphans", "verify_files", "read_ticks", "summary", "STORE", "TICKS"]
