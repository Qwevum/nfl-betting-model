"""In-game price recorder (polymarket/record.py): planning, change-only top rows, rotating
order books, game end, rate-limit back-off, crash safety, hash-chained file records.

Fake clock and fake client only; no network, no SDK, no real sleeping.
"""
import copy
import gzip
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflmodel import store  # noqa: E402
from polymarket import client as pm, markets, record as rec  # noqa: E402
from polymarket import run as pmrun  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "polymarket"
EVENTS = json.loads((FIX / "events_week13.json").read_text())
BOOKS = json.loads((FIX / "books_week13.json").read_text())
MKTS, _ = markets.parse_events(EVENTS["events"])
KC = next(m for m in MKTS if m.away == "KC")           # kickoff 2026-12-04 01:15Z
JAX = next(m for m in MKTS if m.away == "JAX")
KICK = KC.start_utc


def games(**shift_minutes):
    """nflverse-style schedule rows for the fixture games (Eastern date + clock time)."""
    rows = []
    for m in MKTS:
        k = m.start_utc + pd.Timedelta(minutes=shift_minutes.get(m.away, 0))
        et = k.tz_convert("America/New_York")
        rows.append(dict(game_id=f"2026_13_{m.away}_{m.home}", season=2026, week=13,
                         gameday=pd.Timestamp(et.date()), gametime=et.strftime("%H:%M"),
                         away_team=m.away, home_team=m.home))
    return pd.DataFrame(rows)


def events(quotes=None, status=None, drop=()):
    """The fixture events with best bid/ask set per market slug: quotes = {slug: (bid, ask)}."""
    evs = copy.deepcopy(EVENTS["events"])
    out = []
    for e in evs:
        m = e["markets"][0]
        if m["slug"] in drop:
            continue
        bid, ask = (quotes or {}).get(m["slug"], (0.50, 0.5025))
        m["bestBidQuote"] = None if bid is None else {"value": f"{bid:.4f}", "currency": "USD"}
        m["bestAskQuote"] = None if ask is None else {"value": f"{ask:.4f}", "currency": "USD"}
        m["status"] = (status or {}).get(m["slug"], "MARKET_STATUS_OPEN")
        out.append(e)
    return out


class Clock:
    def __init__(self, t):
        self.t = pd.Timestamp(t)
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += pd.Timedelta(seconds=s)


class ScriptedClient:
    """events.list -> ev_script(t, week); markets.book -> book_script(t, slug). Either may raise."""

    def __init__(self, clock, ev_script, book_script=None):
        self.clock, self.calls = clock, []
        outer = self
        book_script = book_script or (lambda t, s: {"marketData": BOOKS[s]["marketData"]})

        class Markets:
            def book(self, slug):
                outer.calls.append((outer.clock.t, "book", slug))
                return book_script(outer.clock.t, slug)

        class Events:
            def list(self, params=None):
                outer.calls.append((outer.clock.t, "events", params.get("tagSlug")))
                evs = ev_script(outer.clock.t, params.get("tagSlug"))
                off = params.get("offset", 0)
                return {"events": evs[off:off + params.get("limit", 100)]}

        self.markets, self.events = Markets(), Events()

    def count(self, kind):
        return sum(1 for c in self.calls if c[1] == kind)


class NotFoundError(Exception):
    status_code = 404


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out, self.log = self.root / "ticks", self.root / "logs" / "ticks.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def target(self, m=KC, start=None, end_hours=4.5):
        return rec.Target(f"2026_13_{m.away}_{m.home}", 13, m, m.start_utc,
                          start or m.start_utc - pd.Timedelta(minutes=30), m.start_utc + pd.Timedelta(hours=end_hours))

    def run_rec(self, clock, client, targets, **kw):
        with redirect_stdout(StringIO()):
            return rec.record(client, targets, run_id="RUN", now_fn=clock.now, sleep=clock.sleep,
                              out_dir=self.out, store_path=self.log, **kw)

    def rows(self, r):
        return rec.read_ticks(Path(r["data"]["file"]))     # absolute: outside the repo


class Planning(Base):
    def test_matches_schedule_and_sets_windows(self):
        now = KICK - pd.Timedelta(hours=2)
        targets, bad = rec.plan(games(), MKTS, now, horizon_hours=24)
        self.assertEqual(bad, [])
        self.assertEqual([t.game_id for t in targets], ["2026_13_KC_LA"])   # Sunday games are > 24 h away
        t = targets[0]
        self.assertEqual((t.week, t.start, t.end),
                         (13, KICK - pd.Timedelta(minutes=30), KICK + pd.Timedelta(hours=4.5)))

    def test_horizon_past_games_and_filter(self):
        now = KICK - pd.Timedelta(hours=2)
        self.assertEqual(len(rec.plan(games(), MKTS, now, horizon_hours=72)[0]), 3)
        targets, _ = rec.plan(games(), MKTS, now, horizon_hours=72, only={"2026_13_BUF_NE"})
        self.assertEqual([t.game_id for t in targets], ["2026_13_BUF_NE"])
        targets, _ = rec.plan(games(), MKTS, KICK + pd.Timedelta(hours=5), horizon_hours=72)   # KC @ LA over
        self.assertNotIn("2026_13_KC_LA", [t.game_id for t in targets])

    def test_never_guesses(self):
        now = KICK - pd.Timedelta(hours=2)
        targets, bad = rec.plan(games(KC=180), MKTS, now, horizon_hours=72)   # schedule says 3 h later
        self.assertNotIn("2026_13_KC_LA", [t.game_id for t in targets])
        self.assertEqual([p.what for p in bad], [KC.market_slug])
        g = games()
        dup = pd.concat([g, g[g.away_team == "KC"].assign(game_id="2026_13_KC_LA_dup")])
        _, bad = rec.plan(dup, MKTS, now, horizon_hours=72)
        self.assertIn("refusing to choose", bad[0].reason)

    def test_start_now(self):
        now = KICK - pd.Timedelta(hours=2)
        self.assertEqual(rec.plan(games(), MKTS, now, start_now=True)[0][0].start, now)

    def test_weeks_near(self):
        self.assertEqual(rec.weeks_near(games(), KICK - pd.Timedelta(hours=2), 24), [(2026, 13)])
        self.assertEqual(rec.weeks_near(games(), KICK - pd.Timedelta(days=10), 24), [])
        self.assertEqual(rec.weeks_near(games(), KICK + pd.Timedelta(hours=3), 1), [(2026, 13)])  # in progress


class Rows(unittest.TestCase):
    def test_top_row(self):
        m = rec.game_markets_by_slug(events({KC.market_slug: (0.55, 0.5525)}))[KC.market_slug]
        self.assertEqual(rec.top_row(m), {"kind": "top", "state": "MARKET_STATUS_OPEN", "bid": 0.55, "ask": 0.5525})
        self.assertEqual(rec.top_row(None)["state"], rec.MISSING)
        m["bestBidQuote"] = {"value": "0"}
        self.assertIsNone(rec.top_row(m)["bid"])

    def test_book_levels_sorted_and_top(self):
        r = rec.book_row(BOOKS["aec-nfl-jax-chi-2026-12-06"]["marketData"], levels=3)
        self.assertEqual((r["bid"], r["bid_qty"], r["ask"]), (0.365, 3767.9, 0.37))
        self.assertEqual([p for p, _ in r["bids"]], [0.365, 0.3625, 0.36])
        self.assertEqual(r["asks"], sorted(r["asks"]))
        self.assertEqual(len(r["asks"]), 3)

    def test_empty_book(self):
        r = rec.book_row({"state": "MARKET_STATE_OPEN"})
        self.assertEqual((r["bid"], r["ask"], r["bids"], r["asks"]), (None, None, [], []))


class Recording(Base):
    def test_full_game_change_only_rows_and_chain(self):
        clock = Clock(KICK - pd.Timedelta(minutes=30))
        close_at = KICK + pd.Timedelta(hours=3)

        def ev(t, tag):
            self.assertEqual(tag, "nfl-week-13")
            if t >= close_at:
                return events(drop={KC.market_slug})                    # closed markets drop out of the list
            k = int((t - KICK).total_seconds() // 600) % 8             # price moves every 10 minutes
            return events({KC.market_slug: (0.50 + 0.0025 * k, 0.5025 + 0.0025 * k)})

        client = ScriptedClient(clock, ev)
        recs = self.run_rec(clock, client, [self.target()])
        self.assertEqual(len(recs), 1)
        d = recs[0]["data"]
        self.assertTrue(d["complete"])
        self.assertIn("MISSING", d["end_reason"])
        self.assertLess(clock.t, close_at + pd.Timedelta(minutes=12))   # about CLOSED_GRACE after the close
        df = self.rows(recs[0])
        self.assertEqual(len(df), d["rows"])
        self.assertEqual((d["top_rows"], d["book_rows"]), ((df.kind == "top").sum(), (df.kind == "book").sum()))
        # ~3.6 h at 2 s = ~6500 events requests, but only changes and minute heartbeats are written
        self.assertGreater(client.count("events"), 6000)
        self.assertLess(d["top_rows"], 300)
        tops = df[df.kind == "top"]
        self.assertLessEqual(tops["t"].diff().dt.total_seconds().max(), 62)
        # one game: its book every BOOK_EVERY seconds
        self.assertAlmostEqual(client.count("book"), client.count("events") / 2, delta=client.count("events") * 0.05)
        self.assertTrue(d["file"].endswith(".jsonl.gz"))
        self.assertFalse(any(self.out.glob("*/*.jsonl")))      # raw file removed
        self.assertEqual(store.verify(self.log), (True, "1 records, chain intact"))
        self.assertTrue(rec.verify_files(self.log, self.root)[0])

    def test_tampered_or_missing_file_fails_verification(self):
        clock = Clock(KICK)
        client = ScriptedClient(clock, lambda t, tag: events())
        recs = self.run_rec(clock, client, [self.target(start=KICK)], stop_at=KICK + pd.Timedelta(minutes=2))
        f = Path(recs[0]["data"]["file"])
        f.write_bytes(gzip.compress(gzip.decompress(f.read_bytes()).replace(b"0.5025", b"0.9900")))
        ok, msg = rec.verify_files(self.log, self.root)
        self.assertFalse(ok)
        self.assertIn("does not match", msg)
        f.unlink()
        self.assertIn("missing", rec.verify_files(self.log, self.root)[1])

    def test_halt_during_game_is_not_the_end(self):
        clock = Clock(KICK)
        halt = (KICK + pd.Timedelta(minutes=60), KICK + pd.Timedelta(minutes=90))

        def ev(t, tag):
            return events(status={KC.market_slug: "MARKET_STATUS_HALTED"} if halt[0] <= t < halt[1] else None)

        recs = self.run_rec(clock, ScriptedClient(clock, ev), [self.target(start=KICK, end_hours=3)], book_every=0)
        self.assertEqual(recs[0]["data"]["end_reason"], "recording window ended")
        self.assertGreaterEqual(clock.t, KICK + pd.Timedelta(hours=3))
        df = self.rows(recs[0])
        self.assertEqual(set(df["state"]), {"MARKET_STATUS_OPEN", "MARKET_STATUS_HALTED"})
        self.assertNotIn("book", set(df["kind"]))                          # depth off

    def test_waits_for_window_without_requests(self):
        clock = Clock(KICK - pd.Timedelta(hours=3))
        client = ScriptedClient(clock, lambda t, tag: events())
        self.run_rec(clock, client, [self.target()], stop_at=KICK)
        self.assertGreaterEqual(client.calls[0][0], KICK - pd.Timedelta(minutes=30))
        self.assertTrue(all(s <= 60 for s in clock.slept))

    def test_events_errors_logged_and_back_off(self):
        clock = Clock(KICK)
        fail_until = KICK + pd.Timedelta(minutes=5)

        def ev(t, tag):
            if t < fail_until:
                raise RuntimeError("429 Too Many Requests")
            return events()

        client = ScriptedClient(clock, ev)
        recs = self.run_rec(clock, client, [self.target(start=KICK)], stop_at=KICK + pd.Timedelta(minutes=20),
                            book_every=0)
        d = recs[0]["data"]
        self.assertEqual((d["complete"], d["end_reason"]), (False, "stopped early (--max-minutes)"))
        self.assertGreater(d["errors"], 0)
        self.assertLess(d["errors"], 25)               # backed off: far fewer than 150 requests in 5 min
        df = self.rows(recs[0])
        err = df[df.kind == "error"].iloc[0]
        self.assertEqual(err["source"], "events")
        self.assertIn("429", err["msg"])
        self.assertTrue((df.kind == "top").any())      # recovered

    def test_book_errors_back_off_and_404(self):
        clock = Clock(KICK)

        def book(t, slug):
            if t < KICK + pd.Timedelta(minutes=2):
                raise pm.APIUnavailable("RateLimitError 429: HTML error page (gateway or Cloudflare)")
            raise NotFoundError("market gone")

        client = ScriptedClient(clock, lambda t, tag: events(), book)
        recs = self.run_rec(clock, client, [self.target(start=KICK)], stop_at=KICK + pd.Timedelta(minutes=6))
        df = self.rows(recs[0])
        self.assertLess(client.count("book"), 6 * 60 / 4 / 2)   # backed off below the normal 90 requests
        self.assertEqual(df[df.kind == "error"]["source"].unique().tolist(), ["book"])
        self.assertIn("NOT_FOUND", set(df[df.kind == "book"]["state"]))

    def test_books_rotate_over_live_games(self):
        clock = Clock(KICK)
        client = ScriptedClient(clock, lambda t, tag: events())
        ts = [self.target(start=KICK), self.target(JAX, start=KICK)]
        recs = self.run_rec(clock, client, ts, stop_at=KICK + pd.Timedelta(minutes=4))
        self.assertEqual(sorted(r["data"]["game_id"] for r in recs), ["2026_13_JAX_CHI", "2026_13_KC_LA"])
        slugs = [c[2] for c in client.calls if c[1] == "book"]
        self.assertAlmostEqual(slugs.count(KC.market_slug), slugs.count(JAX.market_slug), delta=1)
        self.assertAlmostEqual(len(slugs), 4 * 60 / rec.BOOK_EVERY, delta=3)
        # one /events request per cycle covers both games
        self.assertAlmostEqual(client.count("events"), 4 * 60 / rec.INTERVAL, delta=5)

    def test_crash_finishes_files(self):
        clock = Clock(KICK)
        client = ScriptedClient(clock, lambda t, tag: events())

        def boom(s):
            clock.sleep(s)
            if clock.t > KICK + pd.Timedelta(minutes=1):
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt), redirect_stdout(StringIO()):
            rec.record(client, [self.target(start=KICK)], run_id="RUN", now_fn=clock.now, sleep=boom,
                       out_dir=self.out, store_path=self.log)
        r = store.read(self.log)
        self.assertEqual(len(r), 1)
        self.assertEqual((r[0]["data"]["complete"], r[0]["data"]["end_reason"]), (False, "interrupted"))
        self.assertTrue(rec.verify_files(self.log, self.root)[0])

    def test_orphan_raw_file_is_finished_as_incomplete(self):
        raw = self.out / "OLD" / "2026_13_KC_LA.jsonl"
        raw.parent.mkdir(parents=True)
        raw.write_text('{"t":"2026-12-04T01:15:00.000Z","kind":"top"}\n{"t":"2026-12-04T01:15:02.000Z"')
        done = rec.finish_orphans(self.out, self.log)
        self.assertEqual(len(done), 1)
        self.assertFalse(done[0]["data"]["complete"])
        self.assertEqual(done[0]["data"]["first_utc"], "2026-12-04T01:15:00.000Z")
        self.assertFalse(raw.exists())
        self.assertEqual(rec.finish_orphans(self.out, self.log), [])


class Command(Base):
    def args(self, **kw):
        base = dict(week=None, season=None, game=None, interval=2.0, book_every=4.0, pre_minutes=30.0,
                    max_game_hours=4.5, horizon_hours=24.0, start_now=False, max_minutes=None, no_refresh=True,
                    out=None, log=None)
        base.update(kw)
        return Namespace(**base)

    def test_record_trial_then_ticks(self):
        clock = Clock(KICK - pd.Timedelta(hours=40))
        client = ScriptedClient(clock, lambda t, tag: events())
        a = self.args(start_now=True, max_minutes=2, game=["2026_13_KC_LA"], horizon_hours=48)
        with redirect_stdout(StringIO()) as out:
            recs = pmrun.cmd_record(a, client=client, games=games(), now_fn=clock.now, sleep=clock.sleep,
                                    out_dir=self.out, store_path=self.log)
        self.assertEqual(len(recs), 1, out.getvalue())
        self.assertEqual({c[2] for c in client.calls if c[1] == "book"}, {KC.market_slug})
        with redirect_stdout(StringIO()) as out:
            pmrun.cmd_ticks(Namespace(log=None), store_path=self.log)
        self.assertIn("1 records, chain intact", out.getvalue())
        self.assertIn("1 tick files, hashes match", out.getvalue())

    def test_nothing_today(self):
        clock = Clock(KICK - pd.Timedelta(days=10))
        with redirect_stdout(StringIO()) as out:
            recs = pmrun.cmd_record(self.args(), client=object(), games=games(), now_fn=clock.now,
                                    sleep=clock.sleep, out_dir=self.out, store_path=self.log)
        self.assertEqual(recs, [])
        self.assertIn("nothing to record", out.getvalue())

    def test_read_only(self):
        src = Path(rec.__file__).read_text()
        for word in ("place_order", "orders.", "authenticated=True", "load_credentials"):
            self.assertNotIn(word, src)


if __name__ == "__main__":
    unittest.main()
