"""PM-MOVE paper strategy (polymarket/move.py). Mocked API only; synthetic data."""
import ast
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflmodel import store  # noqa: E402
from nflmodel.model import OutcomeDist  # noqa: E402
from nflmodel.timeutil import fmt  # noqa: E402
from polymarket import client as pm, config, integrity, move  # noqa: E402

S = config.PolymarketSettings()
SUPPORT = np.arange(-80, 81)
FLAT = move.Dist(13.5, tuple(int(x) for x in SUPPORT), tuple([1.0] * len(SUPPORT)))
NOW = pd.Timestamp("2026-12-04T12:00:00Z")
KICK = NOW + pd.Timedelta(hours=100)            # inside the 84-168 h window
GID = "2026_14_MIN_NE"
SLUG = "aec-nfl-min-ne-2026-12-10"


def key_dist():
    """Key-number weights: 3 and 7 heavy, ties rare (like the real fit)."""
    w = np.ones(len(SUPPORT))
    for k, f in ((3, 3.0), (-3, 3.0), (7, 2.0), (-7, 2.0), (0, 0.3)):
        w[SUPPORT == k] = f
    return move.Dist(13.0, tuple(int(x) for x in SUPPORT), tuple(float(x) for x in w))


def fc_rows(own_line=0.0, kick=KICK, gid=GID, away="MIN", home="NE"):
    return pd.DataFrame([{"game_id": gid, "season": 2026, "week": 14, "away_team": away, "home_team": home,
                          "kickoff_utc": fmt(kick), "own_line": own_line, "run_id": "fc1",
                          "prediction_completed_utc": "2026-12-01T16:00:00Z"}])


def runs(own_line=0.0, kick=KICK, dist=FLAT):
    return {(2026, 14): (fc_rows(own_line, kick), {"run_id": "fc1", "dist": dist,
                                                   "prediction_completed_utc": "2026-12-01T16:00:00Z"})}


def event(away="min", home="ne", slug=SLUG, start=KICK, fee=0.11):
    extra = {} if fee is None else {"feeCoefficient": fee}
    return {"slug": slug.replace("aec-", ""), "markets": [{
        "slug": slug, "sportsMarketType": "football_team_full_game_winner", "active": True, "closed": False,
        "orderPriceMinTickSize": 0.0025, "gameStartTime": fmt(start), "status": "MARKET_STATUS_OPEN", **extra,
        "marketSides": [{"long": True, "team": {"ordering": "away", "abbreviation": away}},
                        {"long": False, "team": {"ordering": "home", "abbreviation": home}}]}]}


def bbo(bid, ask, last=None, traded=100.0, state="MARKET_STATE_OPEN"):
    v = (lambda x: None if x is None else {"value": f"{x:.4f}", "currency": "USD"})
    return {"marketData": {"bestBid": v(bid), "bestAsk": v(ask), "lastTradePx": v(last),
                           "sharesTraded": f"{traded:.4f}", "state": state}}


class FakeClient:
    """Public endpoints only: /events and /bbo. No orders, account or portfolio attribute, so any
    order code path would raise AttributeError."""

    def __init__(self, quotes, events=None):
        self.quotes = quotes          # slug -> bbo payload (mutable between runs)
        self._events = events if events is not None else [event()]
        self.calls = []
        self.events = SimpleNamespace(list=self._list)
        self.markets = SimpleNamespace(bbo=self._bbo)

    def _list(self, params):
        self.calls.append(("events", params["tagSlug"]))
        return {"events": self._events}

    def _bbo(self, slug):
        self.calls.append(("bbo", slug))
        return self.quotes[slug]


def scan(client, path, now=NOW, own_line=0.0, dist=FLAT, kick=KICK, **kw):
    with redirect_stdout(io.StringIO()):
        return move.cmd_scan(SimpleNamespace(week=None, dry_run=kw.pop("dry_run", False), all=False, forecast_dir=None),
                             client=client, now=now, path=path, runs=runs(own_line, kick, dist), settings=S,
                             sleep=lambda s: None, now_fn=lambda: now, **kw)


class LineConversion(unittest.TestCase):
    def test_even_price_is_a_pick_em(self):
        line, clipped = move.implied_line(0.5, FLAT)
        self.assertAlmostEqual(line, 0.0, places=6)
        self.assertFalse(clipped)

    def test_round_trip(self):
        d = key_dist()
        for mu in (-10.0, -6.5, -3.0, 0.0, 2.5, 7.0):
            v = d.home_value(mu)
            line, clipped = move.implied_line(1 - v, d)        # the away price is 1 - home value
            self.assertAlmostEqual(line, mu, places=5)
            self.assertFalse(clipped)

    def test_home_favorite_has_positive_line(self):
        line, _ = move.implied_line(0.30, key_dist())           # away at 30c: home favored
        self.assertGreater(line, 0)

    def test_tie_pays_half(self):
        d = key_dist()
        p = d.pmf(1.5)
        s = SUPPORT
        self.assertAlmostEqual(d.home_value(1.5), p[s > 0].sum() + 0.5 * p[s == 0].sum(), places=12)
        # a distribution with many more ties: the tie's half value moves the line
        w = np.ones(len(SUPPORT))
        w[SUPPORT == 0] = 25.0
        heavy = move.Dist(13.0, tuple(int(x) for x in SUPPORT), tuple(float(x) for x in w))
        price_home = 0.60
        line, _ = move.implied_line(1 - price_home, heavy)
        ph = heavy.pmf(line)
        self.assertAlmostEqual(ph[SUPPORT > 0].sum() + 0.5 * ph[SUPPORT == 0].sum(), price_home, places=6)
        self.assertLess(ph[SUPPORT > 0].sum(), price_home)      # P(win) alone would be the wrong target

    def test_same_pmf_as_the_model(self):
        d = key_dist()
        od = OutcomeDist(d.sd, np.asarray(d.w), SUPPORT)
        for mu in (-4.2, 0.0, 6.6):
            np.testing.assert_allclose(d.pmf(mu), od.pmf(mu), rtol=0, atol=1e-14)

    def test_dist_record_round_trip(self):
        from nflmodel import forecast
        od = OutcomeDist(12.9, np.linspace(0.5, 1.5, len(SUPPORT)), SUPPORT)
        d = move.Dist.from_record(json.loads(json.dumps(forecast.dist_record(od))))
        np.testing.assert_allclose(d.pmf(3.0), od.pmf(3.0), atol=1e-14)

    def test_unreachable_price_is_clipped_and_flagged(self):
        line, clipped = move.implied_line(1e-12, FLAT)
        self.assertEqual(line, move.LINE_RANGE[1])
        self.assertTrue(clipped)

    def test_signal_side(self):
        obs = {"bid": 0.495, "ask": 0.505}
        self.assertEqual(move.signal(obs, 4.5, FLAT)["signal_side"], "home")     # own 4.5 vs pick'em
        self.assertEqual(move.signal(obs, -4.0, FLAT)["signal_side"], "away")    # exactly 4 counts
        self.assertIsNone(move.signal(obs, 3.99, FLAT)["signal_side"])


class Window(unittest.TestCase):
    def test_edges_inclusive(self):
        self.assertTrue(move.in_window(84.0))
        self.assertTrue(move.in_window(168.0))
        self.assertFalse(move.in_window(83.999))
        self.assertFalse(move.in_window(168.001))

    def _entries_at(self, hours):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.jsonl"
            kick = NOW + pd.Timedelta(hours=hours)
            c = FakeClient({SLUG: bbo(0.495, 0.505)}, [event(start=kick)])
            scan(c, path, own_line=6.0, kick=kick)
            return len(move.ledger_state(path).entries)

    def test_scan_at_the_edges(self):
        self.assertEqual(self._entries_at(168.0), 2)          # model + baseline
        self.assertEqual(self._entries_at(84.0), 2)
        self.assertEqual(self._entries_at(168.0 + 1 / 3600), 0)
        self.assertEqual(self._entries_at(84.0 - 1 / 3600), 0)


class MakerFill(unittest.TestCase):
    E = {"side": "away", "maker_level": 0.45, "observed_utc": "2026-12-04T12:00:00Z", "traded": 100.0}

    def obs(self, t="2026-12-04T14:00:00Z", **kw):
        return {"observed_utc": t, "bid": 0.44, "ask": 0.46, "last": 0.45, "traded": 100.0,
                "state": "MARKET_STATE_OPEN", **kw}

    def test_touch_is_not_a_fill(self):
        self.assertIsNone(move.through(self.obs(last=0.45, traded=150.0), self.E))   # traded AT our level
        self.assertIsNone(move.through(self.obs(ask=0.45), self.E))                   # ask touches our bid

    def test_trade_through_needs_new_volume(self):
        self.assertIsNone(move.through(self.obs(last=0.44, traded=100.0), self.E))    # stale last trade
        self.assertIn("trade at 0.4400", move.through(self.obs(last=0.44, traded=101.0), self.E))

    def test_ask_through_our_bid(self):
        self.assertIn("best ask", move.through(self.obs(ask=0.4475), self.E))

    def test_only_later_observations(self):
        self.assertIsNone(move.through(self.obs(t=self.E["observed_utc"], ask=0.40), self.E))
        self.assertIsNone(move.through(self.obs(t="2026-12-04T11:00:00Z", ask=0.40), self.E))

    def test_home_side_uses_complements(self):
        e = {**self.E, "side": "home", "maker_level": 0.55}       # home bid 0.55 = instrument ask 0.45
        self.assertIsNone(move.through(self.obs(last=0.45, traded=200.0), e))          # touch
        self.assertIsNotNone(move.through(self.obs(last=0.46, traded=200.0), e))       # home traded at 0.54
        self.assertIsNotNone(move.through(self.obs(bid=0.4525, ask=0.47), e))          # home ask 0.5475 < 0.55

    def test_failed_observation_never_fills(self):
        self.assertIsNone(move.through({**self.obs(ask=0.40), "error": "boom"}, self.E))


class EntryRules(unittest.TestCase):
    def test_earliest_signal_only_one_position_per_game(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.jsonl"
            c = FakeClient({SLUG: bbo(0.495, 0.505, traded=100)})
            scan(c, path, own_line=6.0)                                      # g = 6: enter home
            c.quotes[SLUG] = bbo(0.30, 0.31, traded=300)                     # later: an even bigger g
            scan(c, path, now=NOW + pd.Timedelta(hours=2), own_line=-6.0)  # and even the other side
            st = move.ledger_state(path)
            self.assertEqual(len(st.entries), 2)
            e = st.entries[(GID, "model")]
            self.assertEqual((e["side"], e["observed_utc"]), ("home", fmt(NOW)))
            self.assertAlmostEqual(e["maker_level"], 1 - 0.505)             # home bid = 1 - away ask
            self.assertAlmostEqual(e["taker_price"], 1 - 0.495)
            self.assertAlmostEqual(e["taker_cost"], (1 - 0.495) + 0.0695 * (1 - 0.495) * 0.495)
            self.assertEqual(st.entries[(GID, "baseline")]["side"], move.baseline_side(GID))
            kinds = [r["kind"] for r in store.read(path)]
            self.assertEqual(kinds.count("entry"), 2)
            self.assertEqual(kinds.count("observation"), 2)                  # the second scan still observes
            self.assertTrue(store.verify(path)[0])

    def test_no_signal_then_signal(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.jsonl"
            c = FakeClient({SLUG: bbo(0.495, 0.505)})
            scan(c, path, own_line=3.0)                                      # |g| < 4: nothing
            self.assertEqual(move.ledger_state(path).entries, {})
            later = NOW + pd.Timedelta(hours=2)
            scan(c, path, now=later, own_line=-5.0)
            self.assertEqual(move.ledger_state(path).entries[(GID, "model")]["observed_utc"], fmt(later))

    def test_bad_book_or_missing_inputs_never_enter(self):
        for quotes, own, dist, why in ((bbo(0.50, 0.50), 6.0, FLAT, "crossed or locked"),
                                       (bbo(None, 0.50), 6.0, FLAT, "empty"),
                                       (bbo(0.49, 0.51, state="MARKET_STATE_HALTED"), 6.0, FLAT, "not open"),
                                       (bbo(0.49, 0.51), float("nan"), FLAT, "no own_line"),
                                       (bbo(0.49, 0.51), 6.0, None, "margin_dist")):
            with self.subTest(why=why), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "m.jsonl"
                res = scan(FakeClient({SLUG: quotes}), path, own_line=own, dist=dist)
                self.assertEqual(move.ledger_state(path).entries, {})
                self.assertTrue(any(why in p.reason for p in res["problems"]))
                self.assertTrue(any(r["kind"] == "unmatched" for r in store.read(path)))

    def test_unmatched_game_is_logged_not_guessed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.jsonl"
            c = FakeClient({}, [event(away="ne", home="min")])               # home/away reversed
            scan(c, path, own_line=6.0)
            un = [r["data"] for r in store.read(path) if r["kind"] == "unmatched"]
            self.assertEqual([u["game_id"] for u in un], [GID])
            self.assertIn("reversed", un[0]["reason"])
            self.assertFalse(any(k == "bbo" for k, _ in c.calls))

    def test_dry_run_records_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.jsonl"
            res = scan(FakeClient({SLUG: bbo(0.495, 0.505)}), path, own_line=6.0, dry_run=True)
            self.assertEqual(len(res["entries"]), 2)
            self.assertFalse(path.exists())

    def test_all_and_forecast_dir_need_dry_run(self):
        for flag in ("all", "forecast_dir"):
            args = SimpleNamespace(week=14, dry_run=False, all=flag == "all",
                                   forecast_dir="x" if flag == "forecast_dir" else None)
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                move.cmd_scan(args, client=FakeClient({}), now=NOW, path=Path("unused"), runs=runs(), settings=S)

    def test_requests_are_paced(self):
        sleeps = []
        kick2 = KICK + pd.Timedelta(hours=3)
        r = runs(6.0)
        rows = pd.concat([r[(2026, 14)][0], fc_rows(6.0, kick2, "2026_14_ATL_CLE", "ATL", "CLE")])
        r = {(2026, 14): (rows, r[(2026, 14)][1])}
        c = FakeClient({SLUG: bbo(0.49, 0.51), "aec-nfl-atl-cle": bbo(0.49, 0.51)},
                       [event(), event("atl", "cle", "aec-nfl-atl-cle", kick2)])
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            move.cmd_scan(SimpleNamespace(week=None, dry_run=True, all=False, forecast_dir=None), client=c, now=NOW,
                          path=Path(d) / "m.jsonl", runs=r, settings=S, sleep=sleeps.append, now_fn=lambda: NOW)
        self.assertEqual([k for k, _ in c.calls], ["events", "bbo", "bbo"])
        self.assertEqual(sleeps, [move.BBO_PAUSE])


class ExitRules(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "m.jsonl"
        self.c = FakeClient({SLUG: bbo(0.495, 0.505, traded=100)})
        scan(self.c, self.path, own_line=6.0)                    # model: home; maker bid 0.495, taker ask 0.505
        self.due = KICK - pd.Timedelta(minutes=S.live_cancel_minutes_before_kickoff)

    def tearDown(self):
        self.tmp.cleanup()

    def run_exit(self, now, wait=move.EXIT_WAIT_MINUTES, dry=False):
        clock = {"t": now}
        sleeps = []

        def sleep(sec):
            sleeps.append(sec)
            clock["t"] = clock["t"] + pd.Timedelta(seconds=sec)
        with redirect_stdout(io.StringIO()):
            res = move.cmd_exit(SimpleNamespace(dry_run=dry, wait_minutes=wait, game=None), client=self.c, now=now,
                                path=self.path, settings=S, sleep=sleep, now_fn=lambda: clock["t"])
        return res, sleeps

    def test_not_due_yet(self):
        res, sleeps = self.run_exit(self.due - pd.Timedelta(hours=3))
        self.assertEqual(res["exits"], [])
        self.assertEqual(sleeps, [])

    def test_waits_for_the_due_time_then_sells_at_the_bid(self):
        # a later scan sees home trade at 0.48, through our 0.495 home bid: the maker bid fills
        self.c.quotes[SLUG] = bbo(0.51, 0.52, last=0.52, traded=200)
        scan(self.c, self.path, now=NOW + pd.Timedelta(hours=2), own_line=6.0)
        self.assertIn((GID, "model"), move.ledger_state(self.path).fills)
        self.c.quotes[SLUG] = bbo(0.40, 0.41, last=0.40, traded=500)   # then home moves toward the model: bid 0.59
        res, sleeps = self.run_exit(self.due - pd.Timedelta(minutes=45))
        self.assertAlmostEqual(sleeps[0], 45 * 60)
        st = move.ledger_state(self.path)
        x = st.exits[(GID, "model")]
        self.assertEqual((x["status"], x["observed_utc"]), ("ok", fmt(self.due)))
        bid = 1 - 0.41
        value = bid - 0.0695 * bid * (1 - bid)
        self.assertAlmostEqual(x["exit_value"], value)
        self.assertAlmostEqual(x["taker_pnl"], value - ((1 - 0.495) + 0.0695 * 0.505 * 0.495))
        self.assertTrue(x["maker_filled"])
        self.assertAlmostEqual(x["maker_pnl"], value - (1 - 0.505))
        # the favorable move alone (home up) would not have filled a resting home bid
        self.assertIsNone(move.through({"observed_utc": fmt(self.due), "bid": 0.40, "ask": 0.41, "last": 0.40,
                                        "traded": 500.0}, st.entries[(GID, "model")]))

    def test_unfilled_maker_has_no_pnl(self):
        self.c.quotes[SLUG] = bbo(0.49, 0.50, last=0.505, traded=100)    # no volume, home ask = 0.51 > 0.495
        self.run_exit(self.due)
        x = move.ledger_state(self.path).exits[(GID, "model")]
        self.assertFalse(x["maker_filled"])
        self.assertIsNone(x["maker_pnl"])
        self.assertIsNotNone(x["taker_pnl"])

    def test_late_exit_before_kickoff(self):
        self.run_exit(self.due + pd.Timedelta(minutes=20))
        x = move.ledger_state(self.path).exits[(GID, "model")]
        self.assertEqual(x["status"], "late")
        self.assertAlmostEqual(x["late_minutes"], 20.0)

    def test_after_kickoff_is_missed_and_never_priced(self):
        n_bbo = sum(k == "bbo" for k, _ in self.c.calls)
        self.run_exit(KICK + pd.Timedelta(minutes=1))
        x = move.ledger_state(self.path).exits[(GID, "model")]
        self.assertEqual(x["status"], "missed")
        self.assertIsNone(x["taker_pnl"])
        self.assertEqual(sum(k == "bbo" for k, _ in self.c.calls), n_bbo)

    def test_dry_run_never_waits_or_records(self):
        before = len(store.read(self.path))
        res, sleeps = self.run_exit(self.due - pd.Timedelta(minutes=45), dry=True)
        self.assertEqual(sleeps, [])
        self.assertEqual(len(store.read(self.path)), before)
        self.assertTrue(any("would wait" in n for n in res["notes"]))

    def test_closed_once(self):
        self.run_exit(self.due)
        res, _ = self.run_exit(self.due + pd.Timedelta(minutes=5))
        self.assertEqual(res["exits"], [])
        self.assertEqual(sum(r["kind"] == "exit" for r in store.read(self.path)), 2)

    def test_scan_after_the_exit_time_does_not_fill(self):
        self.c.quotes[SLUG] = bbo(0.30, 0.31, last=0.30, traded=900)
        scan(self.c, self.path, now=self.due + pd.Timedelta(minutes=1), own_line=6.0)
        self.assertEqual(move.ledger_state(self.path).fills, {})


class Settle(unittest.TestCase):
    def test_decision_rule(self):
        self.assertTrue(move.decision(49, 0.01, 0.05).startswith("collecting"))
        self.assertIn("proposed", move.decision(50, 0.001, 0.03))
        self.assertIn("continue to n=100", move.decision(50, -0.01, 0.03))
        self.assertIn("retire", move.decision(50, -0.05, -0.01))
        self.assertIn("retire", move.decision(100, -0.01, 0.03))

    def test_score_from_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.jsonl"
            ex = []
            for i in range(6):
                for arm in move.ARMS:
                    ex.append({"game_id": f"g{i}", "arm": arm, "side": "home", "kickoff_utc": f"2026-12-1{i}T18:00:00Z",
                               "status": "missed" if i == 5 else "ok", "maker_filled": i % 2 == 0,
                               "maker_pnl": 0.02 if i % 2 == 0 and i < 5 else None,
                               "taker_pnl": None if i == 5 else 0.01 * i, "exit_bid": 0.5})
            store.append(path, "exit", ex)
            sc = move.score(path)
            m = sc["arms"]["model"]
            self.assertEqual((m["closed"], m["missed"]), (5, 1))
            self.assertEqual(m["taker"]["n"], 5)
            self.assertAlmostEqual(m["taker"]["mean"], 0.02)
            self.assertEqual(m["maker"]["n"], 3)
            self.assertAlmostEqual(m["fill_rate"], 3 / 5)
            self.assertTrue(m["taker"]["decision"].startswith("collecting"))
            with redirect_stdout(io.StringIO()):
                move.cmd_settle(SimpleNamespace(), path=path)


class Forecasts(unittest.TestCase):
    def test_latest_forecast_run_per_week_with_its_distribution(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            gf, snaps = d / "gf.jsonl", d / "snapshots"
            base = {"game_id": GID, "season": 2026, "week": 14, "away_team": "MIN", "home_team": "NE",
                    "kickoff_utc": fmt(KICK), "prediction_completed_utc": "2026-12-01T16:00:00Z"}
            store.append(gf, "game_forecast", [{**base, "run_id": "old", "command": "forecast", "own_line": 1.0}])
            store.append(gf, "game_forecast", [{**base, "run_id": "new", "command": "forecast", "own_line": 2.0}])
            store.append(gf, "game_forecast", [{**base, "run_id": "pred", "command": "predict", "own_line": 9.0}])
            (snaps / "new").mkdir(parents=True)
            (snaps / "new" / "meta.json").write_text(json.dumps({"margin_dist": {"sd": 13.0, "support": [-1, 0, 1],
                                                                                 "w": [1, 1, 1]}}))
            r = move.forecast_runs(gf, snaps)
            rows, meta = r[(2026, 14)]
            self.assertEqual(meta["run_id"], "new")                 # latest FORECAST run, not the predict run
            self.assertEqual(float(rows["own_line"].iloc[0]), 2.0)
            self.assertEqual(meta["dist"].sd, 13.0)

    def test_forecast_slate_records_own_line(self):
        from nflmodel import store as st
        self.assertIn("own_line", st.GAME_FORECAST_FIELDS)


class Fees(unittest.TestCase):
    """The listed feeCoefficient is recorded and P&L is reported under it as well as under 0.0695."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "m.jsonl"
        self.due = KICK - pd.Timedelta(minutes=S.live_cancel_minutes_before_kickoff)

    def tearDown(self):
        self.tmp.cleanup()

    def close_at_due(self, c):
        with redirect_stdout(io.StringIO()):
            move.cmd_exit(SimpleNamespace(dry_run=False, wait_minutes=110, game=None), client=c, now=self.due,
                          path=self.path, settings=S, sleep=lambda s: None, now_fn=lambda: self.due)
        return move.ledger_state(self.path)

    def test_listed_coefficient_parsed(self):
        from polymarket import markets
        mk, _ = markets.parse_events([event(fee=0.11), event("atl", "cle", "aec-nfl-atl-cle", fee=None),
                                      event("kc", "cin", "aec-nfl-kc-cin", fee="n/a")])
        self.assertEqual([m.fee_coefficient for m in mk], [0.11, None, None])
        self.assertEqual(markets.listed_coefficients(mk), [0.11])

    def test_every_observation_and_trade_carries_both(self):
        c = FakeClient({SLUG: bbo(0.495, 0.505, traded=100)})
        scan(c, self.path, own_line=6.0)                         # model: home at ask 0.505
        recs = store.read(self.path)
        self.assertTrue(all(r["data"]["listed_fee_coefficient"] == 0.11 for r in recs if r["kind"] == "observation"))
        e = move.ledger_state(self.path).entries[(GID, "model")]
        ask = 1 - 0.495
        self.assertAlmostEqual(e["taker_cost"], ask + 0.0695 * ask * (1 - ask))
        self.assertAlmostEqual(e["taker_cost_listed"], ask + 0.11 * ask * (1 - ask))
        c.quotes[SLUG] = bbo(0.40, 0.41, traded=100)
        x = self.close_at_due(c).exits[(GID, "model")]
        bid = 1 - 0.41
        self.assertEqual(x["listed_fee_coefficient"], 0.11)
        self.assertAlmostEqual(x["taker_pnl"], bid - 0.0695 * bid * (1 - bid) - e["taker_cost"])
        self.assertAlmostEqual(x["taker_pnl_listed"], bid - 0.11 * bid * (1 - bid) - e["taker_cost_listed"])
        self.assertLess(x["taker_pnl_listed"], x["taker_pnl"])
        exit_obs = [r["data"] for r in store.read(self.path) if r["kind"] == "observation"][-1]
        self.assertEqual((exit_obs["purpose"], exit_obs["listed_fee_coefficient"]), ("exit", 0.11))

    def test_unknown_coefficient_is_never_assumed(self):
        c = FakeClient({SLUG: bbo(0.495, 0.505, traded=100)}, [event(fee=None)])
        scan(c, self.path, own_line=6.0)
        x = self.close_at_due(c).exits[(GID, "model")]
        self.assertIsNotNone(x["taker_pnl"])
        self.assertIsNone(x["taker_pnl_listed"])
        self.assertIsNone(x["listed_fee_coefficient"])

    def test_settle_reports_both(self):
        ex = [{"game_id": f"g{i}", "arm": arm, "side": "home", "kickoff_utc": f"2026-12-1{i}T18:00:00Z",
               "status": "ok", "maker_filled": False, "maker_pnl": None, "taker_pnl": 0.01,
               "taker_pnl_listed": 0.004, "listed_fee_coefficient": 0.11, "exit_bid": 0.5}
              for i in range(3) for arm in move.ARMS]
        store.append(self.path, "exit", ex)
        sc = move.score(self.path)
        self.assertAlmostEqual(sc["arms"]["model"]["taker_listed"]["mean"], 0.004)
        self.assertEqual(sc["listed"], [0.11])
        out = io.StringIO()
        with redirect_stdout(out):
            move.cmd_settle(SimpleNamespace(), path=self.path)
        self.assertIn("taker (listed)", out.getvalue())
        self.assertIn("holds in both rows", out.getvalue())

    def test_fee_flag(self):
        from polymarket import edge
        self.assertIsNone(edge.fee_flag([], 0.0695))
        self.assertIsNone(edge.fee_flag([0.0695], 0.0695))
        msg = edge.fee_flag([0.11], 0.0695)
        self.assertIn("FEE UNCONFIRMED", msg)
        self.assertIn("1.01 cents", msg)           # (0.11 - 0.0695) x 0.25

    def test_live_flags_the_uncertainty_and_keeps_preview_fees(self):
        from polymarket import live, markets, run as pmrun
        mk, _ = markets.parse_events([event(fee=0.11)])
        notes = pmrun.live_fee_notes(mk, S)
        self.assertEqual(len(notes), 2)
        self.assertIn("0 maker fee", notes[1])
        self.assertEqual(pmrun.live_fee_notes(markets.parse_events([event(fee=0.0695)])[0], S), [])
        pv = {"price": {"value": "0.5"}, "makerCommissionsBasisPoints": 0, "takerCommissionsBasisPoints": 110,
              "feeCoefficient": "0.11", "quantity": 1}
        self.assertEqual(live.preview_fees(pv), {"makerCommissionsBasisPoints": 0, "takerCommissionsBasisPoints": 110,
                                                 "feeCoefficient": "0.11"})


def sched(*games):
    return pd.DataFrame([{"game_id": g, "season": 2026, "week": w, "away_team": "A", "home_team": "H",
                          "kickoff_utc": k} for g, w, k in games])


def both_games():
    return {(2026, 14): (pd.concat([fc_rows(2.0), fc_rows(2.0, KICK, "2026_14_ATL_CLE", "ATL", "CLE")]),
                         {"run_id": "fc2", "dist": FLAT})}


class ForecastPrep(unittest.TestCase):
    """move-forecast: a forecast is run for weeks with games entering the window without own_line."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "m.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def games(self):
        return sched((GID, 14, KICK),                                              # in the window now
                     ("2026_14_ATL_CLE", 14, NOW + pd.Timedelta(hours=168 + 20)),  # window opens in 20 h
                     ("2026_15_X_Y", 15, NOW + pd.Timedelta(hours=168 + 30)),      # opens in 30 h: not yet
                     ("2026_13_P_Q", 13, NOW + pd.Timedelta(hours=60)))            # window already closed

    def test_needs(self):
        r = runs(own_line=float("nan"))
        needs = move.prep_needs(self.games(), r, NOW)
        self.assertEqual([n["game_id"] for n in needs], [GID, "2026_14_ATL_CLE"])
        self.assertIn("no own_line", needs[0]["reason"])
        self.assertIn("does not include", needs[1]["reason"])
        ok = runs(own_line=2.0)
        self.assertEqual([n["game_id"] for n in move.prep_needs(sched((GID, 14, KICK)), ok, NOW)], [])
        no_dist = runs(own_line=2.0, dist=None)
        self.assertIn("margin_dist", move.prep_needs(sched((GID, 14, KICK)), no_dist, NOW)[0]["reason"])
        self.assertIn("no recorded", move.prep_needs(sched((GID, 14, KICK)), {}, NOW)[0]["reason"])

    def prep(self, version="abc1234", dry=False, after=None, before=None):
        calls = []
        seq = iter([before if before is not None else runs(own_line=float("nan")), after or runs(own_line=2.0)])
        with redirect_stdout(io.StringIO()):
            res = move.cmd_prep(SimpleNamespace(dry_run=dry), now=NOW, path=self.path,
                                games=sched((GID, 14, KICK), ("2026_14_ATL_CLE", 14, KICK)),
                                forecast_fn=lambda s, w: calls.append((s, w)) or 0, version_fn=lambda: version,
                                runs_fn=lambda: next(seq))
        return res, calls

    def test_runs_once_per_week_and_records(self):
        res, calls = self.prep(after=both_games())
        self.assertEqual(calls, [(2026, 14)])
        a = res["actions"][0]
        self.assertEqual((a["action"], a["exit_code"], a["forecast_run_id"], a["resolved"]),
                         ("ran forecast", 0, "fc2", True))
        rec = [r for r in store.read(self.path) if r["kind"] == "prep"]
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0]["data"]["model_version"], "abc1234")
        self.assertTrue(store.verify(self.path)[0])

    def test_reports_a_forecast_that_did_not_resolve(self):
        res, _ = self.prep(after=runs(own_line=float("nan")))
        self.assertFalse(res["actions"][0]["resolved"])
        self.assertEqual(len(res["actions"][0]["still_missing"]), 2)

    def test_only_from_committed_code(self):
        for v in ("abc1234-modified", "unknown"):
            res, calls = self.prep(version=v)
            self.assertEqual(calls, [])
            self.assertTrue(res["actions"][0]["action"].startswith("skipped"))
        self.assertEqual(sum(r["kind"] == "prep" for r in store.read(self.path)), 2)   # logged what it did

    def test_dry_run_runs_and_records_nothing(self):
        res, calls = self.prep(dry=True)
        self.assertEqual(calls, [])
        self.assertTrue(res["actions"][0]["action"].startswith("dry run"))
        self.assertFalse(self.path.exists())

    def test_nothing_needed_records_nothing(self):
        res, calls = self.prep(before=both_games())
        self.assertEqual((res["needs"], calls), ([], []))
        self.assertFalse(self.path.exists())

    def test_deferred_when_an_exit_is_due_soon(self):
        other = "2026_13_KC_LA"
        store.append(self.path, "entry", [{"game_id": other, "arm": "model", "side": "away", "week": 13,
                                           "kickoff_utc": fmt(NOW + pd.Timedelta(minutes=50)),
                                           "exit_due_utc": fmt(NOW + pd.Timedelta(minutes=20)),
                                           "market_slug": "aec-nfl-kc-lar"}])
        res, calls = self.prep()
        self.assertEqual(calls, [])
        self.assertTrue(res["actions"][0]["action"].startswith("deferred"))

    def test_exit_wait_counts_from_the_task_start(self):
        a = SimpleNamespace(wait_minutes=110.0, started=None)
        self.assertEqual(move.exit_wait(a, NOW), 110.0)
        a.started = (NOW - pd.Timedelta(minutes=25)).timestamp()
        self.assertAlmostEqual(move.exit_wait(a, NOW), 85.0)
        a.started = (NOW - pd.Timedelta(minutes=200)).timestamp()
        self.assertEqual(move.exit_wait(a, NOW), 0.0)

    def test_task_script_order(self):
        txt = (Path(move.ROOT) / "tools" / "move_task.cmd").read_text(encoding="utf-8")
        i = [txt.index(f"-m polymarket.run {c}") for c in ("move-forecast", "move-scan", "move-exit --started")]
        self.assertEqual(i, sorted(i))


class PaperOnly(unittest.TestCase):
    def test_module_never_imports_live_trading(self):
        tree = ast.parse(Path(move.__file__).read_text(encoding="utf-8"))
        names = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                names |= {a.name for a in n.names} | {n.module or ""}
            elif isinstance(n, ast.Import):
                names |= {a.name for a in n.names}
            elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "pm":
                self.assertNotIn(n.attr, {"create_order", "preview_order", "cancel_order", "open_orders",
                                          "positions", "balances", "load_credentials"})
        self.assertFalse({"live", "polymarket.live"} & names)

    def test_commands_never_reach_order_code(self):
        boom = mock.Mock(side_effect=AssertionError("live order code called"))
        with mock.patch.multiple(pm, create_order=boom, preview_order=boom, cancel_order=boom,
                                 open_orders=boom, balances=boom, positions=boom, load_credentials=boom), \
                mock.patch("polymarket.client.make_client", boom), tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.jsonl"
            c = FakeClient({SLUG: bbo(0.495, 0.505)})
            scan(c, path, own_line=6.0)
            due = KICK - pd.Timedelta(minutes=S.live_cancel_minutes_before_kickoff)
            with redirect_stdout(io.StringIO()):
                move.cmd_exit(SimpleNamespace(dry_run=False, wait_minutes=110, game=None), client=c, now=due,
                              path=path, settings=S, sleep=lambda s: None, now_fn=lambda: due)
                move.cmd_settle(SimpleNamespace(), path=path)
            self.assertEqual(sum(r["kind"] == "exit" for r in store.read(path)), 2)
        boom.assert_not_called()

    def test_log_is_verified(self):
        self.assertIn(move.STORE, integrity.log_paths())


if __name__ == "__main__":
    unittest.main()
