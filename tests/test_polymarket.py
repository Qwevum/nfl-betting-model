"""Polymarket US paper trading: fees, market parsing and matching, sizing, decisions, ledger, settlement.

Mocked API responses only (tests/fixtures/polymarket, trimmed from live public responses); no
network calls and no SDK required.
"""
import io
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflmodel import store  # noqa: E402
from nflmodel.config import SettingsError, load_settings  # noqa: E402
from polymarket import client as pm, config, edge, markets, paper, sizing  # noqa: E402
from polymarket import run as pmrun  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "polymarket"
EVENTS = json.loads((FIX / "events_week13.json").read_text())
BOOKS = json.loads((FIX / "books_week13.json").read_text())
NOW = pd.Timestamp("2026-12-01T03:00:00Z")
COMPLETED = "2026-12-01T00:00:00Z"


class NotFoundError(Exception):   # same name as the SDK's, which client.settlement() recognises
    status_code = 404


class FakeClient:
    """Stands in for polymarket_us.PolymarketUS: events.list, markets.book, markets.settlement."""

    def __init__(self, events=None, books=None, settle=None):
        self.calls = []
        evs, bks, st = events if events is not None else EVENTS["events"], books or BOOKS, settle or {}
        outer = self

        class Events:
            def list(self, params=None):
                outer.calls.append(("events", dict(params or {})))
                off, lim = params.get("offset", 0), params.get("limit", 100)
                return {"events": evs[off:off + lim]}

        class Markets:
            def book(self, slug):
                outer.calls.append(("book", slug))
                return bks[slug]

            def settlement(self, slug):
                outer.calls.append(("settlement", slug))
                if slug not in st:
                    raise NotFoundError(f"Settlement not found for market {slug}")
                return {"slug": slug, "settlement": st[slug]}

        self.events, self.markets = Events(), Markets()


def fc_rows(**over):
    rows = [
        dict(game_id="2026_13_KC_LA", season=2026, week=13, kickoff_utc="2026-12-04T01:15:00Z", away_team="KC",
             home_team="LA", p_away=0.545, p_home=0.452, p_tie=0.003, away_moneyline=-120, home_moneyline=100),
        dict(game_id="2026_13_JAX_CHI", season=2026, week=13, kickoff_utc="2026-12-06T18:00:00Z", away_team="JAX",
             home_team="CHI", p_away=0.45, p_home=0.547, p_tie=0.003, away_moneyline=170, home_moneyline=-200),
        dict(game_id="2026_13_BUF_NE", season=2026, week=13, kickoff_utc="2026-12-06T21:25:00Z", away_team="BUF",
             home_team="NE", p_away=0.86, p_home=0.137, p_tie=0.003, away_moneyline=-400, home_moneyline=320),
    ]
    df = pd.DataFrame(rows)
    for k, v in over.items():
        df[k] = v
    df["run_id"], df["hash"], df["recorded_utc"] = "R1", "h", COMPLETED
    return df


def forecasts(df=None):
    return (fc_rows() if df is None else df), {"run_id": "R1", "snapshot_id": "S1",
                                               "prediction_completed_utc": COMPLETED, "source": "test"}


def args(**kw):
    d = dict(week=None, season=None, snapshot=None, dry_run=False, no_refresh=True)
    d.update(kw)
    return Namespace(**d)


def quiet(fn, *a, **kw):
    with redirect_stdout(io.StringIO()) as out:
        res = fn(*a, **kw)
    return res, out.getvalue()


S = config.PolymarketSettings()


class Fees(unittest.TestCase):
    def test_doc_examples(self):
        # docs.polymarket.us/fees, 100-lot examples at the API coefficient 0.0695
        for p, fee in ((0.50, 1.74), (0.10, 0.63), (0.65, 1.58), (0.30, 1.46), (0.90, 0.63), (0.01, 0.07)):
            self.assertEqual(edge.taker_fee(100, p, 0.0695), fee, p)

    def test_bankers_rounding(self):
        self.assertEqual(edge.taker_fee(1, 0.5, 0.1), 0.02)     # 0.025 -> 0.02 (half to even)
        self.assertEqual(edge.taker_fee(1, 0.5, 0.14), 0.04)    # 0.035 -> 0.04
        self.assertEqual(edge.taker_fee(1, 0.5, 0.0695), 0.02)  # 0.017375 -> 0.02

    def test_payout_and_edge(self):
        self.assertAlmostEqual(edge.expected_payout(0.45, 0.004), 0.452)
        self.assertAlmostEqual(edge.edge_per_contract(0.4515, 0.37, 0.0695), 0.4515 - 0.37 - 0.0695 * 0.37 * 0.63)
        # rounded fee for 1 contract (0.02) is worse than the unrounded rate (0.0162)
        self.assertAlmostEqual(edge.edge_per_contract(0.4515, 0.37, 0.0695, 1), 0.4515 - 0.37 - 0.02)

    def test_novig(self):
        a, h = edge.novig(150, -170)
        self.assertAlmostEqual(a + h, 1.0)
        self.assertAlmostEqual(a, 0.4 / (0.4 + 170 / 270))
        self.assertEqual(edge.novig(None, -110), (None, None))
        self.assertEqual(edge.novig(float("nan"), -110), (None, None))
        self.assertIsNone(edge.american_to_prob(50))

    def test_tick(self):
        self.assertTrue(edge.on_tick(0.3675, 0.0025))
        self.assertFalse(edge.on_tick(0.3676, 0.0025))


class Markets(unittest.TestCase):
    def test_parse_fixture(self):
        mk, bad = markets.parse_events(EVENTS["events"])
        self.assertEqual(bad, [])
        got = {(m.away, m.home): m for m in mk}
        self.assertEqual(set(got), {("KC", "LA"), ("JAX", "CHI"), ("BUF", "NE")})   # lar -> LA
        m = got[("JAX", "CHI")]
        self.assertEqual(m.market_slug, "aec-nfl-jax-chi-2026-12-06")
        self.assertEqual(m.event_slug, "nfl-jax-chi-2026-12-06")
        self.assertEqual(m.tick, 0.0025)
        self.assertTrue(m.tradable)
        self.assertEqual(m.start_utc, pd.Timestamp("2026-12-06T18:00:00Z"))

    def test_team_codes(self):
        self.assertEqual(markets.repo_team("lar"), "LA")
        self.assertEqual(markets.repo_team("jax"), "JAX")
        self.assertEqual(markets.repo_team("lac"), "LAC")
        self.assertIsNone(markets.repo_team("xyz"))
        self.assertIsNone(markets.repo_team(None))

    def _event(self):
        return json.loads(json.dumps(EVENTS["events"][1]))

    def test_long_side_must_be_away(self):
        e = self._event()
        for sd in e["markets"][0]["marketSides"]:
            sd["long"] = not sd["long"]
        mk, bad = markets.parse_events([e])
        self.assertEqual(mk, [])
        self.assertIn("long side is not the away team", bad[0].reason)

    def test_unknown_team_and_market_count(self):
        e = self._event()
        e["markets"][0]["marketSides"][0]["team"]["abbreviation"] = "zzz"
        e2 = self._event()
        e2["markets"].append(dict(e2["markets"][0]))
        e3 = self._event()
        e3["markets"][0]["sportsMarketType"] = "football_spread"
        mk, bad = markets.parse_events([e, e2, e3])
        self.assertEqual(mk, [])
        self.assertIn("unknown team", bad[0].reason)
        self.assertIn("found 2", bad[1].reason)
        self.assertIn("found 0", bad[2].reason)

    def test_match_never_guesses(self):
        mk, _ = markets.parse_events(EVENTS["events"])
        fc = fc_rows()
        extra = pd.DataFrame([
            dict(game_id="2026_13_CHI_JAX", away_team="CHI", home_team="JAX", kickoff_utc="2026-12-06T18:00:00Z"),
            dict(game_id="2026_13_KC_LA_late", away_team="KC", home_team="LA", kickoff_utc="2026-12-05T01:15:00Z"),
            dict(game_id="2026_13_MIA_DEN", away_team="MIA", home_team="DEN", kickoff_utc="2026-12-06T21:05:00Z")])
        pairs, bad = markets.match(pd.concat([fc.iloc[1:], extra]), mk, 90)
        self.assertEqual({r["game_id"] for r, _ in pairs}, {"2026_13_JAX_CHI", "2026_13_BUF_NE"})
        reasons = {p.what: p.reason for p in bad}
        self.assertIn("reversed", reasons["2026_13_CHI_JAX"])
        self.assertIn("start time differs", reasons["2026_13_KC_LA_late"])
        self.assertIn("no Polymarket market", reasons["2026_13_MIA_DEN"])
        self.assertIn("no matching forecast", reasons["aec-nfl-kc-lar-2026-12-03"])

    def test_top_of_book_uses_contracts_at_best_price(self):
        t = markets.top_of_book(BOOKS["aec-nfl-jax-chi-2026-12-06"]["marketData"])
        self.assertEqual((t.best_bid, t.bid_qty, t.best_ask, t.ask_qty), (0.365, 3767.9, 0.37, 4468.23))
        self.assertAlmostEqual(t.spread, 0.005)
        self.assertEqual(t.side("away"), (0.37, 4468.23))
        price, qty = t.side("home")              # buy CHI = sell the instrument at the bid
        self.assertAlmostEqual(price, 0.635)
        self.assertEqual(qty, 3767.9)

    def test_top_of_book_empty_and_unsorted(self):
        t = markets.top_of_book({"bids": [], "offers": [{"px": {"value": "0.6"}, "qty": "5"},
                                                         {"px": {"value": "0.55"}, "qty": "2"},
                                                         {"px": {"value": "0.55"}, "qty": "3"}]})
        self.assertIsNone(t.best_bid)
        self.assertEqual((t.best_ask, t.ask_qty), (0.55, 5.0))
        self.assertIsNone(t.spread)
        self.assertEqual(t.side("home"), (None, 0.0))


class Sizing(unittest.TestCase):
    def test_kelly(self):
        self.assertAlmostEqual(sizing.kelly_full(0.6, 0.5), 0.2)
        self.assertEqual(sizing.kelly_full(0.4, 0.5), 0.0)

    def test_per_trade_cap(self):
        z = sizing.size_trade(0.4515, 0.37, 5000, 1000, 0.0, S)
        self.assertEqual(z.binding, "per-trade cap")
        self.assertEqual(z.contracts, 51)
        self.assertEqual(z.fee, 0.83)
        self.assertAlmostEqual(z.cost, 51 * 0.37 + 0.83)
        self.assertLessEqual(z.cost, 20.0)

    def test_kelly_binds_on_small_edge(self):
        z = sizing.size_trade(0.42, 0.37, 5000, 1000, 0.0, S)
        self.assertEqual(z.binding, "kelly")
        self.assertLess(z.cost, 20.0)

    def test_weekly_and_depth_caps(self):
        z = sizing.size_trade(0.4515, 0.37, 5000, 1000, 95.0, S)
        self.assertEqual(z.binding, "weekly exposure cap")
        self.assertLessEqual(z.cost, 5.0)
        z = sizing.size_trade(0.4515, 0.37, 10.76, 1000, 0.0, S)
        self.assertEqual((z.contracts, z.binding), (10, "depth at best price"))
        z = sizing.size_trade(0.4515, 0.37, 5000, 1000, 100.0, S)
        self.assertEqual(z.contracts, 0)


class Decisions(unittest.TestCase):
    def setUp(self):
        self.mk = {m.market_slug: m for m in markets.parse_events(EVENTS["events"])[0]}
        self.fc = {r["game_id"]: r for r in fc_rows().to_dict("records")}

    def ev(self, gid, slug, **kw):
        top = kw.pop("top", None) or markets.top_of_book(BOOKS[slug]["marketData"])
        opts = dict(now=NOW, bankroll=1000.0, week_open_cost=0.0, already_open=False, loss_limit_hit=False)
        opts.update(kw)
        return paper.evaluate(self.fc[gid], self.mk[slug], top, S, **opts)

    def test_trade(self):
        d = self.ev("2026_13_JAX_CHI", "aec-nfl-jax-chi-2026-12-06")
        self.assertEqual(d["action"], "PAPER BUY JAX", d["reasons"])
        self.assertEqual((d["side"], d["order"], d["limit_price"], d["contracts"]), ("away", "buy", 0.37, 51))
        self.assertAlmostEqual(d["edge"], 0.4515 - 0.37 - 0.0695 * 0.37 * 0.63)
        self.assertAlmostEqual(d["consensus_away"] + d["consensus_home"], 1.0)
        self.assertAlmostEqual(d["mid"], 0.3675)

    def test_home_side_is_a_sell_at_the_bid(self):
        fc = dict(self.fc["2026_13_JAX_CHI"], p_away=0.28, p_home=0.717)
        d = paper.evaluate(fc, self.mk["aec-nfl-jax-chi-2026-12-06"],
                           markets.top_of_book(BOOKS["aec-nfl-jax-chi-2026-12-06"]["marketData"]), S, now=NOW,
                           bankroll=1000.0, week_open_cost=0.0, already_open=False, loss_limit_hit=False)
        self.assertEqual((d["side"], d["team"], d["order"], d["limit_price"]), ("home", "CHI", "sell", 0.365))
        self.assertAlmostEqual(d["price"], 0.635)
        self.assertEqual(d["action"], "PAPER BUY CHI", d["reasons"])

    def test_thin_book_and_small_edge_pass(self):
        d = self.ev("2026_13_BUF_NE", "aec-nfl-buf-ne-2026-12-06")
        self.assertEqual(d["action"], "PASS")
        self.assertIn("depth 10.76 < 100", d["reasons"])
        d = self.ev("2026_13_KC_LA", "aec-nfl-kc-lar-2026-12-03")
        self.assertEqual(d["action"], "PASS")
        self.assertIn("edge", d["reasons"])
        self.assertEqual(d["contracts"], 0)

    def test_filters(self):
        wide = markets.Top(0.30, 5000, 0.37, 5000, "MARKET_STATE_OPEN")
        d = self.ev("2026_13_JAX_CHI", "aec-nfl-jax-chi-2026-12-06", top=wide)
        self.assertIn("spread 0.0700 > 0.03", d["reasons"])
        crossed = markets.Top(0.37, 5000, 0.37, 5000, "MARKET_STATE_OPEN")
        self.assertIn("crossed", self.ev("2026_13_JAX_CHI", "aec-nfl-jax-chi-2026-12-06", top=crossed)["reasons"])
        halted = markets.Top(0.365, 5000, 0.37, 5000, "MARKET_STATE_HALTED")
        self.assertIn("not open", self.ev("2026_13_JAX_CHI", "aec-nfl-jax-chi-2026-12-06", top=halted)["reasons"])
        late = self.ev("2026_13_JAX_CHI", "aec-nfl-jax-chi-2026-12-06", now=pd.Timestamp("2026-12-06T17:50:00Z"))
        self.assertIn("kickoff within", late["reasons"])
        held = self.ev("2026_13_JAX_CHI", "aec-nfl-jax-chi-2026-12-06", already_open=True)
        self.assertIn("already holding", held["reasons"])
        lim = self.ev("2026_13_JAX_CHI", "aec-nfl-jax-chi-2026-12-06", loss_limit_hit=True)
        self.assertIn("daily loss limit", lim["reasons"])
        for d in (late, held, lim):
            self.assertEqual((d["contracts"], d["cost"], d["action"]), (0, 0.0, "PASS"))

    def test_no_consensus_no_trade(self):
        fc = dict(self.fc["2026_13_JAX_CHI"], away_moneyline=None, home_moneyline=float("nan"))
        top = markets.top_of_book(BOOKS["aec-nfl-jax-chi-2026-12-06"]["marketData"])
        kw = dict(now=NOW, bankroll=1000.0, week_open_cost=0.0, already_open=False, loss_limit_hit=False)
        d = paper.evaluate(fc, self.mk["aec-nfl-jax-chi-2026-12-06"], top, S, **kw)
        self.assertEqual(d["action"], "PASS")
        self.assertIn("no sportsbook consensus", d["reasons"])
        self.assertIsNone(d["consensus_away"])
        off = config.PolymarketSettings(require_consensus=False)
        self.assertEqual(paper.evaluate(fc, self.mk["aec-nfl-jax-chi-2026-12-06"], top, off, **kw)["action"],
                         "PAPER BUY JAX")

    def test_rounded_fee_can_kill_a_marginal_trade(self):
        # 1 contract at 0.50: unrounded fee 0.0174 passes 3c, rounded fee 0.02 does not
        top = markets.Top(0.4975, 5000, 0.50, 5000, "MARKET_STATE_OPEN")
        fc = dict(self.fc["2026_13_JAX_CHI"], p_away=0.5465, p_home=0.4505, p_tie=0.003)   # payout 0.548
        s = config.PolymarketSettings(bankroll=30.0, kelly_fraction=1.0)   # per-trade cap $0.60 -> 1 contract
        d = paper.evaluate(fc, self.mk["aec-nfl-jax-chi-2026-12-06"], top, s, now=NOW, bankroll=30.0,
                           week_open_cost=0.0, already_open=False, loss_limit_hit=False)
        self.assertEqual(d["contracts"], 0)
        self.assertIn("rounded fee", d["reasons"])


class PaperFlow(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.ledger = Path(self.dir.name) / "polymarket_paper.jsonl"

    def tearDown(self):
        self.dir.cleanup()

    def paper(self, **kw):
        return quiet(pmrun.cmd_paper, args(**kw.pop("a", {})), client=kw.pop("client", FakeClient()),
                     ledger=self.ledger, forecasts=kw.pop("forecasts", forecasts()), now=kw.pop("now", NOW),
                     settings=kw.pop("settings", S), pause=kw.pop("pause", lambda _s: None))

    def test_end_to_end_records_a_valid_chain(self):
        evals, out = self.paper()
        self.assertTrue(store.verify(self.ledger)[0])
        kinds = [r["kind"] for r in store.read(self.ledger)]
        self.assertEqual(kinds, ["run", "evaluation", "evaluation", "evaluation"])
        trades = [d for d in evals if d["contracts"]]
        self.assertEqual([d["game_id"] for d in trades], ["2026_13_JAX_CHI"])
        for col in ("Model prob", "Book consensus", "Polymarket", "Edge", "Suggested size", "Action"):
            self.assertIn(col, out)
        self.assertIn("PAPER BUY JAX", out)
        self.assertIn("Recorded 3 evaluations (1 paper trades)", out)

    def test_dry_run_and_second_run(self):
        _, out = self.paper(a={"dry_run": True})
        self.assertIn("nothing recorded", out)
        self.assertFalse(self.ledger.exists())
        self.paper()
        evals, _ = self.paper()      # same week again: the open position is not doubled
        jax = [d for d in evals if d["game_id"] == "2026_13_JAX_CHI"][0]
        self.assertEqual(jax["contracts"], 0)
        self.assertIn("already holding", jax["reasons"])

    def test_unmatched_logged(self):
        fc = fc_rows()
        fc.loc[0, ["p_home", "p_away", "p_tie"]] = None
        extra = fc_rows().iloc[[1]].assign(game_id="2026_13_MIA_DEN", away_team="MIA", home_team="DEN")
        _, out = self.paper(forecasts=forecasts(pd.concat([fc, extra], ignore_index=True)))
        un = {r["data"]["what"]: r["data"]["reason"] for r in store.read(self.ledger) if r["kind"] == "unmatched"}
        self.assertIn("no win probabilities", un["2026_13_KC_LA"])
        self.assertIn("no matching forecast", un["aec-nfl-kc-lar-2026-12-03"])
        self.assertIn("no Polymarket market", un["2026_13_MIA_DEN"])
        self.assertIn("never guessed", out)

    def test_stale_forecast_refused(self):
        with self.assertRaises(SystemExit):
            self.paper(now=pd.Timestamp("2026-12-06T00:00:00Z"))

    def test_weekly_room_goes_to_best_edge_first(self):
        fc = fc_rows()
        fc.loc[0, ["p_away", "p_home"]] = [0.62, 0.377]   # KC edge ~0.05, JAX edge ~0.065
        s = config.PolymarketSettings(max_trade_fraction=0.02, max_week_exposure_fraction=0.025)
        evals, _ = self.paper(forecasts=forecasts(fc), settings=s)
        by = {d["game_id"]: d for d in evals}
        self.assertEqual(by["2026_13_JAX_CHI"]["binding"], "per-trade cap")
        self.assertEqual(by["2026_13_KC_LA"]["binding"], "weekly exposure cap")
        self.assertLessEqual(sum(d["cost"] for d in evals), 25.0 + 1e-9)

    def test_api_failures_are_short_and_contained(self):
        class Boom(Exception):
            status_code = 502

        html = "<!DOCTYPE html><html><head><title>502 Bad gateway</title></head>" + "x" * 5000 + "</html>"
        books = dict(BOOKS)
        c = FakeClient(books=books)
        orig = c.markets.book
        c.markets.book = lambda slug: (_ for _ in ()).throw(Boom(html)) if "buf-ne" in slug else orig(slug)
        slept = []
        evals, out = self.paper(client=c, pause=slept.append)
        self.assertEqual(len(evals), 2)
        self.assertIn(pmrun.RETRY_PAUSE, slept)          # one delayed retry before giving up
        self.assertEqual(sum(1 for k, v in c.calls if k == "book"), 2)   # fake records only the good calls
        self.assertIn("order book unavailable (Boom 502: HTML error page", out)
        self.assertNotIn("DOCTYPE", out)
        c2 = FakeClient()
        c2.events.list = lambda params=None: (_ for _ in ()).throw(Boom(html))
        with self.assertRaises(SystemExit) as cm:
            self.paper(client=c2)
        self.assertIn("events request failed", str(cm.exception))
        self.assertLess(len(str(cm.exception)), 300)
        self.assertEqual(len(pm.short_error(Boom("y" * 1000))), len("Boom 502: ") + 163)

    def test_book_retry_recovers(self):
        c, fails = FakeClient(), []
        orig = c.markets.book

        def flaky(slug):
            if "jax-chi" in slug and not fails:
                fails.append(slug)
                raise RuntimeError("429 Too Many Requests")
            return orig(slug)
        c.markets.book = flaky
        evals, out = self.paper(client=c)
        self.assertEqual(len(evals), 3)
        self.assertNotIn("unavailable", out)

    def test_events_pagination_and_filter(self):
        evs = EVENTS["events"] * 70          # 210 events -> 3 pages
        c = FakeClient(events=evs)
        self.assertEqual(len(pm.week_events(c, 13)), 210)
        params = [p for k, p in c.calls if k == "events"]
        self.assertEqual([p["offset"] for p in params], [0, 100, 200])
        self.assertEqual(params[0]["tagSlug"], "nfl-week-13")
        self.assertIs(params[0]["closed"], False)

    def test_settle_and_score(self):
        self.paper()
        c = FakeClient(settle={"aec-nfl-jax-chi-2026-12-06": 1, "aec-nfl-buf-ne-2026-12-06": 0.5})
        results = {"2026_13_JAX_CHI": -3.0, "2026_13_BUF_NE": 7.0}   # BUF lost: exchange says 0.5 -> mismatch
        later = pd.Timestamp("2026-12-08T12:00:00Z")
        live_ledger = self.ledger.with_name("live.jsonl")
        res, out = quiet(pmrun.cmd_settle, args(), client=c, ledger=self.ledger, results=results, now=later,
                         live_ledger=live_ledger)
        sc = res["paper"]
        self.assertEqual(res["live"]["n_trades"], 0)
        self.assertIn("Paper vs live", out)
        self.assertTrue(store.verify(self.ledger)[0])
        self.assertEqual(sc["n_trades"], 1)
        t = sc["trades"][0]
        self.assertAlmostEqual(sc["pnl"], 51 * 1.0 - (51 * 0.37 + 0.83))
        self.assertAlmostEqual(sc["roi"], sc["pnl"] / t["cost"])
        self.assertEqual(sc["hit_rate"], 1.0)
        self.assertEqual(sc["n_games"], 2)
        self.assertAlmostEqual(sc["brier"]["model"], ((0.4515 - 1) ** 2 + (0.8615 - 0) ** 2) / 2)
        self.assertAlmostEqual(sc["brier"]["polymarket"], ((0.3675 - 1) ** 2 + (0.81375 - 0) ** 2) / 2)
        self.assertEqual(len(sc["mismatches"]), 1)
        self.assertIn("1 not settled", out)          # KC-LA: exchange has no settlement yet
        _, out2 = quiet(pmrun.cmd_settle, args(), client=c, ledger=self.ledger, results=results, now=later,
                        live_ledger=live_ledger)
        self.assertIn("Settled 0 market(s)", out2)  # already-settled markets are not re-recorded
        self.assertEqual(len([r for r in store.read(self.ledger) if r["kind"] == "settlement"]), 2)

    def test_settled_pnl_feeds_bankroll_and_loss_limit(self):
        self.paper()
        store.append(self.ledger, "settlement", [paper.settlement_record(
            {"market_slug": "aec-nfl-jax-chi-2026-12-06", "game_id": "2026_13_JAX_CHI", "season": 2026, "week": 13},
            0.0, 3.0)], recorded_utc="2026-12-01T05:00:00Z")
        st = paper.book_state(self.ledger, today="2026-12-01")
        self.assertAlmostEqual(st["pnl"], -19.70)
        self.assertEqual(st["open"], {})
        s = config.PolymarketSettings(daily_loss_limit_fraction=0.01)   # $10 limit, $19.70 lost today
        evals, out = self.paper(settings=s, now=pd.Timestamp("2026-12-01T06:00:00Z"))
        self.assertTrue(all(d["contracts"] == 0 for d in evals))
        self.assertIn("Daily loss limit reached", out)


class ForecastInput(unittest.TestCase):
    def test_latest_run_with_consensus(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            log, snaps = d / "game_forecasts.jsonl", d / "snapshots"
            rows = fc_rows().drop(columns=["run_id", "hash", "recorded_utc", "away_moneyline", "home_moneyline"])
            for run in ("OLD_fc", "NEW_fc"):
                store.append(log, "game_forecast", [{**r, "run_id": run, "snapshot_id": "sid-" + run,
                                                      "prediction_completed_utc": COMPLETED}
                                                     for r in rows.to_dict("records")], recorded_utc=COMPLETED)
            (snaps / "NEW_fc").mkdir(parents=True)
            fc_rows()[["game_id", "away_moneyline", "home_moneyline"]].to_csv(snaps / "NEW_fc" / "schedule_rows.csv",
                                                                             index=False)
            fc, meta = pmrun.latest_forecasts(path=log, snapshots=snaps)
            self.assertEqual(meta["run_id"], "NEW_fc")
            self.assertEqual(meta["snapshot_id"], "sid-NEW_fc")
            self.assertEqual(len(fc), 3)
            self.assertEqual(fc.set_index("game_id").loc["2026_13_JAX_CHI", "away_moneyline"], 170)
            self.assertTrue(fc["hash"].notna().all())

    def test_empty_history(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                pmrun.latest_forecasts(path=Path(d) / "none.jsonl")


class Settings(unittest.TestCase):
    def test_table_loads_and_main_settings_ignore_it(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "settings.toml"
            p.write_text("min_edge = 0.05\n\n[polymarket]\nbankroll = 500\nmin_edge = 0.04\n")
            s = config.load(p)
            self.assertEqual((s.bankroll, s.min_edge, s.kelly_fraction), (500, 0.04, 0.25))
            self.assertEqual(load_settings(p).min_edge, 0.05)

    def test_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "settings.toml"
            p.write_text("[polymarket]\nbankrol = 500\n")
            with self.assertRaises(SettingsError):
                config.load(p)
        for bad in (dict(kelly_fraction=0), dict(min_edge=-0.01), dict(max_spread=float("nan")),
                    dict(bankroll="1000"), dict(max_trade_fraction=0.2, max_week_exposure_fraction=0.1)):
            with self.assertRaises(SettingsError):
                config.PolymarketSettings(**bad)

    def test_defaults_match_the_agreed_plan(self):
        self.assertEqual((S.kelly_fraction, S.max_trade_fraction, S.max_week_exposure_fraction, S.min_edge,
                          S.taker_fee_coefficient), (0.25, 0.02, 0.10, 0.03, 0.0695))


class SafetyAndCredentials(unittest.TestCase):
    def test_live_mode_defaults_to_plan_and_paper_never_authenticates(self):
        from polymarket import live
        ap_src = Path(pmrun.__file__).read_text()
        self.assertIn('choices=["plan", "live"], default="plan"', ap_src)
        self.assertFalse(hasattr(pm, "place_order"))
        # paper mode builds only public clients; live orders go through live.execute's gates
        paper_src = Path(paper.__file__).read_text()
        for word in ("create_order", "authenticated=True", "load_credentials"):
            self.assertNotIn(word, paper_src)
        self.assertIn("create_order", Path(live.__file__).read_text())

    def test_credentials_never_shown(self):
        with tempfile.TemporaryDirectory() as d:
            env = Path(d) / ".env"
            env.write_text("POLYMARKET_KEY_ID=key-123\nexport POLYMARKET_PRIVATE_KEY='c2VjcmV0LWtleQ=='\n")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(pm.KEY_ID_VAR, None)
                os.environ.pop(pm.PRIVATE_KEY_VAR, None)
                c = pm.load_credentials(env)
            self.assertTrue(c.complete)
            self.assertEqual(c.private_key, "c2VjcmV0LWtleQ==")
            for text in (repr(c), str(c)):
                self.assertNotIn("key-123", text)
                self.assertNotIn("c2VjcmV0LWtleQ==", text)
            self.assertEqual(pm.redact("id key-123 secret c2VjcmV0LWtleQ==", c), "id *** secret ***")
            with mock.patch.dict(os.environ, {pm.KEY_ID_VAR: "env-id"}):
                self.assertEqual(pm.load_credentials(env).key_id, "env-id")

    def test_only_us_hosts(self):
        self.assertEqual(pm.GATEWAY, "https://gateway.polymarket.us")
        self.assertEqual(pm.API, "https://api.polymarket.us")
        src = "".join(p.read_text() for p in Path(pm.__file__).parent.glob("*.py"))
        for banned in ("clob.polymarket.com", "gamma-api.polymarket.com", "polymarket.com/"):
            self.assertNotIn(banned, src)

    def test_settlement_not_found_is_pending(self):
        with self.assertRaises(pm.NotSettled):
            pm.settlement(FakeClient(), "aec-nfl-jax-chi-2026-12-06")
        self.assertEqual(pm.settlement(FakeClient(settle={"m": 0.5}), "m"), 0.5)

    def test_ledger_is_separate_and_verified(self):
        self.assertEqual(paper.STORE.name, "polymarket_paper.jsonl")
        self.assertNotEqual(paper.STORE.name, "paper_forecasts.jsonl")
        from polymarket import integrity
        self.assertIn(paper.STORE, integrity.log_paths())
        import run as main_run
        self.assertIn("integrity.verify_all", Path(main_run.__file__).read_text())


if __name__ == "__main__":
    unittest.main()
