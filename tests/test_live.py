"""Live trading (polymarket/live.py, `python -m polymarket.run live`): mocked exchange only.

Covers idempotency (deterministic keys, no retry after a failed create, reconciliation),
loss-limit lockout and manual reset, the kill switch, preview mismatch aborts, partial fills,
exposure and order caps, hard ceilings on the settings, every gate, pre-kickoff cancels,
paper-vs-live settlement, and that no key-like string reaches any log.
"""
import copy
import json
import os
import re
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
from nflmodel.config import SettingsError  # noqa: E402
from polymarket import client as pm, config, live  # noqa: E402
from polymarket import run as pmrun  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
FIX = Path(__file__).resolve().parent / "fixtures" / "polymarket"
EVENTS = json.loads((FIX / "events_week13.json").read_text())
NOW = pd.Timestamp("2026-12-01T20:00:00Z")
KEY_ID = "kid-7f3a9c1e-test"
SECRET = "Q2xhdWRlVGVzdFNlY3JldEtleUZvclBvbHltYXJrZXQ="     # fake base64 Ed25519-looking key
CREDS = pm.Credentials(KEY_ID, SECRET)
SLUG = {"KC": "aec-nfl-kc-lar-2026-12-03", "JAX": "aec-nfl-jax-chi-2026-12-06", "BUF": "aec-nfl-buf-ne-2026-12-06"}
KICK = {"KC": "2026-12-04T01:15:00Z", "JAX": "2026-12-06T18:00:00Z", "BUF": "2026-12-06T21:25:00Z"}
HOME = {"KC": "LA", "JAX": "CHI", "BUF": "NE"}


def events(quotes=None):
    out = copy.deepcopy(EVENTS["events"])
    for e in out:
        m = e["markets"][0]
        bid, ask = (quotes or {}).get(m["slug"], (0.50, 0.5025))
        m["bestBidQuote"] = {"value": f"{bid:.4f}", "currency": "USD"}
        m["bestAskQuote"] = {"value": f"{ask:.4f}", "currency": "USD"}
        m["status"] = "MARKET_STATUS_OPEN"
    return out


def forecasts(p_away=None, p_home=None):
    rows = []
    for t in ("KC", "JAX", "BUF"):
        pa = (p_away or {}).get(t, 0.70)
        ph = (p_home or {}).get(t, 1 - pa - 0.004)
        rows.append(dict(game_id=f"2026_13_{t}_{HOME[t]}", season=2026, week=13, kickoff_utc=KICK[t], away_team=t,
                         home_team=HOME[t], p_away=pa, p_home=ph, p_tie=0.004, away_moneyline=-110,
                         home_moneyline=-110, run_id="R1", hash="h"))
    meta = {"run_id": "R1", "snapshot_id": None, "prediction_completed_utc": "2026-12-01T16:00:00Z", "source": "t"}
    return pd.DataFrame(rows), meta


class Exchange:
    """A fake Polymarket US account: orders, fills, positions, balance, previews, settlements."""

    def __init__(self, quotes=None, balance=100.0):
        self.calls, self.orders, self.positions_db, self.settle = [], {}, {}, {}
        self.balance, self.quotes = balance, quotes
        self.preview_hook = None      # f(request) -> preview order dict
        self.create_hook = None       # f(request) -> may raise / mutate
        self.n = 0
        ex = self

        class Events:
            def list(self, params=None):
                ex.calls.append(("events",))
                return {"events": events(ex.quotes)[params.get("offset", 0):]}

        class Markets:
            def settlement(self, slug):
                ex.calls.append(("settlement", slug))
                if slug not in ex.settle:
                    raise type("NotFoundError", (Exception,), {"status_code": 404})("none")
                return {"settlement": ex.settle[slug]}

        class Account:
            def balances(self):
                ex.calls.append(("balances",))
                return {"balances": [{"buyingPower": ex.balance, "currentBalance": ex.balance}]}

        class Portfolio:
            def positions(self, params=None):
                ex.calls.append(("positions", (params or {}).get("market")))
                m = (params or {}).get("market")
                return {"positions": {k: v for k, v in ex.positions_db.items() if m in (None, k)}}

        class Orders:
            def preview(self, params):
                ex.calls.append(("preview", params["request"]["marketSlug"]))
                req = params["request"]
                if ex.preview_hook:
                    return {"order": ex.preview_hook(req)}
                return {"order": {"marketSlug": req["marketSlug"], "intent": req["intent"], "price": req["price"],
                                  "quantity": req["quantity"], "tif": req["tif"], "goodTillTime": req["goodTillTime"],
                                  "makerCommissionsBasisPoints": "0", "commissionsBasisPoints": "0"}}

            def create(self, req):
                ex.calls.append(("create", req["marketSlug"]))
                if ex.create_hook:
                    ex.create_hook(req)
                return {"id": ex.add_order(req), "executions": []}

            def list(self, params=None):
                ex.calls.append(("open_orders",))
                slugs = (params or {}).get("slugs")
                return {"orders": [o for o in ex.orders.values() if o["state"] in live.RESTING
                                   and (not slugs or o["marketSlug"] in slugs)]}

            def retrieve(self, oid):
                ex.calls.append(("retrieve", oid))
                return {"order": copy.deepcopy(ex.orders[oid])}

            def cancel(self, oid, params):
                ex.calls.append(("cancel", oid))
                o = ex.orders[oid]
                o["state"], o["leavesQuantity"] = "ORDER_STATE_CANCELED", 0

        self.events, self.markets, self.account = Events(), Markets(), Account()
        self.portfolio, self.orders_api = Portfolio(), Orders()

    def add_order(self, req):
        self.n += 1
        oid = f"ord-{self.n}"
        self.orders[oid] = {"id": oid, "marketSlug": req["marketSlug"], "intent": req["intent"],
                            "price": req["price"], "quantity": req["quantity"], "cumQuantity": 0,
                            "leavesQuantity": req["quantity"], "state": "ORDER_STATE_NEW"}
        return oid

    def fill(self, oid, qty, px):
        o = self.orders[oid]
        o["cumQuantity"] += qty
        o["leavesQuantity"] = o["quantity"] - o["cumQuantity"]
        o["avgPx"] = {"value": f"{px:.4f}", "currency": "USD"}
        o["commissionNotionalTotalCollected"] = {"value": "0.00", "currency": "USD"}
        o["state"] = "ORDER_STATE_FILLED" if o["leavesQuantity"] == 0 else "ORDER_STATE_PARTIALLY_FILLED"
        self.positions_db[o["marketSlug"]] = {"netPosition": str(o["cumQuantity"]), "avgPx": o["avgPx"]}

    def count(self, kind):
        return sum(1 for c in self.calls if c[0] == kind)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ledger = self.root / "live.jsonl"
        self.kill = self.root / "KILL"
        self.ex = Exchange()
        self.out = []
        self.typed = None                        # None: type the exact phrase from the prompt

    def tearDown(self):
        self.tmp.cleanup()

    def client(self):
        return SimpleClient(self.ex)

    def settings(self, **kw):
        return config.PolymarketSettings(**kw)

    def env(self, s=None, creds=CREDS, verify=(True, []), tty=True, **kw):
        def typed(prompt):
            return self.typed if self.typed is not None else prompt.split("  ")[1]
        return live.Env(settings=s or self.settings(), now=kw.get("now", NOW), creds=creds,
                        make_client=lambda: self.client(), verify_logs=lambda: verify, input_fn=typed,
                        isatty=lambda: tty, path=self.ledger, kill_file=self.kill, out=self.out.append)

    def run_live(self, mode="live", s=None, fc=None, env=None, now=NOW):
        s = s or self.settings()
        with redirect_stdout(StringIO()) as buf:
            res = pmrun.cmd_live(Namespace(week=13, season=None, snapshot=None, mode=mode), client=self.client(),
                                 env=env or self.env(s), forecasts=fc or forecasts(), settings=s, now=now)
        self.stdout = buf.getvalue()
        return res

    def kinds(self):
        return [r["kind"] for r in store.read(self.ledger)]


class SimpleClient:
    """SDK-shaped view of the fake exchange (events, markets, account, portfolio, orders)."""

    def __init__(self, ex):
        self.events, self.markets, self.account, self.portfolio = ex.events, ex.markets, ex.account, ex.portfolio
        self.orders = ex.orders_api


class PlanAndIdempotency(Base):
    def test_plan_mode_sends_nothing_and_records_nothing(self):
        orders = self.run_live(mode="plan")
        self.assertEqual(len(orders), 3)
        self.assertEqual({c[0] for c in self.ex.calls}, {"events"})      # public data only
        self.assertFalse(self.ledger.exists())
        self.assertIn("Plan only", self.stdout)

    def test_orders_are_post_only_gtd_limit_away_side(self):
        orders = self.run_live(mode="plan")
        r = orders[0].request
        self.assertEqual((r["type"], r["tif"], r["participateDontInitiate"], r["intent"]),
                         ("ORDER_TYPE_LIMIT", "TIME_IN_FORCE_GOOD_TILL_DATE", True, "ORDER_INTENT_BUY_LONG"))
        kick = pd.Timestamp(orders[0].fc["kickoff_utc"])
        self.assertEqual(pd.Timestamp(r["goodTillTime"]), kick - pd.Timedelta(minutes=30))
        self.assertEqual(r["price"]["value"], "0.5000")                  # joins the best bid (maker)

    def test_live_places_then_rerun_places_nothing(self):
        sent = self.run_live()
        self.assertEqual(len(sent), 3)
        self.assertEqual(self.ex.count("create"), 3)
        k = self.kinds()
        self.assertLess(k.index("intent"), k.index("order"))             # intent written before sending
        self.run_live()
        self.assertEqual(self.ex.count("create"), 3)                     # second run: nothing new

    def test_key_is_deterministic(self):
        a = live.order_key(2026, 13, "2026_13_KC_LA", "away")
        self.assertEqual(a, live.order_key(2026, 13, "2026_13_KC_LA", "away"))
        self.assertNotEqual(a, live.order_key(2026, 13, "2026_13_KC_LA", "home"))
        self.assertNotEqual(a, live.order_key(2026, 14, "2026_13_KC_LA", "away"))

    def test_execute_twice_with_same_plan_sends_once(self):
        s = self.settings()
        env = self.env(s)
        st = live.ledger_state(self.ledger)
        from polymarket import markets
        mk, _, tops = pmrun.week_quotes(self.client(), 13)
        pairs, _ = markets.match(forecasts()[0], mk, 90)
        orders, _ = live.plan(pairs, tops, s, st, now=NOW)
        with redirect_stdout(StringIO()):
            live.execute(env, self.client(), orders, "run1")
            live.execute(env, self.client(), orders, "run2")              # a retry of the same plan
        self.assertEqual(self.ex.count("create"), 3)
        self.assertTrue(any("idempotency" in o for o in self.out))

    def test_failed_create_is_not_retried_and_reconciled_next_run(self):
        def boom(req):
            if req["marketSlug"] == SLUG["KC"]:
                self.ex.add_order(req)                    # the exchange DID accept it ...
                raise TimeoutError("read timed out")      # ... but the response was lost
        self.ex.create_hook = boom
        self.run_live()
        self.assertEqual([c[1] for c in self.ex.calls if c[0] == "create"].count(SLUG["KC"]), 1)
        errs = [r["data"] for r in store.read(self.ledger) if r["kind"] == "error"]
        self.assertEqual((errs[0]["stage"], errs[0]["outcome"]), ("create", "unknown"))
        self.ex.create_hook = None
        self.run_live()
        rec = [r["data"] for r in store.read(self.ledger) if r["kind"] == "reconcile"]
        self.assertEqual(rec[0]["found"], "open_order")
        self.assertEqual([c[1] for c in self.ex.calls if c[0] == "create"].count(SLUG["KC"]), 1)

    def test_failed_create_proven_absent_can_be_sent_on_a_later_run(self):
        def boom(req):
            if req["marketSlug"] == SLUG["KC"]:
                raise ConnectionError("connection reset")      # nothing reached the exchange
        self.ex.create_hook = boom
        self.run_live()
        self.ex.create_hook = None
        self.run_live()
        rec = [r["data"] for r in store.read(self.ledger) if r["kind"] == "reconcile"]
        self.assertEqual(rec[0]["found"], "absent")
        self.assertEqual([c[1] for c in self.ex.calls if c[0] == "create"].count(SLUG["KC"]), 2)

    def test_existing_exchange_position_blocks_the_market(self):
        self.ex.positions_db[SLUG["KC"]] = {"netPosition": "10"}          # e.g. bought by hand
        self.run_live()
        created = [c[1] for c in self.ex.calls if c[0] == "create"]
        self.assertNotIn(SLUG["KC"], created)
        self.assertEqual(len(created), 2)


class KillSwitchAndGates(Base):
    def test_kill_file_refuses_the_run(self):
        self.kill.write_text("")
        with self.assertRaises(SystemExit) as cm:
            self.run_live()
        self.assertIn("kill switch", str(cm.exception))
        self.assertEqual(self.ex.count("create") + self.ex.count("preview"), 0)

    def test_kill_file_mid_run_stops_remaining_orders(self):
        self.ex.create_hook = lambda req: self.kill.write_text("stop")
        self.run_live()
        self.assertEqual(self.ex.count("create"), 1)
        self.assertIn("abort", self.kinds())

    def test_gates(self):
        cases = [(dict(creds=pm.Credentials(None, None)), "API keys missing"),
                 (dict(verify=(False, ["logs/x.jsonl: FAILED - edited"])), "verify-log failed"),
                 (dict(tty=False), "interactive terminal")]
        for kw, msg in cases:
            with self.subTest(msg=msg), self.assertRaises(SystemExit) as cm:
                self.run_live(env=self.env(**kw))
            self.assertIn(msg, str(cm.exception))
        self.ex.balance = 1.0
        with self.assertRaises(SystemExit) as cm:
            self.run_live()
        self.assertIn("buying power", str(cm.exception))
        self.assertEqual(self.ex.count("create"), 0)

    def test_exchange_failure_during_reconciliation_refuses_cleanly(self):
        self.ex.create_hook = lambda req: (_ for _ in ()).throw(TimeoutError("lost"))
        self.run_live(s=self.settings(live_max_orders_per_run=1))     # leaves one unknown outcome
        self.ex.create_hook = None

        def down(params=None):
            raise RuntimeError("503 Service Unavailable")
        self.ex.orders_api.list = down
        with self.assertRaises(SystemExit) as cm:
            self.run_live()
        self.assertIn("before any order was sent", str(cm.exception))
        self.assertEqual(self.ex.count("create"), 1)

    def test_wrong_confirmation_sends_nothing(self):
        self.typed = "yes"
        self.assertEqual(self.run_live(), [])
        self.assertEqual(self.ex.count("create"), 0)
        self.assertEqual(self.kinds(), ["abort"])


class Preview(Base):
    def _preview(self, **change):
        def f(req):
            d = {"marketSlug": req["marketSlug"], "intent": req["intent"], "price": req["price"],
                 "quantity": req["quantity"], "tif": req["tif"], "goodTillTime": req["goodTillTime"],
                 "makerCommissionsBasisPoints": "0"}
            d.update(change)
            return {k: v for k, v in d.items() if v is not None}
        return f

    def test_mismatches_abort_before_create(self):
        for change, msg in [(dict(price={"value": "0.5100", "currency": "USD"}), "previewed price"),
                            (dict(makerCommissionsBasisPoints="25"), "maker fee"),
                            (dict(makerCommissionsBasisPoints=None), "no maker commission"),
                            (dict(quantity=999), "quantity"),
                            (dict(goodTillTime="2026-12-07T00:00:00Z"), "expiry")]:
            with self.subTest(msg=msg):
                self.tearDown()
                self.setUp()
                self.ex.preview_hook = self._preview(**change)
                self.run_live()
                self.assertEqual(self.ex.count("create"), 0)
                mm = [r["data"] for r in store.read(self.ledger) if r["kind"] == "preview_mismatch"]
                self.assertEqual(len(mm), 3)
                self.assertTrue(any(msg in p for p in mm[0]["problems"]), mm[0]["problems"])
                self.assertNotIn("intent", self.kinds())

    def test_preview_runs_before_every_create(self):
        self.run_live()
        seq = [c[0] for c in self.ex.calls if c[0] in ("preview", "create")]
        self.assertEqual(seq, ["preview", "create"] * 3)


class FillsAndCancels(Base):
    def test_partial_fill_cancel_and_settle(self):
        s = self.settings(live_max_orders_per_run=1)
        self.run_live(s=s)
        oid = next(iter(self.ex.orders))
        q = self.ex.orders[oid]["quantity"]
        self.ex.fill(oid, q // 2, 0.50)
        with redirect_stdout(StringIO()):
            live.sync(self.client(), live.ledger_state(self.ledger), self.ledger, CREDS)
        p = next(iter(live.ledger_state(self.ledger).positions.values()))
        self.assertEqual(p.state, "ORDER_STATE_PARTIALLY_FILLED")
        self.assertAlmostEqual(p.exposure, q * 0.50)                     # filled half + resting half
        kick = pd.Timestamp(p.intent["kickoff_utc"])
        early = kick - pd.Timedelta(hours=2)
        self.assertEqual(live.cancel_due(self.client(), live.ledger_state(self.ledger), s, early,
                                         self.ledger, CREDS), [])     # not yet in the window
        due = kick - pd.Timedelta(minutes=29)
        self.assertEqual(len(live.cancel_due(self.client(), live.ledger_state(self.ledger), s, due,
                                             self.ledger, CREDS)), 1)
        live.sync(self.client(), live.ledger_state(self.ledger), self.ledger, CREDS)
        p = next(iter(live.ledger_state(self.ledger).positions.values()))
        self.assertEqual(p.state, "ORDER_STATE_CANCELED")
        self.assertAlmostEqual(p.exposure, (q // 2) * 0.50)               # only the filled part
        self.ex.settle[p.intent["market_slug"]] = 1.0
        new, _ = live.settle(self.client(), kick + pd.Timedelta(hours=4), {}, self.ledger, CREDS)
        self.assertAlmostEqual(new[0]["data"]["pnl"], (q // 2) * 1.0 - (q // 2) * 0.50)

    def test_live_cancel_command(self):
        self.run_live()
        env = self.env()
        with redirect_stdout(StringIO()):
            done = pmrun.cmd_live_cancel(Namespace(), env=env, settings=self.settings(), now=NOW)
        self.assertEqual(len(done), 3)
        self.assertTrue(all(o["state"] == "ORDER_STATE_CANCELED" for o in self.ex.orders.values()))


class Caps(Base):
    def test_per_order_and_weekly_caps(self):
        sent = self.run_live()
        st = live.ledger_state(self.ledger)
        for p in st.positions.values():
            self.assertLessEqual(p.intent["cost"], 0.02 * 100 + 1e-9)
        self.assertLessEqual(st.week_exposure(2026, 13), 10.0)
        self.assertEqual(len(sent), 3)
        self.tearDown()
        self.setUp()
        s = self.settings(live_max_week_exposure_fraction=0.03)          # $3 a week
        self.run_live(s=s)
        st = live.ledger_state(self.ledger)
        self.assertLessEqual(st.week_exposure(2026, 13), 3.0 + 1e-9)
        self.assertIn("size rounds to 0", self.stdout)

    def test_max_orders_per_run(self):
        self.run_live(s=self.settings(live_max_orders_per_run=2))
        self.assertEqual(self.ex.count("create"), 2)

    def test_limit_recheck_refuses_a_tampered_order(self):
        s = self.settings()
        from polymarket import markets
        mk, _, tops = pmrun.week_quotes(self.client(), 13)
        pairs, _ = markets.match(forecasts()[0], mk, 90)
        orders, _ = live.plan(pairs, tops, s, live.ledger_state(self.ledger), now=NOW)
        o = orders[0]
        o.quantity, o.cost = 400, 200.0
        errs = live.limit_problems(o, s, live.ledger_state(self.ledger), placed_this_run=0)
        self.assertTrue(any("per-order cap" in e for e in errs))
        self.assertTrue(any("Kelly" in e for e in errs))
        o2 = orders[1]
        o2.request = dict(o2.request, participateDontInitiate=False)
        self.assertIn("order is not post-only", live.limit_problems(o2, s, live.ledger_state(self.ledger),
                                                                    placed_this_run=0))
        self.assertIn("max orders per run reached",
                      live.limit_problems(orders[2], s, live.ledger_state(self.ledger), placed_this_run=5))

    def test_hard_ceilings_cannot_be_raised_by_settings(self):
        for bad in (dict(live_bankroll=500), dict(live_kelly_fraction=0.5), dict(live_max_trade_fraction=0.05),
                    dict(live_max_week_exposure_fraction=0.2), dict(live_daily_loss_limit_fraction=0.2),
                    dict(live_weekly_loss_limit_fraction=0.5), dict(live_max_orders_per_run=50),
                    dict(live_max_orders_per_run=2.5), dict(live_cancel_minutes_before_kickoff=1)):
            with self.subTest(**bad), self.assertRaises(SettingsError):
                config.PolymarketSettings(**bad)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "settings.toml"
            p.write_text("[polymarket]\nlive_bankroll = 50\nlive_max_orders_per_run = 2\n")
            s = config.load(p)
            self.assertEqual((s.live_bankroll, s.live_max_orders_per_run, s.bankroll), (50, 2, 1000.0))
            p.write_text("[polymarket]\nlive_bankroll = 1000\n")
            with self.assertRaises(SettingsError):
                config.load(p)

    def test_home_side_refused_until_verified(self):
        fc = forecasts(p_away={"KC": 0.30, "JAX": 0.30, "BUF": 0.30}, p_home={"KC": 0.70, "JAX": 0.70, "BUF": 0.70})
        orders = self.run_live(mode="plan", fc=fc)
        self.assertEqual(orders, [])
        self.assertIn("BUY_SHORT", self.stdout)


class LossLimits(Base):
    def _settled_loss(self, pnl, kickoff="2026-12-01T18:00:00Z", key="k1"):
        live.write(self.ledger, "intent", [{"key": key, "game_id": "g", "season": 2026, "week": 13,
                                            "kickoff_utc": kickoff, "market_slug": f"m-{key}", "side": "away",
                                            "team": "KC", "price": 0.5, "quantity": 10, "cost": 5.0}], CREDS)
        live.write(self.ledger, "settlement", [{"key": key, "market_slug": f"m-{key}", "game_id": "g",
                                                "season": 2026, "week": 13, "kickoff_utc": kickoff, "side": "away",
                                                "team": "KC", "contracts": 10, "cost": 5.0, "settlement_long": 0,
                                                "settle": 0, "pnl": pnl, "result": 3, "check": "ok"}], CREDS)

    def test_lockout_refuses_until_manual_reset(self):
        s = self.settings()
        self._settled_loss(-6.0)                                      # daily limit: 5% of $100
        lk = live.check_loss_limits(s, NOW, self.ledger, CREDS)
        self.assertEqual([r["data"]["kind"] for r in lk], ["daily"])
        with self.assertRaises(SystemExit) as cm:
            self.run_live()
        self.assertIn("lockout", str(cm.exception))
        self.assertEqual(self.ex.count("create"), 0)
        self.typed = "RESET LOCKOUT"
        with redirect_stdout(StringIO()):
            self.assertIsNotNone(pmrun.cmd_live_reset(Namespace(), env=self.env(s), settings=s))
        self.assertEqual(live.check_loss_limits(s, NOW, self.ledger, CREDS), [])   # same loss: no relock
        self.typed = None
        self.run_live()
        self.assertEqual(self.ex.count("create"), 3)

    def test_new_loss_after_reset_relocks_and_weekly_limit(self):
        s = self.settings()
        self._settled_loss(-6.0)
        live.check_loss_limits(s, NOW, self.ledger, CREDS)
        live.reset_lockouts(self.ledger, CREDS)
        self._settled_loss(-1.0, key="k2")
        self.assertEqual([r["data"]["kind"] for r in live.check_loss_limits(s, NOW, self.ledger, CREDS)], ["daily"])
        live.reset_lockouts(self.ledger, CREDS)
        self._settled_loss(-4.0, kickoff="2026-11-28T18:00:00Z", key="k3")      # 3 days ago: weekly only
        kinds = [r["data"]["kind"] for r in live.check_loss_limits(s, NOW, self.ledger, CREDS)]
        self.assertEqual(kinds, ["weekly"])                                     # 6 + 1 + 4 = 11 >= 10

    def test_wrong_reset_phrase_keeps_lockout(self):
        s = self.settings()
        self._settled_loss(-6.0)
        live.check_loss_limits(s, NOW, self.ledger, CREDS)
        self.typed = "reset"
        with redirect_stdout(StringIO()):
            self.assertIsNone(pmrun.cmd_live_reset(Namespace(), env=self.env(s), settings=s))
        self.assertTrue(live.ledger_state(self.ledger).active_lockouts)


class SettleSideBySide(Base):
    def test_paper_and_live_reported_separately(self):
        self.run_live(s=self.settings(live_max_orders_per_run=1))
        oid = next(iter(self.ex.orders))
        self.ex.fill(oid, self.ex.orders[oid]["quantity"], 0.50)
        self.ex.settle[SLUG["KC"]] = 1.0
        paper_ledger = self.root / "paper.jsonl"
        with redirect_stdout(StringIO()) as buf:
            out = pmrun.cmd_settle(Namespace(no_refresh=True), client=self.client(), ledger=paper_ledger, results={},
                                   now=pd.Timestamp("2026-12-04T06:00:00Z"), live_ledger=self.ledger,
                                   auth_client=self.client(), creds=CREDS)
        text = buf.getvalue()
        self.assertIn("Paper vs live", text)
        self.assertRegex(text, r"Settled trades\s+│\s+0\s+│\s+1")
        self.assertEqual(out["live"]["n_trades"], 1)
        self.assertGreater(out["live"]["pnl"], 0)
        self.assertEqual(out["paper"]["n_trades"], 0)
        self.assertFalse(paper_ledger.exists())


class Secrets(Base):
    B64_KEY = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{40,88}={1,2}")

    def _env_secrets(self):
        vals = []
        envf = REPO / ".env"
        if envf.exists():
            for line in envf.read_text(encoding="utf-8-sig").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    if any(w in k.upper() for w in ("KEY", "SECRET", "TOKEN")) and len(v.strip().strip("'\"")) >= 8:
                        vals.append(v.strip().strip("'\""))
        vals += [os.environ[k] for k in (pm.KEY_ID_VAR, pm.PRIVATE_KEY_VAR, "ODDS_API_KEY") if os.environ.get(k)]
        return vals

    def test_secrets_in_errors_are_redacted_in_the_ledger(self):
        def boom(req):
            raise RuntimeError(f"401 bad signature for key {KEY_ID} using {SECRET}")
        self.ex.create_hook = boom
        self.run_live()
        text = self.ledger.read_text()
        self.assertNotIn(SECRET, text)
        self.assertNotIn(KEY_ID, text)
        self.assertIn("***", text)
        self.assertIsNone(self.B64_KEY.search(text))

    def test_no_key_like_string_in_any_repo_log(self):
        secrets = self._env_secrets()
        files = sorted((REPO / "logs").rglob("*.jsonl"))        # includes logs/archive/
        self.assertTrue(files)
        for f in files:
            text = f.read_text(encoding="utf-8", errors="replace")
            m = self.B64_KEY.search(text)
            self.assertIsNone(m, f"{f.name}: base64 key-like string at offset {m.start() if m else -1}")
            self.assertNotIn("-----BEGIN", text, f"{f.name}: PEM block")
            self.assertIsNone(re.search(r"apiKey=(?!\*\*\*)[^&\"\s]+", text), f"{f.name}: unredacted apiKey")
            for i, sec in enumerate(secrets):
                self.assertNotIn(sec, text, f"{f.name}: contains the value of secret #{i} from .env/env")

    def test_live_ledger_is_in_verify_log(self):
        from polymarket import integrity
        self.assertIn(live.STORE, integrity.log_paths())
        self.assertEqual(live.STORE.name, "polymarket_live.jsonl")


if __name__ == "__main__":
    unittest.main()
