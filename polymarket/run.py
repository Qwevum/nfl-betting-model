"""Polymarket US paper and live trading for the NFL game forecasts.

  python -m polymarket.run paper [--week N] [--season S] [--snapshot DIR] [--dry-run]
      Match the latest recorded `python run.py forecast` run to this week's Polymarket US game
      markets, print the decision table and append it to logs/polymarket_paper.jsonl.
  python -m polymarket.run settle [--no-refresh]
      Fetch exchange settlements for past paper evaluations and live positions, record them in
      their own ledgers, and report paper and live side by side (plus the paper Brier scores).
  python -m polymarket.run record [--week N] [--game GAME_ID ...] [--interval S] [--book-every S] [--max-minutes M]
      Record each game's best prices (every 2 s) and order book (rotating) from 30 min before
      kickoff until the market stops trading (polymarket/record.py). Waits for later games of
      the day, then exits. Read-only.
  python -m polymarket.run ticks
      List the recorded tick files and check their hashes.
  python -m polymarket.run live [--week N] [--mode plan|live]
      REAL MONEY with --mode live (run by hand, never scheduled). Default `plan` shows the
      orders and sends nothing. Gates, limits and the ledger: polymarket/live.py.
  python -m polymarket.run live-cancel | live-reset
      Cancel every resting live order | clear a loss-limit lockout after review.
  python -m polymarket.run move-scan [--week N] [--dry-run] | move-exit [--dry-run] | move-settle
      PM-MOVE paper strategy (polymarket/move.py; protocol in docs/EXPERIMENTS.md): enter games
      84-168 h before kickoff when |own line - Polymarket line| >= 4, close before kickoff, report.
  python -m polymarket.run move-forecast [--dry-run]
      Record `run.py forecast` for weeks with a game entering the PM-MOVE window within 24 h and no
      usable recorded forecast (free; committed code only). Run by tools/move_task.cmd.

Paper, record, PM-MOVE and plan mode call only public endpoints (no API keys needed).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from nflmodel import store
from nflmodel.report import table
from nflmodel.timeutil import fmt, now_utc, parse_utc

from . import client as pm, config, edge, markets, paper

ROOT = Path(__file__).resolve().parent.parent
BOOK_PAUSE = 0.2      # seconds between order-book requests (well under 25 req/s; the IP limit is shared)
RETRY_PAUSE = 3.0     # one more try after this, if a book request still fails after the SDK's retries


# ---------------------------------------------------------------- forecast input

def latest_forecasts(season: int | None = None, week: int | None = None,
                     path: Path | None = None, snapshots: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Rows of the latest recorded `forecast` run (optionally the latest covering season/week),
    joined with the nflverse consensus moneylines from that run's snapshot."""
    path = path or store.GAME_FORECASTS
    ok, msg = store.verify(path)
    if not ok:
        raise SystemExit(f"{path.name} failed verification ({msg}); refusing to use it")
    recs = [r for r in store.read(path) if r["kind"] == "game_forecast"]
    df = pd.DataFrame([{**r["data"], "recorded_utc": r["recorded_utc"], "hash": r["hash"], "seq": r["seq"]}
                       for r in recs])
    if df.empty:
        raise SystemExit(f"No game forecasts in {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}; "
                         "run `python run.py forecast` first.")
    if season is not None:
        df = df[df["season"] == season]
    if week is not None:
        df = df[df["week"] == week]
    if df.empty:
        raise SystemExit("No recorded game forecasts for that season/week; run `python run.py forecast`.")
    run_id = df.loc[df["seq"].idxmax(), "run_id"]
    fc = df[df["run_id"] == run_id].copy()
    meta = {"run_id": run_id, "snapshot_id": fc["snapshot_id"].iloc[0],
            "prediction_completed_utc": fc["prediction_completed_utc"].iloc[0], "source": str(path.name)}
    sched = (snapshots or store.SNAPSHOTS) / run_id / "schedule_rows.csv"
    return _with_consensus(fc, sched), meta


def snapshot_forecasts(directory: Path) -> tuple[pd.DataFrame, dict]:
    """Forecasts straight from a snapshot folder (game_forecasts.csv + schedule_rows.csv)."""
    fc = pd.read_csv(directory / "game_forecasts.csv")
    meta_path = directory / "meta.json"
    import json
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    fc["run_id"] = directory.name
    done = meta.get("prediction_completed_utc")
    if not done:
        raise SystemExit(f"{meta_path} has no prediction_completed_utc; cannot check forecast age")
    return _with_consensus(fc, directory / "schedule_rows.csv"), {
        "run_id": directory.name, "snapshot_id": None, "prediction_completed_utc": done, "source": str(directory)}


def _with_consensus(fc: pd.DataFrame, sched: Path) -> pd.DataFrame:
    if sched.exists():
        ml = pd.read_csv(sched, usecols=lambda c: c in {"game_id", "away_moneyline", "home_moneyline"})
        fc = fc.drop(columns=[c for c in ("away_moneyline", "home_moneyline") if c in fc]).merge(
            ml, on="game_id", how="left")
    else:
        print(f"  ! {sched} not found: sportsbook consensus column will be empty")
        fc["away_moneyline"] = fc["home_moneyline"] = None
    return fc


# ---------------------------------------------------------------- paper

def _pct(x):
    return "" if x is None or pd.isna(x) else f"{x * 100:.1f}%"


def decision_table(evals: list[dict], min_edge: float, fee: float) -> str:
    rows = []
    for d in evals:
        sd = d["side"]
        model = d["payout_away"] if sd == "away" else d["payout_home"] if sd == "home" else None
        cons = d["consensus_away"] if sd == "away" else d["consensus_home"] if sd == "home" else None
        book_only = (cons is not None and d["price"] is not None
                     and cons - d["price"] - fee * d["price"] * (1 - d["price"]) >= min_edge)
        e = "" if d["edge"] is None else f"{d['edge']:+.3f}" + ("*" if book_only else "")
        size = f"{d['contracts']} @ {d['price']:.4f} = ${d['cost']:.2f}" if d["contracts"] else ""
        action = d["action"] + (f" ({d['reasons']})" if d["reasons"] else "")
        rows.append([f"{d['away_team']} @ {d['home_team']}", d["team"] or "-", _pct(model), _pct(cons),
                     "" if d["price"] is None else f"{d['price']:.4f}", e, size, action])
    return table(rows, ["Game", "Side", "Model prob", "Book consensus", "Polymarket", "Edge", "Suggested size",
                        "Action"], "llrrrrrl")


def week_forecasts(args, s, now, forecasts=None):
    """(forecast rows with probabilities, meta, season, week, rows without probabilities, age in hours)."""
    if forecasts is not None:
        fc, meta = forecasts
    elif getattr(args, "snapshot", None):
        fc, meta = snapshot_forecasts(Path(args.snapshot))
    else:
        fc, meta = latest_forecasts(args.season, args.week)
    age_h = (now - parse_utc(meta["prediction_completed_utc"])).total_seconds() / 3600
    if age_h > s.max_forecast_age_hours:
        raise SystemExit(f"Forecast run {meta['run_id']} is {age_h:.0f} h old (> {s.max_forecast_age_hours:g} h); "
                         "run `python run.py forecast` again.")
    if args.season is not None:
        fc = fc[fc["season"] == args.season]
    week = args.week if args.week is not None else int(fc["week"].min())
    fc = fc[fc["week"] == week]
    if fc.empty:
        raise SystemExit(f"Forecast run {meta['run_id']} has no games in week {week}.")
    season = int(fc["season"].iloc[0]) if len(fc) else args.season
    no_prob = fc[fc[["p_home", "p_away", "p_tie"]].isna().any(axis=1)]
    return fc.drop(no_prob.index), meta, season, week, no_prob, age_h


def cmd_paper(args, client=None, ledger: Path | None = None, forecasts=None, now=None, settings=None,
              pause=time.sleep) -> list[dict]:
    s = settings or config.load()
    now = now or now_utc()
    fc, meta, season, week, no_prob, age_h = week_forecasts(args, s, now, forecasts)
    client = client or pm.make_client()
    try:
        events = pm.week_events(client, week)
    except pm.APIUnavailable as e:
        raise SystemExit(f"Polymarket US events request failed: {e}. Nothing recorded; try again.")
    mk, problems = markets.parse_events(events)
    pairs, unmatched = markets.match(fc, mk, s.kickoff_match_minutes)
    problems += unmatched + [markets.Problem(g, "forecast has no win probabilities") for g in no_prob["game_id"]]

    state = paper.book_state(ledger, today=fmt(now)[:10])
    bankroll = s.bankroll + state["pnl"]
    loss_hit = state["pnl_today"] <= -s.daily_loss_limit_fraction * s.bankroll
    tops = {}
    for i, (r, m) in enumerate(list(pairs)):
        if i:
            pause(BOOK_PAUSE)
        for attempt in (1, 2):
            try:
                tops[m.market_slug] = markets.top_of_book(pm.book(client, m.market_slug))
                break
            except pm.APIUnavailable as e:
                if attempt == 1:
                    pause(RETRY_PAUSE)
                    continue
                pairs.remove((r, m))
                problems.append(markets.Problem(m.market_slug, f"order book unavailable ({e}); not evaluated"))

    def best_edge(pair):
        r, m = pair
        t = tops[m.market_slug]
        vals = []
        for sd, p_win in (("away", r["p_away"]), ("home", r["p_home"])):
            price = t.side(sd)[0]
            if price is not None:
                vals.append(edge.edge_per_contract(edge.expected_payout(p_win, r["p_tie"]), price,
                                                         s.taker_fee_coefficient))
        return max(vals, default=-1.0)

    week_cost = state["week_cost"].get((season, week), 0.0)
    evals = []
    for r, m in sorted(pairs, key=best_edge, reverse=True):   # best edges get the weekly room first
        d = paper.evaluate(r, m, tops[m.market_slug], s, now=now, bankroll=bankroll, week_open_cost=week_cost,
                           already_open=m.market_slug in state["open"], loss_limit_hit=loss_hit)
        week_cost += d["cost"]
        evals.append(d)
    evals.sort(key=lambda d: (d["kickoff_utc"], d["game_id"]))

    print(f"\n=== Polymarket US paper: {season} week {week} ===  forecasts {meta['run_id']} "
          f"({age_h:.0f} h old)  |  bankroll ${bankroll:,.2f}  |  week cost incl. this run ${week_cost:,.2f} "
          f"of ${s.max_week_exposure_fraction * bankroll:,.2f}\n")
    print(decision_table(evals, s.min_edge, s.taker_fee_coefficient))
    print("\nModel prob / Book consensus are for the Side team. Model prob = P(win) + 0.5 P(tie). "
          "Polymarket = price to buy that team now (best ask, or 1 - best bid for the home team).\n"
          "Edge = model prob - price - taker fee, $ per $1 contract. * = the sportsbook consensus alone shows "
          "that edge too: it is a book-vs-Polymarket disagreement, not model skill (the model is anchored to "
          "the consensus and has no demonstrated edge over the closing line).")
    flag = edge.fee_flag(markets.listed_coefficients(mk), s.taker_fee_coefficient)
    if flag:
        print(f"  ! {flag} Paper edges above use {s.taker_fee_coefficient:g}.")
    if loss_hit:
        print(f"  ! Daily loss limit reached (settled today: ${state['pnl_today']:,.2f}); no new paper trades.")
    if problems:
        print("\nNot matched / not used (never guessed):")
        for p in problems:
            print(f"  - {p.what}: {p.reason}")
    if args.dry_run:
        print("\nDry run: nothing recorded.")
        return evals
    path = ledger or paper.STORE
    when = fmt(now_utc())
    run_id = when.replace(":", "").replace("-", "") + "_pm"
    store.append(path, "run", [{"run_id": run_id, "season": season, "week": week, "forecast_run_id": meta["run_id"],
                                "forecast_snapshot_id": meta["snapshot_id"], "forecast_source": meta["source"],
                                "forecast_completed_utc": meta["prediction_completed_utc"], "bankroll": bankroll,
                                "evaluated": len(evals), "trades": sum(1 for d in evals if d["contracts"]),
                                "unmatched": len(problems), "settings": str(vars(s)),
                                "listed_fee_coefficients": markets.listed_coefficients(mk)}], recorded_utc=when)
    store.append(path, "evaluation", [{"run_id": run_id, **d} for d in evals], recorded_utc=when)
    if problems:
        store.append(path, "unmatched", [{"run_id": run_id, "season": season, "week": week, "what": p.what,
                                          "reason": p.reason} for p in problems], recorded_utc=when)
    print(f"\nRecorded {len(evals)} evaluations ({sum(1 for d in evals if d['contracts'])} paper trades) "
          f"to {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return evals


# ---------------------------------------------------------------- settle

def _results(refresh: bool) -> dict:
    from nflmodel.data import load_games
    g = load_games(refresh=refresh)
    return dict(zip(g["game_id"], g["result"]))


def cmd_settle(args, client=None, ledger: Path | None = None, results: dict | None = None, now=None,
               live_ledger: Path | None = None, auth_client=None, creds=None) -> dict:
    """Paper and live are settled from their own ledgers and reported side by side."""
    now = now or now_utc()
    sc = _settle_paper(args, client, ledger, results, now)
    lsc = _settle_live(args, client, live_ledger, results, now, auth_client, creds)
    print_side_by_side(sc, ledger, lsc)
    return {"paper": sc, "live": lsc}


def _settle_live(args, client, path, results, now, auth_client=None, creds=None) -> dict:
    from . import live
    st = live.ledger_state(path)
    if not st.positions:
        return live.score(path)
    creds = creds or pm.load_credentials()
    s = config.load()
    print("\n--- Live ---")
    if auth_client is None and creds.complete:
        auth_client = pm.make_client(authenticated=True, creds=creds, max_retries=0)
    if auth_client is not None:
        live.reconcile(auth_client, st, path, creds)
        live.sync(auth_client, live.ledger_state(path), path, creds)
    else:
        print("  ! API keys missing: live fills not synced with the exchange; settling from the ledger as recorded")
    client = client or auth_client or pm.make_client()
    if results is None:
        results = _results(not args.no_refresh)
    new, pending = live.settle(client, now, results, path, creds)
    print(f"Settled {len(new)} live position(s); {len(pending)} not settled by the exchange yet.")
    for p in pending:
        print(f"  - pending: {p}")
    for r in live.check_loss_limits(s, now, path, creds):
        print(f"  ! LOCKOUT: {r['data']['kind']} loss ${r['data']['loss']:.2f} >= ${r['data']['limit']:.2f}; "
              "live orders refused until `python -m polymarket.run live-reset`")
    lsc = live.score(path)
    for m in lsc["mismatches"]:
        print(f"  ! {m['market_slug']}: {m['check']} (settled {m['settlement_long']}, result {m['result']})")
    return lsc


def print_side_by_side(paper_sc: dict, paper_ledger, live_sc: dict) -> None:
    def f(x, spec):
        return "n/a" if x is None else format(x, spec)
    ps = paper.book_state(paper_ledger)
    rows = [
        ["Settled trades", str(paper_sc["n_trades"]), str(live_sc["n_trades"])],
        ["Cost $", f"{paper_sc['cost']:,.2f}", f"{live_sc['cost']:,.2f}"],
        ["P&L $", f"{paper_sc['pnl']:+,.2f}", f"{live_sc['pnl']:+,.2f}"],
        ["ROI", f(paper_sc["roi"], "+.1%"), f(live_sc["roi"], "+.1%")],
        ["Hit rate (ex ties)", f(paper_sc["hit_rate"], ".1%"), f(live_sc["hit_rate"], ".1%")],
        ["Open positions", str(len(ps["open"])), str(live_sc["open_positions"])],
        ["Open cost / exposure $", f"{sum(ps['week_cost'].values()):,.2f}", f"{live_sc['open_exposure']:,.2f}"],
        ["Resting orders", "-", str(live_sc["resting_orders"])],
        ["Loss-limit lockout", "-", "ACTIVE" if live_sc["active_lockouts"] else "none"],
    ]
    print("\nPaper vs live (separate ledgers: logs/polymarket_paper.jsonl, logs/polymarket_live.jsonl)")
    print(table(rows, ["", "Paper", "Live"], "lrr"))


def _settle_paper(args, client, ledger, results, now) -> dict:
    settled = paper.settlements(ledger)
    todo = {}
    for r in paper.records(ledger, "evaluation"):
        d = r["data"]
        if d["market_slug"] not in settled and parse_utc(d["kickoff_utc"]) < now:
            todo[d["market_slug"]] = d
    new, pending = [], []
    if todo:
        client = client or pm.make_client()
        results = results if results is not None else _results(not args.no_refresh)
        for slug, d in todo.items():
            try:
                v = pm.settlement(client, slug)
            except pm.NotSettled:
                pending.append(slug)
                continue
            except pm.APIUnavailable as e:
                pending.append(f"{slug} ({e})")
                continue
            new.append(paper.settlement_record(d, v, results.get(d["game_id"])))
    if new:
        store.append(ledger or paper.STORE, "settlement", new)
    print(f"Settled {len(new)} market(s); {len(pending)} not settled by the exchange yet.")
    for p in pending:
        print(f"  - pending: {p}")
    sc = paper.score(ledger)
    print_score(sc)
    return sc


def print_score(sc: dict) -> None:
    def f(x, spec):
        return "n/a" if x is None else format(x, spec)
    print(f"\nPaper trades settled: {sc['n_trades']}  |  cost ${sc['cost']:,.2f}  |  P&L ${sc['pnl']:+,.2f}  |  "
          f"ROI {f(sc['roi'], '+.1%')}  |  hit rate {f(sc['hit_rate'], '.1%')} (ties: {sc['ties']})")
    if sc["trades"]:
        print(table([[t["game_id"], t["team"], str(t["contracts"]), f"{t['price']:.4f}", f"{t['cost']:.2f}",
                      f"{t['settle']:g}", f"{t['pnl']:+.2f}"] for t in sc["trades"]],
                    ["Game", "Team", "Contracts", "Price", "Cost $", "Settled", "P&L $"], "llrrrrr"))
    b = sc["brier"]
    print(f"\nScored games (last pre-kickoff evaluation, settled, result known): {sc['n_games']}")
    print(f"Brier score, away side (lower is better): model {f(b['model'], '.4f')}  |  "
          f"Polymarket mid {f(b['polymarket'], '.4f')}  |  sportsbook consensus {f(b['consensus'], '.4f')}")
    for k, rows in sc["calibration"].items():
        if rows:
            print(f"\nCalibration - {k}")
            print(table([[r["bin"], str(r["n"]), f"{r['mean_prob']:.3f}", f"{r['observed']:.3f}"] for r in rows],
                        ["Prob bin", "Games", "Mean prob", "Observed"], "lrrr"))
    for m in sc["mismatches"]:
        print(f"  ! {m['market_slug']}: {m['check']} (settled {m['settlement_long']}, result {m['result']})")
    if sc["n_games"] < 50:
        print("\nFewer than 50 scored games: these numbers are noise, not evidence of edge.")


def cmd_record(args, client=None, games=None, now_fn=None, sleep=time.sleep, out_dir: Path | None = None,
               store_path: Path | None = None) -> list[dict]:
    from nflmodel import data
    from . import record as rec
    now_fn = now_fn or now_utc
    now = now_fn()
    out_dir = Path(args.out) if args.out else out_dir
    store_path = Path(args.log) if args.log else store_path
    for r in rec.finish_orphans(out_dir, store_path):
        print(f"Finished an interrupted tick file: {r['data']['file']} ({r['data']['rows']} rows, incomplete)")
    if games is None:
        games = data.load_games(refresh=not args.no_refresh)
    if args.week:
        season = args.season or int(games.loc[games["gameday"] <= now.tz_localize(None), "season"].max())
        weeks = [(season, args.week)]
    else:
        weeks = rec.weeks_near(games, now, args.horizon_hours, args.max_game_hours)
    if not weeks:
        print(f"No NFL games from {args.max_game_hours:g} h ago to {args.horizon_hours:g} h ahead; nothing to record.")
        return []
    client = client or pm.make_client(max_retries=0)
    markets_all, problems = [], []
    for wk in sorted({w for _, w in weeks}):
        try:
            ms, bad = markets.parse_events(pm.week_events(client, wk))
        except pm.APIUnavailable as e:
            raise SystemExit(f"Polymarket US events unavailable: {e}")
        markets_all += ms
        problems += bad
    sched = games[games.apply(lambda g: (int(g["season"]), int(g["week"])) in set(weeks), axis=1)]
    targets, bad = rec.plan(sched, markets_all, now, horizon_hours=args.horizon_hours,
                            pre_minutes=args.pre_minutes, max_game_hours=args.max_game_hours,
                            start_now=args.start_now, only=set(args.game) if args.game else None)
    problems += bad
    for p in problems:
        print(f"  not recorded: {p.what}: {p.reason}")
    if args.game:
        missing = set(args.game) - {t.game_id for t in targets}
        for g in sorted(missing):
            print(f"  not recorded: {g}: no open market in the window")
    if not targets:
        print("No markets to record.")
        return []
    run_id = now.strftime("%Y%m%dT%H%M%SZ") + "_ticks"
    print(f"Recording run {run_id}: {len(targets)} game(s); best prices every {args.interval:g} s, "
          f"one order book every {args.book_every:g} s (rotating)")
    rows = [[t.game_id, t.market.market_slug, fmt(t.kickoff), fmt(t.start), fmt(t.end)] for t in targets]
    print(table(rows, ["Game", "Market", "Kickoff (UTC)", "Start", "Latest end"], "lllll"))
    stop_at = now + pd.Timedelta(minutes=args.max_minutes) if args.max_minutes else None
    recs = rec.record(client, targets, run_id=run_id, now_fn=now_fn, sleep=sleep, out_dir=out_dir,
                      store_path=store_path, interval=args.interval, book_every=args.book_every, stop_at=stop_at)
    print(f"Recorded {len(recs)} tick file(s) to {(store_path or rec.STORE).name}")
    return recs


def cmd_ticks(args, store_path: Path | None = None) -> None:
    from . import record as rec
    store_path = Path(args.log) if getattr(args, "log", None) else store_path
    path = store_path or rec.STORE
    ok, msg = store.verify(path)
    print(f"{path.name}: {'OK' if ok else 'FAILED'} - {msg}")
    fok, fmsg = rec.verify_files(path)
    print(f"tick files: {'OK' if fok else 'FAILED'} - {fmsg}")
    df = rec.summary(path)
    if not df.empty:
        cols = ["run_id", "game_id", "rows", "errors", "max_gap_s", "first_utc", "last_utc", "complete", "end_reason"]
        view = df.reindex(columns=cols).astype(object)
        rows = [["" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v) for v in r]
                for r in view.values.tolist()]
        print(table(rows, cols, "llrrrllll"))
    if not (ok and fok):
        raise SystemExit(1)


def week_quotes(client, week: int):
    """Markets, problems and top of book for every game of the week from ONE /events request
    (the /book endpoint allows only about 20 requests a minute)."""
    from . import record as rec
    events = pm.week_events(client, week)
    mk, problems = markets.parse_events(events)
    raw = rec.game_markets_by_slug(events)
    tops = {}
    for m in mk:
        t = rec.top_row(raw.get(m.market_slug))
        tops[m.market_slug] = markets.Top(t["bid"], 0.0, t["ask"], 0.0, t["state"])
    return mk, problems, tops


def default_env(s, now):
    from . import integrity, live
    return live.Env(settings=s, now=now, creds=pm.load_credentials(),
                    make_client=lambda: pm.make_client(authenticated=True, max_retries=0),
                    verify_logs=integrity.verify_all, input_fn=input, isatty=sys.stdin.isatty)


def live_fee_notes(mk, s) -> list[str]:
    """The fee uncertainty as it bears on live mode's edge math (printed in plan and live runs)."""
    flag = edge.fee_flag(markets.listed_coefficients(mk), s.taker_fee_coefficient)
    if not flag:
        return []
    return [flag, "Live edges above assume a 0 maker fee (post-only orders; edge.maker_fee). Each order's preview "
                  "must report 0 maker bps or the order is aborted, and the preview's fee fields are recorded with "
                  "the intent. If the listed coefficient also applied to maker fills, the preview check would "
                  "refuse every order rather than trade at an overstated edge."]


def cmd_live(args, client=None, env=None, forecasts=None, settings=None, now=None) -> list:
    """Plan (default) or, with --mode live, place real orders. See polymarket/live.py."""
    from . import live
    s = settings or config.load()
    now = now or now_utc()
    env = env or default_env(s, now)
    is_live = getattr(args, "mode", "plan") == "live"
    try:
        auth = None
        if is_live:
            live.gate(env)
            auth = env.make_client()
            st = live.prepare(env, auth)
        else:
            st = live.ledger_state(env.path)
        fc, meta, season, week, _no_prob, age_h = week_forecasts(args, s, now, forecasts)
        client = client or auth or pm.make_client(max_retries=0)
        try:
            mk, problems, tops = week_quotes(client, week)
        except pm.APIUnavailable as e:
            raise live.LiveRefused(f"Polymarket US events request failed: {e}")
        pairs, unmatched = markets.match(fc, mk, s.kickoff_match_minutes)
        orders, passes = live.plan(pairs, tops, s, st, now=now)
        bank = live.bankroll(s, st)
        total = sum(o.cost for o in orders)
        print(f"\n=== Polymarket US LIVE {'(REAL ORDERS)' if is_live else '(plan only)'}: {season} week {week} ===  "
              f"forecasts {meta['run_id']} ({age_h:.0f} h old)  |  live bankroll ${bank:,.2f}  |  "
              f"week exposure ${st.week_exposure(season, week):,.2f} of "
              f"${min(s.live_max_week_exposure_fraction, config.LIVE_HARD_MAX['live_max_week_exposure_fraction']) * bank:,.2f}\n")
        if orders:
            print(table([[o.fc["game_id"], o.team, o.request["intent"].replace("ORDER_INTENT_", ""), str(o.quantity),
                          f"{o.price:.4f}", f"{o.cost:.2f}", f"{o.edge:+.3f}", o.binding, o.good_till]
                         for o in orders],
                        ["Game", "Team", "Intent", "Contracts", "Limit (post-only)", "At risk $", "Edge", "Size set by",
                         "Expires (UTC)"], "lllrrrrll"))
            print(f"Total at risk: ${total:.2f}")
        else:
            print("No orders: nothing clears every rule.")
        if passes:
            print("\nPassed:")
            for p in passes:
                print(f"  - {p['game_id']} {p['side'] or ''}: {p['reasons']}")
        for p in problems + unmatched:
            print(f"  not matched / not used: {p.what}: {p.reason}")
        for line in live_fee_notes(mk, s):
            print(f"  ! {line}")
        if st.active_lockouts:
            print("  ! loss-limit lockout active: live orders are refused until `live-reset`")
        if not is_live:
            print("\nPlan only: nothing sent, nothing recorded. To place these: add --mode live.")
            return orders
        if not orders:
            return []
        bal = pm.balances(auth)
        try:
            buying_power = float(bal.get("buyingPower"))
        except (TypeError, ValueError):
            raise live.LiveRefused("balance check failed: no buying power in the account response")
        if buying_power + 1e-9 < total:
            raise live.LiveRefused(f"balance check failed: buying power ${buying_power:,.2f} < ${total:,.2f} at risk")
        print(f"Buying power ${buying_power:,.2f} covers ${total:,.2f}.")
        if not live.confirm(env, orders):
            live.write(env.path, "abort", [{"reason": "typed confirmation not given", "orders": len(orders),
                                            "total_at_risk": round(total, 2)}], env.creds)
            print("Not confirmed: nothing sent.")
            return []
        run_id = fmt(now_utc()).replace(":", "").replace("-", "") + "_live"
        live.write(env.path, "run", [{
            "run_id": run_id, "season": season, "week": week, "forecast_run_id": meta["run_id"],
            "forecast_completed_utc": meta["prediction_completed_utc"], "orders": len(orders),
            "total_at_risk": round(total, 2), "buying_power": buying_power, "bankroll": bank,
            "listed_fee_coefficients": markets.listed_coefficients(mk),
            "settings": {k: getattr(s, k) for k in vars(s) if k.startswith("live_") or k in ("min_edge", "max_spread")},
        }], env.creds)
        sent = live.execute(env, auth, orders, run_id)
        print(f"\nSent {len(sent)} of {len(orders)} order(s). Ledger: {(env.path or live.STORE).name}. "
              "Check fills later with `python -m polymarket.run settle` or another live run.")
        return sent
    except live.LiveRefused as e:
        raise SystemExit(f"LIVE REFUSED: {e}")
    except pm.APIUnavailable as e:   # reconciliation, sync, balance: nothing is sent without them
        raise SystemExit(f"LIVE REFUSED: exchange request failed before any order was sent ({e})")


def cmd_live_cancel(args, env=None, settings=None, now=None) -> list:
    """Cancel every resting order this ledger placed (risk-reducing: no confirmation needed)."""
    from . import live
    s = settings or config.load()
    now = now or now_utc()
    env = env or default_env(s, now)
    if not env.creds.complete:
        raise SystemExit(f"LIVE REFUSED: API keys missing: set {pm.KEY_ID_VAR} and {pm.PRIVATE_KEY_VAR} in .env")
    auth = env.make_client()
    live.reconcile(auth, live.ledger_state(env.path), env.path, env.creds)
    live.sync(auth, live.ledger_state(env.path), env.path, env.creds)
    done = live.cancel_due(auth, live.ledger_state(env.path), s, now, env.path, env.creds, everything=True)
    live.sync(auth, live.ledger_state(env.path), env.path, env.creds)
    print(f"Cancel requested for {len(done)} resting order(s).")
    for r in done:
        print(f"  - {r['data']['order_id']} ({r['data']['key']})")
    return done


def cmd_live_reset(args, env=None, settings=None, now=None):
    from . import live
    s = settings or config.load()
    env = env or default_env(s, now or now_utc())
    st = live.ledger_state(env.path)
    if not st.active_lockouts:
        print("No active loss-limit lockout.")
        return None
    for r in st.active_lockouts:
        d = r["data"]
        print(f"  lockout #{r['seq']}: {d['kind']} loss ${d['loss']:.2f} >= limit ${d['limit']:.2f} (as of {d['as_of_utc']})")
    if not env.isatty():
        raise SystemExit("live-reset needs an interactive terminal for the typed confirmation")
    if env.input_fn("Type exactly  RESET LOCKOUT  to allow new live orders again: ").strip() != "RESET LOCKOUT":
        print("Not reset.")
        return None
    rec = live.reset_lockouts(env.path, env.creds)
    print(f"Reset recorded (ledger record #{rec['seq']}).")
    return rec


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="python -m polymarket.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("paper", help="paper decisions for this week's games (records to the paper ledger)")
    p.add_argument("--week", type=int); p.add_argument("--season", type=int)
    p.add_argument("--snapshot", help="use snapshots/<run> directly instead of logs/game_forecasts.jsonl")
    p.add_argument("--dry-run", action="store_true", help="print the table, record nothing")
    st = sub.add_parser("settle", help="record exchange settlements and score the paper trades")
    st.add_argument("--no-refresh", action="store_true", help="use cached nflverse results")
    from . import record as rec
    r = sub.add_parser("record", help="record in-game order books for today's games (read-only)")
    r.add_argument("--week", type=int, help="this week's games (default: games within --horizon-hours)")
    r.add_argument("--season", type=int)
    r.add_argument("--game", action="append", help="only this game_id (repeatable)")
    r.add_argument("--interval", type=float, default=rec.INTERVAL,
                   help="seconds between best-price requests (one /events request covers every game)")
    r.add_argument("--book-every", type=float, default=rec.BOOK_EVERY,
                   help="seconds between order-book requests, rotating over live games (0 = off)")
    r.add_argument("--pre-minutes", type=float, default=rec.PRE_MINUTES, help="start this long before kickoff")
    r.add_argument("--max-game-hours", type=float, default=rec.MAX_GAME_HOURS,
                   help="stop this long after kickoff at the latest")
    r.add_argument("--horizon-hours", type=float, default=24.0, help="record games kicking off within this window")
    r.add_argument("--start-now", action="store_true", help="start immediately, not before kickoff (trials)")
    r.add_argument("--max-minutes", type=float, help="stop after this many minutes (trials); files marked incomplete")
    r.add_argument("--no-refresh", action="store_true", help="use the cached nflverse schedule")
    r.add_argument("--out", help="tick directory (default ticks/)")
    r.add_argument("--log", help="tick log (default logs/polymarket_ticks.jsonl)")
    t = sub.add_parser("ticks", help="list recorded tick files and verify their hashes")
    t.add_argument("--log", help="tick log (default logs/polymarket_ticks.jsonl)")
    lv = sub.add_parser("live", help="REAL MONEY with --mode live; plan only by default (polymarket/live.py)")
    lv.add_argument("--week", type=int); lv.add_argument("--season", type=int)
    lv.add_argument("--snapshot", help="use snapshots/<run> directly instead of logs/game_forecasts.jsonl")
    lv.add_argument("--mode", choices=["plan", "live"], default="plan",
                    help="plan (default): show the orders, send nothing; live: place them after every gate")
    sub.add_parser("live-cancel", help="cancel every resting live order placed from this ledger")
    sub.add_parser("live-reset", help="clear an active loss-limit lockout (typed confirmation)")
    from . import move
    ms = sub.add_parser("move-scan", help="PM-MOVE paper: log signals, entries and price observations")
    ms.add_argument("--week", type=int, help="only this NFL week's games (default: every game in the window)")
    ms.add_argument("--dry-run", action="store_true", help="print the signal table, record nothing")
    ms.add_argument("--all", action="store_true",
                    help="dry runs only: evaluate every upcoming game of --week, also outside the entry window")
    ms.add_argument("--forecast-dir", help="dry runs only: forecasts from this folder (game_forecasts.csv with "
                                           "own_line, meta.json with margin_dist) instead of the recorded runs")
    mx = sub.add_parser("move-exit", help="PM-MOVE paper: close positions that are due")
    mx.add_argument("--dry-run", action="store_true", help="show what is due, record nothing, never wait")
    mx.add_argument("--wait-minutes", type=float, default=move.EXIT_WAIT_MINUTES,
                    help="wait for exits due within this many minutes (default %(default)g)")
    mx.add_argument("--game", help="dry runs only: preview the exit of this game now, both sides, no position")
    mx.add_argument("--started", type=float,
                    help="the scheduled task's start (epoch seconds): waiting ends 110 min after it")
    mf = sub.add_parser("move-forecast", help="PM-MOVE: record a forecast for weeks with games entering the "
                                              "entry window without one (free; committed code only)")
    mf.add_argument("--dry-run", action="store_true", help="report what would run; run and record nothing")
    mf.add_argument("--no-refresh", action="store_true", help="use the cached nflverse schedule")
    sub.add_parser("move-settle", help="PM-MOVE paper: metrics, fill rate, baseline, pre-registered looks")
    args = ap.parse_args(argv)
    {"paper": cmd_paper, "settle": cmd_settle, "record": cmd_record, "ticks": cmd_ticks,
     "live": cmd_live, "live-cancel": cmd_live_cancel, "live-reset": cmd_live_reset,
     "move-scan": move.cmd_scan, "move-exit": move.cmd_exit, "move-settle": move.cmd_settle,
     "move-forecast": move.cmd_prep}[args.cmd](args)


if __name__ == "__main__":
    main()
