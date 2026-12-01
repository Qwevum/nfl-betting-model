"""Polymarket US paper trading for the NFL game forecasts.

  python -m polymarket.run paper [--week N] [--season S] [--snapshot DIR] [--dry-run]
      Match the latest recorded `python run.py forecast` run to this week's Polymarket US game
      markets, print the decision table and append it to logs/polymarket_paper.jsonl.
  python -m polymarket.run settle [--no-refresh]
      Fetch exchange settlements for past paper evaluations, record them with the game result,
      and print P&L, ROI, hit rate, Brier scores and calibration.
  python -m polymarket.run record [--week N] [--game GAME_ID ...] [--interval S] [--book-every S] [--max-minutes M]
      Record each game's best prices (every 2 s) and order book (rotating) from 30 min before
      kickoff until the market stops trading (polymarket/record.py). Waits for later games of
      the day, then exits. Read-only.
  python -m polymarket.run ticks
      List the recorded tick files and check their hashes.
  python -m polymarket.run live
      Refuses. Live order placement is not implemented.

Only public Polymarket US endpoints are called (no API keys needed for paper mode).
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


def cmd_paper(args, client=None, ledger: Path | None = None, forecasts=None, now=None, settings=None,
              pause=time.sleep) -> list[dict]:
    s = settings or config.load()
    now = now or now_utc()
    if forecasts is not None:
        fc, meta = forecasts
    elif args.snapshot:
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
    fc = fc.drop(no_prob.index)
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
                                "unmatched": len(problems), "settings": str(vars(s))}], recorded_utc=when)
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


def cmd_settle(args, client=None, ledger: Path | None = None, results: dict | None = None, now=None) -> dict:
    now = now or now_utc()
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


def cmd_live(_args):
    try:
        pm.place_order()
    except pm.LiveTradingDisabled as e:
        raise SystemExit(str(e))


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
    sub.add_parser("live", help="refuses: live trading is disabled")
    args = ap.parse_args(argv)
    {"paper": cmd_paper, "settle": cmd_settle, "record": cmd_record, "ticks": cmd_ticks,
     "live": cmd_live}[args.cmd](args)


if __name__ == "__main__":
    main()
