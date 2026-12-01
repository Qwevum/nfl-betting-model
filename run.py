#!/usr/bin/env python3
"""NFL spread / moneyline / total model.

  python run.py predict [--week N] [--season YYYY]   game forecasts + betting opportunities + log
  python run.py forecast [--week N] [--season YYYY]  game forecasts only (no odds requests; free)
  python run.py recommend [--date YYYY-MM-DD]        decision table for a game day (live or historical)
  python run.py validate [--from 2015]               out-of-sample validation vs baselines and market
  python run.py ratings                              current team power ratings
  python run.py grade [--season S --weeks A-B]       forecasts, recommendations and wagers, graded separately
  python run.py coverage --season S --weeks A-B      which slate games have horizon-eligible forecasts
  python run.py place --forecast ID --stake U        record a wager you actually placed
  python run.py verify-log                           check the hash chains of history, ledgers and paper logs
  python run.py collect [--days 7]                   snapshot odds + injuries for upcoming games (no model)
  python run.py check-live                           is the live bookmaker feed configured and usable?
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nflmodel import decide, inputs, pricing, report, runtime, store, track, validate
from nflmodel.config import load_settings
from nflmodel.timeutil import fmt, kickoff_utc, now_utc, parse_utc
from nflmodel.backtest import grade as grade_bet, profit
from nflmodel.data import (FIRST_PBP_SEASON, SOURCES, load_games, load_injuries, load_team_games,
                           save_sources)
from nflmodel.model import fit
from nflmodel.odds import consensus_offers, gather_offers, validate_offers
from nflmodel.report import table
from nflmodel.ratings import build_features

ROOT = Path(__file__).resolve().parent
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def build(refresh: bool = True, params: dict | None = None):
    """params: ratings parameter overrides (experiments only; None = ratings.PARAMS)."""
    print("Loading schedules, scores and lines ...")
    games = load_games(refresh=refresh)
    upcoming = games["result"].isna() & (games["gameday"] >= pd.Timestamp.today().normalize() - pd.Timedelta(days=1))
    current = int(games.loc[upcoming, "season"].min() if upcoming.any() else games["season"].max())
    print("Loading play-by-play ...")
    tg, qg = load_team_games(list(range(FIRST_PBP_SEASON, current + 1)), refresh_current=refresh)
    print("Building ratings ...")
    feat, table_, qbr = build_features(games, tg, qg, params=params)
    feat["kickoff_utc"] = [_kick(d, t) for d, t in zip(feat["gameday"], feat["gametime"])]
    return games, feat, table_, current, qbr


def _kick(gameday, gametime):
    try:
        return kickoff_utc(gameday, gametime)
    except ValueError:
        return pd.NaT


# ---------------------------------------------------------------- core analysis

def analyze(games, feat, qbr, day: pd.DataFrame, cutoff: pd.Timestamp, live: bool, settings,
            refresh: bool, clock):
    """Fit on games before `cutoff`, price `day`, and build decisions with context.

    Live: bookmaker offers are validated (timestamp, freshness, pre-kickoff) before
    any best-price selection; games already started are dropped.
    """
    train = feat[feat["result"].notna() & (feat["gameday"] < cutoff) & (feat["season"] > FIRST_PBP_SEASON)]
    model = fit(train)
    coefs = model.pure.raw_coefs()
    notes = []
    art = {"offers_raw": pd.DataFrame(), "offers_rejected": pd.DataFrame(), "offers_valid": pd.DataFrame(),
           "consensus": pd.DataFrame(), "references": pd.DataFrame(), "injury_season": None,
           "inputs_rejected": pd.DataFrame(columns=inputs.REJECT_COLS), "weather_accepted": pd.DataFrame(),
           "qb_accepted": pd.DataFrame(), "train": train, "refs_by_game": None}

    overrides, weather = {}, {}
    if live:
        now = clock.stamp("inputs_read")   # decision time for user inputs
        started = day[day["kickoff_utc"].isna() | (day["kickoff_utc"] <= now)]
        for g in started.itertuples(index=False):
            notes.append(f"{g.game_id} skipped: kickoff {'unknown' if pd.isna(g.kickoff_utc) else fmt(g.kickoff_utc)} "
                         f"is not after {fmt(now)}")
        day = day.drop(started.index)
        if day.empty:
            return model, coefs, model.predict(day), pd.DataFrame(), {}, notes, art
        # validate user inputs against the decision time and kickoff; only accepted rows are applied
        overrides, rej_qb = inputs.load_qb_overrides(day, settings, now)
        weather, rej_wx = inputs.load_weather(day, settings, now)
        rejected_inputs = pd.concat([rej_qb, rej_wx], ignore_index=True)
        art.update(inputs_rejected=rejected_inputs, qb_accepted=pd.DataFrame(list(overrides.values())),
                   weather_accepted=pd.DataFrame(list(weather.values())))
        for x in rejected_inputs.itertuples(index=False):
            notes.append(f"{x.file} row rejected ({x.game_id}{', ' + x.team if isinstance(x.team, str) else ''}): "
                         f"{x.reason}")
        day = inputs.apply_qb_overrides(day, overrides, games, qbr)
        # Weather is NOT applied to the model: wind/temperature are not features. A valid
        # forecast only lifts the "no outdoor total without a forecast" rule (decide.py).

    if not live:
        # historical replay: untimed consensus only; only rules applicable from data available then
        preds = model.predict(day)
        offers = consensus_offers(day)
        rows, contexts = [], {}
        for g in preds.itertuples(index=False):
            ctx = decide.GameContext()
            if pd.notna(g.spread_line) and abs(g.model_margin - g.spread_line) >= settings.gap_points:
                ctx.block["spread"].append("model vs market gap"); ctx.block["ml"].append("model vs market gap")
            contexts[g.game_id] = ctx
            rows += decide.decide_game(model, g, offers[offers["game_id"] == g.game_id], ctx, settings, refs=None)
        rows = pd.DataFrame(rows)
        if len(rows):
            best = decide.best_per_market(rows)
            rows["is_best_side"] = rows.set_index(["game_id", "market", "side"]).index.isin(
                best.set_index(["game_id", "market", "side"]).index)
        clock.stamp("prediction_completed")
        art["timeline"] = clock.as_dict()
        return model, coefs, preds, rows, contexts, notes, art

    inj = load_injuries(int(day["season"].iloc[0]), refresh=refresh)
    clock.stamp("injuries_retrieved")
    print("Gathering odds ...")
    kick = inputs.kickoff_map(day)
    books, consensus, n3 = gather_offers(day, kick, settings)
    collected = clock.stamp("odds_collected")   # quotes are validated against the time they were fetched
    notes += n3
    # 1) validate quotes, 2) build references from valid quotes, 3) predict and decide
    valid, rejected = validate_offers(books, kick, collected, settings)
    art.update(offers_raw=books, offers_rejected=rejected, offers_valid=valid, consensus=consensus,
               injury_season=int(day["season"].iloc[0]))
    if len(rejected):
        notes.append(f"{len(rejected)} bookmaker quote(s) rejected before price selection "
                     f"({rejected['reject_reason'].str.split(':').str[0].value_counts().to_dict()})")

    def context_fn(g):
        ctx = decide.build_context(g, inj, SOURCES, coefs, model.k_spread, overrides, weather, settings)
        rej = art["inputs_rejected"]
        for x in rej[rej["game_id"] == g.game_id].itertuples(index=False):
            ctx.missing.append(f"{x.file} row rejected and NOT applied"
                               f"{' (' + x.team + ')' if isinstance(x.team, str) else ''}: {x.reason}")
        return ctx

    first = {}

    def price(v):
        p = pricing.price_slate(model, day, v, consensus, settings, context_fn)
        first.setdefault("references", p.references)
        return p

    # price, then revalidate EVERY quote (selected offers and reference quotes) at completion
    # and re-price from the quotes still valid; finally downgrade anything stale or post-kickoff
    priced, info = runtime.finalize(price, books, kick, clock, settings, valid)
    if info["repriced"]:
        notes.append(f"{info['expired_quotes']} quote(s) expired while the run was processing; the slate was "
                     f"re-priced {info['repriced']} time(s) from the quotes still valid at completion")
    if not info["stable"]:
        notes.append("quotes kept expiring during re-pricing; executable bets relying on any stale quote were "
                     "downgraded to conditional")
    art.update(references=priced.references, references_at_collection=first.get("references"),
               offers_valid_final=priced.valid, reprice=info, refs_by_game=priced.refs_by_game)
    rows = priced.rows
    if len(rows):
        n_late = int(rows["post_kickoff"].sum())
        if n_late:
            notes.append(f"{n_late} side(s) dropped: kickoff passed before the run completed")
    art["timeline"] = clock.as_dict()
    return model, coefs, priced.preds, rows, priced.contexts, notes, art


# ---------------------------------------------------------------- forecasts and uncertainty

def compute_uncertainty(train: pd.DataFrame, settings, mode: str) -> tuple[list, dict]:
    """Bootstrap replicates for `train` (fast: uncertainty_replicates, deep: uncertainty_deep_replicates).
    Never raises: a failure is reported in meta['status'] and no bounds are produced."""
    import time
    from nflmodel import uncertainty as unc
    n = {"off": 0, "fast": settings.uncertainty_replicates, "deep": settings.uncertainty_deep_replicates}[mode]
    meta = {"method": unc.METHOD, "method_version": unc.METHOD_VERSION, "scheme": settings.uncertainty_scheme,
            "seed": settings.uncertainty_seed, "level": settings.uncertainty_level, "replicates": 0,
            "train_hash": unc.train_hash(train), "seconds": None, "cached": False, "mode": mode}
    if n == 0:
        meta["status"] = ("off (--uncertainty off)" if mode == "off" else "off (uncertainty_replicates = 0)")
        return [], meta
    workers = settings.uncertainty_workers or unc.default_workers()
    try:
        meta["cached"] = unc.is_cached(train, n, settings.uncertainty_seed, settings.uncertainty_scheme)
        if not meta["cached"]:
            print(f"Fitting {n} bootstrap replicates ({mode}; {workers} worker(s)) ...", flush=True)
        t0 = time.time()
        reps = unc.fit_replicates(train, n, settings.uncertainty_seed, settings.uncertainty_scheme, workers=workers)
        meta.update(seconds=time.time() - t0, replicates=len(reps), status=f"ok ({mode})")
        return reps, meta
    except Exception as e:   # shown explicitly; never replaced by invented bounds
        meta["status"] = f"FAILED ({type(e).__name__}: {str(e)[:120]}); no uncertainty bounds shown"
        return [], meta


def _data_time(timeline: dict | None) -> str:
    """Retrieval times of the inputs, for the forecast section."""
    src = dict(SOURCES)
    if not src and (ROOT / "data" / "sources.json").exists():
        import json
        try:
            src = json.loads((ROOT / "data" / "sources.json").read_text())
        except Exception:
            src = {}
    parts = []
    s = src.get("schedule_scores_lines", {})
    parts.append(f"schedule and consensus lines retrieved {s.get('retrieved_utc', 'unknown')}")
    if timeline and timeline.get("odds_collected_utc"):
        parts.append(f"bookmaker odds collected {timeline['odds_collected_utc']}")
    if timeline and timeline.get("prediction_completed_utc"):
        parts.append(f"prediction completed {timeline['prediction_completed_utc']}")
    return "; ".join(parts) + " (UTC)"


def _unc_fields(meta: dict) -> dict:
    return {"unc_method": meta["method_version"], "unc_scheme": meta["scheme"], "unc_seed": meta["seed"],
            "unc_train_hash": meta["train_hash"]}


def _all_book_refs(refs_by_game: dict | None) -> dict | None:
    if not refs_by_game:
        return None
    return {gid: {mk: refs.get((mk, None)) for mk in ("spread", "ml", "total")} for gid, refs in refs_by_game.items()}


# ---------------------------------------------------------------- recording

def record(rows, preds, art, settings, clock, args, games, fc=None, umeta=None) -> None:
    """Snapshot the exact inputs and append every priced side to the forecast history.

    Simulated-time runs (--now) and runs from uncommitted code are never recorded.
    Forecasts carry every stage timestamp; their recorded time is the actual write
    time, never earlier than prediction completion. Sides whose game kicked off
    before the run completed are not recorded."""
    version = track.model_version()
    if clock.simulated or args.now or version.endswith("-modified") or version == "unknown":
        print("Not recorded: simulated time (--now) or uncommitted model code.")
        return
    if "post_kickoff" in rows:
        rows = rows[~rows["post_kickoff"].astype(bool)]
    if rows.empty:
        return
    timeline = art["timeline"]
    run_utc = timeline["prediction_completed_utc"]
    run_id = run_utc.replace(":", "").replace("-", "") + "_" + version
    slate = games[games["game_id"].isin(rows["game_id"])]
    inj = art.get("injury_season")
    sid, d = store.save_snapshot(
        run_id,
        files={"sources.json": ROOT / "data" / "sources.json",
               "injuries.parquet": ROOT / "data" / f"injuries_{inj}.parquet" if inj else None,
               "odds_manual.csv": ROOT / "odds_manual.csv", "qb_overrides.csv": ROOT / "qb_overrides.csv",
               "weather_manual.csv": ROOT / "weather_manual.csv"},
        frames={"schedule_rows.csv": slate, "offers_raw.csv": art["offers_raw"],
                "offers_rejected.csv": art["offers_rejected"], "offers_valid.csv": art["offers_valid"],
                "consensus.csv": art["consensus"], "references.csv": art["references"],
                "references_at_collection.csv": art.get("references_at_collection"),
                "offers_valid_final.csv": art.get("offers_valid_final"),
                "inputs_rejected.csv": art["inputs_rejected"], "qb_accepted.csv": art["qb_accepted"],
                "weather_accepted.csv": art["weather_accepted"], "predictions.csv": preds,
                "game_forecasts.csv": fc},
        meta={"model_version": version, "settings": vars(settings), "reprice": art.get("reprice"), **timeline})
    kick = dict(zip(preds["game_id"], preds["kickoff_utc"].map(fmt)))
    done = parse_utc(run_utc)
    lead = rows["game_id"].map(lambda g: (dict(zip(preds["game_id"], preds["kickoff_utc"]))[g] - done)
                               .total_seconds() / 60)
    rows = rows.assign(lead_minutes_at_issue=lead, horizon_tag=lead.map(lambda m: track.horizon_tag(m, settings)))
    recs = store.record_forecasts(
        rows.assign(kickoff_utc=rows["game_id"].map(kick),
                    season=rows["game_id"].map(dict(zip(preds["game_id"], preds["season"]))),
                    week=rows["game_id"].map(dict(zip(preds["game_id"], preds["week"]))),
                    away_team=rows["game_id"].map(dict(zip(preds["game_id"], preds["away_team"]))),
                    home_team=rows["game_id"].map(dict(zip(preds["game_id"], preds["home_team"])))),
        {"run_id": run_id, "model_version": version, "snapshot_id": sid,
         "horizon_minutes": settings.horizon_minutes, **timeline})
    if fc is not None and len(fc):
        fc = fc[fc["game_id"].isin(rows["game_id"])]
        g = store.record_game_forecasts(fc.assign(kickoff_utc=fc["kickoff_utc"].map(fmt)), {
            "run_id": run_id, "command": "predict", "model_version": version, "snapshot_id": sid,
            "market_input": "live bookmaker references when available, else nflverse consensus",
            **{k: umeta[k] for k in ("method_version", "scheme", "seed", "train_hash", "status")}, **timeline})
        print(f"Recorded {len(g)} game forecasts to {store.GAME_FORECASTS.relative_to(ROOT)}")
    if len(art.get("weather_accepted", [])):
        n = store.archive_weather({w["game_id"]: w for w in art["weather_accepted"].to_dict("records")}, run_id)
        print(f"Archived {n} new weather forecast(s) to {store.WEATHER_ARCHIVE.relative_to(ROOT)}")
    ex = sum(r["data"]["tier"] == "executable" for r in recs)
    cond = sum(r["data"]["tier"] == "conditional" for r in recs)
    print(f"Recorded {len(recs)} forecasts ({ex} executable, {cond} conditional) to "
          f"{store.FORECASTS.relative_to(ROOT)}; inputs in {d.relative_to(ROOT)}")
    print("Forecast ids for `python run.py place`: first 10 characters of the hash below")
    for r in recs:
        if r["data"]["tier"] != "pass":
            x = r["data"]
            print(f"  {r['hash'][:10]}  {x['decision']:22s} {x['game_id']} {x['market']} {x['team']} "
                  f"{'' if x['point'] is None else x['point']} {x['price']:+.0f} @ {x['book']}")


# ---------------------------------------------------------------- commands

def cmd_predict(args):
    clock = runtime.Clock(parse_utc(args.now) if args.now else None)
    clock.stamp("run_started")
    games, feat, _, current, qbr = build(refresh=not args.no_refresh)
    season = args.season or current
    upcoming = feat[(feat["season"] == season) & feat["result"].isna()]
    week = args.week or int(upcoming["week"].min())
    wk = feat[(feat["season"] == season) & (feat["week"] == week)]
    if wk.empty:
        raise SystemExit(f"No games found for {season} week {week}")
    live = wk["result"].isna().any()
    cutoff = wk["gameday"].min()
    settings = load_settings(min_edge=args.min_edge, max_odds_age_minutes=args.max_odds_age)
    model, coefs, preds, rows, contexts, notes, art = analyze(
        games, feat, qbr, wk, cutoff, live, settings, refresh=not args.no_refresh, clock=clock)
    for n in notes:
        print(f"  ! {n}")
    from nflmodel import betrange, forecast
    reps, umeta = compute_uncertainty(art["train"], settings, args.uncertainty)
    level = settings.uncertainty_level
    fc = forecast.forecast_slate(model, preds, _all_book_refs(art.get("refs_by_game")), settings, reps, level)
    umeta.update(model_version=track.model_version(), data_time=_data_time(art.get("timeline")))
    print()
    print(report.terminal_forecasts(fc, umeta))
    print()
    if rows.empty:
        raise SystemExit("No odds available for these games yet: forecasts above; no betting assessment.")
    save_sources()
    rows = betrange.ev_uncertainty(rows, preds, reps, art.get("refs_by_game"), settings, level)
    rows = betrange.apply_lower_bound_rule(rows, settings).assign(**_unc_fields(umeta))

    from nflmodel import diagnose
    rows["category"] = diagnose.categorize(rows, settings)
    best = rows[rows["is_best_side"]]
    print(f"\n=== {season} Week {week} ===  model {track.model_version()}  |  probability model "
          f"{settings.probability_model}  |  EV > {settings.min_edge:.1%} and robust to a 0.5-pt error; stakes "
          f"{settings.kelly_fraction:g}x Kelly capped at {settings.max_stake_units:g}u; gap rule {settings.gap_points:g} pts\n")
    print(report.terminal_actionable(rows, preds))
    print()
    watch = diagnose.watchlist(rows, settings)
    print(report.terminal_watchlist(watch, preds))
    fun = diagnose.funnel(best, settings)
    print("\nWhy (best side per market): " + "; ".join(f"{r.stage} {r.remaining}" for r in fun.itertuples()))
    print(f"Primary cause: {diagnose.primary_cause(rows, settings)}.")
    n_bet = int((rows["decision"] == "BET").sum())
    print(f"\n{n_bet} actionable of {len(best)} markets ({len(rows)} sides). Full table per game in the report.")

    val = ROOT / "reports" / "validation_summary.md"
    md = report.header(season, week, SOURCES, track.model_version(), model, settings,
                       val.read_text() if val.exists() else None, art.get("timeline", {}), clock.simulated)
    missing = {gid: list(c.missing) for gid, c in contexts.items()}
    md += "\n" + report.forecasts_md(fc, umeta, missing)
    md += "\n" + report.betting_md(rows, preds, settings)
    md += "\n" + report.actionable_md(rows, settings) + "\n" + report.watchlist_md(watch, settings, preds)
    md += "\n" + report.diagnostics_md(rows, settings)
    fcx = fc.set_index("game_id")
    for g in preds.itertuples(index=False):
        md += "\n" + report.game_section(g, contexts[g.game_id], rows[rows["game_id"] == g.game_id], coefs, model,
                                         settings, fcx.loc[g.game_id] if g.game_id in fcx.index else None)
    out = ROOT / "reports" / ("dev" if args.now or track.model_version().endswith("-modified") else "") \
        / f"{season}_week{week:02d}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(exist_ok=True)
    out.write_text(md)
    print(f"Report: {out.relative_to(ROOT)}")
    if out.parent == ROOT / "reports":
        latest = ROOT / "reports" / "LATEST.md"
        latest.write_text(f"# Latest weekly report\n\n[{season} week {week}]({out.name}) - model "
                          f"`{track.model_version()}`, completed {art.get('timeline', {}).get('prediction_completed_utc', '?')}"
                          f" (UTC): {n_bet} actionable of {len(best)} markets.\n")
        print(f"Latest-report link: {latest.relative_to(ROOT)}")
    if live:
        record(rows, preds, art, settings, clock, args, games, fc, umeta)


def cmd_forecast(args):
    """GAME FORECASTS only. Uses the nflverse consensus lines in the schedule (no bookmaker requests,
    no API credits). Live weeks are recorded to logs/game_forecasts.jsonl from committed code."""
    from nflmodel import forecast
    clock = runtime.Clock(parse_utc(args.now) if args.now else None)
    clock.stamp("run_started")
    games, feat, _, current, qbr = build(refresh=not args.no_refresh)
    season = args.season or current
    upcoming = feat[(feat["season"] == season) & feat["result"].isna()]
    if args.week is None and upcoming.empty:
        raise SystemExit(f"No upcoming games in {season}; pass --week for a past week.")
    week = args.week or int(upcoming["week"].min())
    day = feat[(feat["season"] == season) & (feat["week"] == week)]
    if day.empty:
        raise SystemExit(f"No games found for {season} week {week}")
    live = day["result"].isna().any()
    settings = load_settings()
    cutoff = day["gameday"].min()
    train = feat[feat["result"].notna() & (feat["gameday"] < cutoff) & (feat["season"] > FIRST_PBP_SEASON)]
    model = fit(train)
    notes, missing, inputs_note = [], {}, None
    if live:
        now = clock.stamp("inputs_read")
        started = day[day["kickoff_utc"].isna() | (day["kickoff_utc"] <= now)]
        for g in started.itertuples(index=False):
            notes.append(f"{g.game_id} skipped: kickoff is not after {fmt(now)}")
        day = day.drop(started.index)
        overrides, rej = inputs.load_qb_overrides(day, settings, now)
        for x in rej.itertuples(index=False):
            notes.append(f"{x.file} row rejected ({x.game_id}): {x.reason}")
        day = inputs.apply_qb_overrides(day, overrides, games, qbr)
        inj = load_injuries(season, refresh=not args.no_refresh)
        preds0 = model.predict(day)
        for g in preds0.itertuples(index=False):
            ctx = decide.build_context(g, inj, SOURCES, model.pure.raw_coefs(), model.k_spread, overrides, {}, settings)
            missing[g.game_id] = [m for m in ctx.missing if not m.startswith("Weather forecast")]
        inputs_note = "QB overrides applied where valid; injury reports listed as missing inputs only"
    for n in notes:
        print(f"  ! {n}")
    reps, umeta = compute_uncertainty(train, settings, args.uncertainty)
    fc = forecast.forecast_slate(model, day, None, settings, reps, settings.uncertainty_level)
    clock.stamp("prediction_completed")
    timeline = clock.as_dict()
    version = track.model_version()
    umeta.update(model_version=version, data_time=_data_time(timeline))
    print(f"\n=== {season} Week {week} forecasts ===  model {version}  |  market input: nflverse consensus lines "
          "(untimed); no bookmaker requests\n")
    print(report.terminal_forecasts(fc, umeta))
    md = [f"# NFL {season} Week {week} - game forecasts", ""]
    if clock.simulated:
        md += ["> **SIMULATED RUN** (`--now`): nothing is recorded.", ""]
    md += [f"Market input: nflverse consensus lines (untimed); no bookmaker quotes were requested. "
           f"{inputs_note or 'Historical week: outcomes are shown for checking only; nothing is recorded.'}", "",
           report.forecasts_md(fc, umeta, missing)]
    if not live:
        lv = f"{round(settings.uncertainty_level * 100):d}"
        res = day.set_index("game_id")
        md += ["## Results (historical week: known after the fact, not used by the forecast)", "",
               f"| Game | Final (home - away) | Margin in {lv}% PI | Total | Total in {lv}% PI | Predicted winner won |",
               "|---|---|---|---|---|---|"]
        for _, r in fc.iterrows():
            x = res.loc[r["game_id"]]
            if pd.isna(x["result"]) or pd.isna(r["p_home"]):
                continue
            m_in = r[f"margin_lo_{lv}"] <= x["result"] <= r[f"margin_hi_{lv}"]
            t_in = (r[f"total_lo_{lv}"] <= x["total"] <= r[f"total_hi_{lv}"]) if pd.notna(r["total_mean"]) else None
            won = "tie" if x["result"] == 0 else ("yes" if (x["result"] > 0) == (r["winner"] == r["home_team"]) else "no")
            md.append(f"| {r['away_team']} @ {r['home_team']} | {x['result']:+.0f} | {'yes' if m_in else 'no'} | "
                      f"{x['total']:.0f} | {'n/a' if t_in is None else ('yes' if t_in else 'no')} | {won} |")
        md.append("")
    out = ROOT / "reports" / ("dev" if args.now or version.endswith("-modified") else "") \
        / f"{season}_week{week:02d}_forecast.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Report: {out.relative_to(ROOT)}")
    if live and not (clock.simulated or args.now or version.endswith("-modified") or version == "unknown"):
        run_id = timeline["prediction_completed_utc"].replace(":", "").replace("-", "") + "_" + version + "_fc"
        sid, d = store.save_snapshot(run_id, files={"sources.json": ROOT / "data" / "sources.json",
                                                    "qb_overrides.csv": ROOT / "qb_overrides.csv"},
                                     frames={"schedule_rows.csv": day, "game_forecasts.csv": fc},
                                     meta={"model_version": version, "settings": vars(settings), **timeline})
        g = store.record_game_forecasts(fc.assign(kickoff_utc=fc["kickoff_utc"].map(fmt)), {
            "run_id": run_id, "command": "forecast", "model_version": version, "snapshot_id": sid,
            "market_input": "nflverse consensus (untimed)",
            **{k: umeta[k] for k in ("method_version", "scheme", "seed", "train_hash", "status")}, **timeline})
        print(f"Recorded {len(g)} game forecasts to {store.GAME_FORECASTS.relative_to(ROOT)}; inputs in "
              f"{d.relative_to(ROOT)}")
    elif live:
        print("Not recorded: simulated time (--now) or uncommitted model code.")


def cmd_recommend(args):
    clock = runtime.Clock(parse_utc(args.now) if args.now else None)
    clock.stamp("run_started")
    games, feat, _, _, qbr = build(refresh=not args.no_refresh)
    today = pd.Timestamp.today().normalize()
    start = pd.Timestamp(args.date) if args.date else None
    if start is None:
        ahead = feat.loc[(feat["gameday"] >= today) & feat["result"].isna(), "gameday"]
        if ahead.empty:
            raise SystemExit("No upcoming games in the schedule.")
        start = ahead.min()
    end = start + pd.Timedelta(days=args.days)
    day = feat[(feat["gameday"] >= start) & (feat["gameday"] < end)]
    if day.empty:
        raise SystemExit(f"No games between {start.date()} and {(end - pd.Timedelta(days=1)).date()}.")
    live = start >= today
    settings = load_settings(min_edge=args.min_edge, max_odds_age_minutes=args.max_odds_age)
    model, coefs, preds, rows, contexts, notes, art = analyze(
        games, feat, qbr, day, start, live, settings, refresh=not args.no_refresh, clock=clock)
    for n in notes:
        print(f"  ! {n}")
    if rows.empty:
        raise SystemExit("No odds available for these games yet.")
    from nflmodel import diagnose
    rows["category"] = diagnose.categorize(rows, settings)
    from nflmodel import betrange
    reps, umeta = compute_uncertainty(art["train"], settings, args.uncertainty)
    rows = betrange.ev_uncertainty(rows, preds, reps, art.get("refs_by_game"), settings, settings.uncertainty_level)
    rows = betrange.apply_lower_bound_rule(rows, settings).assign(**_unc_fields(umeta))
    rows["category"] = diagnose.categorize(rows, settings)
    markets = set(args.markets.split(","))
    rows = rows[rows["market"].isin(markets)]
    show = rows if args.all else rows[rows["is_best_side"]]

    g = preds.set_index("game_id")
    head = ["Date", "Game", "Market", "Bet", "Book", "Odds", "Implied", "Raw mkt", "Final", "EV",
            f"EV {settings.uncertainty_level:.0%} range", "EV -0.5pt", "Kelly", "Stake", "Status"]
    align = "llllllrrrrrrrrl"
    graded = not live
    if graded:
        head += ["Result", "Units"]; align += "lr"
    out, total, rec = [], 0.0, []
    for _, r in show.sort_values(["decision", "ev"], ascending=[True, False]).iterrows():
        x = g.loc[r["game_id"]]
        line = [pd.Timestamp(x.gameday).strftime("%a %m/%d"), f"{x.away_team} @ {x.home_team}",
                report.MARKET[r["market"]], report._bet(r), str(r["book"]), f"{int(r['price']):+d}",
                report._pct(r["implied"]), report._pct(r["market_prob"]), report._pct(r["model_prob"]),
                f"{r['ev']:+.1%}",
                f"{r['ev_lo']:+.1%}..{r['ev_hi']:+.1%}" if pd.notna(r["ev_lo"]) else "n/a",
                f"{r['ev[fair 0.5 worse]']:+.1%}", f"{r['kelly']:.1%}",
                # historical replay grades every non-NO-BET side (closing consensus, see validate.py)
                f"{r['stake_units']:.2f}u" if r["decision"] == "BET" or (graded and r["decision"] != "NO BET")
                else "-", report.status_label(r)]
        if graded:
            res = grade_bet(r["market"], r["side"], r["point"], x.home_score, x.away_score) if pd.notna(x.home_score) else ""
            u = profit(res, r["price"]) * r["stake_units"] if res and r["decision"] != "NO BET" else np.nan
            line += [res, "" if np.isnan(u) else f"{u:+.2f}"]
            if not np.isnan(u):
                total += u; rec.append(res)
        out.append(line)
    span = start.strftime("%a %b %d, %Y") + ("" if args.days == 1 else
                                             f" - {(end - pd.Timedelta(days=1)).strftime('%a %b %d')}")
    print(f"\n{span}  |  {len(day)} games  |  "
          f"{'live odds' if live else 'historical closing lines, model fit on earlier games only'}  |  "
          f"flag: EV > {settings.min_edge:.1%}; stakes {settings.kelly_fraction:g}x Kelly capped at "
          f"{settings.max_stake_units:g}u; gap rule {settings.gap_points:g} pts\n")
    print(table(out, head, align))
    b = show[show["decision"] != "NO BET"]
    print(f"\n{len(b)} bet(s), {b['stake_units'].sum():.2f}u total stake ({settings.kelly_fraction:g}x Kelly, "
          f"max {settings.max_stake_units:g}u per bet). Decision reasons: `predict` report or the saved CSV.")
    if graded and rec:
        print(f"Result: {rec.count('W')}-{rec.count('L')}-{rec.count('P')}, {total:+.2f}u "
              "(one day is noise; see `validate` for the full record)")
    path = ROOT / "picks" / f"recommend_{start.date()}.csv"
    path.parent.mkdir(exist_ok=True)
    show.to_csv(path, index=False)
    print(f"Saved {path.relative_to(ROOT)}")
    print(f"EV range: {umeta['status']}, {umeta['replicates']} replicates, conditional on the market snapshot.")
    if live:
        record(rows, preds, art, settings, clock, args, games)


def cmd_validate(args):
    _, feat, _, _, _ = build(refresh=not args.no_refresh)
    last = int(feat.loc[feat["result"].notna(), "season"].max())
    seasons = list(range(args.start, last + 1))
    settings = load_settings(min_edge=args.min_edge)
    min_edge = settings.min_edge
    print(f"Settings: {settings.describe()}")
    print(f"Validating {seasons[0]}-{seasons[-1]} (each season predicted by a model fit on earlier ones) ...")
    preds, bets = validate.run(feat, seasons, settings)
    print("Replay at standard retail juice (4.76% overround, as -110/-110) ...")
    _, bets_retail = validate.run(feat, seasons, settings, bet_overround=0.0476)
    print("Ablation: same model without the QB-change feature ...")
    no_qb = [f for f in validate.FEATURES if f != "f_qb"]
    preds_nq, _ = validate.run(feat, seasons, settings, features=no_qb, with_bets=False)

    probs = validate.prob_table(preds)
    # ablation scored on exactly the same rows as the full model
    abl = preds.drop(columns=["p_model", "p_cover", "p_over"]).merge(
        preds_nq[["game_id", "p_model", "p_cover", "p_over"]], on="game_id")
    probs_nq = validate.prob_table(abl, n_boot=200)
    probs_nq = probs_nq[probs_nq["predictor"] == "model"].assign(predictor="model without QB feature")
    probs = pd.concat([probs, probs_nq]).sort_values(["target", "predictor"]).reset_index(drop=True)
    seas = validate.season_diffs(preds)
    cal = validate.calibration(preds)
    mae = validate.mae_table(preds)
    mae_nq = validate.mae_table(preds_nq)[["season", "MAE model own line"]].rename(
        columns={"MAE model own line": "MAE own line w/o QB"})
    mae = mae.merge(mae_nq, on="season")
    bt = validate.bet_table(bets)
    bs = validate.bet_seasons(bets).merge(validate.overround_by_season(feat), on="season", how="right").fillna(
        {"bets": 0, "flat_units": 0.0})
    bt_r = validate.bet_table(bets_retail)
    bs_r = validate.bet_seasons(bets_retail).rename(columns={"bets": "bets @4.76%", "flat_units": "units @4.76%",
                                                             "flat_roi": "roi @4.76%"})
    bs = bs.merge(bs_r, on="season", how="left")
    bs = bs[bs["season"] >= seasons[0]]

    pd.set_option("display.max_colwidth", 40)
    print("\nProbability quality on identical rows (lower is better; ECE = calibration error):")
    print(probs.round(5).to_string(index=False))
    print("\nModel minus market Brier by season (negative = model better):")
    print(seas.round(5).to_string(index=False))
    print("\nCalibration of win probabilities (same games):")
    print(cal.round(3).to_string(index=False))
    print("\nMargin error by season (points):")
    print(mae.round(2).to_string(index=False))
    print(f"\nHistorical replay at CLOSING consensus prices (EV > {min_edge:.1%}, robust to 0.5 pt, "
          f"{settings.gap_points:g}-pt gap rule;"
          " live-only rules NOT applied), one side per market:")
    print(bt.round(4).to_string(index=False))
    print("\nSame rules, every bet priced at standard retail juice (4.76% overround):")
    print(bt_r.round(4).to_string(index=False))
    print("\nBy season, with the median overround of the recorded consensus prices:")
    print(bs.round(4).to_string(index=False))

    fmt_b = {"flat ROI": "{:+.1%}", "flat units": "{:+.1f}", "flat max drawdown": "{:.1f}",
             "qtr-Kelly ROI": "{:+.1%}", "qtr-Kelly max drawdown": "{:.1f}"}
    md = [f"# Validation {seasons[0]}-{seasons[-1]}", "", validate.__doc__.strip(), "",
          f"Settings used: `{settings.describe()}`", "",
          "## Probability quality (identical rows for every predictor)", "",
          "`model minus market (Brier)`: negative means the model beat the closing market; the CI resamples "
          "whole games.", "", validate.to_markdown(probs), "",
          "## Model minus market Brier, by season", "", validate.to_markdown(seas), "",
          "## Calibration of win probabilities", "", validate.to_markdown(cal), "",
          "## Margin error by season", "", validate.to_markdown(mae), "",
          f"## Historical replay at closing consensus prices (staking: flat 1u, and {settings.kelly_fraction:g}x "
          f"Kelly capped at {settings.max_stake_units:g}u)", "",
          f"Rules applied: EV above {settings.min_edge:.1%}, robustness to a 0.5-pt error, "
          f"{settings.gap_points:g}-pt gap. Not applied: quote "
          "freshness, multi-book reference, starter availability, weather. CIs resample whole games, so a "
          "spread, moneyline and total on the same game are not treated as independent.", "",
          validate.to_markdown(bt, fmt_b), "",
          "### Same rules at standard retail juice (4.76% overround)", "",
          "The recorded consensus prices carry about 2.4% overround through 2022 and about 4.7% from 2023 "
          "(see the season table). Most bettors pay the latter. Here every consensus pair is re-priced "
          "proportionally at 4.76% (the -110/-110 margin), keeping its no-vig probabilities, and the decision "
          "rules are re-applied at those prices.", "",
          validate.to_markdown(bt_r, fmt_b), "", "### By season", "",
          validate.to_markdown(bs, {"flat_units": "{:+.1f}", "flat_roi": "{:+.1%}", "units @4.76%": "{:+.1f}",
                                    "roi @4.76%": "{:+.1%}", "spread_or": "{:.2%}", "ml_or": "{:.2%}",
                                    "total_or": "{:.2%}"})]
    from nflmodel import spreadcal
    print("Value of the model's edge (offset calibration c) per walk-forward season, game bootstrap ...")
    ct = spreadcal.c_table(feat, seasons, n=1000, seed=0)
    md += ["", "## Value of the model's edge: offset calibration c, per walk-forward season", "",
           "c is the change in log-odds per point of model edge (blend minus line) in the live probability "
           "sigmoid(logit p_market + c * edge). Each row is the model used for that test season (fit on earlier "
           "seasons only); the 95% CI resamples whole games of its inner out-of-sample rows (1000 resamples). "
           "c = 0 means the model's disagreement with the market adds nothing.", "",
           validate.to_markdown(ct, {"c": "{:+.4f}", "lo": "{:+.4f}", "hi": "{:+.4f}"}), ""]
    for mk in ("spread", "total", "ml"):
        x = ct[ct["market"] == mk]
        n0 = int(x["includes 0"].sum())
        md.append(f"* **{mk}**: the 95% CI includes 0 in {n0} of {len(x)} seasons"
                  + (" (every season): the model's edge is not distinguishable from no value." if n0 == len(x) else "."))
    out = ROOT / "reports" / "validation.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(md) + "\n")
    w = probs[probs["target"] == "winner"].set_index("predictor")
    allb = bt[bt["market"] == "all"].iloc[0]
    retail = bt_r[bt_r["market"] == "all"].iloc[0] if len(bt_r) and (bt_r["market"] == "all").any() else \
        {"bets": 0, "flat ROI": float("nan"), "flat ROI 95% (game-clustered)": "n/a"}
    summary = (f"Validation {seasons[0]}-{seasons[-1]} (out of sample, closing information set, "
               f"{int(w.loc['model', 'n'])} games scored identically): winner Brier model "
               f"{w.loc['model', 'brier']:.4f} vs closing market {w.loc['market no-vig (closing)', 'brier']:.4f}, "
               f"difference {w.loc['model minus market (Brier)', 'brier']:+.5f} "
               f"(95% CI {w.loc['model minus market (Brier)', 'ci95']}). Historical replay at closing consensus "
               f"prices (live-only rules not applied): {allb['bets']} bets on {allb['games']} games, flat ROI "
               f"{allb['flat ROI']:+.1%} ({allb['flat ROI 95% (game-clustered)']}, game-clustered), max drawdown "
               f"{allb['flat max drawdown']:.1f}u; at standard 4.76% juice: {retail['bets']} bets, flat ROI "
               f"{retail['flat ROI']:+.1%} ({retail['flat ROI 95% (game-clustered)']}). Full tables: reports/validation.md")
    (ROOT / "reports" / "validation_summary.md").write_text(summary + "\n")
    print(f"\n{summary}")


def cmd_ratings(args):
    _, _, table_, _, _ = build(refresh=not args.no_refresh)
    print("points_rating = points better than an average team on a neutral field\n")
    print(table_.round(3).to_string(index=False))


def cmd_collect(args):
    """Snapshot market and injury data for upcoming games, without the model.

    Run it on a schedule (e.g. hourly, and around kickoff - 60 minutes) to build the
    timestamped history that horizon-matched evaluation needs. Nothing is backfilled."""
    settings = load_settings(max_odds_age_minutes=args.max_odds_age)
    clock = runtime.Clock()
    now = clock.stamp("run_started")
    games = load_games(refresh=not args.no_refresh)
    games = games.assign(kickoff_utc=[_kick(d, t) for d, t in zip(games["gameday"], games["gametime"])])
    window = games[(games["kickoff_utc"] > now) & (games["kickoff_utc"] <= now + pd.Timedelta(days=args.days))]
    if window.empty:
        raise SystemExit(f"No games kicking off in the next {args.days} days.")
    kick = inputs.kickoff_map(window)
    books, consensus, notes = gather_offers(window, kick, settings)
    collected = clock.stamp("odds_collected")
    valid, rejected = validate_offers(books, kick, collected, settings)
    season = int(window["season"].iloc[0])
    inj = load_injuries(season, refresh=not args.no_refresh)
    clock.stamp("injuries_retrieved")
    weather, rej_wx = inputs.load_weather(window, settings, clock.stamp("inputs_read"))
    save_sources()
    run_utc = fmt(collected)
    run_id = "collect_" + run_utc.replace(":", "").replace("-", "")
    sid, d = store.save_snapshot(
        run_id,
        files={"sources.json": ROOT / "data" / "sources.json", "injuries.parquet": ROOT / "data" / f"injuries_{season}.parquet",
               "odds_manual.csv": ROOT / "odds_manual.csv", "weather_manual.csv": ROOT / "weather_manual.csv"},
        frames={"schedule_rows.csv": window, "offers_raw.csv": books, "offers_valid.csv": valid,
                "offers_rejected.csv": rejected, "consensus.csv": consensus, "inputs_rejected.csv": rej_wx,
                "weather_accepted.csv": pd.DataFrame(list(weather.values()))},
        meta={"settings": vars(settings), "notes": notes, **clock.as_dict()})
    store.append(store.COLLECTIONS, "collection", [{
        "run_id": run_id, "snapshot_id": sid, **clock.as_dict(), "games": int(len(window)),
        "valid_quotes": int(len(valid)), "rejected_quotes": int(len(rejected)),
        "books": int(valid["book"].nunique()) if len(valid) else 0, "injury_rows": int(len(inj))}],
        )
    n_wx = store.archive_weather(weather, run_id) if weather else 0
    for x in rej_wx.itertuples(index=False):
        notes.append(f"{x.file} row rejected ({x.game_id}): {x.reason}")
    for n in notes:
        print(f"  ! {n}")
    print(f"Weather: {len(weather)} valid forecast(s), {n_wx} newly archived, {len(rej_wx)} rejected")
    print(f"Collected {len(window)} games, {len(valid)} valid / {len(rejected)} rejected quotes, "
          f"{len(inj)} injury rows -> {d.relative_to(ROOT)}")
    _ol1_paper(window, valid, collected, settings, args, run_id, sid)


def _ol1_paper(window, valid, now, settings, args, run_id: str, sid: str) -> None:
    """OL1-paper (docs/EXPERIMENTS.md): record |own line - multi-book reference| >= 4 in the early window.
    Separate from live decisions; recorded only from committed code with live quotes."""
    from nflmodel import paper
    lead = (window["kickoff_utc"] - now).dt.total_seconds() / 3600
    early = window[(lead >= settings.early_horizon_min_hours) & (lead <= settings.early_horizon_max_hours)]
    if early.empty:
        print("OL1-paper: no game in the early window (84-168 h before kickoff) this run")
        return
    if valid.empty:
        print(f"OL1-paper: {len(early)} game(s) in the early window, but no validated bookmaker quotes "
              "(live feed not configured or no books); nothing recorded")
        return
    version = track.model_version()
    if version.endswith("-modified") or version == "unknown":
        print("OL1-paper: not recorded (uncommitted model code)")
        return
    _, feat, _, _, _ = build(refresh=False)    # collect already refreshed the schedule and results
    train = feat[feat["result"].notna() & (feat["gameday"] < early["gameday"].min())
                 & (feat["season"] > FIRST_PBP_SEASON)]
    model = fit(train)
    rows = feat[feat["game_id"].isin(early["game_id"])].drop(columns=["kickoff_utc"], errors="ignore").merge(
        early[["game_id", "kickoff_utc"]], on="game_id")
    cands, notes = paper.candidates(model.predict(rows), valid, now, settings)
    for n in notes:
        print(f"  OL1-paper: {n}")
    recs = paper.record(cands, {"run_id": run_id, "snapshot_id": sid, "model_version": version,
                                "issued_utc": fmt(now), "horizon_tag": "early", "gap_threshold": paper.GAP})
    print(f"OL1-paper: {len(early)} game(s) in the early window, {len(recs)} recorded to "
          f"{paper.STORE.name} (|own line - reference| >= {paper.GAP:g})")


def cmd_experiment(args):
    from nflmodel import availability, experiment
    version = track.model_version()
    if version.endswith("-modified") or version == "unknown":
        raise SystemExit("Experiments are recorded against a commit; commit your changes first.")
    _, feat, _, _, _ = build(refresh=not args.no_refresh)
    last = int(feat.loc[feat["result"].notna(), "season"].max())
    if args.group in experiment.ALT_GROUPS:
        return _alt_experiment(args, experiment, version, last)
    if args.group in ("G3", "G4"):
        print("Building snap-count availability / OL continuity table ...")
        tbl = availability.team_game_table(list(range(availability.FIRST_SEASON, last + 1)))
        feat = availability.add_features(feat, tbl)
    print(f"Running {args.group} on {'HOLDOUT' if args.holdout else 'development'} seasons ...")
    rec = experiment.run(feat, args.group, args.holdout, last, version)
    print(f"\n{rec['group']} ({rec['period']}, seasons {rec['seasons'][0]}-{rec['seasons'][-1]}): {rec['verdict']}")
    for t in ("winner", "home covers", "over hits"):
        x = rec["results"][t]
        print(f"  {t:12s} n={x['n']}  log loss {x['logloss_base']:.5f} -> {x['logloss_exp']:.5f}  "
              f"diff {x['d_logloss']:+.5f} (95% CI {x['ci_lo']:+.5f} to {x['ci_hi']:+.5f})  "
              f"improved {x['seasons_improved']}/{x['seasons']} seasons")
    m = rec["results"]["own_line_mae"]
    print(f"  own-line MAE margin {m['margin_base']:.3f} -> {m['margin_exp']:.3f}, "
          f"total {m['total_base']:.3f} -> {m['total_exp']:.3f}")


def _alt_experiment(args, experiment, version: str, last: int) -> None:
    """G5 / G6: arms that rebuild the ratings with different parameters (docs/EXPERIMENTS.md)."""
    from nflmodel.ratings import PARAMS
    cache: dict = {}

    def feats(params: dict):
        key = tuple(sorted(params.items()))
        if key not in cache:
            cache[key] = build(refresh=False, params=params)[1]
        return cache[key]
    base = dict(PARAMS)
    if args.group == "G5":
        if (ROOT / "data" / "preseason_win_totals.csv").exists():
            print("data/preseason_win_totals.csv found: G5a is pre-registered but run separately; running G5b only.")
        exp_params, details = {**base, **experiment.G5_PARAMS}, {"variant": "G5b", "params": experiment.G5_PARAMS}
    else:
        if args.holdout:
            done = [r for r in experiment.history("G6") if r["period"] == "development" and r["passed"]]
            if not done:
                raise SystemExit("G6 has not passed the development criteria; holdout not allowed")
            exp_params = done[-1]["details"]["best_params"]
            details = {"best_params": exp_params}
        else:
            print("G6 search: current values, 12 one-at-a-time moves, then the combined improving moves ...")
            exp_params, tried = experiment.g6_search(feats, base, version)
            for r in tried:
                print(f"  {r['config']:45s} own-line MAE {r['own_line_mae_margin']:.4f} / total "
                      f"{r['own_line_mae_total']:.4f}; home-covers log loss {r['logloss_home covers']:.5f}")
            details = {"best_params": exp_params,
                       "changed": {k: v for k, v in exp_params.items() if base.get(k) != v}}
    print(f"Running {args.group} on {'HOLDOUT' if args.holdout else 'development'} seasons "
          f"(changed: {({k: v for k, v in exp_params.items() if base.get(k) != v})}) ...")
    rec = experiment.run_alt(feats(base), feats(exp_params), args.group, args.holdout, last, version, details)
    print(f"\n{rec['group']} ({rec['period']}, seasons {rec['seasons'][0]}-{rec['seasons'][-1]}): {rec['verdict']}")
    for t in ("winner", "home covers", "over hits"):
        x = rec["results"][t]
        print(f"  {t:12s} n={x['n']}  log loss {x['logloss_base']:.5f} -> {x['logloss_exp']:.5f}  "
              f"diff {x['d_logloss']:+.5f} (95% CI {x['ci_lo']:+.5f} to {x['ci_hi']:+.5f})  "
              f"improved {x['seasons_improved']}/{x['seasons']} seasons")
    m = rec["results"]["own_line_mae"]
    print(f"  own-line MAE margin {m['margin_base']:.3f} -> {m['margin_exp']:.3f}, "
          f"total {m['total_base']:.3f} -> {m['total_exp']:.3f}")


def cmd_compare_models(args):
    """Legacy vs model vs market-only probabilities on development seasons (docs/EXPERIMENTS.md, CAL)."""
    from nflmodel import modes
    version = track.model_version()
    if version.endswith("-modified") or version == "unknown":
        raise SystemExit("Comparisons are recorded against a commit; commit your changes first.")
    _, feat, _, _, _ = build(refresh=not args.no_refresh)
    print("Comparing probability models on development seasons 2015-2021 (3 arms x 2 price sets) ...")
    rec = modes.run(feat, version, load_settings())
    md = modes.to_markdown(rec)
    out = ROOT / "reports" / "probability_models.md"
    out.write_text("# Probability model comparison (development seasons)\n\n" + md + "\n")
    print(md)
    print(f"\nRecorded in logs/experiments.jsonl; report {out.relative_to(ROOT)}")


STRESS_SHOCKS = {"tau_team_margin": 2.0, "tau_season_hfa": 1.0, "tau_team_total": 2.0, "tau_season_total": 2.0}


def _require_commit() -> str:
    version = track.model_version()
    if version.endswith("-modified") or version == "unknown":
        raise SystemExit("Evaluations are recorded against a commit; commit your changes first.")
    return version


def cmd_simulate_intervals(args):
    """Known-truth simulation that selects the bootstrap block scheme (docs/UNCERTAINTY.md)."""
    from nflmodel import fcvalidate as fv, uncertainty as unc
    version = _require_commit()
    settings = load_settings()
    _, feat, _, _, _ = build(refresh=not args.no_refresh)
    workers = args.workers or unc.default_workers()
    print(f"Simulation: {args.sims} simulated histories x {args.replicates} replicates x {len(unc.SCHEMES)} schemes, "
          f"{workers} worker(s) ...", flush=True)
    a = fv.simulate(feat, (2011, 2020), 2021, R=args.sims, B=args.replicates, seed=settings.uncertainty_seed,
                    workers=workers)
    chosen = fv.select_scheme(a["table"])
    runs = [("Scenario A: dependence estimated from real residuals (used for selection)", a)]
    if not args.no_stress:
        print("Sensitivity scenario with larger, fixed shocks ...", flush=True)
        b = fv.simulate(feat, (2011, 2020), 2021, R=args.sims, B=args.replicates, seed=settings.uncertainty_seed + 1,
                        workers=workers, shocks_override=STRESS_SHOCKS)
        runs.append(("Scenario B (sensitivity only, not used for selection): larger fixed shocks", b))
    md = fv.simulation_md(runs, chosen)
    out = ROOT / "reports" / "uncertainty_simulation.md"
    out.write_text(md + "\n", encoding="utf-8")
    for name, r in runs:
        fv.record({"period": "development-simulation", "seasons": [2011, 2021], "model_version": version,
                   "passed": None, "verdict": f"selected {chosen[0]}: {chosen[1]}" if r is a else "sensitivity",
                   "scenario": name, "R": r["R"], "B": r["B"], "seed": r["seed"],
                   "shocks": {k: v for k, v in r["shocks"].items()},
                   "table": r["table"].round(4).to_dict("records")})
    print(md)
    print(f"\nReport {out.relative_to(ROOT)}; recorded in logs/experiments.jsonl")


def cmd_validate_forecasts(args):
    """Out-of-sample evaluation of forecasts and intervals (development seasons; --holdout once)."""
    from nflmodel import fcvalidate as fv, uncertainty as unc
    version = _require_commit()
    settings = load_settings()
    _, feat, _, _, _ = build(refresh=not args.no_refresh)
    last = int(feat.loc[feat["result"].notna(), "season"].max())
    if args.holdout:
        done = [r for r in fv.past_records("holdout")
                if r.get("method") == unc.METHOD_VERSION and r.get("scheme") == settings.uncertainty_scheme]
        if done:
            raise SystemExit("This method and scheme were already evaluated on the holdout; the protocol allows one run.")
        seasons, period = list(range(2022, last + 1)), "holdout"
    else:
        seasons, period = list(range(2015, 2022)), "development"
    B = args.replicates if args.replicates is not None else settings.uncertainty_replicates
    workers = args.workers or unc.default_workers()
    print(f"Forecast validation, {period} seasons {seasons[0]}-{seasons[-1]}, {B} replicates, scheme "
          f"{settings.uncertainty_scheme}, {workers} worker(s) ...", flush=True)
    res = fv.evaluate(feat, seasons, settings, B=B, workers=workers)
    md = fv.validation_md(res, settings, period)
    out = ROOT / "reports" / f"forecast_validation_{'holdout' if args.holdout else 'dev'}.md"
    out.write_text(md + "\n", encoding="utf-8")
    fv.record(fv.summary_record(res, settings, period, version))
    print(md)
    print(f"\nReport {out.relative_to(ROOT)}; recorded in logs/experiments.jsonl")


HIST_LINES_HELP = """Opening lines are not in nflverse games.csv. Supply a historical open/close file:
  * Download the NFL historical results & odds spreadsheet from aussportsbetting.com
    (Data -> Historical NFL Results and Odds Data; file nfl.xlsx).
  * Save it as data/historical_lines.xlsx (needs `pip install openpyxl`) or export the sheet to
    data/historical_lines.csv.
  * Needed columns (names are matched loosely; see nflmodel/histlines.py ROLES): game date,
    home team, away team, home line OPEN and CLOSE; optional: home/away line odds open and close,
    total open/close. If the names differ, write data/historical_lines.mapping.json as
    {"date": "...", "home_team": "...", "away_team": "...", "home_line_open": "...", "home_line_close": "..."}.
"""


def cmd_clv_backtest(args):
    """Opening-line backtest: does the close move toward the model, and does betting the open earn CLV?"""
    from nflmodel import clv, histlines
    from nflmodel.validate import to_markdown
    path = histlines.find_file()
    if path is None:
        print("No data/historical_lines.* found: nothing to backtest.\n")
        print(HIST_LINES_HELP)
        return
    games, feat, _, _, _ = build(refresh=not args.no_refresh)
    lines, rep = histlines.load(path, games)
    a, b = (int(x) for x in args.seasons.split("-"))
    seasons = list(range(a, b + 1))
    settings = load_settings(min_edge=args.min_edge)
    rows = clv.game_rows(feat, lines, seasons, settings)
    if rows.empty:
        raise SystemExit(f"No matched games with open and close lines in {args.seasons}.")
    lm, bt = clv.line_move(rows), clv.bets(rows, settings.min_edge)
    bs = clv.bet_summary(bt)
    md = [f"# Opening lines and closing-line value ({args.seasons})", "", clv.__doc__.strip(), "",
          "## Data", "", f"File `{rep['file']}`: {rep['rows']} rows, {rep['matched']} matched to schedule games "
          f"({rep['swapped']} with home/away swapped), {len(rep['unmatched'])} unmatched. Sign convention: "
          f"{rep['sign_convention']}. Median |file close - nflverse close|: {rep['median |close - nflverse close|']}.",
          "", f"Column mapping: `{rep['mapping']}`", "",
          f"Games used: {len(rows)}; opening line odds from the file for {int(rows['odds_from_file'].sum())} "
          "(otherwise -110/-110).", "",
          "## 1. Does the line move toward the model?", "", to_markdown(lm), "",
          f"## 2. Bet at the open when EV > {settings.min_edge:.0%} (probability_model `{settings.probability_model}`)",
          "", to_markdown(bs), ""]
    if rep["unmatched"]:
        md += ["## Unmatched rows (first 50)", "", to_markdown(pd.DataFrame(rep["unmatched"][:50])), ""]
    out = ROOT / "reports" / "clv_backtest.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nReport {out.relative_to(ROOT)}")


def cmd_open_line(args):
    """OL1 (docs/EXPERIMENTS.md): bet the opening spread toward the model. Historical only."""
    import hashlib
    from nflmodel import experiment, histlines, openline as ol
    from nflmodel.validate import to_markdown
    version = _require_commit()
    path = histlines.find_file()
    if path is None:
        print(HIST_LINES_HELP)
        return
    games, feat, _, _, _ = build(refresh=not args.no_refresh)
    lines, rep = histlines.load(path, games)
    last = int(feat.loc[feat["result"].notna(), "season"].max())
    past = [r for r in experiment.history() if r.get("group") == "OL1"]
    if args.holdout:
        if any(r["period"] == "holdout" for r in past):
            raise SystemExit("OL1 was already evaluated on the holdout; the protocol allows one run.")
        dev = [r for r in past if r["period"] == "development" and r["passed"]]
        if not dev:
            raise SystemExit("OL1 has not passed the development criteria; holdout not allowed.")
        T, seasons, period = float(dev[-1]["threshold"]), list(range(ol.HOLDOUT_FIRST, last + 1)), "holdout"
    else:
        T, seasons, period = None, ol.DEV, "development"
    rows, models = ol.season_rows(feat, lines, list(range(2014, seasons[-1] + 1)))
    moves = ol.move_params(rows, seasons)
    test = rows[rows["season"].isin(seasons)]
    by_T = {th: ol.summarize(ol.bets(test, th, moves, models)) for th in ol.THRESHOLDS}
    if T is None:
        T = ol.choose_threshold(by_T)
    if T is None:
        raise SystemExit("no threshold has the minimum number of bets")
    b = ol.bets(test, T, moves, models)
    s = by_T[T]
    if period == "development":
        passed = bool(s["roi_110_lo"] > 0)
        verdict = (f"T={T:g}: ROI at -110 {s['roi_110']:+.1%} (95% CI {s['roi_110_lo']:+.1%} to "
                   f"{s['roi_110_hi']:+.1%}) - " + ("PASSES (CI above 0)" if passed else "fails (CI includes 0)"))
    else:
        passed = bool(s["roi_110"] > 0)
        verdict = (f"T={T:g}: holdout ROI at -110 {s['roi_110']:+.1%} (95% CI {s['roi_110_lo']:+.1%} to "
                   f"{s['roi_110_hi']:+.1%}) - " + ("confirms" if passed else "does not confirm"))
    tab = pd.DataFrame([{"T": th, **{k: v.get(k) for k in ("bets", "W", "L", "P", "cover", "cover_lo", "cover_hi",
                                                              "pred_cover", "roi_110", "roi_110_lo", "roi_110_hi",
                                                              "roi_105", "roi_105_lo", "roi_105_hi", "roi_open",
                                                              "clv_points", "clv_points_lo", "clv_points_hi",
                                                              "mean_exp_move")}}
                        for th, v in by_T.items()])
    brk = ol.breakdown(b)
    pct = {c: "{:.1%}" for c in ("cover", "cover_lo", "cover_hi", "pred_cover")}
    pct.update({c: "{:+.1%}" for c in ("roi_110", "roi_110_lo", "roi_110_hi", "roi_105", "roi_105_lo", "roi_105_hi",
                                         "roi_open")})
    pct.update({c: "{:+.2f}" for c in ("clv_points", "clv_points_lo", "clv_points_hi", "mean_exp_move")})
    md = [f"# OL1: bet the opening spread toward the model ({period}, seasons {seasons[0]}-{seasons[-1]})", "",
          f"Protocol: docs/EXPERIMENTS.md, section OL1. Model `{version}`. **Historical only: nothing changes live "
          "predictions or decisions.**", "", f"> **Timing flag.** {ol.OPEN_TIMING_FLAG}", "",
          f"Data: `{rep['file']}`, {rep['matched']} of {rep['rows']} rows matched; games with an opening line in "
          f"these seasons: {len(test)}. Expected move a + b*g fit on earlier seasons only: "
          + ", ".join(f"{k}: a={a:+.2f}, b={bb:.3f}" for k, (a, bb) in sorted(moves.items())) + ".", "",
          "## Thresholds (|own line - open| >= T); break-even 52.4% at -110, 51.2% at -105", "",
          to_markdown(tab, pct), "",
          f"**{'Chosen' if period == 'development' else 'Pre-chosen'} T = {T:g}.** {verdict}.", "",
          f"## Breakdown at T = {T:g} (descriptive)", "",
          "`pred_cover` = mean predicted P(cover | no push) from the expected move through the key-number margin "
          "distribution (expected close treated as fair); `cover` = actual.", "",
          to_markdown(brk, pct), ""]
    out = ROOT / "reports" / f"open_line_experiment_{'holdout' if args.holdout else 'dev'}.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    store.append(experiment.LOG, "experiment", [{
        "group": "OL1", "period": period, "seasons": seasons, "threshold": T, "passed": passed,
        "verdict": verdict, "by_threshold": {str(k): v for k, v in by_T.items()},
        "breakdown": brk.to_dict("records"), "moves": {str(k): list(v) for k, v in moves.items()},
        "timing_flag": ol.OPEN_TIMING_FLAG, "model_version": version,
        "protocol_sha256": hashlib.sha256(experiment.PROTOCOL.read_bytes()).hexdigest()}])
    print("\n".join(md))
    print(f"\nReport {out.relative_to(ROOT)}; recorded in logs/experiments.jsonl")


def cmd_quota(args):
    """Odds API credits (from the free /sports endpoint, which costs no credits) and the monthly
    usage of a collect schedule. Writes nothing and installs nothing."""
    from nflmodel import apikey, quota
    settings = load_settings()
    per_run = 3 * len(settings.odds_api_regions.split(","))
    status = quota.remaining(apikey.get()) if apikey.get() else None
    print(quota.report(status, per_run, args.every_hours, args.gameday_hourly))


def cmd_check_live(args):
    """Diagnose the live bookmaker feed. Prints statistics only; writes nothing."""
    from nflmodel import apikey, livecheck
    from nflmodel.odds import fetch_odds_api
    settings = load_settings(max_odds_age_minutes=args.max_odds_age)
    ok, desc = livecheck.key_status()
    print(desc)
    if not ok:
        print("\nLive feed: NOT AVAILABLE. No quotes were fetched or invented; nflverse consensus lines are not a "
              "live feed.\n")
        print(livecheck.SETUP)
        return
    clock = runtime.Clock()
    clock.stamp("run_started")
    games = load_games(refresh=not args.no_refresh)
    games = games.assign(kickoff_utc=[_kick(d, t) for d, t in zip(games["gameday"], games["gametime"])])
    now = clock.now()
    window = games[(games["kickoff_utc"] > now) & (games["kickoff_utc"] <= now + pd.Timedelta(days=args.days))]
    if window.empty:
        raise SystemExit(f"No games kicking off in the next {args.days} days to check against.")
    kick = inputs.kickoff_map(window)
    regions = settings.odds_api_regions
    print(f"Requesting odds once for {len(window)} games in the next {args.days:g} days "
          f"(regions {regions}: {3 * len(regions.split(','))} credits) ...")
    try:
        books = fetch_odds_api(window, kick, apikey.get(), regions)
    except Exception as exc:  # noqa: BLE001 - report any transport/API failure without the key
        print(f"\nLive feed: FAILED. {livecheck.describe_failure(exc)}")
        return
    collected = clock.stamp("odds_collected")
    valid, rejected = validate_offers(books, kick, collected, settings)
    summary = livecheck.summarize(valid, rejected, kick, collected, settings.min_reference_books)
    print("\nLive feed: " + ("WORKING" if summary["valid_quotes"] else "REACHABLE BUT NO VALID QUOTES"))
    print(livecheck.format_summary(summary, settings.min_reference_books))
    from nflmodel.config import actionable_set
    mine = actionable_set(settings)
    print("\nActionable books: " + (", ".join(sorted(mine)) + " (all others are reference-only)" if mine else
                                   "not configured (actionable_books in settings.toml); all books treated as actionable"))
    cmp_ = livecheck.compare_books(valid, mine)
    if len(cmp_):
        cmp_.to_csv(ROOT / "data" / "book_comparison.csv", index=False)
        print(table([[r.game_id, r.market, r.side, str(r.books), r.lines, r.best, r.worst]
                     for r in cmp_.itertuples(index=False)],
                    ["Game", "Market", "Side", "Books", "Lines", "Best (actionable)", "Worst"], "lllrlll"))
        print("Every quote with its book: data/book_comparison.csv")
    if livecheck.quota_line(SOURCES):
        print(livecheck.quota_line(SOURCES))


def cmd_templates(args):
    _, feat, _, current, _ = build(refresh=not args.no_refresh)
    season = args.season or current
    upcoming = feat[(feat["season"] == season) & feat["result"].isna()]
    week = args.week or int(upcoming["week"].min())
    day = feat[(feat["season"] == season) & (feat["week"] == week)]
    for p in inputs.write_templates(day, ROOT / "templates"):
        print(f"wrote {p.relative_to(ROOT)}")
    print("Copy the rows you need into odds_manual.csv / qb_overrides.csv / weather_manual.csv.")


def _slate_from_args(args, games):
    """Explicit evaluation slate from --season/--week(s) or --from/--to."""
    if args.date_from or args.date_to:
        season = args.season
        desc = f"{args.date_from or '...'} to {args.date_to or '...'}" + (f", season {season}" if season else "")
        return track.define_slate(games, season=season, date_from=args.date_from, date_to=args.date_to), desc
    season = args.season or int(games.loc[games["result"].notna(), "season"].max())
    weeks = None
    if args.weeks:
        a, _, b = args.weeks.partition("-")
        weeks = (int(a), int(b or a))
    desc = f"season {season}" + (f", weeks {weeks[0]}-{weeks[1]}" if weeks else ", all weeks")
    return track.define_slate(games, season=season, weeks=weeks), desc


def cmd_grade(args):
    games = load_games(refresh=not args.no_refresh)
    settings = load_settings()
    for path in (store.FORECASTS, store.LEDGER):
        ok, msg = store.verify(path)
        print(f"{path.relative_to(ROOT)}: {msg}")
        if not ok:
            raise SystemExit("integrity check failed; not grading")
    slate, desc = _slate_from_args(args, games)
    markets = tuple(args.markets.split(","))
    now = parse_utc(args.now) if args.now else now_utc()
    g = track.grade_all(games, settings, slate=slate, now=now, markets=markets)
    track.report(g, settings, f"{desc}; markets {','.join(markets)}")
    from nflmodel import closing
    refs = closing.last_references(closing.snapshot_quotes(), closing.kickoff_map(games), settings.min_reference_books)
    print("\n4) CLOSING-LINE VALUE vs the last valid pre-kickoff reference in snapshots "
          f"({len(refs)} game/market references; median of >= {settings.min_reference_books} books)")
    fc_all = store.forecasts_frame()
    if len(fc_all):
        fc_all = fc_all[fc_all["game_id"].isin(slate["game_id"]) & fc_all["market"].isin(markets)]
    for which, label in (("kickoff", f"kickoff - {settings.horizon_minutes:g} min"), ("early", "early horizon")):
        sel, _ = track.at_horizon(fc_all, settings, which) if len(fc_all) else (pd.DataFrame(), None)
        if sel is None or sel.empty:
            print(f"   forecasts at {label}: none selected")
            continue
        best = sel[sel["is_best_side"].astype(bool)] if "is_best_side" in sel else sel
        c = closing.clv(best, refs)
        g[f"clv_{which}"] = c
        print(f"   forecasts at {label} (best side per market):")
        print("   " + closing.summary(c).round(4).to_string(index=False).replace("\n", "\n   "))
    led = g.get("ledger")
    if led is not None and len(led):
        fh = store.forecasts_frame()
        mp = fh[["hash", "market_prob"]] if len(fh) else pd.DataFrame(columns=["hash", "market_prob"])
        led_ = led.drop(columns=["market_prob"], errors="ignore").merge(
            mp.rename(columns={"hash": "forecast_hash"}), on="forecast_hash", how="left")
        c = closing.clv(led_, refs)
        g["clv_ledger"] = c
        print("   wagers (ledger):")
        print("   " + closing.summary(c).round(4).to_string(index=False).replace("\n", "\n   "))
    if refs.empty:
        print("   no snapshot has two-sided quotes from enough books before kickoff yet: run `collect` on a schedule")
    from nflmodel import paper
    pf = paper.frame()
    print("\n5) OL1-PAPER (prospective, no stakes; earliest forecast per game; docs/EXPERIMENTS.md OL1-paper)")
    if pf.empty:
        print("   no OL1-paper forecasts recorded yet")
    else:
        pg = paper.graded(pf, refs, games)
        g["ol1_paper"] = pg
        s = paper.summary(pg)
        print(f"   {s['recorded_games']} game(s) with a forecast; {s['graded_with_clv']} graded on CLV")
        if s["graded_with_clv"]:
            print(f"   mean CLV, no-vig probability {s['mean_clv_prob']:+.4f} (95% CI {s['clv_prob_lo']:+.4f} to "
                  f"{s['clv_prob_hi']:+.4f}); points {s['mean_clv_points']:+.2f} ({s['clv_points_lo']:+.2f} to "
                  f"{s['clv_points_hi']:+.2f})")
            print(f"   settled {s['settled']}: {s['record']}, ROI at the recorded price {s['roi_at_recorded_price']:+.1%}")
        print(f"   status: {s['decision']}")
    for name, df in g.items():
        df.to_csv(ROOT / "logs" / f"graded_{name}.csv", index=False)


def cmd_coverage(args):
    """Coverage of the forecast history against an explicit slate (writes nothing)."""
    games = load_games(refresh=not args.no_refresh)
    settings = load_settings()
    ok, msg = store.verify(store.FORECASTS)
    print(f"{store.FORECASTS.relative_to(ROOT)}: {msg}")
    if not ok:
        raise SystemExit("integrity check failed")
    slate, desc = _slate_from_args(args, games)
    markets = tuple(args.markets.split(","))
    now = parse_utc(args.now) if args.now else now_utc()
    games_cov, mk, _ = track.slate_coverage(slate, store.forecasts_frame(), settings, now, markets)
    track.print_coverage(f"{desc}; markets {','.join(markets)}", games_cov, mk, settings)
    if args.list:
        print(games_cov.to_string(index=False))


def cmd_place(args):
    rec = store.place_bet(args.forecast, args.stake, placed_utc=args.placed_utc, price=args.price,
                          point=args.point, book=args.book, note=args.note or "")
    d = rec["data"]
    print(f"Recorded bet {d['bet_id']}: {d['game_id']} {d['market']} {d['team']} "
          f"{'' if d['point'] is None else d['point']} {d['price']:+.0f} @ {d['book']}, {d['stake_units']}u "
          f"(forecast said {d['forecast_decision']} at {d['forecast_price']:+.0f})")


def cmd_void(args):
    store.void_bet(args.bet_id, args.reason)
    print(f"Voided {args.bet_id}")


def cmd_verify_log(args):
    bad = False
    from nflmodel import experiment
    from nflmodel import paper
    from polymarket import paper as pm_paper
    from polymarket import record as pm_record
    for path in (store.FORECASTS, store.GAME_FORECASTS, store.LEDGER, store.COLLECTIONS, experiment.LOG,
                 store.WEATHER_ARCHIVE, paper.STORE, pm_paper.STORE, pm_record.STORE):
        ok, msg = store.verify(path)
        bad |= not ok
        print(f"{path.relative_to(ROOT)}: {'OK' if ok else 'FAILED'} - {msg}")
    ok, msg = pm_record.verify_files()
    bad |= not ok
    print(f"{pm_record.TICKS.relative_to(ROOT)}/ (files in {pm_record.STORE.name}): {'OK' if ok else 'FAILED'} - {msg}")
    if bad:
        raise SystemExit(1)


def main():
    import sys
    for s in (sys.stdout, sys.stderr):   # tables use box-drawing characters; Windows pipes default to cp1252
        if (getattr(s, "encoding", "") or "").lower().replace("-", "") != "utf8":
            try:
                s.reconfigure(encoding="utf-8")
            except Exception:
                pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict"); p.add_argument("--week", type=int); p.add_argument("--season", type=int)
    fo = sub.add_parser("forecast", help="game forecasts only (nflverse consensus lines; no odds requests)")
    fo.add_argument("--week", type=int); fo.add_argument("--season", type=int)
    r = sub.add_parser("recommend", help="decision table for a game day, live or historical")
    r.add_argument("--date", help="YYYY-MM-DD (default: next game day)")
    r.add_argument("--days", type=int, default=1, help="number of days from --date (default 1)")
    r.add_argument("--markets", default="spread,ml,total", help="comma list of spread,ml,total")
    r.add_argument("--all", action="store_true", help="show both sides of every market")
    v = sub.add_parser("validate"); v.add_argument("--from", dest="start", type=int, default=2015)
    sub.add_parser("ratings")
    gr = sub.add_parser("grade", help="forecasts on an explicit slate, recommendations, wagers")
    cv = sub.add_parser("coverage", help="forecast coverage of an explicit slate (writes nothing)")
    cv.add_argument("--list", action="store_true", help="print every game's status")
    for x in (gr, cv):
        x.add_argument("--season", type=int, help="default: latest season with results")
        x.add_argument("--weeks", help="week or range, e.g. 5 or 5-8 (default: all weeks)")
        x.add_argument("--from", dest="date_from", help="first game date YYYY-MM-DD (instead of weeks)")
        x.add_argument("--to", dest="date_to", help="last game date YYYY-MM-DD")
        x.add_argument("--markets", default="spread,ml,total", help="comma list of spread,ml,total")
    pl = sub.add_parser("place", help="record a wager you actually placed")
    pl.add_argument("--forecast", required=True, help="forecast id (hash prefix) printed by predict")
    pl.add_argument("--stake", type=float, required=True, help="units staked")
    pl.add_argument("--price", type=float, help="price you got, if different from the forecast")
    pl.add_argument("--point", type=float, help="line you got, if different")
    pl.add_argument("--book"); pl.add_argument("--note")
    pl.add_argument("--placed-utc", help="when you placed it (ISO-8601 UTC); default now")
    vo = sub.add_parser("void", help="void a recorded wager (e.g. cancelled by the book)")
    vo.add_argument("--bet-id", required=True); vo.add_argument("--reason", required=True)
    sub.add_parser("verify-log", help="check the forecast history and ledger hash chains")
    sub.add_parser("compare-models", help="legacy vs model vs market-only probabilities (dev seasons)")
    ex = sub.add_parser("experiment", help="ablate one feature group (docs/EXPERIMENTS.md)")
    ex.add_argument("--group", required=True, choices=["G1", "G2", "G3", "G4", "G5", "G6"])
    ex.add_argument("--holdout", action="store_true", help="the one-time holdout evaluation (2022+)")
    ck = sub.add_parser("check-live", help="check the live bookmaker feed (never shows the key; writes nothing)")
    ck.add_argument("--days", type=float, default=7, help="games kicking off within this many days")
    co = sub.add_parser("collect", help="snapshot odds + injury data for upcoming games (no model)")
    co.add_argument("--days", type=float, default=7, help="games kicking off within this many days")
    si = sub.add_parser("simulate-intervals", help="known-truth simulation selecting the bootstrap scheme")
    si.add_argument("--sims", type=int, default=60, help="simulated histories (default 60)")
    si.add_argument("--replicates", type=int, default=50, help="bootstrap replicates per scheme (default 50)")
    si.add_argument("--workers", type=int, default=0, help="parallel processes (default: automatic)")
    si.add_argument("--no-stress", action="store_true", help="skip the larger-shock sensitivity scenario")
    vf = sub.add_parser("validate-forecasts", help="out-of-sample forecast and interval evaluation")
    vf.add_argument("--holdout", action="store_true", help="the one-time holdout evaluation (2022+)")
    vf.add_argument("--replicates", type=int, help="bootstrap replicates (default: uncertainty_replicates)")
    vf.add_argument("--workers", type=int, default=0, help="parallel processes (default: automatic)")
    qp = sub.add_parser("quota", help="Odds API credits left (no credits spent) and a collect schedule's monthly usage")
    qp.add_argument("--every-hours", type=float, default=4.0, help="collect interval, Sunday night to kickoff")
    qp.add_argument("--gameday-hourly", action="store_true", help="plus hourly runs on game days 08:00-20:00 ET")
    olp = sub.add_parser("open-line", help="OL1: bet the opening spread toward the model (historical experiment)")
    olp.add_argument("--holdout", action="store_true", help="the one-time holdout run (only after a dev pass)")
    cb = sub.add_parser("clv-backtest", help="opening-line / closing-line-value backtest (needs data/historical_lines.*)")
    cb.add_argument("--seasons", default="2015-2021", help="test seasons, e.g. 2015-2021 (default: development)")
    t = sub.add_parser("templates", help="write input templates (game_id, kickoff_utc) for a week")
    t.add_argument("--week", type=int); t.add_argument("--season", type=int)
    for s in (p, fo, r):
        s.add_argument("--uncertainty", choices=["fast", "deep", "off"], default="fast",
                       help="bootstrap uncertainty: fast (uncertainty_replicates, cached), deep "
                            "(uncertainty_deep_replicates), off")
    for s in sub.choices.values():
        s.add_argument("--no-refresh", action="store_true", help="use cached data, no downloads")
        s.add_argument("--min-edge", type=float, default=None,
                       help="minimum EV to bet (0.02 = 2%%); default from settings")
        s.add_argument("--max-odds-age", type=float, default=None,
                       help="reject bookmaker quotes older than this many minutes; default from settings")
        s.add_argument("--now", help="evaluate as of this UTC time (ISO-8601 with Z), for reproducible runs")
    args = ap.parse_args()
    {"predict": cmd_predict, "forecast": cmd_forecast, "recommend": cmd_recommend, "validate": cmd_validate,
     "ratings": cmd_ratings, "grade": cmd_grade, "templates": cmd_templates,
     "place": cmd_place, "void": cmd_void, "verify-log": cmd_verify_log,
     "collect": cmd_collect, "experiment": cmd_experiment, "check-live": cmd_check_live,
     "compare-models": cmd_compare_models,
     "coverage": cmd_coverage, "simulate-intervals": cmd_simulate_intervals,
     "validate-forecasts": cmd_validate_forecasts, "clv-backtest": cmd_clv_backtest,
     "open-line": cmd_open_line, "quota": cmd_quota}[args.cmd](args)


if __name__ == "__main__":
    main()
