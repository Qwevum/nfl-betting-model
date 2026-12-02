"""PM-ROI step 2: search Polymarket strategy settings for ROI, chosen on 2015-2019, tested on 2020-2023.

    python tools/pm_roi_preds.py                 # step 1 (writes reports/dev/pm_roi_dev_preds.csv)
    python tools/pm_roi_search.py [--preds CSV] [--out DIR]

Exploratory, not pre-registered: see docs/EXPERIMENTS.md, "PM-ROI", for the method, the results
and the split amendment of 2026-12-02. Refuses input with any holdout season (2024 on).
The first run's split is `--train 2015-2018 --test 2019-2021`.

Price proxy (Polymarket has no NFL price history before 2026): the no-vig closing consensus.
  PM taker            consensus + half a tick, on the 0.0025 grid, plus fee 0.0695 p(1-p)
  PM maker (all fill) consensus - half a tick, no fee, every order assumed to fill (upper bound)
  Book close          the actual closing consensus moneyline, with vig
A tie pays $0.50; a $1 stake buys 1/cost contracts.

"Excess" = ROI of the selected bets minus ROI of every bet in the same venue, side and price band
without the model, with a paired game-level bootstrap 95% CI.

Writes all_configs.csv, top15_by_train.csv, excess.csv and summary.json to --out
(default reports/dev/pm_roi/, gitignored).
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_FIRST = 2024          # PM-ROI holdout: 2024, 2025, 2026 through week 12
TRAIN, TEST = range(2015, 2020), range(2020, 2024)
TICK, FEE = 0.0025, 0.0695
EDGES = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10)
SIDES = ("either", "away only")
BANDS = {"all": (0, 1), "dogs <0.5": (0, 0.5), "favs >=0.5": (0.5, 1), "0.2-0.8": (0.2, 0.8)}
BLEND_WEIGHTS = (0.1, 0.2, 0.3, 0.5, 0.7)
LIVE = ("anchored (live)", "PM maker (all fill)", 0.03, "away only", "all")
KEYS = ("prob", "venue", "min_edge", "sides", "band")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def profit_per_dollar(american):
    a = np.asarray(american, float)
    return np.where(a > 0, a / 100, 100 / -a)


class Search:
    def __init__(self, games: pd.DataFrame):
        if games["season"].max() >= HOLDOUT_FIRST:
            raise SystemExit(f"input contains a holdout season (>= {HOLDOUT_FIRST}); refusing to run")
        g = games.dropna(subset=["p_model", "p_ratings_only", "p_market", "home_moneyline", "away_moneyline",
                                 "result"])
        self.g = g[(g["p_market"] > 0.01) & (g["p_market"] < 0.99)].reset_index(drop=True)
        g = self.g
        self.season = g["season"].to_numpy()
        self.y_home = np.where(g["result"] > 0, 1.0, np.where(g["result"] < 0, 0.0, 0.5))
        raw, mkt = g["p_ratings_only"].to_numpy(), g["p_market"].to_numpy()
        self.probs = {"anchored (live)": g["p_model"].to_numpy(), "raw ratings": raw}
        for w in BLEND_WEIGHTS:
            self.probs[f"blend w={w}"] = sigmoid(w * logit(raw) + (1 - w) * logit(mkt))
        self.venues = {}
        for name, half, fee in (("PM taker", +TICK / 2, True), ("PM maker (all fill)", -TICK / 2, False)):
            v = {}
            for sd, fair in (("h", mkt), ("a", 1 - mkt)):
                px = np.clip(np.round((fair + half) / TICK) * TICK, TICK, 1 - TICK)
                v[f"price_{sd}"], v[f"cost_{sd}"] = px, px + (FEE * px * (1 - px) if fee else 0)
            self.venues[name] = v
        book = {}
        for sd, col in (("h", "home_moneyline"), ("a", "away_moneyline")):
            book[f"cost_{sd}"] = book[f"price_{sd}"] = 1 / (1 + profit_per_dollar(g[col]))
        self.venues["Book close"] = book

    def bets(self, prob, venue, min_edge, sides, band):
        """(selected mask, ROI per $1 for every game's chosen side, edge)."""
        p_h, v = self.probs[prob], self.venues[venue]
        e_h, e_a = p_h - v["cost_h"], (1 - p_h) - v["cost_a"]
        home = (e_h >= e_a) & (sides == "either")
        e = np.where(home, e_h, e_a)
        price = np.where(home, v["price_h"], v["price_a"])
        cost = np.where(home, v["cost_h"], v["cost_a"])
        lo, hi = BANDS[band]
        sel = (e >= min_edge) & (e > 0) & (price >= lo) & (price < hi)
        roi = np.where(home, self.y_home, 1 - self.y_home) / cost - 1
        return sel, roi, e

    def pool(self, venue, sides, band):
        """Every bet in the same venue/side/price band, no model: per game, the summed ROI of its
        in-band bets and how many there are (0, 1 or 2). Pooled ROI = sum(ROI) / sum(count)."""
        v, (lo, hi) = self.venues[venue], BANDS[band]
        roi, count = np.zeros(len(self.g)), np.zeros(len(self.g))
        for sd in (["a"] if sides == "away only" else ["h", "a"]):
            y = self.y_home if sd == "h" else 1 - self.y_home
            m = (v[f"price_{sd}"] >= lo) & (v[f"price_{sd}"] < hi)
            roi += np.where(m, y / v[f"cost_{sd}"] - 1, 0)
            count += m
        return roi, count

    def in_period(self, seasons):
        return np.isin(self.season, list(seasons))

    def table(self) -> pd.DataFrame:
        rows = []
        for cfg in itertools.product(self.probs, self.venues, EDGES, SIDES, BANDS):
            sel, roi, e = self.bets(*cfg)
            rec = dict(zip(KEYS, cfg))
            for nm, seasons in (("train", TRAIN), ("test", TEST), ("dev", range(TRAIN.start, TEST.stop))):
                m = sel & self.in_period(seasons)
                rec[f"{nm}_bets"] = int(m.sum())
                rec[f"{nm}_roi"] = float(roi[m].mean()) if m.any() else np.nan
                rec[f"{nm}_pred_edge"] = float(e[m].mean()) if m.any() else np.nan
            rows.append(rec)
        return pd.DataFrame(rows)

    def roi_ci(self, cfg, seasons, rng, n=4000):
        sel, roi, _ = self.bets(*cfg)
        x = roi[sel & self.in_period(seasons)]
        if len(x) < 5:
            return np.nan, np.nan
        b = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
        return tuple(np.percentile(b, [2.5, 97.5]))

    def excess(self, cfg, seasons, rng, n=2000):
        """ROI(selected) - ROI(no-model pool), point and paired game-level bootstrap 95% CI."""
        sel, roi, _ = self.bets(*cfg)
        pool_roi, pool_n = self.pool(cfg[1], cfg[3], cfg[4])
        idx = np.where(self.in_period(seasons))[0]

        def diff(ix):
            return roi[ix][sel[ix]].mean() - pool_roi[ix].sum() / pool_n[ix].sum()
        draws = [diff(b) for b in (rng.choice(idx, len(idx)) for _ in range(n)) if sel[b].sum() >= 5]
        return diff(idx), *np.percentile(draws, [2.5, 97.5])


def main(argv=None):
    global TRAIN, TEST
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", default=str(ROOT / "reports" / "dev" / "pm_roi_dev_preds.csv"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "dev" / "pm_roi"))
    ap.add_argument("--min-bets", type=int, default=50, help="minimum selection-period bets to be eligible")
    ap.add_argument("--train", default=f"{TRAIN.start}-{TRAIN.stop - 1}", help="selection seasons, e.g. 2015-2019")
    ap.add_argument("--test", default=f"{TEST.start}-{TEST.stop - 1}", help="test seasons, e.g. 2020-2023")
    args = ap.parse_args(argv)
    TRAIN, TEST = (range(int(a), int(b) + 1) for a, b in (x.split("-") for x in (args.train, args.test)))
    if TEST.stop > HOLDOUT_FIRST or TRAIN.stop > TEST.start:
        raise SystemExit("test must end before the holdout, and selection must precede test")
    s = Search(pd.read_csv(args.preds))
    res = s.table()
    eligible = res[res["train_bets"] >= args.min_bets]
    top = eligible.sort_values("train_roi", ascending=False).head(15).copy()
    rng = np.random.default_rng(20261202)
    for i, r in top.iterrows():
        top.loc[i, "test_ci_lo"], top.loc[i, "test_ci_hi"] = s.roi_ci(tuple(r[k] for k in KEYS), TEST, rng)
    rng = np.random.default_rng(7)
    ex = []
    for cfg in [tuple(r[k] for k in KEYS) for _, r in top.iterrows()] + [LIVE]:
        sel, roi, _ = s.bets(*cfg)
        for lab, seasons in (("train", TRAIN), ("test", TEST)):
            m = sel & s.in_period(seasons)
            pt, lo, hi = s.excess(cfg, seasons, rng)
            ex.append({**dict(zip(KEYS, cfg)), "period": lab, "bets": int(m.sum()), "roi": roi[m].mean(),
                       "excess": pt, "ci_lo": lo, "ci_hi": hi, "live_settings": cfg == LIVE})
    ex = pd.DataFrame(ex)
    tt = ex[(ex["period"] == "test") & ~ex["live_settings"]]
    sp = eligible[["train_roi", "test_roi"]].dropna()
    summary = {
        "games": int(len(s.g)), "configs": int(len(res)), "eligible_configs": int(len(eligible)),
        "share_positive_train": float((eligible["train_roi"] > 0).mean()),
        "share_positive_test": float((eligible["test_roi"] > 0).mean()),
        "rank_corr_train_vs_test": float(sp["train_roi"].rank().corr(sp["test_roi"].rank())),
        "top15_test_mean_excess": float(tt["excess"].mean()),
        "top15_test_excess_ci_excludes_0": int(((tt["ci_lo"] > 0) | (tt["ci_hi"] < 0)).sum()),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "all_configs.csv", index=False)
    top.to_csv(out / "top15_by_train.csv", index=False)
    ex.to_csv(out / "excess.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 250)
    print(json.dumps(summary, indent=2))
    print(f"\nTop 15 by {TRAIN.start}-{TRAIN.stop - 1} ROI, with {TEST.start}-{TEST.stop - 1} ROI and excess "
          "over the no-model pool:")
    print(ex.drop(columns="live_settings").round(3).to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
