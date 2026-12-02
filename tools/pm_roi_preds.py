"""PM-ROI step 1: walk-forward out-of-sample win probabilities for the selection and test seasons.

    python tools/pm_roi_preds.py [--out reports/dev/pm_roi_dev_preds.csv]

Writes one row per 2015-2023 game: p_model (final market-anchored probability, what live uses),
p_ratings_only (model alone) and p_market (no-vig closing consensus), plus the result and the
closing moneylines. Uses the cached nflverse data (no download). Never computes the holdout
(2024 through 2026 week 12; split amended 2026-12-02).
See docs/EXPERIMENTS.md, "PM-ROI". Takes a few minutes.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HOLDOUT_FIRST = 2024          # PM-ROI holdout: 2024, 2025, 2026 through week 12
DEV = list(range(2015, HOLDOUT_FIRST))
COLS = ["game_id", "season", "week", "game_type", "away_team", "home_team", "result",
        "home_moneyline", "away_moneyline", "spread_line", "p_model", "p_ratings_only", "p_market"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "reports" / "dev" / "pm_roi_dev_preds.csv"))
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    import run as main_run                      # noqa: E402  (repo-root run.py)
    from nflmodel import validate               # noqa: E402
    _, feat, _, _, _ = main_run.build(refresh=False)
    preds, _ = validate.run(feat, DEV, with_bets=False, verbose=False)
    preds = preds[[c for c in COLS if c in preds.columns]]
    if preds["season"].max() >= HOLDOUT_FIRST:
        raise SystemExit("holdout season in the output; refusing to write")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out, index=False)
    print(f"{len(preds)} games, seasons {preds['season'].min()}-{preds['season'].max()} -> {out}")


if __name__ == "__main__":
    main()
