# Archived chains from `spread-improvements`

Imported 2026-12-02, byte-for-byte (each file's git blob id equals the source blob), from branch
`spread-improvements` at commit `6fb4353` (tag `archive/spread-improvements`). Its two commits outside the
main line of development:
* `5557fa5` Record the scheduled collect runs from 2026-10-11 to 2026-11-26 (36 runs)
* `6fb4353` Record the 2026-10-11 week 5 rerun at 5f9c5bd and the OL1-paper forecast logs

The branch forked from the canonical history at `5f9c5bd`. These chains are **frozen**: `store.append`
refuses any path under `logs/archive/`, and `python run.py verify-log` checks each one on its own.
They were not spliced into the canonical logs.

| file | records | source blob | relation to the canonical log |
|---|---|---|---|
| forecasts.jsonl | 336 | `10469f9e5ab4` | no fork: the canonical `logs/forecasts.jsonl` IS this chain (continued from it on 2026-12-02) |
| game_forecasts.jsonl | 14 | `211e1145fb50` | separate chain (started on spread-improvements; the canonical one started on polymarket-paper) |
| collections.jsonl | 38 | `c48a80149215` | shares records 0-1 with the canonical chain, then forks at record 2 |
| paper_forecasts.jsonl | 49 | `50727bf018d4` | separate chain (49 OL1-paper records, 16 games, 2026 weeks 6-12) |

`reports/` holds that branch's versions of `reports/2026_week05.md` and `reports/LATEST.md` (the week 5 rerun),
which differ from the canonical ones.

The branch's 38 snapshot folders (36 `collect_*` runs and 2 week-5 rerun runs) were added to `snapshots/`
unchanged: they are per-run folders with no name clashes, and OL1-paper grading reads its closing references
from `snapshots/`.
