"""Archived chains (logs/archive/<branch>/): verified by verify-log, frozen, read by OL1-paper grading."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflmodel import paper, store  # noqa: E402
from polymarket import integrity  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


class Archive(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.arch = self.root / "archive"
        (self.arch / "old-branch").mkdir(parents=True)
        self.p = mock.patch.object(store, "ARCHIVE", self.arch)
        self.p.start()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def _chain(self, path, n, kind="OL1-paper", game="g"):
        for i in range(n):
            # write as if recorded elsewhere: bypass the archive guard with a temp file, then move
            tmp = self.root / "w.jsonl"
            if path.exists():
                tmp.write_bytes(path.read_bytes())
            store.append(tmp, kind, [{"game_id": f"{game}{i}", "kickoff_utc": "2026-10-12T17:00:00Z"}])
            path.write_bytes(tmp.read_bytes())
            tmp.unlink()

    def test_append_to_archive_is_refused(self):
        f = self.arch / "old-branch" / "paper_forecasts.jsonl"
        self._chain(f, 2)
        before = f.read_bytes()
        with self.assertRaises(store.StoreError):
            store.append(f, "OL1-paper", [{"game_id": "x"}])
        self.assertEqual(f.read_bytes(), before)

    def test_archived_logs_listed_and_in_verify_log(self):
        f = self.arch / "old-branch" / "collections.jsonl"
        self._chain(f, 1, kind="collection")
        self.assertEqual(store.archived_logs(), [f])
        self.assertEqual(store.archived_logs("paper_forecasts.jsonl"), [])
        self.assertIn(f, integrity.log_paths())

    def test_ol1_paper_frame_reads_canonical_and_archive(self):
        canon = self.root / "paper_forecasts.jsonl"
        self._chain(self.arch / "old-branch" / "paper_forecasts.jsonl", 3, game="a")
        self._chain(canon, 2, game="c")
        with mock.patch.object(paper, "STORE", canon), mock.patch.object(paper, "_DEFAULT_STORE", canon):
            df = paper.frame()
        self.assertEqual(len(df), 5)
        self.assertEqual(df["source"].str.endswith("archive/old-branch/paper_forecasts.jsonl").sum(), 3)
        with mock.patch.object(paper, "STORE", canon):          # redirected store: read alone
            self.assertEqual(len(paper.frame()), 2)
        self.assertEqual(len(paper.frame(canon)), 2)


class RepoArchive(unittest.TestCase):
    def test_imported_spread_improvements_chains_verify(self):
        arch = REPO / "logs" / "archive" / "spread-improvements"
        if not arch.exists():
            self.skipTest("no archive in this checkout")
        for f in sorted(arch.glob("*.jsonl")):
            ok, msg = store.verify(f)
            self.assertTrue(ok, f"{f.name}: {msg}")


if __name__ == "__main__":
    unittest.main()
