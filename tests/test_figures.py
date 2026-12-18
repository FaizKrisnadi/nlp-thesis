"""Unit tests for figure generation without hardcoded /tmp side effects."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from figures import make_figures


class TestMakeFigures(unittest.TestCase):
    def test_no_tmp_png_written_by_default(self) -> None:
        tmp_pngs = [
            Path("/tmp/results-overview.png"),
            Path("/tmp/xlmr-frame-confusion.png"),
        ]
        existed_before = {p: p.exists() for p in tmp_pngs}
        mtimes_before = {p: (p.stat().st_mtime_ns if p.exists() else None) for p in tmp_pngs}

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            with mock.patch.object(make_figures, "FIG_DIR", out_dir):
                make_figures.results_overview()
                make_figures.xlmr_frame_confusion()

            self.assertTrue((out_dir / "results-overview.svg").is_file())
            self.assertTrue((out_dir / "xlmr-frame-confusion.svg").is_file())
            self.assertGreater((out_dir / "results-overview.svg").stat().st_size, 0)
            self.assertGreater((out_dir / "xlmr-frame-confusion.svg").stat().st_size, 0)

        for p in tmp_pngs:
            if not existed_before[p]:
                self.assertFalse(p.exists(), f"Unexpected PNG written to {p}")
            else:
                self.assertEqual(p.stat().st_mtime_ns, mtimes_before[p])

    def test_png_written_when_png_dir_provided(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "svgs"
            png_dir = Path(tmp_dir) / "pngs"
            out_dir.mkdir()
            with mock.patch.object(make_figures, "FIG_DIR", out_dir):
                make_figures.results_overview(png_dir=png_dir)
                make_figures.xlmr_frame_confusion(png_dir=png_dir)

            self.assertTrue((png_dir / "results-overview.png").is_file())
            self.assertTrue((png_dir / "xlmr-frame-confusion.png").is_file())


if __name__ == "__main__":
    unittest.main()
