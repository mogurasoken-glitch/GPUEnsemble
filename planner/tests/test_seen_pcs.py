"""PCs that lent their GPUs lately are asked again before they are left out (a viewer's report, 2026-12-17:
a PC over Tailscale was found on some readings and not on others)."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from gpuensemble_planner import cli
from gpuensemble_planner.discovery import Found

GPUS = [{"llama_device": "CUDA0", "name": "GPU0 NVIDIA GeForce RTX 4090 on pc4090", "vram_gib": 24.0}]


class SeenPcsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.home = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.home, ignore_errors=True))
        for patch in (mock.patch.object(cli, "home_dir", lambda: self.home),
                      mock.patch.object(cli.tailscale, "read_status", lambda: None),
                      mock.patch.object(cli.tailscale, "peers", lambda status: []),
                      mock.patch.object(cli, "is_this_pc", lambda w: False)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_a_pc_that_answered_is_remembered_and_asked_by_address_next_time(self) -> None:
        pc = Found("100.64.0.2", 50052, "pc4090", True, False, GPUS)
        with mock.patch.object(cli, "find_workers", return_value=[pc]):
            self.assertEqual(cli._find("auto", remember=True), [pc])
        self.assertEqual(list(cli.seen_pcs(self.home)), ["100.64.0.2"])
        asked = []

        def find_workers(port=0, also=None, at=None, timeout=1.5):
            asked.append((at, also, timeout))
            return [pc] if at else []
        err = io.StringIO()
        with mock.patch.object(cli, "find_workers", find_workers), contextlib.redirect_stderr(err):
            self.assertEqual(cli._find("auto", remember=True), [pc])
        # asked with the others first, then once more at its address with a longer wait
        self.assertEqual(asked[0][1], ["100.64.0.2"])
        self.assertEqual(asked[1][0], ["100.64.0.2"])
        self.assertEqual(asked[1][2], cli.SEEN_WAIT)
        self.assertIn("pc4090 at 100.64.0.2:50052 answered late", err.getvalue())

    def test_a_pc_that_stays_silent_is_named(self) -> None:
        cli.remember_pcs([Found("100.64.0.2", 50052, "pc4090", True, False, GPUS)], self.home)
        err = io.StringIO()
        with mock.patch.object(cli, "find_workers", lambda port=0, also=None, at=None, timeout=1.5: []), \
                contextlib.redirect_stderr(err):
            self.assertEqual(cli._find("auto", remember=True), [])
        self.assertIn("pc4090 at 100.64.0.2 lent its GPUs lately but did not answer now", err.getvalue())

    def test_not_asked_again_when_it_answered_at_another_address(self) -> None:
        cli.remember_pcs([Found("100.64.0.2", 50052, "pc4090", True, False, GPUS)], self.home)
        lan = Found("192.168.1.20", 50052, "PC4090", True, False, GPUS)
        calls = []

        def find_workers(port=0, also=None, at=None, timeout=1.5):
            calls.append(at)
            return [lan]
        with mock.patch.object(cli, "find_workers", find_workers):
            cli._find("auto", remember=True)
        self.assertEqual(calls, [None])

    def test_old_entries_are_dropped_and_a_broken_file_is_ignored(self) -> None:
        cli.remember_pcs([Found("100.64.0.2", 50052, "pc4090", True)], self.home, now=1000.0)
        self.assertEqual(cli.seen_pcs(self.home, now=1000.0 + cli.SEEN_DAYS * 86400 + 1), {})
        with open(os.path.join(self.home, cli.SEEN_FILE), "w", encoding="utf-8") as f:
            f.write("{not json")
        self.assertEqual(cli.seen_pcs(self.home), {})
        with open(os.path.join(self.home, cli.SEEN_FILE), "w", encoding="utf-8") as f:
            json.dump({"pcs": {"100.64.0.3": {"port": "x"}}}, f)
        self.assertEqual(cli.seen_pcs(self.home), {})

    def test_without_remember_nothing_is_read_or_written(self) -> None:
        pc = Found("100.64.0.2", 50052, "pc4090", True, False, GPUS)
        with mock.patch.object(cli, "find_workers", return_value=[pc]):
            cli._find("auto")
        self.assertFalse(os.path.exists(os.path.join(self.home, cli.SEEN_FILE)))


if __name__ == "__main__":
    unittest.main()
