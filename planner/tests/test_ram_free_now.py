"""Plans held to the RAM free right now (benchmarks/ram-free-now.md)."""

import argparse
import contextlib
import io
import unittest
from unittest import mock

from gpuensemble_planner import cli, devices
from gpuensemble_planner.devices import FREE_RAM_MARGIN, GIB, ram_for_weights, ram_for_weights_now


class RamNowTest(unittest.TestCase):
    def test_share_unless_less_is_free(self) -> None:
        share = ram_for_weights(32 * GIB)  # 24 GiB on a 32 GiB PC
        self.assertEqual(ram_for_weights_now(share, 30 * GIB), share)
        # the 4090 PC with a browser open: 20.1 GiB free leaves 17.1 for weights
        self.assertEqual(ram_for_weights_now(share, int(20.1 * GIB)), int(20.1 * GIB) - FREE_RAM_MARGIN)
        self.assertEqual(ram_for_weights_now(share, GIB), 0)
        self.assertEqual(ram_for_weights_now(share, None), share)

    def args(self, ram_gib=None):
        return argparse.Namespace(rig=None, ram_gib=ram_gib)

    def hardware(self, free, ram_gib=None):
        err = io.StringIO()
        with mock.patch.object(cli, "local_gpus", return_value=([], [])), \
                mock.patch.object(devices, "physical_ram_bytes", return_value=32 * GIB), \
                mock.patch.object(cli, "available_ram_bytes", return_value=free), \
                contextlib.redirect_stderr(err):
            _, host = cli._hardware(self.args(ram_gib))
        return host, err.getvalue()

    def test_hardware_plans_with_what_is_free(self) -> None:
        host, err = self.hardware(int(20.1 * GIB))
        self.assertAlmostEqual(host.ram_bytes / GIB, 17.1, places=1)
        self.assertIn("closing programs", err)

    def test_quiet_when_enough_is_free(self) -> None:
        host, err = self.hardware(30 * GIB)
        self.assertEqual(host.ram_bytes, ram_for_weights(32 * GIB))
        self.assertNotIn("closing programs", err)

    def test_ram_gib_is_taken_as_given(self) -> None:
        host, _ = self.hardware(4 * GIB, ram_gib=20)
        self.assertEqual(host.ram_bytes, 20 * GIB)


if __name__ == "__main__":
    unittest.main()
