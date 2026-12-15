"""Fortissimo mode on one PC: experts that fit neither on the cards nor in RAM stay in the model file
on the drive, and the plan is compared with the one that uses other PCs' RAM."""

import contextlib
import dataclasses
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

from gpuensemble_planner import childproc, cli, diskprobe, llamacpp
from gpuensemble_planner.devices import GIB, Device, Host, lent_ram, load_gpus
from gpuensemble_planner.llamacpp import WARMUP_PROMPTS_SHORT, WORKING_SET_MARGIN, LlamaCommand, llama_command
from gpuensemble_planner.model import LayerProfile, ModelProfile
from gpuensemble_planner.plan import (DISK_REUSE, DRIVE_TIE, PlanError, disk_expert_seconds, fortissimo_note,
                                      make_plan, wants_larger_chunks)
from gpuensemble_planner.recommend import Candidate, _placement

try:  # run by discover (-s tests) or by name (tests.test_fortissimo_disk)
    from test_fortissimo import entries
    from test_up import UpCase
except ImportError:
    from tests.test_fortissimo import entries
    from tests.test_up import UpCase

HOST = Host(int(16 * GIB), 20e9, 17e9, expert_path="cpu")
FAST = dataclasses.replace(HOST, disk_bandwidth=1.2e9)  # an NVMe SSD
SLOW = dataclasses.replace(HOST, disk_bandwidth=0.03e9)  # a hard disk


def moe(n_layers: int = 40, dense_gib: float = 0.1, expert_gib: float = 2.6) -> ModelProfile:
    """108 GiB, like DeepSeek V4.1 Flash at 1 bit: 6 of 384 experts for a token."""
    layers = [LayerProfile(int(dense_gib * GIB), int(expert_gib * GIB), 1024)] * n_layers
    return ModelProfile("m", "moe", layers, int(0.3 * GIB), int(0.3 * GIB), n_expert=384, n_expert_used=6)


def card() -> list[Device]:
    return [Device("GPU0 RTX 4090", int(24 * GIB), 756e9, llama_device="CUDA0")]


def arg(cmd, flag):
    return cmd.args[cmd.args.index(flag) + 1]


class PlanTest(unittest.TestCase):
    def test_experts_beyond_the_ram_stay_in_the_file(self) -> None:
        model = moe()
        with self.assertRaisesRegex(PlanError, "does not fit"):
            make_plan(model, card(), HOST, context=4096)  # no drive rate: every expert has to be in RAM
        plan = make_plan(model, card(), FAST, context=4096)
        self.assertEqual((plan.mode, plan.cpu_layers), ("moe", 0))
        [stage] = plan.stages
        self.assertEqual(stage.n_layers, 40)  # the dense part of every layer is on the card
        self.assertGreater(stage.expert_fraction_on_gpu, 0)  # ... and the experts that fit beside it
        self.assertEqual(plan.cpu_bytes, FAST.ram_bytes)  # the RAM is full
        off_card = round((1 - stage.expert_fraction_on_gpu) * 40) * int(2.6 * GIB)
        self.assertEqual(plan.expert_ram_bytes, off_card)
        self.assertEqual(plan.disk_bytes, off_card + int(0.3 * GIB) - FAST.ram_bytes)  # (the embedding table is in RAM)
        self.assertGreater(plan.disk_seconds, 0)
        self.assertTrue(any("stay in the model file" in n and "memory-mapped" in n for n in plan.notes))

    def test_the_reads_are_part_of_the_time(self) -> None:
        model = moe()
        fast = make_plan(model, card(), FAST, context=4096)
        faster = make_plan(model, card(), dataclasses.replace(FAST, disk_bandwidth=2.4e9), context=4096)
        self.assertAlmostEqual(fast.disk_seconds, 2 * faster.disk_seconds)
        self.assertAlmostEqual(fast.seconds_per_token - fast.disk_seconds, faster.seconds_per_token - faster.disk_seconds)
        # with an empty and a full context too
        self.assertGreater(fast.seconds_empty, fast.disk_seconds)
        self.assertAlmostEqual(fast.seconds_empty - faster.seconds_empty, fast.disk_seconds - faster.disk_seconds)

    def test_what_a_token_reads(self) -> None:
        # 96 GiB of experts off the card, 16 GiB of RAM for them: a token uses 1/64 of them, 5/6 of
        # that is not in RAM when used uniformly, and real text misses DISK_REUSE of that
        seconds = disk_expert_seconds(96 * GIB, 16 * GIB, 6 / 384, FAST)
        self.assertAlmostEqual(seconds, 96 * GIB / 64 * (5 / 6) * DISK_REUSE / 1.2e9)
        self.assertEqual(disk_expert_seconds(16 * GIB, 16 * GIB, 6 / 384, FAST), 0.0)  # all of them in RAM
        # with RAM for 6% of the experts the ones used most fall out too: 0.8 of what a token uses is
        # read (measured: 3.4 GiB a token of the 4.2 GiB used, 269 GiB of experts and 16 GiB of RAM)
        cold = disk_expert_seconds(269 * GIB, 16 * GIB, 6 / 384, FAST)
        self.assertAlmostEqual(cold * 1.2e9 / (269 * GIB * 6 / 384), 0.80, delta=0.03)
        self.assertLessEqual(disk_expert_seconds(269 * GIB, 0, 6 / 384, FAST), 269 * GIB * 6 / 384 / 1.2e9)
        # and with RAM for 14% about 0.2 (measured: 0.3 to 0.5 GiB a token of 2.1, 136 GiB and 18.8 GiB)
        cool = disk_expert_seconds(136 * GIB, 18.8 * GIB, 6 / 384, FAST)
        self.assertAlmostEqual(cool * 1.2e9 / (136 * GIB * 6 / 384), 0.20, delta=0.03)
        self.assertEqual(disk_expert_seconds(96 * GIB, 16 * GIB, 6 / 384, HOST), 0.0)  # (no rate: no such plan)

    def test_more_ram_reads_less(self) -> None:
        model = moe()
        small = make_plan(model, card(), FAST, context=4096)
        large = make_plan(model, card(), dataclasses.replace(FAST, ram_bytes=48 * GIB), context=4096)
        self.assertLess(large.disk_bytes, small.disk_bytes)
        self.assertLess(large.disk_seconds, small.disk_seconds)

    def test_a_model_that_fits_is_planned_as_before(self) -> None:
        model = moe(expert_gib=0.6)  # 28 GiB: the card and the RAM hold it
        usual = make_plan(model, card(), HOST, context=4096)
        plan = make_plan(model, card(), FAST, context=4096)
        self.assertEqual(plan.disk_bytes, 0)
        self.assertEqual((plan.mode, plan.seconds_per_token, plan.cpu_bytes), (usual.mode, usual.seconds_per_token, usual.cpu_bytes))
        self.assertFalse(any("model file" in n for n in plan.notes))

    def test_what_is_not_an_expert_has_to_fit(self) -> None:
        # a dense model has nothing a token uses only part of: it is never left in the file
        dense = ModelProfile("d", "llama", [LayerProfile(int(1.5 * GIB), 0, 4096)] * 40, int(0.5 * GIB), int(0.3 * GIB))
        with self.assertRaisesRegex(PlanError, "does not fit"):
            make_plan(dense, card(), FAST, context=4096)
        # ... nor the dense part of a MoE model's layers: 40 GiB of it on a 24 GiB card and 16 GiB of RAM
        heavy = moe(dense_gib=1.2)
        with self.assertRaisesRegex(PlanError, "does not fit"):
            make_plan(heavy, card(), FAST, context=4096)
        # ... and without a card nothing is planned this way
        with self.assertRaisesRegex(PlanError, "does not fit"):
            make_plan(moe(), [], FAST, context=4096)

    def test_a_drive_plan_whose_prompts_copy_the_cpus_weights(self) -> None:
        # (larger prompt chunks: the plan with the fastest first link is looked for among the drive plans;
        # with no other plan this ended in "max() iterable argument is empty", 2026-12-09)
        from gpuensemble_planner import plan as planmod
        with mock.patch.object(planmod, "streams_cpu_weights", return_value=True):
            p = make_plan(moe(), card(), FAST, context=4096)
        self.assertGreater(p.disk_bytes, 0)
        two = card() + [Device("GPU1 RTX 2080 SUPER", int(8 * GIB), 372e9, llama_device="CUDA1")]
        with mock.patch.object(planmod, "streams_cpu_weights", return_value=True):
            p = make_plan(moe(), two, FAST, context=4096)
        self.assertGreater(p.disk_bytes, 0)

    def test_only_for_llama_cpp(self) -> None:
        # experts streamed to the card over PCIe come from RAM: the own engine's path has no such plan
        with self.assertRaisesRegex(PlanError, "does not fit"):
            make_plan(moe(), card(), dataclasses.replace(FAST, expert_path="auto"), context=4096)
        with self.assertRaisesRegex(PlanError, "does not fit"):
            make_plan(moe(), card(), FAST, context=4096, mode="whole")

    def test_prompt_chunks_stay_short(self) -> None:
        plan = make_plan(moe(), card(), FAST, context=16384)
        self.assertEqual(plan.ubatch, 512)
        self.assertFalse(wants_larger_chunks(plan, card()))


class ChoiceTest(unittest.TestCase):
    """This PC's drive or other PCs' RAM: the faster one by the estimate."""

    def devices(self, **more) -> list[Device]:
        told = entries(ram_gib=100.0, **more)
        return card() + load_gpus(told) + lent_ram(told)

    def test_a_fast_drive_wins_over_other_pcs_ram(self) -> None:
        devices = self.devices(rpc_overhead_ms=14.0, rtt_ms=13.0)  # a PC at another site
        lent = make_plan(moe(), devices, HOST, context=4096)
        self.assertTrue(any(s.ram and s.n_layers for s in lent.stages))
        plan = make_plan(moe(), devices, dataclasses.replace(FAST, disk_bandwidth=3e9), context=4096)
        self.assertGreater(plan.disk_bytes, 0)
        self.assertFalse(any(s.ram and s.n_layers for s in plan.stages))  # the other PCs' RAM is not used
        self.assertLess(plan.seconds_per_token, lent.seconds_per_token)
        note = fortissimo_note(plan, devices, lent)
        self.assertIn("stay in its file on this PC's drive", note)
        self.assertIn(f"({plan.tokens_per_second:.1f} against {lent.tokens_per_second:.1f} tokens/s)", note)
        self.assertIn("their RAM is not used", note)

    def test_about_as_fast_the_drive_is_taken(self) -> None:
        # the model starts without sending 80 GiB to the other PC first
        devices = self.devices()
        lent = make_plan(moe(), devices, HOST, context=4096)
        alone = make_plan(moe(), card(), FAST, context=4096)
        self.assertGreater(alone.seconds_per_token, lent.seconds_per_token)
        self.assertLess(alone.seconds_per_token, lent.seconds_per_token * DRIVE_TIE)
        plan = make_plan(moe(), devices, FAST, context=4096)
        self.assertGreater(plan.disk_bytes, 0)
        # ... but not when the other PC's RAM is clearly faster
        slower = make_plan(moe(), devices, dataclasses.replace(FAST, disk_bandwidth=0.6e9), context=4096)
        self.assertEqual(slower.disk_bytes, 0)
        self.assertEqual(slower.seconds_per_token, lent.seconds_per_token)

    def test_a_model_that_fits_in_this_pcs_ram_is_not_read_from_the_drive(self) -> None:
        # 52 GiB with layers on the CPU: slow, but it fits, and the drive would only stand in for RAM
        model = moe(n_layers=20)
        roomy = dataclasses.replace(FAST, ram_bytes=40 * GIB)
        plan = make_plan(model, card(), roomy, context=4096)
        self.assertEqual(plan.disk_bytes, 0)

    def test_a_slow_drive_loses(self) -> None:
        devices = self.devices()
        lent = make_plan(moe(), devices, HOST, context=4096)
        plan = make_plan(moe(), devices, SLOW, context=4096)
        self.assertEqual(plan.disk_bytes, 0)
        self.assertEqual(plan.seconds_per_token, lent.seconds_per_token)
        self.assertIn("kept in the RAM of another PC", fortissimo_note(plan, devices))

    def test_a_slow_drive_is_still_used_when_nothing_else_holds_the_model(self) -> None:
        plan = make_plan(moe(), card(), SLOW, context=4096)
        self.assertGreater(plan.disk_bytes, 0)
        self.assertLess(plan.tokens_per_second, 0.2)  # ... and the estimate says how slowly
        self.assertNotIn("other PCs", fortissimo_note(plan, card()))

    def test_the_other_pcs_cards_may_still_hold_layers(self) -> None:
        # (a card holds its layers' experts too: fewer of them are left to this PC's CPU and drive)
        plan = make_plan(moe(), self.devices(), FAST, context=4096)
        self.assertGreater(plan.disk_bytes, 0)
        self.assertGreater(sum(s.n_layers for s in plan.stages if "192.168.10.2" in s.device), 0)
        self.assertLess(plan.disk_bytes, make_plan(moe(), card(), FAST, context=4096).disk_bytes)

    def test_the_cpu_of_another_pc_is_as_slow_with_low_bit_experts(self) -> None:
        # IQ1_S experts at a third of the usual rate: on this PC's CPU and in the RAM another PC lends alike
        model = moe()
        model.expert_types = {"IQ1_S": sum(layer.expert_bytes for layer in model.layers)}
        devices = self.devices()
        usual = make_plan(model, devices, HOST, context=4096)
        slow = make_plan(model, devices, dataclasses.replace(HOST, expert_type_rates={"IQ1_S": 0.33}), context=4096)
        ram = lambda plan: next(s for s in plan.stages if s.ram and s.n_layers)  # noqa: E731
        self.assertGreater(ram(slow).seconds_per_token / ram(slow).n_layers,
                           1.2 * ram(usual).seconds_per_token / ram(usual).n_layers)
        on_card = lambda plan: next(s for s in plan.stages if s.device == "GPU0 RTX 4090")  # noqa: E731
        self.assertAlmostEqual(on_card(slow).seconds_per_token / on_card(slow).n_layers,
                               on_card(usual).seconds_per_token / on_card(usual).n_layers)

    def test_the_table_says_what_is_read_from_the_drive(self) -> None:
        plan = make_plan(moe(), card(), FAST, context=4096)
        text = _placement(Candidate({"id": "m"}, moe(), plan))
        self.assertIn(f"{plan.disk_bytes / GIB:.0f} GiB of experts read from the drive", text)
        self.assertIn("experts left on the drive", cli.format_plan(plan))


class CommandTest(unittest.TestCase):
    def test_the_file_stays_mapped(self) -> None:
        model = moe()
        plan = make_plan(model, card(), FAST, context=4096)
        cmd = llama_command(plan, model, card(), threads=18, ram_bytes=FAST.ram_bytes)
        self.assertNotIn("-lm", cmd.args)  # (read into RAM, the model would not fit)
        self.assertNotIn("--no-host", cmd.args)
        self.assertEqual((arg(cmd, "-ngl"), arg(cmd, "-dev"), arg(cmd, "-t")), ("999", "CUDA0", "18"))
        self.assertIn("--no-op-offload", cmd.args)
        self.assertNotIn("-ub", cmd.args)
        # the experts of the first layers are pinned to the CPU; the last layers keep theirs on the card
        self.assertTrue(arg(cmd, "-ot").startswith(r"blk\.(0|1|2|"))
        self.assertEqual(cmd.cpu_expert_layers, list(range(len(cmd.cpu_expert_layers))))
        self.assertEqual(len(cmd.cpu_expert_layers) * int(2.6 * GIB), plan.expert_ram_bytes)
        self.assertTrue(any("memory-mapped" in n and "stay on the drive" in n for n in cmd.notes))
        # the server's RAM is limited, and only short prompts warm it up
        self.assertEqual(cmd.working_set_bytes, FAST.ram_bytes - WORKING_SET_MARGIN)
        self.assertEqual(cmd.warmup_sizes, WARMUP_PROMPTS_SHORT)

    def test_no_limit_for_other_plans(self) -> None:
        model = moe(expert_gib=0.6)
        plan = make_plan(model, card(), FAST, context=4096)
        cmd = llama_command(plan, model, card(), threads=18, ram_bytes=FAST.ram_bytes)
        self.assertEqual((cmd.working_set_bytes, cmd.warmup_sizes), (0, None))

    def test_the_limit_is_set_when_the_server_starts(self) -> None:
        proc = mock.Mock()
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        proc.returncode = 0
        said: list[str] = []
        log = mock.Mock()
        log.say.side_effect = said.append
        command = LlamaCommand(args=[], env={}, working_set_bytes=14 * GIB)
        with mock.patch.object(llamacpp, "spawn", return_value=(proc, childproc.Guard(True, "test"))), \
                mock.patch.object(llamacpp, "limit_working_set", return_value=None) as limit:
            llamacpp.run("llama-bench", command, "m.gguf", log=log)
        limit.assert_called_once_with(proc, 14 * GIB)
        self.assertTrue(any("may keep 14.0 GiB in RAM at most" in line for line in said))
        # a limit that cannot be set is said, and the model still starts
        said.clear()
        with mock.patch.object(llamacpp, "spawn", return_value=(proc, childproc.Guard(True, "test"))), \
                mock.patch.object(llamacpp, "limit_working_set", return_value="SetProcessWorkingSetSizeEx failed (5)"):
            self.assertEqual(llamacpp.run("llama-bench", command, "m.gguf", log=log), 0)
        self.assertTrue(any(line.startswith("warning: no limit on the RAM") for line in said))
        # ... and a plan without one sets none
        with mock.patch.object(llamacpp, "spawn", return_value=(proc, childproc.Guard(True, "test"))), \
                mock.patch.object(llamacpp, "limit_working_set") as limit:
            llamacpp.run("llama-bench", LlamaCommand(args=[], env={}), "m.gguf", log=log)
        limit.assert_not_called()

    @unittest.skipIf(sys.platform == "win32", "Windows sets the limit")
    def test_other_systems_need_no_limit(self) -> None:
        self.assertEqual(childproc.limit_working_set(mock.Mock(), 8 * GIB), "")

    @unittest.skipUnless(sys.platform == "win32", "the working set limit is a Windows setting")
    def test_windows_limits_a_running_process(self) -> None:
        import subprocess

        proc = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(30)"])
        try:
            self.assertIsNone(childproc.limit_working_set(proc, 512 * 2**20))
        finally:
            proc.kill()
            proc.wait()


class ProbeTest(unittest.TestCase):
    def file(self, size: int) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "model.gguf")
        with open(path, "wb") as f:
            f.truncate(size)
        return path

    def test_a_split_model_is_probed_in_its_largest_part(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        sizes = {1: 5, 2: 300, 3: 200}  # (the first part of a split model may hold only the header)
        for i, n in sizes.items():
            with open(os.path.join(tmp.name, f"m-{i:05d}-of-00003.gguf"), "wb") as f:
                f.truncate(n)
        first = os.path.join(tmp.name, "m-00001-of-00003.gguf")
        self.assertEqual(diskprobe.largest_part(first), os.path.join(tmp.name, "m-00002-of-00003.gguf"))
        os.remove(os.path.join(tmp.name, "m-00003-of-00003.gguf"))
        self.assertEqual(diskprobe.largest_part(first), first)  # (incomplete: left to the model's reading)
        one = self.file(10)
        self.assertEqual(diskprobe.largest_part(one), one)

    def test_places_spread_over_the_file(self) -> None:
        offsets = diskprobe._offsets(1000 * diskprobe.BLOCK + 5)
        self.assertEqual(len(offsets), diskprobe.BLOCKS)
        self.assertEqual(offsets[0], 0)
        self.assertTrue(all(o % diskprobe.BLOCK == 0 for o in offsets))
        self.assertEqual(sorted(set(offsets)), offsets)
        self.assertGreater(offsets[-1], 900 * diskprobe.BLOCK)
        self.assertLessEqual(offsets[-1] + diskprobe.BLOCK, 1000 * diskprobe.BLOCK + 5)
        self.assertEqual(len(diskprobe._offsets(3 * diskprobe.BLOCK)), 3)  # a small file: its whole blocks
        self.assertEqual(diskprobe._offsets(diskprobe.BLOCK - 1), [])

    def test_the_rate_is_bytes_over_seconds(self) -> None:
        path = self.file(200 * diskprobe.BLOCK)
        read: list[int] = []
        closed: list[bool] = []

        def reader(p):
            self.assertEqual(p, path)
            return (lambda offset: read.append(offset) or diskprobe.BLOCK), (lambda: closed.append(True))

        rate = diskprobe.read_rate(path, reader=reader, clock=FakeClock(0.5))  # half a second for all of it
        self.assertEqual(sorted(read), diskprobe._offsets(200 * diskprobe.BLOCK))
        self.assertEqual(closed, [True])
        self.assertAlmostEqual(rate, diskprobe.BLOCKS * diskprobe.BLOCK / 0.5)

    def test_a_drive_too_slow_is_not_read_to_the_end(self) -> None:
        path = self.file(200 * diskprobe.BLOCK)
        read: list[int] = []
        clock = FakeClock(0.0, step=1.0)  # every look at the clock is a second later
        rate = diskprobe.read_rate(path, reader=lambda p: ((lambda o: read.append(o) or diskprobe.BLOCK), lambda: None),
                                   clock=clock)
        self.assertLess(len(read), diskprobe.BLOCKS)
        self.assertGreater(len(read), 0)
        self.assertGreater(rate, 0)

    def test_what_cannot_be_measured(self) -> None:
        self.assertIsNone(diskprobe.read_rate(os.path.join(tempfile.gettempdir(), "no-such-model.gguf")))
        self.assertIsNone(diskprobe.read_rate(self.file(100)))  # smaller than a block
        path = self.file(4 * diskprobe.BLOCK)
        self.assertIsNone(diskprobe.read_rate(path, reader=lambda p: None))  # no read past the file cache here

        def failing(p):
            def read(offset):
                raise OSError("read error")
            return read, lambda: None
        self.assertIsNone(diskprobe.read_rate(path, reader=failing))

    def test_a_real_file(self) -> None:
        # this system's own unbuffered read, where the folder for temporary files allows one
        path = self.file(8 * diskprobe.BLOCK)
        rate = diskprobe.read_rate(path)
        if rate is not None:
            self.assertGreater(rate, 0)

    def test_mapped_pages_come_in_more_slowly(self) -> None:
        self.assertEqual(diskprobe.mapped_rate(None), 0.0)
        self.assertAlmostEqual(diskprobe.mapped_rate(4e9), 4e9 * diskprobe.MAPPED_SHARE)
        self.assertLess(diskprobe.MAPPED_SHARE, 1)

    def test_the_largest_model_of_the_folder(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.assertIsNone(diskprobe.largest_gguf(tmp.name))
        os.makedirs(os.path.join(tmp.name, "a", "b"))
        for name, size in (("small.gguf", 10), (os.path.join("a", "b", "large.GGUF"), 30), ("notes.txt", 99)):
            with open(os.path.join(tmp.name, name), "wb") as f:
                f.truncate(size)
        self.assertEqual(diskprobe.largest_gguf(tmp.name), os.path.join(tmp.name, "a", "b", "large.GGUF"))
        self.assertIsNone(diskprobe.largest_gguf(os.path.join(tmp.name, "nowhere")))


class FakeClock:
    """A clock that says ``start`` first, then ``start + total`` (or ``step`` more on every look)."""

    def __init__(self, total: float, step: float = 0.0) -> None:
        self.total, self.step, self.looks = total, step, 0

    def __call__(self) -> float:
        self.looks += 1
        if self.step:
            return (self.looks - 1) * self.step
        return 0.0 if self.looks == 1 else self.total


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.rig = os.path.join(tmp.name, "rig.json")
        with open(self.rig, "w", encoding="utf-8") as f:
            json.dump({"gpus": [{"name": "RTX 4090", "vram_gib": 24.0, "bandwidth_gbs": 756, "llama_device": "CUDA0"}],
                       "host": {"ram_for_weights_gib": 16, "cpu_bandwidth_gbs": 20, "expert_bandwidth_gbs": 17,
                                "threads": 18}}, f)
        self.model = os.path.join(tmp.name, "moe.json")
        with open(self.model, "w", encoding="utf-8") as f:
            f.write(moe().to_json())

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_the_drive_counts_only_in_fortissimo_mode(self) -> None:
        code, out, err = self.cli("plan", self.model, "--rig", self.rig, "--ctx", "4096", "--disk-gbs", "1.2")
        self.assertEqual(code, 1)  # (the rate alone does not ask for such a plan)
        self.assertIn("does not fit", err)
        code, out, err = self.cli("args", self.model, "--rig", self.rig, "--ctx", "4096", "--pool-ram", "--disk-gbs", "1.2")
        self.assertEqual(code, 0, err)
        self.assertIn("experts left on the drive", out)
        self.assertIn("stay in the model file", out)
        self.assertNotIn("-lm none", out)
        self.assertIn("no other PC lends its RAM", err)

    def test_zero_turns_it_off(self) -> None:
        code, out, err = self.cli("plan", self.model, "--rig", self.rig, "--ctx", "4096", "--pool-ram", "--disk-gbs", "0")
        self.assertEqual(code, 1)
        self.assertIn("does not fit", err)

    def test_the_file_given_is_measured(self) -> None:
        # (a profile has no file to read: nothing is measured, and the model does not fit)
        with mock.patch.object(cli.diskprobe, "read_rate") as probe:
            code, out, err = self.cli("plan", self.model, "--rig", self.rig, "--ctx", "4096", "--pool-ram")
        probe.assert_not_called()
        self.assertEqual(code, 1)
        gguf = os.path.join(self.dir, "model.gguf")
        with open(gguf, "wb") as f:
            f.truncate(16)
        with mock.patch.object(cli, "_named_model", return_value=(moe(), gguf)), \
                mock.patch.object(cli.diskprobe, "read_rate", return_value=4e9) as probe:
            code, out, err = self.cli("plan", gguf, "--rig", self.rig, "--ctx", "4096", "--pool-ram")
        self.assertEqual(code, 0, err)
        probe.assert_called_once_with(gguf)
        self.assertIn("drive: the model file's drive reads at 4.00 GB/s", err)
        self.assertIn("experts left on the drive", out)
        # a drive that cannot be measured: said, and no such plan
        with mock.patch.object(cli, "_named_model", return_value=(moe(), gguf)), \
                mock.patch.object(cli.diskprobe, "read_rate", return_value=None):
            code, out, err = self.cli("plan", gguf, "--rig", self.rig, "--ctx", "4096", "--pool-ram")
        self.assertEqual(code, 1)
        self.assertIn("could not be measured", err)


class UpTest(UpCase):
    """`up --mode fortissimo` on one PC with a 24 GB card, 16 GiB of RAM for weights and a 108 GiB MoE model."""

    def setUp(self) -> None:
        super().setUp()
        self.rig = os.path.join(self.home, "rig.json")
        with open(self.rig, "w", encoding="utf-8") as f:
            json.dump({"gpus": [{"name": "RTX 4090", "vram_gib": 24.0, "bandwidth_gbs": 756, "llama_device": "CUDA0"}],
                       "host": {"ram_for_weights_gib": 16, "cpu_bandwidth_gbs": 20, "expert_bandwidth_gbs": 17,
                                "threads": 18}}, f)
        self.gguf = os.path.join(self.home, "big-moe.gguf")
        with open(self.gguf, "wb") as f:
            f.truncate(16)
        self.remote = os.path.join(self.home, "remote.json")
        with open(self.remote, "w", encoding="utf-8") as f:
            json.dump({"gpus": entries(ram_gib=100.0)}, f)
        for patch in (mock.patch.object(cli, "_load_model", return_value=moe()),
                      mock.patch.object(cli.worker, "unreachable_servers", return_value=[]),
                      mock.patch.object(cli.hub, "pull_mtp", side_effect=LookupError("the repository has no MTP head"))):
            patch.start()
            self.addCleanup(patch.stop)

    def start(self, *args: str, rate: float | None = 4e9) -> tuple[int, str]:
        with mock.patch.object(cli.diskprobe, "read_rate", return_value=rate) as self.probe:
            return self.up("--model", self.gguf, "--rig", self.rig, "--ctx", "4096", "--mode", "fortissimo", *args)

    def test_the_model_runs_from_this_pcs_drive(self) -> None:
        code, err = self.start()
        self.assertEqual(code, 0, err)
        if os.environ.get("SHOW_UP"):
            print(err)
        self.probe.assert_called_once_with(self.gguf)
        command, _, extra = cli.run.call_args.args[1:]
        self.assertEqual(command.rpc_servers, [])
        self.assertNotIn("-lm", command.args)
        self.assertGreater(command.working_set_bytes, 0)
        self.assertEqual(command.warmup_sizes, WARMUP_PROMPTS_SHORT)
        self.assertEqual(extra[extra.index("--cache-ram") + 1], "0")  # the RAM is for the experts
        self.assertIn("drive: the model file's drive reads at 4.00 GB/s", err)
        self.assertIn("note: Fortissimo mode:", err)
        self.assertIn("stay in its file on this PC's drive", err)
        self.assertNotIn("other PCs' RAM", err.split("note: Fortissimo mode:")[1].splitlines()[0])

    def test_no_mtp_head_when_experts_are_read_from_the_drive(self) -> None:
        # (measured on one PC, 2026-12-09: the head halved the speed there; it is not even downloaded)
        cli.hub.pull_mtp.reset_mock()
        with mock.patch.object(cli, "_mtp_head") as head:
            code, err = self.start()
        self.assertEqual(code, 0, err)
        head.assert_not_called()
        self.assertNotIn("-md", cli.run.call_args.args[3])
        self.assertIn("generating without the MTP head: experts are read from the model file on the drive", err)
        # with the drive left out (other PCs' RAM holds the layers) the head is looked for as before
        with mock.patch.object(cli, "_mtp_head", return_value=None) as head:
            code, err = self.start("--remote", self.remote, "--disk-gbs", "0")
        self.assertEqual(code, 0, err)
        head.assert_called_once()
        self.assertNotIn("experts are read from the model file", err)

    def test_not_in_the_usual_mode(self) -> None:
        with mock.patch.object(cli.diskprobe, "read_rate", return_value=4e9) as probe:
            code, err = self.up("--model", self.gguf, "--rig", self.rig, "--ctx", "4096")
        self.assertEqual(code, 1)
        self.assertIn("does not fit", err)
        probe.assert_not_called()

    def test_the_faster_of_the_drive_and_the_other_pcs_ram(self) -> None:
        code, err = self.start("--remote", self.remote)
        self.assertEqual(code, 0, err)
        command = cli.run.call_args.args[1]
        self.assertGreater(command.working_set_bytes, 0)
        self.assertNotIn("192.168.10.2:50055", command.rpc_servers)
        self.assertIn("faster than keeping layers in other PCs' RAM", err)
        # a hard disk: the other PC's RAM holds the layers instead
        code, err = self.start("--remote", self.remote, rate=0.1e9)
        self.assertEqual(code, 0, err)
        command = cli.run.call_args.args[1]
        self.assertEqual(command.working_set_bytes, 0)
        self.assertIn("192.168.10.2:50055", command.rpc_servers)
        self.assertIn("kept in the RAM of another PC", err)

    def test_a_rate_given_is_not_measured(self) -> None:
        code, err = self.start("--disk-gbs", "1.5")
        self.assertEqual(code, 0, err)
        self.probe.assert_not_called()
        code, err = self.start("--disk-gbs", "0")
        self.assertEqual(code, 1)
        self.assertIn("does not fit", err)


if __name__ == "__main__":
    unittest.main()
