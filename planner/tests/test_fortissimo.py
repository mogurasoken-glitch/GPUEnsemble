"""Fortissimo mode: the RAM that other PCs lend holds the layers that fit on no card."""

import contextlib
import dataclasses
import io
import json
import os
import tempfile
import time
import unittest
from unittest import mock

from gpuensemble_planner import cli, monitor, mtp, worker
from gpuensemble_planner.devices import (GIB, LENT_RAM_BANDWIDTH, RPC_GATE_OVERHEAD, RPC_LAN_OVERHEAD, Device, Host,
                                         lent_ram, lent_ram_port, load_gpus)
from gpuensemble_planner.llamabin import Install
from gpuensemble_planner.llamacpp import llama_command
from gpuensemble_planner.model import LayerProfile, ModelProfile
from gpuensemble_planner.plan import PlanError, _Prefix, _stage_cost, lent_ram_note, make_plan, plan_on_other_pc
from gpuensemble_planner.recommend import Candidate, _placement

try:  # run by discover (-s tests) or by name (tests.test_fortissimo)
    from test_up import UpCase
except ImportError:
    from tests.test_up import UpCase

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
HOST = Host(int(16 * GIB), 20e9, 17e9, expert_path="cpu")


def arg(cmd, flag):
    return cmd.args[cmd.args.index(flag) + 1]


def dense(n_layers: int, layer_gib: float) -> ModelProfile:
    return ModelProfile("d", "llama", [LayerProfile(int(layer_gib * GIB), 0, 4096)] * n_layers,
                        int(0.5 * GIB), int(0.3 * GIB))


def moe(n_layers: int = 40, dense_gib: float = 0.1, expert_gib: float = 1.4) -> ModelProfile:
    layers = [LayerProfile(int(dense_gib * GIB), int(expert_gib * GIB), 1024)] * n_layers
    return ModelProfile("m", "moe", layers, int(0.3 * GIB), int(0.3 * GIB), n_expert=128, n_expert_used=8)


def entries(ram_gib: float = 48.0, address: str = "192.168.10.2", **more) -> list[dict]:
    """Two cards of another PC as its worker tells them, the first with the RAM it lends."""
    cards = [{"name": f"GPU{i} RTX 2080 SUPER on {address}", "vram_gib": 8.0, "reserve_gib": 1.0, "bandwidth_gbs": 372,
              "rpc": f"{address}:50052", "llama_device": f"CUDA{i}", **more} for i in range(2)]
    cards[0]["lend_ram"] = {"port": 50055, "ram_gib": ram_gib, "threads": 16}
    return cards


def here() -> list[Device]:
    return [Device("GPU0 RTX 4090", int(24 * GIB), 756e9, llama_device="CUDA0")]


class LentRamTest(unittest.TestCase):
    def test_the_ram_a_worker_lends_is_a_device_of_its_own_server(self) -> None:
        [ram] = lent_ram(entries())
        self.assertEqual((ram.name, ram.rpc, ram.llama_device), ("RAM on 192.168.10.2", "192.168.10.2:50055", "CPU"))
        self.assertTrue(ram.ram and ram.is_remote)
        self.assertEqual((ram.vram_bytes, ram.usable_bytes), (48 * GIB, 48 * GIB))  # the worker kept its margin
        self.assertEqual((ram.bandwidth, ram.pc_threads), (LENT_RAM_BANDWIDTH, 16))
        self.assertEqual((ram.rpc_slot, ram.rpc_cards), (0, 1))
        self.assertEqual(ram.rpc_overhead, RPC_LAN_OVERHEAD)

    def test_the_cards_stay_as_they_were(self) -> None:
        # A main PC that does not pool RAM, or runs an older version, reads the same two cards.
        cards = load_gpus(entries())
        self.assertEqual([(d.rpc_slot, d.rpc_cards, d.ram) for d in cards], [(0, 2, False), (1, 2, False)])
        self.assertEqual({d.rpc for d in cards}, {"192.168.10.2:50052"})

    def test_the_way_there_is_the_way_to_the_cards(self) -> None:
        # the gate and the measured round trip count for the RAM's server as for the cards'
        [ram] = lent_ram(entries(gate=True))
        self.assertAlmostEqual(ram.rpc_overhead, RPC_LAN_OVERHEAD + RPC_GATE_OVERHEAD)
        [far] = lent_ram(entries(gate=True, rpc_overhead_ms=18.0, rtt_ms=8.0, network_gbs=0.05))
        self.assertAlmostEqual(far.rpc_overhead, 0.018)
        self.assertTrue(far.is_far)
        self.assertEqual(far.network_bandwidth, 0.05e9)

    def test_no_ram_lent(self) -> None:
        cards = entries()
        del cards[0]["lend_ram"]
        self.assertEqual(lent_ram(cards), [])
        self.assertEqual(lent_ram(entries(ram_gib=0)), [])
        # a worker that tells no port listens on the usual one
        cards[0]["lend_ram"] = {"ram_gib": 8}
        self.assertEqual(lent_ram(cards)[0].rpc, f"192.168.10.2:{lent_ram_port(50052)}")
        # local cards (a rig file) lend nothing
        self.assertEqual(lent_ram([{"name": "x", "vram_gib": 8, "lend_ram": {"ram_gib": 8}}]), [])


class PlanTest(unittest.TestCase):
    def devices(self, pool: bool, *pcs: list[dict]) -> list[Device]:
        told = [e for pc in pcs or (entries(),) for e in pc]
        return here() + load_gpus(told) + (lent_ram(told) if pool else [])

    def test_a_model_too_large_for_the_cards_and_this_pcs_ram_fits_with_lent_ram(self) -> None:
        model = moe()  # 60 GiB: the cards hold about 33, this PC's RAM 16
        with self.assertRaisesRegex(PlanError, "does not fit"):
            make_plan(model, self.devices(False), HOST, context=4096)
        devices = self.devices(True)
        plan = make_plan(model, devices, HOST, context=4096)
        [ram] = [s for s in plan.stages if s.ram]
        self.assertEqual(ram.device, "RAM on 192.168.10.2")
        self.assertGreater(ram.n_layers, 0)
        # whole layers: nothing of them is left to this PC's CPU
        self.assertEqual(ram.expert_fraction_on_gpu, 1.0)
        self.assertEqual(ram.weight_bytes, ram.n_layers * (int(0.1 * GIB) + int(1.4 * GIB)))
        self.assertLessEqual(ram.used_bytes, ram.capacity_bytes)
        # every layer is placed once, in order
        placed = sorted((s.first_layer, s.last_layer) for s in plan.stages if s.n_layers)
        self.assertEqual(placed[0][0], plan.cpu_layers)
        self.assertEqual(placed[-1][1], model.n_layers - 1)
        for (_, last), (first, _) in zip(placed, placed[1:]):
            self.assertEqual(first, last + 1)
        self.assertLessEqual(plan.cpu_bytes, HOST.ram_bytes)
        self.assertTrue(any("kept in the RAM on 192.168.10.2" in n and "192.168.10.2:50055" in n for n in plan.notes))
        self.assertIn("kept in the RAM of another PC", lent_ram_note(plan, devices))
        self.assertIn("every start sends", lent_ram_note(plan, devices))

    def test_ram_whose_server_keeps_the_weights(self) -> None:
        told = entries(cache=True, fetch=True)
        told[0]["lend_ram"].update(cache=True, fetch=True)
        [dev] = lent_ram(told)
        self.assertEqual((dev.rpc_cache, dev.rpc_fetch, dev.rpc_fetch_at), (True, True, "192.168.10.2:50052"))
        devices = here() + load_gpus(told) + [dev]
        plan = make_plan(moe(), devices, HOST, context=4096)
        note = lent_ram_note(plan, devices)
        self.assertIn("the first start sends", note)
        self.assertIn("later starts send only hashes", note)
        self.assertTrue(any("kept in the RAM on 192.168.10.2" in n and "only their hashes" in n for n in plan.notes))
        # an older worker tells no such thing: sent every time, as before
        [old] = lent_ram(entries())
        self.assertEqual((old.rpc_cache, old.rpc_fetch), (False, False))
        # fetch without cache is nothing
        told[0]["lend_ram"].pop("cache")
        self.assertEqual(lent_ram(told)[0].rpc_fetch, False)

    def test_the_cpu_there_is_slower_than_a_card(self) -> None:
        # the same layers cost more in lent RAM than on a card: the plan fills the cards first
        devices = self.devices(True)
        plan = make_plan(moe(), devices, HOST, context=4096)
        by_name = {s.device: s for s in plan.stages}
        for card in ("GPU0 RTX 4090", "GPU0 RTX 2080 SUPER on 192.168.10.2", "GPU1 RTX 2080 SUPER on 192.168.10.2"):
            self.assertGreater(by_name[card].n_layers, 0, card)
        ram = by_name["RAM on 192.168.10.2"]
        self.assertGreater(ram.seconds_per_token / ram.n_layers,
                           by_name["GPU0 RTX 4090"].seconds_per_token / by_name["GPU0 RTX 4090"].n_layers)

    def test_a_model_that_fits_on_the_cards_leaves_the_ram_alone(self) -> None:
        devices = self.devices(True)
        plan = make_plan(dense(40, 0.4), devices, HOST, context=4096)
        self.assertFalse(any(s.ram and s.n_layers for s in plan.stages))
        self.assertEqual(plan.cpu_layers, 0)
        self.assertIn("no other PC's RAM is used", lent_ram_note(plan, devices))
        cmd = llama_command(plan, dense(40, 0.4), devices)
        self.assertNotIn("192.168.10.2:50055", cmd.rpc_servers)

    def test_a_pc_that_is_not_needed_is_not_used(self) -> None:
        # two PCs lend RAM; the model needs only one of them beside the cards
        model = moe()
        devices = self.devices(True, entries(), entries(address="192.168.10.3"))
        plan = make_plan(model, devices, HOST, context=4096)
        used = [s.device for s in plan.stages if s.ram and s.n_layers]
        self.assertLessEqual(len(used), 1)
        cmd = llama_command(plan, model, devices)
        self.assertEqual(len([s for s in cmd.rpc_servers if s.endswith(":50055")]), len(used))

    def test_the_command_names_the_ram_as_a_device_of_its_server(self) -> None:
        model = moe()
        devices = self.devices(True)
        plan = make_plan(model, devices, HOST, context=4096, mode="whole")
        cmd = llama_command(plan, model, devices, threads=16, ram_bytes=HOST.ram_bytes)
        # the cards' server first (RPC0, RPC1), then the server for the RAM (RPC2)
        self.assertEqual(cmd.rpc_servers, ["192.168.10.2:50052", "192.168.10.2:50055"])
        stages = [s for s in plan.stages if s.n_layers]
        names = arg(cmd, "-dev").split(",")
        self.assertEqual(len(names), len(stages))
        self.assertEqual(names[[s.ram for s in stages].index(True)], "RPC2")
        # whole numbers of layers, the output with the last device
        counts = [int(c) for c in arg(cmd, "-ts").split(",")]
        self.assertEqual(counts, [s.n_layers for s in stages[:-1]] + [stages[-1].n_layers + 1])
        self.assertEqual(sum(counts) + plan.cpu_layers, model.n_layers + 1)

    def test_lent_ram_holds_whole_layers_in_moe_mode_too(self) -> None:
        # moe mode: experts of a card's layers may stay in this PC's RAM (-ot ...=CPU); a layer that
        # another PC keeps in its RAM is there whole, experts and all, and is priced that way
        model = moe()
        [ram] = lent_ram(entries())
        pre = _Prefix(model, 4096)
        seconds, weights, in_ram, fraction, path = _stage_cost(model, pre, ram, HOST, 0, 30, False, "moe")
        self.assertEqual((weights, in_ram, fraction, path), (sum(pre.span(0, 30)[:2]), 0, 1.0, ""))
        self.assertEqual(_stage_cost(model, pre, ram, HOST, 0, 30, False, "moe"),
                         _stage_cost(model, pre, ram, HOST, 0, 30, False, "whole"))
        self.assertIsNone(_stage_cost(model, pre, ram, HOST, 0, 33, False, "moe"))  # 49.5 GiB in 48
        # ... so a plan in moe mode never lists such a layer's experts for this PC's CPU
        host = dataclasses.replace(HOST, ram_bytes=30 * GIB)
        devices = self.devices(True)
        plan = make_plan(model, devices, host, context=4096, mode="moe")
        cmd = llama_command(plan, model, devices, threads=16, ram_bytes=host.ram_bytes)
        for s in plan.stages:
            if s.ram and s.n_layers:
                self.assertFalse(set(range(s.first_layer, s.last_layer + 1)) & set(cmd.cpu_expert_layers))

    def test_ram_alone_is_no_pc_that_holds_the_model_on_its_cards(self) -> None:
        # 20 GiB: more than that PC's two cards, less than the RAM it lends
        model = dense(40, 0.5)
        devices = self.devices(True)
        self.assertIsNone(plan_on_other_pc(model, devices, HOST, 4096))
        plan = make_plan(model, devices, HOST, context=4096)
        self.assertEqual(plan.other_pc, "")

    def test_the_table_says_where_the_layers_are(self) -> None:
        model = moe()
        plan = make_plan(model, self.devices(True), HOST, context=4096)
        text = _placement(Candidate({"id": "m"}, model, plan))
        self.assertIn("3 GPUs", text)
        self.assertIn("layers in other PCs' RAM", text)

    def test_the_monitor_asks_only_the_workers_of_cards(self) -> None:
        model = moe()
        devices = self.devices(True)
        plan = make_plan(model, devices, HOST, context=4096)
        run = monitor.run_info(plan, devices, "m", "127.0.0.1", 8080)
        self.assertEqual([s["ram"] for s in run["stages"]], [s.ram for s in plan.stages])
        self.assertEqual(monitor.remote_endpoints(run), ["192.168.10.2:50052"])


class MtpTest(unittest.TestCase):
    def test_room_for_the_head_is_kept_before_the_plan(self) -> None:
        head = mtp.MtpHead("h.gguf", card_bytes=1 * GIB, ram_bytes=3 * GIB)
        devices = here() + load_gpus(entries()) + lent_ram(entries())
        kept, host, card = mtp.reserve(devices, HOST, head)
        self.assertEqual(card.name, "GPU0 RTX 4090")  # this PC's card, never another PC's
        self.assertEqual(card.usable_bytes, devices[0].usable_bytes - 1 * GIB)
        self.assertEqual([d.usable_bytes for d in kept[1:]], [d.usable_bytes for d in devices[1:]])
        self.assertEqual(host.ram_bytes, HOST.ram_bytes - 3 * GIB)
        self.assertEqual(devices[0].reserve_bytes, 1 * GIB)  # the caller's list is left as it was
        # no card of this PC: the whole head in RAM
        kept, host, card = mtp.reserve(devices[1:], HOST, head)
        self.assertIsNone(card)
        self.assertEqual(host.ram_bytes, HOST.ram_bytes - mtp.ram_needed(head, None))


def detected() -> list[Device]:
    return [Device("GPU0 NVIDIA GeForce RTX 3050", int(4 * GIB), 150e9, llama_device="CUDA0")]


class FakeInstall(Install):
    def __init__(self, folder: str) -> None:
        self.folder = folder

    def tool(self, name: str) -> str:
        return Install("b1", "cuda", self.folder).tool(name)


class WorkerTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        open(os.path.join(self.dir, "ggml-rpc-server.exe"), "w").close()
        self.logs: list[str] = []
        self.ran: list[list[str]] = []
        self.beside: list[list[str]] = []
        self.closed: list[bool] = []
        for name, value in (("physical_ram_bytes", lambda: 64 * GIB), ("available_ram_bytes", lambda: 50 * GIB),
                            ("lent_ram_threads", lambda: 6)):
            patch = mock.patch.object(worker, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def start(self, host="127.0.0.1", port=50052, cache=False, **kw):
        out = io.StringIO()

        def run(argv, log):
            self.ran.append(argv)
            return 0

        def beside(argv, log):
            self.beside.append(argv)
            return mock.Mock(close=lambda: self.closed.append(True))

        kw.setdefault("reachability", lambda host: [])
        kw.setdefault("beside", beside)
        kw.setdefault("disk_free", lambda: 500 * GIB)
        kw.setdefault("cached", lambda: 0)
        code = worker.start(host, port, None, cache, detect=detected, install=lambda: FakeInstall(self.dir),
                            log=self.logs.append, out=out, run=run, **kw)
        return code, json.loads(out.getvalue())["gpus"]

    def test_a_second_server_for_the_cpu(self) -> None:
        code, told = self.start(host="192.168.10.3", allow_any=True, lend_ram=True)
        self.assertEqual(code, 0)
        [cards] = self.ran
        self.assertEqual(cards[1:], ["-H", "192.168.10.3", "-p", "50052", "-d", "CUDA0"])  # as without it
        [ram] = self.beside
        self.assertEqual(ram[1:], ["-H", "192.168.10.3", "-p", "50055", "-d", "CPU", "-t", "6"])
        self.assertEqual(ram[0], cards[0])
        self.assertEqual(self.closed, [True])  # it stops with the worker
        # what is free now less the margin (50 - 3), not the share of the whole RAM (51.2)
        self.assertEqual(told[0]["lend_ram"], {"port": 50055, "ram_gib": 47.0, "threads": 6})
        [dev] = lent_ram(told)
        self.assertEqual((dev.rpc, dev.vram_bytes, dev.pc_threads), ("192.168.10.3:50055", 47 * GIB, 6))
        self.assertNotIn("pc_ram_gib", told[0])  # (that is for --serve)
        self.assertTrue(any("RAM is lent too, on port 50055" in line for line in self.logs))

    def test_with_cache_the_ram_server_keeps_the_weights_too(self) -> None:
        code, told = self.start(host="192.168.10.3", allow_any=True, lend_ram=True, cache=True, fetch=True)
        self.assertEqual(code, 0)
        [cards] = self.ran
        [ram] = self.beside
        self.assertEqual((cards[-1], ram[-1]), ("-c", "-c"))
        self.assertEqual(told[0]["lend_ram"],
                         {"port": 50055, "ram_gib": 47.0, "threads": 6, "cache": True, "fetch": True})
        [dev] = lent_ram(told)
        self.assertEqual((dev.rpc, dev.rpc_cache, dev.rpc_fetch, dev.rpc_fetch_at),
                         ("192.168.10.3:50055", True, True, "192.168.10.3:50052"))
        self.assertTrue(any("kept on its disk too" in line for line in self.logs))

    def test_a_disk_without_room_for_the_lent_ram_keeps_nothing_of_it(self) -> None:
        # 64 GiB of RAM: up to 51.2 GiB lent, so 61.2 GiB of room are wanted
        code, told = self.start(lend_ram=True, cache=True, disk_free=lambda: 60 * GIB)
        self.assertEqual(code, 0)
        [cards] = self.ran
        [ram] = self.beside
        self.assertEqual(cards[-1], "-c")  # the cards' share is kept as before
        self.assertNotIn("-c", ram)
        self.assertNotIn("cache", told[0]["lend_ram"])
        self.assertTrue(any("every load sends them again" in line for line in self.logs))
        code, _ = self.start(lend_ram=True, cache=True, disk_free=lambda: None)
        self.assertNotIn("-c", self.beside[-1])

    def test_weights_kept_before_count_as_room(self) -> None:
        # the laptop after the first load: 32 GiB free, 40 GiB of the model in the cache
        code, told = self.start(lend_ram=True, cache=True, disk_free=lambda: 32 * GIB, cached=lambda: 40 * GIB)
        self.assertEqual(self.beside[-1][-1], "-c")
        self.assertTrue(told[0]["lend_ram"]["cache"])
        code, _ = self.start(lend_ram=True, cache=True, disk_free=lambda: 32 * GIB, cached=lambda: 20 * GIB)
        self.assertNotIn("-c", self.beside[-1])
        self.assertTrue(any("(and 20 GiB in the cache)" in line for line in self.logs))

    def test_the_size_of_the_cache(self) -> None:
        mock.patch.stopall()
        folder = os.path.join(self.dir, "rpc")
        os.makedirs(os.path.join(folder, "sub"))
        for name, size in (("a", 100), ("b", 23), (os.path.join("sub", "c"), 1000)):
            with open(os.path.join(folder, name), "wb") as f:
                f.write(b"x" * size)
        self.assertEqual(worker.cached_bytes(folder), 123)
        self.assertEqual(worker.cached_bytes(os.path.join(self.dir, "none")), 0)

    def test_without_cache_nothing_is_kept(self) -> None:
        code, told = self.start(lend_ram=True)
        [ram] = self.beside
        self.assertNotIn("-c", ram)
        self.assertNotIn("cache", told[0]["lend_ram"])

    def test_the_disk_of_a_folder_not_made_yet(self) -> None:
        mock.patch.stopall()
        self.assertGreater(worker.cache_disk_free(os.path.join(self.dir, "a", "b", "rpc")), 0)

    def test_the_ram_server_finds_its_cache_folder(self) -> None:
        import sys
        seen = {}

        def spawn(argv, env):
            seen["env"] = env
            raise OSError("not started")

        with mock.patch.object(worker, "spawn", spawn), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLAMA_CACHE", None)
            with self.assertRaises(OSError):
                worker.Beside([sys.executable, "-p", "1", "-c"], self.logs.append)
            self.assertEqual(os.path.join(seen["env"]["LLAMA_CACHE"], "rpc"), worker.rpc_cache_dir())
            with self.assertRaises(OSError):
                worker.Beside([sys.executable, "-p", "1"], self.logs.append)
            self.assertNotIn("LLAMA_CACHE", seen["env"])

    def test_not_asked_for(self) -> None:
        code, told = self.start()
        self.assertEqual(self.beside, [])
        self.assertNotIn("lend_ram", told[0])

    def test_behind_a_gate_of_its_own(self) -> None:
        port = worker.free_ports(4)
        code, told = self.start(port=port, allow=["127.0.0.1"], lend_ram=True)
        self.assertEqual(code, 0)
        [ram] = self.beside
        self.assertEqual(ram[ram.index("-H") + 1], "127.0.0.1")
        self.assertNotIn(int(ram[ram.index("-p") + 1]), (port, lent_ram_port(port)))
        self.assertEqual(told[0]["lend_ram"]["port"], lent_ram_port(port))
        self.assertTrue(told[0]["gate"])

    def test_ram_that_cannot_be_read_is_not_lent(self) -> None:
        with mock.patch.object(worker, "physical_ram_bytes", lambda: None):
            code, told = self.start(lend_ram=True)
        self.assertEqual((code, self.beside), (0, []))
        self.assertNotIn("lend_ram", told[0])
        self.assertTrue(any("RAM could not be read" in line for line in self.logs))

    def test_a_server_that_does_not_start_leaves_the_cards_lent(self) -> None:
        def broken(argv, log):
            raise OSError("no such program")

        code, _ = self.start(lend_ram=True, beside=broken)
        self.assertEqual((code, len(self.ran)), (0, 1))
        self.assertTrue(any("only its GPUs are lent" in line for line in self.logs))

    def test_the_second_server_stops_when_closed(self) -> None:
        import sys
        said: list[str] = []
        server = worker.Beside([sys.executable, "-c", "import time; time.sleep(60)"], said.append)
        self.assertIsNone(server.proc.poll())
        server.close()
        self.assertIsNotNone(server.proc.poll())
        self.assertFalse(any("ended by itself" in line for line in said))
        # one that ends by itself is said
        gone = worker.Beside([sys.executable, "-c", "raise SystemExit(3)"], said.append)
        gone.proc.wait(timeout=30)
        for _ in range(100):
            if said:
                break
            time.sleep(0.05)
        self.assertTrue(any("ended by itself (exit code 3)" in line for line in said), said)
        gone.close()

    def test_a_server_that_ended_is_no_longer_told(self) -> None:
        # a main PC that asks later is told the cards only (the entries are made again for each one)
        told_later = []

        class Ended:
            ended = True

            def close(self) -> None:
                pass

        def run(argv, log):
            return 0

        real = worker.LiveEntries

        def live(devices, read, entries_of, log):
            told_later.append(entries_of(devices))
            return real(devices, read, entries_of, log)

        with mock.patch.object(worker, "LiveEntries", live):
            code, first = self.start(lend_ram=True, beside=lambda argv, log: Ended())
        self.assertEqual(code, 0)
        self.assertIn("lend_ram", first[0])
        self.assertNotIn("lend_ram", told_later[0][0])

    def test_one_thread_per_core(self) -> None:
        mock.patch.stopall()
        with mock.patch.object(worker, "cpu_topology", lambda: (1, 6)), mock.patch.object(os, "cpu_count", lambda: 12):
            self.assertEqual(worker.lent_ram_threads(), 6)
        with mock.patch.object(worker, "cpu_topology", lambda: None), mock.patch.object(os, "cpu_count", lambda: 12):
            self.assertEqual(worker.lent_ram_threads(), 6)


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.remote = os.path.join(tmp.name, "pc2.json")
        with open(self.remote, "w", encoding="utf-8") as f:
            json.dump({"gpus": entries(ram_gib=60.0)}, f)
        self.model = os.path.join(tmp.name, "moe.json")
        with open(self.model, "w", encoding="utf-8") as f:
            f.write(moe(60).to_json())  # 90 GiB: more than the E5 rig's cards, its RAM and that PC's cards

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_other_pcs_ram_counts_only_when_asked(self) -> None:
        rig = os.path.join(EXAMPLES, "rig-e5-supers.json")
        code, out, err = self.cli("plan", self.model, "--rig", rig, "--remote", self.remote, "--ctx", "4096")
        self.assertEqual(code, 1)
        self.assertIn("does not fit", err)
        code, out, err = self.cli("args", self.model, "--rig", rig, "--remote", self.remote, "--ctx", "4096",
                                  "--pool-ram")
        self.assertEqual(code, 0, err)
        self.assertIn("RAM on 192.168.10.2", out)
        self.assertIn("192.168.10.2:50055", out)
        self.assertIn("remote: 2 GPU(s)", err)

    def test_nobody_lends_ram(self) -> None:
        with open(self.remote, "w", encoding="utf-8") as f:
            json.dump({"gpus": [{k: v for k, v in e.items() if k != "lend_ram"} for e in entries()]}, f)
        rig = os.path.join(EXAMPLES, "rig-e5-supers.json")
        code, out, err = self.cli("plan", self.model, "--rig", rig, "--remote", self.remote, "--pool-ram")
        self.assertEqual(code, 1)
        self.assertIn("no other PC lends its RAM", err)
        self.assertIn("worker --lan --lend-ram", err)

    def test_the_modes_of_up(self) -> None:
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["up", "--mode", "loud"])
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            cli.main(["up", "--help"])
        self.assertIn("fortissimo", out.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            cli.main(["worker", "--help"])
        self.assertIn("--lend-ram", out.getvalue())


class UpTest(UpCase):
    """`up --mode fortissimo` on a small PC: one 8 GB card and 4 GiB of RAM for weights, with another PC
    that lends a card and its RAM. Qwen3-32B (18 GiB) fits only with that RAM."""

    def setUp(self) -> None:
        super().setUp()
        self.rig = os.path.join(self.home, "rig.json")
        with open(self.rig, "w", encoding="utf-8") as f:
            json.dump({"gpus": [{"name": "RTX 2080 SUPER 8GB", "vram_gib": 8.0, "bandwidth_gbs": 362, "pcie_gbs": 3.2}],
                       "host": {"ram_for_weights_gib": 4, "cpu_bandwidth_gbs": 30, "expert_bandwidth_gbs": 23.5,
                                "threads": 12}}, f)
        self.remote = os.path.join(self.home, "remote.json")
        with open(self.remote, "w", encoding="utf-8") as f:
            json.dump({"gpus": [{"name": "GPU0 RTX 3050 on 192.168.10.3", "vram_gib": 4.0, "bandwidth_gbs": 150,
                                 "rpc": "192.168.10.3:50052", "llama_device": "CUDA0",
                                 "lend_ram": {"port": 50055, "ram_gib": 40.0, "threads": 6}}]}, f)
        patch = mock.patch.object(cli.worker, "unreachable_servers", return_value=[])
        patch.start()
        self.addCleanup(patch.stop)

    def fortissimo(self, *args: str, mode: str = "fortissimo") -> tuple[int, str]:
        return self.up("--model", "qwen3-32b", "--rig", self.rig, "--remote", self.remote, "--ctx", "4096",
                       "--mode", mode, *args)

    def test_the_model_runs_with_the_other_pcs_ram(self) -> None:
        with mock.patch.object(cli.hub, "pull_mtp", side_effect=LookupError("the repository has no MTP head")) as head:
            code, err = self.fortissimo(mode="ensemble")
            self.assertEqual(code, 1)  # the usual mode never counts another PC's RAM
            self.assertIn("does not fit", err)
            head.assert_not_called()  # ... nor looks for an MTP head unless asked
            code, err = self.fortissimo()
        self.assertEqual(code, 0, err)
        if os.environ.get("SHOW_UP"):
            print(err)
        head.assert_called_once()  # Fortissimo mode looks for the head by itself; this model has none
        command, _, extra = cli.run.call_args.args[1:]
        self.assertIn("192.168.10.3:50055", command.rpc_servers)
        self.assertNotIn("-md", extra)
        self.assertIn("RAM on 192.168.10.3", err)
        self.assertIn("note: Fortissimo mode:", err)
        self.assertIn("kept in the RAM of another PC", err)
        self.assertNotIn("generating without the MTP head", err)
        self.assertIn("--cache-ram", extra)  # as with any layers on another PC

    def head(self, card_gib: float, ram_gib: float):
        """Stand-ins for the download of a head and the reading of its file."""
        path = os.path.join(self.home, "mtp-head-Q8_0.gguf")
        found = mtp.MtpHead(path, card_bytes=int(card_gib * GIB), ram_bytes=int(ram_gib * GIB))
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(cli.hub, "pull_mtp", return_value=path))
        stack.enter_context(mock.patch.object(cli.mtp, "read_head", return_value=found))
        return stack

    def card_layers(self, err: str) -> int:
        """Layers on this PC's card, from the plan's table as `up` prints it."""
        row = next(line for line in err.splitlines() if line.startswith("RTX 2080 SUPER 8GB"))
        first, last = row.split()[4].split("-")
        return int(last) - int(first) + 1

    def test_the_mtp_head_gets_its_room_first(self) -> None:
        with self.head(card_gib=1.2, ram_gib=1.0):
            code, without = self.fortissimo("--mtp", "off")  # no head, as in the other modes
            self.assertEqual(code, 0, without)
            self.assertNotIn("-md", cli.run.call_args.args[3])
            code, err = self.fortissimo()
            self.assertEqual(code, 0, err)
        extra = cli.run.call_args.args[3]
        self.assertEqual(extra[extra.index("-md") + 1], os.path.join(self.home, "mtp-head-Q8_0.gguf"))
        self.assertEqual(extra[extra.index("-devd") + 1], "CUDA0")
        self.assertIn("drafts 3 tokens ahead (its attention on RTX 2080 SUPER 8GB", err)
        # the card of this PC holds fewer layers with the head beside them
        self.assertLess(self.card_layers(err), self.card_layers(without))

    def test_a_head_the_model_leaves_no_room_for_is_left_out(self) -> None:
        with self.head(card_gib=1.2, ram_gib=59.0):
            code, err = self.fortissimo()
        self.assertEqual(code, 0, err)
        self.assertNotIn("-md", cli.run.call_args.args[3])
        self.assertIn("generating without the MTP head: the model fits only with the room the head would take", err)

    def test_the_own_engine_is_not_used(self) -> None:
        with mock.patch.object(cli.hub, "pull_mtp", side_effect=LookupError("the repository has no MTP head")):
            code, err = self.fortissimo("--engine", "own")
        self.assertEqual(code, 0, err)
        self.assertIn("Fortissimo mode runs the model with llama.cpp", err)

    def test_the_model_picked_by_itself_may_be_slow(self) -> None:
        self.assertEqual(cli.FORTISSIMO_MIN_SPEED, 1.0)
        picked = []
        real = cli.pick

        def pick(candidates, min_speed):
            picked.append(min_speed)
            return real(candidates, min_speed)

        with mock.patch.object(cli, "pick", side_effect=pick), \
                mock.patch.object(cli.hub, "pull_mtp", side_effect=LookupError("the repository has no MTP head")):
            self.up("--rig", self.rig, "--remote", self.remote, "--ctx", "4096", "--mode", "fortissimo")
            self.up("--rig", self.rig, "--remote", self.remote, "--ctx", "4096")
            self.up("--rig", self.rig, "--remote", self.remote, "--ctx", "4096", "--mode", "fortissimo",
                    "--min-speed", "3")
        self.assertEqual(picked, [1.0, cli.MIN_SPEED, 3.0])


if __name__ == "__main__":
    unittest.main()
