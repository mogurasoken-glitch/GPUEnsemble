import os
import unittest

from gpuensemble_planner import cardkick
from gpuensemble_planner.devices import GIB, Device
from gpuensemble_planner.plan import Plan, Stage


def _dev(name, llama_device=None, rpc=None):
    return Device(name, 8 * GIB, 400e9, llama_device=llama_device, rpc=rpc)


def _stage(device, first, last):
    return Stage(device, first, last, 0, 0, 0, 8 * GIB, 0.01)


def _plan(stages, cpu_layers=0, expert_ram_bytes=0):
    return Plan("m", "dense", 8192, stages, cpu_layers, 0, 0.05, expert_ram_bytes=expert_ram_bytes)


TI, SUPER, FAR = _dev("Ti", "CUDA0"), _dev("SUPER", "CUDA1"), _dev("4090", rpc="100.1.2.3:50052")
DEVICES = [TI, SUPER, FAR]
TWO = [_stage("SUPER", 0, 9), _stage("Ti", 10, 35)]


class WhichCards(unittest.TestCase):
    def cards(self, plan, mode="auto", displays=(0,), platform="win32"):
        return cardkick.cards_for(plan, DEVICES, mode, lambda: list(displays), platform)

    def test_by_itself_only_when_the_cpu_computes_part_of_the_model(self):
        # the whole model on the cards: they work all the time, and the kick changes nothing (experiment 53)
        self.assertEqual(self.cards(_plan(TWO)), [])
        self.assertEqual(self.cards(_plan(TWO, cpu_layers=4)), [0])
        self.assertEqual(self.cards(_plan(TWO, expert_ram_bytes=40 * GIB)), [0])

    def test_asked_for_also_with_the_whole_model_on_the_cards_and_never_when_refused(self):
        self.assertEqual(self.cards(_plan(TWO), mode="on"), [0])
        self.assertEqual(self.cards(_plan(TWO, cpu_layers=4), mode="off"), [])

    def test_only_a_held_card_of_this_pc_with_a_display(self):
        cpu = _plan(TWO, cpu_layers=4)
        self.assertEqual(self.cards(cpu, displays=()), [])
        self.assertEqual(self.cards(cpu, displays=(1, 0, 5)), [0, 1])
        # the display is on a card the model does not use
        self.assertEqual(self.cards(_plan([_stage("SUPER", 4, 35)], cpu_layers=4), displays=(0,)), [])
        # one card alone with nothing on the CPU waits for nothing, also when asked for
        self.assertEqual(self.cards(_plan([_stage("Ti", 0, 35)]), mode="on"), [])

    def test_windows_only_like_the_hold(self):
        self.assertEqual(self.cards(_plan(TWO, cpu_layers=4), platform="linux"), [])

    def test_the_plan_leaves_the_process_its_memory_on_that_card(self):
        roomy = cardkick.with_room(DEVICES, [0])
        self.assertEqual(roomy[0].usable_bytes, TI.usable_bytes - cardkick.MEMORY_BYTES)
        self.assertEqual(roomy[1:], DEVICES[1:])
        self.assertEqual(DEVICES[0].reserve_bytes, TI.reserve_bytes)  # the given list is left as it was
        self.assertEqual(cardkick.with_room(DEVICES, []), DEVICES)


class FakeProc:
    def __init__(self, argv, env):
        self.argv, self.env, self.ended = argv, env, False

    def terminate(self):
        self.ended = True

    def wait(self, timeout=None):
        return 0


class CardKickTest(unittest.TestCase):
    def test_the_cards_with_a_display(self) -> None:
        out = "0, Enabled\n1, Disabled\n"
        self.assertEqual(cardkick.parse_display(out), [0])
        self.assertEqual(cardkick.parse_display("0, Disabled\n1, Enabled\n2, Enabled\n"), [1, 2])
        # a card whose monitor sleeps (display_mode Enabled, display_active Disabled) still has the display
        self.assertEqual(cardkick.parse_display("0, Enabled, Disabled\n1, Disabled, Disabled\n"), [0])
        # what nvidia-smi prints when it cannot answer is not a card
        self.assertEqual(cardkick.parse_display("No devices were found\n"), [])
        self.assertEqual(cardkick.parse_display(""), [])

    def test_a_slot_at_work_means_tokens_are_generated(self) -> None:
        self.assertIs(cardkick.slots_busy('[{"id": 0, "is_processing": false}]'), False)
        self.assertIs(cardkick.slots_busy('[{"id": 0, "is_processing": false}, {"id": 1, "is_processing": true}]'), True)
        # an answer that does not say (an error object, slots without the field, no JSON) is "cannot say"
        self.assertIsNone(cardkick.slots_busy('{"error": {"code": 501}}'))
        self.assertIsNone(cardkick.slots_busy('[{"id": 0}]'))
        self.assertIsNone(cardkick.slots_busy("<html>"))
        self.assertIsNone(cardkick.slots_busy("[]"))

    def test_the_server_is_asked_at_slots(self) -> None:
        asked = []

        def opener(url: str) -> str:
            asked.append(url)
            return '[{"is_processing": true}]'

        self.assertIs(cardkick.server_busy("http://127.0.0.1:8080/", opener), True)
        self.assertEqual(asked, ["http://127.0.0.1:8080/slots"])

        def refused(url: str) -> str:
            raise ConnectionRefusedError()

        self.assertIsNone(cardkick.server_busy("http://127.0.0.1:8080", refused))

    def test_only_a_held_card_with_a_display_gets_a_process(self) -> None:
        started, notes = [], []

        def spawn(argv, env=None):
            started.append(FakeProc(argv, env))
            return started[-1], None

        procs = cardkick.start_for([0, 1], "C:\\llama", "http://127.0.0.1:8080", notes.append, spawn, lambda: [0, 2])
        self.assertEqual(len(procs), 1)
        argv = procs[0].argv
        self.assertEqual(argv[1], "-c")
        self.assertIn("gpuensemble_planner.cardkick", argv[2])
        self.assertEqual(argv[argv.index("--device") + 1], "CUDA0")
        self.assertEqual(argv[argv.index("--bin") + 1], "C:\\llama")
        self.assertEqual(argv[argv.index("--busy-url") + 1], "http://127.0.0.1:8080")
        self.assertEqual(argv[argv.index("--work-ms") + 1], "300")
        self.assertEqual(argv[argv.index("--every-ms") + 1], "3000")
        # CUDA numbers the cards as nvidia-smi does only with this
        self.assertEqual(procs[0].env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(len(notes), 1)
        self.assertIn("CUDA0", notes[0])
        cardkick.stop(procs)
        self.assertTrue(procs[0].ended)
        # no display on a held card: nothing starts, nothing is said
        self.assertEqual(cardkick.start_for([1], "C:\\llama", "http://127.0.0.1:8080", notes.append, spawn, lambda: [0]), [])
        self.assertEqual(len(notes), 1)

    def test_the_process_finds_the_package_without_pythonpath(self) -> None:
        # -I ignores PYTHONPATH, as an embedded Python with a ._pth file does (the E5's, 2026-11-27)
        import subprocess, sys, tempfile
        argv = cardkick.command(sys.executable, "x", "CUDA0")
        with tempfile.TemporaryDirectory() as cwd:
            done = subprocess.run([argv[0], "-I", *argv[1:3], "--help"], cwd=cwd,
                                  capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("--device", done.stdout)

    def test_a_process_that_cannot_start_is_a_note(self) -> None:
        notes = []

        def spawn(argv, env=None):
            raise OSError("no such file")

        self.assertEqual(cardkick.start_for([0], "x", "http://127.0.0.1:1", notes.append, spawn, lambda: [0]), [])
        self.assertEqual(len(notes), 1)
        self.assertIn("could not start", notes[0])

    @unittest.skipUnless(os.environ.get("GPUENSEMBLE_TEST_GGML_BIN"), "needs a llama.cpp build (GPUENSEMBLE_TEST_GGML_BIN)")
    def test_the_kernel_runs_on_the_cpu_device_of_a_real_ggml(self) -> None:
        import time

        began = time.monotonic()
        asked = []

        def busy():
            asked.append(True)
            return len(asked) != 2  # the second round rests

        rounds, products = cardkick.kick(os.environ["GPUENSEMBLE_TEST_GGML_BIN"], "CPU", work_ms=50, every_ms=150,
                                         size=64, busy=busy, stop=lambda: time.monotonic() - began > 0.6)
        self.assertGreaterEqual(rounds, 2)
        self.assertLess(rounds, len(asked))
        self.assertGreater(products, rounds)
        with self.assertRaisesRegex(OSError, "no device"):
            cardkick.kick(os.environ["GPUENSEMBLE_TEST_GGML_BIN"], "NOPE0")


if __name__ == "__main__":
    unittest.main()
