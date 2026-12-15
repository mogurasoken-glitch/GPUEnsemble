import json
import os
import tempfile
import unittest

from gpuensemble_planner import monitor
from gpuensemble_planner.devices import GIB, Device
from gpuensemble_planner.plan import Plan, Stage

# nvidia-smi --query-gpu=<GPU_FIELDS> --format=csv,noheader,nounits on the E5 rig, while a model answers.
SMI = """0, NVIDIA GeForce RTX 2080 Ti, 9810, 11264, 71, 64, 1905, 2100, 180.52, P2
1, NVIDIA GeForce RTX 2080 SUPER, 7302, 8192, 58, 31, 390, 2100, 41.10, P5
"""

# llama-server --metrics (b12375), after the warm-up and one answer.
METRICS = """# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 120
llamacpp:prompt_seconds_total 0.6
llamacpp:tokens_predicted_total 100
llamacpp:tokens_predicted_seconds_total 10
llamacpp:predicted_tokens_seconds 10
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 3
"""


def plan() -> Plan:
    stages = [
        Stage("RTX 2080 SUPER", 0, 17, 6 * GIB, 0, 0, 7 * GIB, 0.030),
        Stage("RTX 2080 Ti", 18, 63, 9 * GIB, 0, GIB // 2, 10 * GIB, 0.050),
        Stage("RTX 4090 (other PC)", 64, 79, 8 * GIB, 0, 0, 22 * GIB, 0.010),
    ]
    return Plan("test", "whole", 8192, stages, cpu_layers=0, cpu_bytes=0, seconds_per_token=0.100)


DEVICES = [
    Device("RTX 2080 Ti", 11 * GIB, 463e9, llama_device="CUDA0"),
    Device("RTX 2080 SUPER", 8 * GIB, 362e9, llama_device="CUDA1"),
    Device("RTX 4090 (other PC)", 24 * GIB, 820e9, llama_device="CUDA0", rpc="100.64.0.2:50052"),
]


class ParseTest(unittest.TestCase):
    def test_cards(self) -> None:
        ti, sup = monitor.parse_gpus(SMI + "garbage line\n")
        self.assertEqual((ti["index"], ti["name"], ti["used_gib"], ti["total_gib"]),
                         (0, "NVIDIA GeForce RTX 2080 Ti", 9.6, 11.0))
        self.assertEqual((ti["temp_c"], ti["load"], ti["clock_mhz"], ti["max_clock_mhz"], ti["pstate"]),
                         (71, 64, 1905, 2100, "P2"))
        self.assertEqual(sup["clock_mhz"], 390)

    def test_values_a_card_does_not_report(self) -> None:
        (g,) = monitor.parse_gpus("0, Tesla P40, 100, 24576, 40, 0, 544, 1531, [N/A], P8\n")
        self.assertIsNone(g["power_w"])

    def test_metrics(self) -> None:
        m = monitor.parse_metrics(METRICS)
        self.assertEqual(m[monitor.TOKENS], 100)
        self.assertEqual(m["llamacpp:spec_decode_num_accepted_tokens_per_pos_total"], 3)
        self.assertNotIn("#", "".join(m))


WARM = {monitor.TOKENS: 14, monitor.TOKEN_SECONDS: 2.0, monitor.PROMPT: 20, monitor.PROMPT_SECONDS: 0.1}


def ready(info: dict, warm: dict | None = None) -> dict:
    """The run file as `up` leaves it once the model is ready."""
    return dict(info, ready=1700000000.0, warm=dict(WARM if warm is None else warm))


RUN = ready({"pid": 1, "started": 1.0})


class RatesTest(unittest.TestCase):
    def test_speed_from_the_counters(self) -> None:
        r = monitor.Rates()
        r.update(None, RUN)
        self.assertIsNone(r.speed)
        r.update(monitor.parse_metrics(METRICS), RUN)  # 100 tokens in 10 s, 14 in 2 s of them the warm-up's
        self.assertAlmostEqual(r.speed, 86 / 8)
        self.assertAlmostEqual(r.prompt_speed, 100 / 0.5)
        r.update({monitor.TOKENS: 300, monitor.TOKEN_SECONDS: 25, monitor.PROMPT: 120, monitor.PROMPT_SECONDS: 0.6}, RUN)
        self.assertAlmostEqual(r.speed, 200 / 15)
        self.assertAlmostEqual(r.prompt_speed, 200.0)  # no new prompt: the last speed stays
        r.update({monitor.TOKENS: 300, monitor.TOKEN_SECONDS: 25}, RUN)
        self.assertAlmostEqual(r.speed, 200 / 15)  # idle: the last speed stays

    def test_the_warm_up_is_not_an_answer(self) -> None:
        r = monitor.Rates()
        loading = {"pid": 1, "started": 1.0}
        r.update({monitor.TOKENS: 6, monitor.TOKEN_SECONDS: 1.0}, loading)  # warming up: not ready yet
        self.assertIsNone(r.speed)
        r.update(dict(WARM), RUN)  # ready, nothing asked yet
        self.assertIsNone(r.speed)
        r.update({monitor.TOKENS: 114, monitor.TOKEN_SECONDS: 75.0}, RUN)
        self.assertAlmostEqual(r.speed, 100 / 73)

    def test_another_model_starts_from_nothing(self) -> None:
        r = monitor.Rates()
        r.update({monitor.TOKENS: 114, monitor.TOKEN_SECONDS: 75.0}, RUN)
        self.assertIsNotNone(r.speed)
        r.update(None, None)  # stopped
        self.assertIsNone(r.speed)
        r.update({monitor.TOKENS: 5, monitor.TOKEN_SECONDS: 1.0}, ready({"pid": 2, "started": 9.0}, warm={}))
        self.assertAlmostEqual(r.speed, 5.0)

    def test_speeds_as_shown(self) -> None:
        self.assertEqual(monitor._speed(1.3749), 1.37)
        self.assertEqual(monitor._speed(13.349), 13.3)
        self.assertIsNone(monitor._speed(None))


class SnapshotTest(unittest.TestCase):
    def run_info(self) -> dict:
        return ready(monitor.run_info(plan(), DEVICES, "llama-3.3-70b", "0.0.0.0", 8080), warm={})

    def snap(self, smi: str = SMI, metrics: dict | None = None, run: dict | None = None) -> dict:
        rates = monitor.Rates()
        metrics = monitor.parse_metrics(METRICS) if metrics is None else metrics
        run = self.run_info() if run is None else run
        rates.update(metrics, run)
        return monitor.snapshot(run, monitor.parse_gpus(smi), metrics, rates)

    def test_run_info(self) -> None:
        info = self.run_info()
        self.assertEqual((info["host"], info["port"], info["model"]), ("127.0.0.1", 8080, "llama-3.3-70b"))
        self.assertEqual([s["index"] for s in info["stages"]], [1, 0, None])
        self.assertEqual([s["here"] for s in info["stages"]], [True, True, False])

    def test_a_running_model(self) -> None:
        snap = self.snap()
        self.assertTrue(snap["running"] and snap["busy"] and snap["ready"])
        self.assertEqual(snap["api"], "http://127.0.0.1:8080/v1")
        self.assertEqual((snap["speed"], snap["estimate"], snap["tokens"]), (10.0, 10.0, 100))
        self.assertEqual(snap["slowest"], "RTX 2080 Ti")
        self.assertEqual([s["ms"] for s in snap["stages"]], [30.0, 50.0, 10.0])
        self.assertIsNone(snap["cpu"])  # the 10 ms the stages leave is not the CPU's
        ti, sup = snap["gpus"]
        self.assertEqual((ti["layers"], sup["layers"]), ("18-63", "0-17"))
        self.assertFalse(ti["clock_down"])
        self.assertTrue(sup["clock_down"])  # P5 while answering
        self.assertTrue(any("2080 SUPER is in P5 at 390 of 2100 MHz" in n for n in snap["notes"]))
        json.dumps(snap)

    def test_the_time_per_stage_follows_the_measured_speed(self) -> None:
        snap = self.snap("", {monitor.TOKENS: 50, monitor.TOKEN_SECONDS: 10})  # 5 tokens/s: half the estimate
        self.assertEqual(snap["speed"], 5.0)
        self.assertEqual([s["ms"] for s in snap["stages"]], [60.0, 100.0, 20.0])
        self.assertTrue(any("generating at 5 tokens/s, below the estimate of 10" in n for n in snap["notes"]))

    def slow(self, smi: str, ram: dict | None, tokens: int = 40) -> dict:
        """A reading while the model makes ``tokens`` tokens in 10 s against an estimate of 10 tokens/s."""
        metrics = {monitor.TOKENS: tokens, monitor.TOKEN_SECONDS: 10}
        rates = monitor.Rates()
        run = self.run_info()
        rates.update(metrics, run)
        return monitor.snapshot(run, monitor.parse_gpus(smi), metrics, rates, ram=ram)

    def test_a_full_card_is_named_when_the_model_is_far_below_its_estimate(self) -> None:
        # A GTX 1070 with 8 MiB left (a viewer's 2080 SUPER + 1070 ran Qwen4 at 4.18 of 31.6 tokens/s).
        full = SMI.replace("7302, 8192", "8184, 8192")
        snap = self.slow(full, {"free_gib": 20.0, "total_gib": 63.9})
        self.assertEqual([(r["kind"], r["gpu"]) for r in snap["slow_reasons"]],
                         [("vram_full", "NVIDIA GeForce RTX 2080 SUPER")])
        self.assertTrue(any("moves part of the model into the PC's RAM" in n for n in snap["notes"]))
        self.assertEqual(snap["ram"]["total_gib"], 63.9)
        json.dumps(snap)

    def test_ram_nearly_used_up_is_named(self) -> None:
        snap = self.slow(SMI, {"free_gib": 0.6, "total_gib": 31.9})
        self.assertEqual([r["kind"] for r in snap["slow_reasons"]], ["ram_short"])
        self.assertTrue(any("only 0.6 GiB of RAM is left" in n for n in snap["notes"]))

    def test_no_reason_is_guessed_near_the_estimate(self) -> None:
        full = SMI.replace("7302, 8192", "8184, 8192")
        # 6 of 10 tokens/s: below the estimate, not below half of it
        snap = self.slow(full, {"free_gib": 0.6, "total_gib": 31.9}, tokens=60)
        self.assertEqual(snap["slow_reasons"], [])
        self.assertFalse(any("GiB in use" in n or "RAM is left" in n for n in snap["notes"]))

    def test_a_full_card_without_layers_is_not_a_reason(self) -> None:
        p = plan()
        p.stages = p.stages[1:]  # the SUPER holds nothing
        info = ready(monitor.run_info(p, DEVICES, "m", "127.0.0.1", 8080), warm={})
        metrics = {monitor.TOKENS: 40, monitor.TOKEN_SECONDS: 10}
        rates = monitor.Rates()
        rates.update(metrics, info)
        snap = monitor.snapshot(info, monitor.parse_gpus(SMI.replace("7302, 8192", "8184, 8192")), metrics, rates,
                                ram={"free_gib": 20.0, "total_gib": 63.9})
        self.assertEqual(snap["slow_reasons"], [])

    def test_watch_reads_the_ram(self) -> None:
        got = []
        monitor.watch(0, 1, got.append, read_run_=self.run_info, read_gpus_=lambda: [],
                      read_metrics_=lambda h, p: None, read_ram_=lambda: {"free_gib": 1.0, "total_gib": 2.0})
        self.assertEqual(got[0]["ram"], {"free_gib": 1.0, "total_gib": 2.0})

    def test_an_idle_card_is_not_said_to_be_slowed_down(self) -> None:
        snap = self.snap(SMI.replace(", 31, 390,", ", 0, 390,"), {monitor.PROCESSING: 0})
        self.assertFalse(snap["gpus"][1]["clock_down"])

    def test_a_working_state_is_not_slowed_down_whatever_its_clock(self) -> None:
        # The E5's 2080 Ti holds P2 at 1350 of 2190 MHz under "prefer maximum performance".
        snap = self.snap("0, NVIDIA GeForce RTX 2080 Ti, 9810, 11264, 59, 20, 1350, 2190, 81.0, P2\n")
        self.assertFalse(snap["gpus"][0]["clock_down"])

    def test_a_card_that_hardly_counts_is_not_said_to_be_slowed_down(self) -> None:
        # 49 layers on the CPU: the cards wait 97% of each token, and their clocks then cost nothing.
        p = plan()
        p.cpu_layers, p.seconds_per_token = 49, 0.700
        for st, sec in zip(p.stages, (0.009, 0.010, 0.0)):
            st.seconds_per_token = sec
        info = ready(monitor.run_info(p, DEVICES, "m", "127.0.0.1", 8080), warm={})
        snap = self.snap(SMI.replace("P2", "P3"), run=info)
        self.assertEqual(snap["slowest"], "CPU")
        self.assertFalse(any(g["clock_down"] for g in snap["gpus"]))
        self.assertFalse(any("lowered its clocks" in n for n in snap["notes"]))

    def test_a_card_that_does_not_tell_its_state_is_judged_by_its_clock(self) -> None:
        snap = self.snap(SMI.replace("P5", "[N/A]"))
        self.assertTrue(snap["gpus"][1]["clock_down"])  # 390 of 2100 MHz
        snap = self.snap(SMI.replace("P5", "[N/A]").replace(", 390,", ", 1650,"))
        self.assertFalse(snap["gpus"][1]["clock_down"])

    def test_cpu_layers_that_take_the_longest(self) -> None:
        p = plan()
        p.cpu_layers, p.seconds_per_token = 5, 0.300
        info = monitor.run_info(p, DEVICES, "m", "127.0.0.1", 8080)
        snap = monitor.snapshot(info, [], None, monitor.Rates())
        self.assertEqual(snap["slowest"], "CPU")
        self.assertEqual((snap["cpu"]["layers"], snap["cpu"]["ms"]), (5, 210.0))

    def test_no_model(self) -> None:
        snap = monitor.snapshot(None, monitor.parse_gpus(SMI), None, monitor.Rates())
        self.assertFalse(snap["running"] or snap["ready"])
        self.assertIsNone(snap["speed"])
        self.assertFalse(any(g["clock_down"] for g in snap["gpus"]))
        self.assertIn("no model is running", monitor.format_text(snap))

    def test_text(self) -> None:
        text = monitor.format_text(self.snap())
        self.assertIn("answering; the answers before this one ran at 10 tokens/s (estimate 10)", text)
        self.assertIn("slowest part: RTX 2080 Ti", text)
        self.assertIn("RTX 4090 (other PC) (other PC): layers 64-79", text)
        self.assertIn("CLOCKED DOWN", text)

    def test_experts_the_cpu_computes_are_named_with_their_stage(self) -> None:
        # gpt-oss-120b on the E5 rig: the 2080 Ti's stage is the slowest because the CPU runs its layers' experts.
        p = plan()
        p.stages[1].expert_path = "cpu"
        run = ready(monitor.run_info(p, DEVICES, "gpt-oss-120b", "127.0.0.1", 8080))
        self.assertEqual([s["cpu_experts"] for s in run["stages"]], [False, True, False])
        snap = self.snap(run=run)
        self.assertTrue(snap["slowest_cpu_experts"])
        text = monitor.format_text(snap)
        self.assertIn("slowest part: RTX 2080 Ti (with the experts of its layers that the CPU computes)", text)
        self.assertIn("RTX 2080 Ti: layers 18-63, experts on the CPU, ~", text)
        self.assertFalse(self.snap()["slowest_cpu_experts"])
        old = self.run_info()  # a run file written before the key existed
        for s in old["stages"]:
            del s["cpu_experts"]
        self.assertFalse(self.snap(run=old)["slowest_cpu_experts"])

    def test_text_says_what_the_model_is_doing(self) -> None:
        idle = dict(monitor.parse_metrics(METRICS), **{monitor.PROCESSING: 0})
        self.assertIn("idle; the last answers ran at 10 tokens/s", monitor.format_text(self.snap(metrics=idle)))
        fresh = {monitor.PROCESSING: 0}
        self.assertIn("ready, no answer yet", monitor.format_text(self.snap(metrics=fresh)))
        self.assertIn("answering its first request", monitor.format_text(self.snap(metrics={monitor.PROCESSING: 1})))
        loading = monitor.run_info(plan(), DEVICES, "m", "127.0.0.1", 8080)
        self.assertIn("loading or warming up", monitor.format_text(self.snap(metrics={}, run=loading)))


class RunFileTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "run", "up.json")

    def test_written_read_and_removed(self) -> None:
        info = monitor.run_info(plan(), DEVICES, "m", "127.0.0.1", 8080)
        monitor.write_run(info, self.path)
        self.assertEqual(monitor.read_run(self.path, alive=lambda pid: True)["model"], "m")
        monitor.clear_run(self.path)
        self.assertIsNone(monitor.read_run(self.path))
        monitor.clear_run(self.path)  # twice is fine

    def test_left_by_an_up_that_is_gone(self) -> None:
        # Killed (the app's Stop button): it could not remove its file. Whoever reads it next does.
        monitor.write_run({"pid": 12345, "model": "m"}, self.path)
        self.assertIsNone(monitor.read_run(self.path, alive=lambda pid: False))
        self.assertFalse(os.path.exists(self.path))

    def test_this_process_is_alive(self) -> None:
        monitor.write_run({"pid": os.getpid(), "model": "m"}, self.path)
        self.assertEqual(monitor.read_run(self.path)["model"], "m")

    def test_ready_notes_the_counters_of_the_warm_up(self) -> None:
        monitor.write_run(monitor.run_info(plan(), DEVICES, "m", "127.0.0.1", 8080), self.path)
        monitor.mark_ready(monitor.parse_metrics(METRICS), self.path)
        info = monitor.read_run(self.path, alive=lambda pid: True)
        self.assertGreater(info["ready"], 0)
        self.assertEqual(info["warm"], {monitor.TOKENS: 100, monitor.TOKEN_SECONDS: 10,
                                        monitor.PROMPT: 120, monitor.PROMPT_SECONDS: 0.6})
        self.assertEqual(info["model"], "m")

    def test_ready_without_counters_or_file(self) -> None:
        monitor.mark_ready(None, self.path)  # no file: nothing to do
        self.assertFalse(os.path.exists(self.path))
        monitor.write_run({"pid": 1}, self.path)
        monitor.mark_ready(None, self.path)  # llama-server did not answer /metrics: count from zero
        self.assertEqual(monitor.read_run(self.path, alive=lambda pid: True)["warm"][monitor.TOKENS], 0.0)


# The 4090's worker answers the monitor's question (discovery.ask_cards) with its card's nvidia-smi reading.
FAR = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "used_gib": 21.4, "total_gib": 24.0, "temp_c": 66,
       "load": 88, "clock_mhz": 2520, "max_clock_mhz": 3120, "power_w": 310.0, "pstate": "P2"}


class OtherPcTest(unittest.TestCase):
    def run_info(self) -> dict:
        return ready(monitor.run_info(plan(), DEVICES, "llama-3.3-70b", "127.0.0.1", 8080), warm={})

    def test_stages_name_the_worker_and_its_card(self) -> None:
        info = self.run_info()
        far = info["stages"][2]
        self.assertEqual((far["rpc"], far["llama_device"], far["index"]), ("100.64.0.2:50052", "CUDA0", None))
        self.assertEqual([s["rpc"] for s in info["stages"][:2]], [None, None])
        self.assertEqual(monitor.remote_endpoints(info), ["100.64.0.2:50052"])
        self.assertEqual(monitor.remote_endpoints(None), [])

    def test_a_card_of_another_pc_is_matched_to_its_stage(self) -> None:
        run = self.run_info()
        rates = monitor.Rates()
        metrics = monitor.parse_metrics(METRICS)
        rates.update(metrics, run)
        far = dict(FAR, rpc="100.64.0.2:50052", pc="PC4090")
        snap = monitor.snapshot(run, monitor.parse_gpus(SMI) + [far], metrics, rates)
        ti, sup, rtx = snap["gpus"]
        # GPU0 of this PC (the Ti) and GPU0 of the other PC are told apart by the worker's address.
        self.assertEqual((ti["layers"], ti["here"], ti["rpc"]), ("18-63", True, None))
        self.assertEqual((rtx["layers"], rtx["here"], rtx["pc"], rtx["temp_c"]), ("64-79", False, "PC4090", 66))
        self.assertEqual(snap["stages"][2]["rpc"], "100.64.0.2:50052")
        self.assertIn("GPU0 NVIDIA GeForce RTX 4090 (other PC PC4090): 21.4/24.0 GiB, 66 C, load 88%",
                      monitor.format_text(snap))
        json.dumps(snap)

    def test_a_slowed_down_card_on_another_pc_is_named_with_its_pc(self) -> None:
        run = self.run_info()
        run["stages"][2]["seconds"] = 0.040  # a large share of the time: its clocks count
        rates = monitor.Rates()
        far = dict(FAR, pstate="P5", clock_mhz=600, rpc="100.64.0.2:50052", pc="PC4090")
        snap = monitor.snapshot(run, [far], {monitor.PROCESSING: 1}, rates)
        self.assertTrue(snap["gpus"][0]["clock_down"])
        self.assertTrue(any(n.startswith("NVIDIA GeForce RTX 4090 on PC4090 is in P5") for n in snap["notes"]))

    def test_remote_cards_asks_the_workers_and_lets_a_silent_one_be(self) -> None:
        now = [100.0]
        asked = []
        answers = {"100.64.0.2:50052": ("PC4090", [FAR, {"name": "no index"}])}

        def ask(endpoints, timeout):
            asked.append(list(endpoints))
            return {e: answers[e] for e in endpoints if e in answers}

        remote = monitor.RemoteCards(ask, clock=lambda: now[0])
        both = ["100.64.0.2:50052", "100.64.0.3:50052"]
        cards, notes = remote.read(both)
        self.assertEqual([(c["pc"], c["rpc"], c["index"]) for c in cards], [("PC4090", "100.64.0.2:50052", 0)])
        self.assertEqual(len(notes), 1)
        self.assertIn("the PC at 100.64.0.3 did not tell how its cards are doing", notes[0])
        now[0] += 2
        cards, notes = remote.read(both)  # the silent one is not asked again for a while, the note stays
        self.assertEqual(asked[-1], ["100.64.0.2:50052"])
        self.assertEqual(len(notes), 1)
        now[0] += monitor.REMOTE_RETRY
        remote.read(both)
        self.assertEqual(asked[-1], both)

    def test_watch_adds_the_cards_of_other_pcs(self) -> None:
        out = []
        info = self.run_info()

        class Remote:
            def read(self, endpoints):
                return [dict(FAR, rpc=endpoints[0], pc="PC4090")], []

        monitor.watch(1.0, 1, out.append, read_run_=lambda: info, read_gpus_=lambda: monitor.parse_gpus(SMI),
                      read_metrics_=lambda h, p: None, remote_=Remote())
        self.assertEqual([g["here"] for g in out[0]["gpus"]], [True, True, False])
        self.assertEqual(out[0]["gpus"][2]["layers"], "64-79")

    def test_no_model_asks_no_other_pc(self) -> None:
        class Remote:
            def read(self, endpoints):
                raise AssertionError("asked")

        out = []
        monitor.watch(1.0, 1, out.append, read_run_=lambda: None, read_gpus_=lambda: [],
                      read_metrics_=lambda h, p: None, remote_=Remote())
        self.assertFalse(out[0]["running"])


class CommandTest(unittest.TestCase):
    def test_json_once(self) -> None:
        import contextlib
        import io
        from unittest import mock

        from gpuensemble_planner import cli

        out = io.BytesIO()
        fake = mock.Mock(buffer=out)
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"GPUENSEMBLE_HOME": home}), \
                mock.patch.object(monitor, "read_gpus", return_value=monitor.parse_gpus(SMI)), \
                mock.patch("sys.stdout", fake), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["monitor", "--json"]), 0)
        snap = json.loads(out.getvalue().decode("utf-8"))
        self.assertFalse(snap["running"])
        self.assertEqual(len(snap["gpus"]), 2)


class WatchTest(unittest.TestCase):
    def test_readings(self) -> None:
        out, slept = [], []
        info = ready(monitor.run_info(plan(), DEVICES, "m", "127.0.0.1", 8080), warm={})
        counters = iter([{monitor.TOKENS: 10, monitor.TOKEN_SECONDS: 1},
                         {monitor.TOKENS: 30, monitor.TOKEN_SECONDS: 3}])
        asked = []

        def metrics(host, port):
            asked.append((host, port))
            return next(counters)

        def no_smi():
            raise RuntimeError("nvidia-smi was not found")

        monitor.watch(2.0, 2, out.append, read_run_=lambda: info, read_gpus_=no_smi,
                      read_metrics_=metrics, sleep=slept.append)
        self.assertEqual(len(out), 2)
        self.assertEqual(slept, [2.0])
        self.assertEqual(asked, [("127.0.0.1", 8080)] * 2)
        self.assertEqual(out[1]["speed"], 10.0)
        self.assertIn("could not read the GPUs: nvidia-smi was not found", out[0]["notes"])

    def test_no_model_asks_no_server(self) -> None:
        out = []
        monitor.watch(1.0, 1, out.append, read_run_=lambda: None, read_gpus_=lambda: [],
                      read_metrics_=lambda h, p: self.fail("asked"))
        self.assertFalse(out[0]["running"])




class OwnEngineTest(unittest.TestCase):
    """`up --engine own`: the cards hold the layers in turn, and nothing estimates the speed."""

    def info(self, context: int = 12288, make_room: bool | None = None) -> dict:
        from gpuensemble_planner.devices import load_rig
        from gpuensemble_planner.model import ModelProfile
        from gpuensemble_planner.ownengine import engine_placement
        examples = os.path.join(os.path.dirname(__file__), "..", "examples")
        devs, _ = load_rig(os.path.join(examples, "rig-e5-turing.json"))
        model = ModelProfile.from_json_file(os.path.join(examples, "gpt-oss-120b.json"))
        return ready(monitor.run_info_own(engine_placement(model, devs, context, make_room=make_room), devs,
                                          "gpt-oss-120b", "0.0.0.0", 8080))

    def gpus(self, ti: str, sup: str) -> list[dict]:
        cards = monitor.parse_gpus(SMI)
        cards[0]["pstate"], cards[1]["pstate"] = ti, sup
        return cards

    def snap(self, ti: str = "P3", sup: str = "P8", context: int = 12288, make_room: bool | None = None) -> dict:
        return monitor.snapshot(self.info(context, make_room), self.gpus(ti, sup), {monitor.PROCESSING: 1},
                                monitor.Rates())

    def test_a_card_on_another_pc_is_a_stage_of_its_own(self) -> None:
        from gpuensemble_planner.devices import GIB, Device, load_rig
        from gpuensemble_planner.model import ModelProfile
        from gpuensemble_planner.ownengine import engine_placement
        examples = os.path.join(os.path.dirname(__file__), "..", "examples")
        devs, _ = load_rig(os.path.join(examples, "rig-e5-turing.json"))
        devs.append(Device("RTX 4090 24GB", 24 * GIB, 820e9, reserve_bytes=2 * GIB, rpc="192.0.2.7:50052",
                           llama_device="CUDA0"))
        model = ModelProfile.from_json_file(os.path.join(examples, "gpt-oss-120b.json"))
        info = monitor.run_info_own(engine_placement(model, devs, 12288), devs, "gpt-oss-120b", "0.0.0.0", 8080)
        # Home shows the other PC's card with its layers (they were missing: the E5 and the 4090, 2026-12-04)
        far_card = dict(monitor.parse_gpus(SMI)[0], rpc="192.0.2.7:50052", index=0, pc="other")
        snap = monitor.snapshot(ready(dict(info)), [far_card], None, monitor.Rates())
        self.assertEqual(snap["gpus"][0]["layers"], "0-11")
        far, small, large = info["stages"]
        self.assertEqual((far["here"], far["rpc"], far["index"], far["first"], far["last"], far["count"], far["ram_experts"]),
                         (False, "192.0.2.7:50052", None, 0, 11, 12, 0))
        self.assertTrue(far["generates"])  # it computes its layers for every token
        self.assertEqual((small["here"], small["first"], small["last"], small["count"]), (True, 12, 34, 12))
        self.assertEqual((large["here"], large["first"], large["last"], large["count"], large["generates"]),
                         (True, 13, 35, 12, True))
        self.assertFalse(small["generates"])  # the attention of generated tokens is gathered on the larger card
        json.dumps(info)

    def test_the_stages_are_the_engines(self) -> None:
        snap = self.snap()
        self.assertEqual(snap["engine"], "own")
        self.assertEqual(snap["api"], "http://127.0.0.1:8080/v1")
        self.assertIsNone(snap["estimate"])
        self.assertIsNone(snap["slowest"])
        self.assertIsNone(snap["cpu"])
        self.assertEqual([(s["index"], s["first"], s["last"], s["count"], s["ram_experts"], s["share"]) for s in snap["stages"]],
                         [(1, 0, 34, 18, 16, None), (0, 1, 35, 18, 15, None)])
        self.assertEqual([g["layers"] for g in snap["gpus"]], ["1-35 in turn (18)", "0-34 in turn (18)"])
        json.dumps(snap)

    def test_the_text(self) -> None:
        text = monitor.format_text(self.snap())
        self.assertIn("(GPUEnsemble's own engine, no estimate)", text)
        self.assertIn("  RTX 2080 SUPER 8GB: layers 0-34 in turn (18), experts of 16 of them in RAM\n", text)
        self.assertIn("  RTX 2080 Ti 11GB: layers 1-35 in turn (18), experts of 15 of them in RAM\n", text)
        self.assertNotIn("ms per token", text)
        self.assertNotIn("slowest", text)

    def test_the_plans_speed_is_the_yardstick(self) -> None:
        # the own engine's run file carries llama.cpp's plan speed for the model: the slow-run checks work
        # (before, estimate was null and the app said "estimate 0.0 tokens/s", 2026-12-14 on the E5)
        info = dict(self.info(), estimate_seconds=1 / 36.4)
        slow = monitor.Rates()
        slow.speed = 15.0
        snap = monitor.snapshot(info, self.gpus("P3", "P8"), {monitor.PROCESSING: 1}, slow,
                                ram={"free_gib": 0.5, "total_gib": 64})
        self.assertEqual(snap["estimate"], 36.4)
        self.assertIsNone(snap["slowest"])
        self.assertEqual([s["share"] for s in snap["stages"]], [None, None])
        self.assertIn("generating at 15 tokens/s, below the estimate of 36.4", snap["notes"])
        self.assertEqual([r["kind"] for r in snap["slow_reasons"]], ["ram_short"])
        self.assertIn("(GPUEnsemble's own engine, estimate 36.4)", monitor.format_text(snap))

    def test_p3_is_how_the_engine_generates(self) -> None:
        snap = self.snap(ti="P3", sup="P8")
        self.assertEqual([g["clock_down"] for g in snap["gpus"]], [False, False])
        self.assertEqual(snap["notes"], [])

    def test_the_card_that_computes_the_attention_in_p5_is_clocked_down(self) -> None:
        snap = self.snap(ti="P5", sup="P8")
        self.assertEqual([g["clock_down"] for g in snap["gpus"]], [True, False])
        self.assertIn("NVIDIA GeForce RTX 2080 Ti is in P5", snap["notes"][0])

    def test_without_the_copies_every_card_counts(self) -> None:
        snap = self.snap(ti="P5", sup="P5", context=16384, make_room=False)
        self.assertEqual([g["clock_down"] for g in snap["gpus"]], [True, True])

    def test_llama_cpp_runs_say_so(self) -> None:
        info = ready(monitor.run_info(plan(), DEVICES, "m", "127.0.0.1", 8080))
        snap = monitor.snapshot(info, monitor.parse_gpus(SMI), None, monitor.Rates())
        self.assertEqual(snap["engine"], "llama.cpp")
        self.assertEqual([g["layers"] for g in snap["gpus"]], ["18-63", "0-17"])
        self.assertIsNone(monitor.snapshot(None, [], None, monitor.Rates())["engine"])


if __name__ == "__main__":
    unittest.main()
