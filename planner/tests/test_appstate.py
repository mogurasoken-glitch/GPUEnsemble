import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from gpuensemble_planner import cli, devices, hub, preview
from gpuensemble_planner.discovery import Found
from gpuensemble_planner.llamabin import DEFAULT_TAG

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
RIG = os.path.join(EXAMPLES, "rig-e5-turing.json")
WORKER_GPUS = [{"name": "RTX 4090", "vram_gib": 24, "llama_device": "CUDA0", "bandwidth_gbs": 820}]


def state(*argv: str) -> tuple[int, dict | None, str]:
    out, err = io.StringIO(), io.StringIO()
    out.buffer = io.BytesIO()  # the app's JSON is written as UTF-8 bytes
    with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"GPUENSEMBLE_HOME": home}), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["state", *argv])
    raw = out.buffer.getvalue()
    return code, json.loads(raw.decode("utf-8")) if raw else None, err.getvalue()


class StateTest(unittest.TestCase):
    def test_rig_gives_gpus_models_and_the_best_one(self) -> None:
        code, s, _ = state("--rig", RIG)
        self.assertEqual(code, 0)
        self.assertEqual(s["version"], 1)
        self.assertEqual([g["name"] for g in s["gpus"]], ["RTX 2080 Ti 11GB", "RTX 2080 SUPER 8GB"])
        self.assertTrue(all(g["here"] and g["pc"] == "this PC" for g in s["gpus"]))
        self.assertEqual(s["best"], "gpt-oss-120b")
        self.assertEqual(s["workers"], [])
        self.assertFalse(s["llama_cpp"])
        ids = [m["id"] for m in s["models"]]
        self.assertIn("gpt-oss-120b", ids)
        for m in s["models"]:
            self.assertEqual(set(m), {"id", "name", "rank", "new", "mine", "tags", "hf_repo", "vision", "local_file", "file_gib", "downloaded", "path", "fits", "speed",
                                      "speed_empty", "there", "own_engine", "placement", "layout", "error", "cpu_layers", "stages"})
            self.assertFalse(m["downloaded"])
            if m["fits"]:
                self.assertGreater(m["speed"], 0)
                self.assertTrue(m["stages"])
                self.assertEqual(m["layout"]["gpus"], sum(1 for st in m["stages"] if st["first"] is not None))
            else:
                self.assertIsNone(m["layout"])
                gpus = {g["name"] for g in s["gpus"]}
                for st in m["stages"]:
                    self.assertIn(st["gpu"], gpus)
                    self.assertLessEqual(st["used_gib"], st["capacity_gib"] + 0.05)
            if not m["fits"]:
                self.assertTrue(m["error"])

    @mock.patch.object(preview, "CONCERTO", True)
    def test_the_conductor_mode_team(self) -> None:
        code, s, _ = state("--rig", RIG)
        self.assertTrue(s["concerto"])
        self.assertTrue(s["fortissimo"])  # (the app shows the Fortissimo button and "lend RAM too")
        team = s["team"]
        self.assertIsNone(team["error"])
        gpus = {g["name"] for g in s["gpus"]}
        self.assertTrue(team["members"][0]["conductor"])
        self.assertEqual(team["members"][0]["gpus"], ["RTX 2080 Ti 11GB"])  # the largest card
        for m in team["members"]:
            self.assertEqual(set(m), {"name", "role", "label", "conductor", "model", "model_name", "gpus", "here", "pc",
                                      "speed", "think", "file_gib", "download_gib"})
            self.assertTrue(set(m["gpus"]) <= gpus)
            self.assertGreater(m["speed"], 0)

    @mock.patch.object(preview, "CONCERTO", True)
    def test_the_team_with_a_video_member(self) -> None:
        # the app's video member switch: `state --video auto` shows the team `up --video auto` runs
        from gpuensemble_planner import imagegen
        with mock.patch.object(imagegen, "auto_video", return_value=("minimax-h3", "runs it")):
            code, s, err = state("--rig", RIG, "--video", "auto")
        self.assertEqual(code, 0)
        members = s["team"]["members"]
        self.assertIsNone(s["team"]["error"])
        video = [m for m in members if m["role"] == "video"]
        self.assertEqual([(m["model"], m["gpus"]) for m in video], [("minimax-h3", ["RTX 2080 Ti 11GB"])])
        self.assertEqual(members[0]["gpus"], ["RTX 2080 SUPER 8GB"])  # the conductor on the card left
        self.assertIn("--video auto: MiniMax H3", err)
        self.assertGreater(video[0]["download_gib"], 40)  # not downloaded: the app says so before the start
        self.assertEqual(members[0]["download_gib"], 0.0)

    @mock.patch.object(preview, "CONCERTO", True)
    def test_the_team_with_a_picture_member(self) -> None:
        # the app's picture member switch: `state --image auto`
        code, s, _ = state("--rig", RIG, "--image", "auto")
        self.assertEqual(code, 0)
        members = s["team"]["members"]
        self.assertIsNone(s["team"]["error"])
        self.assertEqual([(m["model"], m["gpus"]) for m in members if m["role"] == "image"],
                         [("z-image-turbo", ["RTX 2080 SUPER 8GB"])])  # this PC's smallest card
        self.assertTrue(members[0]["conductor"])

    @mock.patch.object(preview, "CONCERTO", True)
    def test_team_check_follows_the_last_state_without_planning_the_list(self) -> None:
        # the app checks the team chosen by hand after each change: `team-check` uses the cards `state` found
        def run(*argv: str) -> tuple[int, dict | None, str]:
            out, err = io.StringIO(), io.StringIO()
            out.buffer = io.BytesIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(list(argv))
            raw = out.buffer.getvalue()
            return code, json.loads(raw.decode("utf-8")) if raw else None, err.getvalue()

        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"GPUENSEMBLE_HOME": home}):
            path = os.path.join(home, "concerto-team.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"defaults": "auto", "conductor": {"model": "gpt-oss-20b", "gpu": "RTX 2080 Ti 11GB"},
                           "agents": [{"name": "code", "role": "code", "model": "qwen3-30b-a3b", "gpu": "RTX 2080 SUPER 8GB"}]}, f)
            code, s, _ = run("state", "--rig", RIG, "--team", path)
            self.assertEqual(code, 0)
            # with nothing changed, the check says what state said
            with mock.patch.object(cli, "evaluate", side_effect=AssertionError("the list is not planned again")), \
                    mock.patch.object(cli, "_find", side_effect=AssertionError("other PCs are not looked for again")), \
                    mock.patch.object(cli, "local_gpus", side_effect=AssertionError("cards are not looked for again")):
                code, t, err = run("team-check", "--team", path)
                self.assertEqual(code, 0, err)
                self.assertEqual(t["team"], s["team"])
                # a change of model: checked on the same cards
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({"defaults": "auto", "conductor": {"model": "gpt-oss-20b", "gpu": "RTX 2080 Ti 11GB"},
                               "agents": [{"name": "code", "role": "code", "model": "qwen3-32b", "gpu": "RTX 2080 SUPER 8GB"}]}, f)
                code, t, _ = run("team-check", "--team", path)
                self.assertEqual(code, 0)
                self.assertEqual(t["team"]["members"][1]["model"], "qwen3-32b")
                self.assertEqual(set(t["team"]["choices"]), set(s["team"]["choices"]))
                # another set of cards needs state again: the app reads it all
                code, t, err = run("team-check", "--team", path, "--skip-gpu", "RTX 2080 Ti 11GB")
                self.assertEqual(code, 2)
                self.assertIsNone(t)
                self.assertIn("other cards", err)

    def test_the_model_fortissimo_mode_would_start(self) -> None:
        code, s, _ = state("--rig", RIG)
        self.assertIsNone(s["fortissimo_pick"])  # (only when the app asks: a second pass over the list)
        code, s, _ = state("--rig", RIG, "--fortissimo")
        self.assertEqual(code, 0)
        pick = s["fortissimo_pick"]
        self.assertEqual(set(pick), {"id", "name", "speed", "file_gib", "downloaded"})
        self.assertFalse(pick["downloaded"])  # nothing is on this PC, so the best-ranked one that reaches 1 token/s
        self.assertGreaterEqual(pick["speed"], 1)
        self.assertIn(pick["id"], [m["id"] for m in s["models"] if m["fits"]])

    @mock.patch.object(preview, "FORTISSIMO", False)
    def test_the_release_without_fortissimo_mode(self) -> None:
        code, s, _ = state("--rig", RIG)
        self.assertEqual(code, 0)
        self.assertFalse(s["fortissimo"])

    @mock.patch.object(preview, "CONCERTO", False)
    def test_the_release_without_concerto_mode(self) -> None:
        code, s, _ = state("--rig", RIG)
        self.assertEqual(code, 0)
        self.assertFalse(s["concerto"])
        self.assertEqual(s["team"]["members"], [])
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            cli.main(["team"])
        for argv in (["--help"], ["up", "--help"]):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
                cli.main(argv)
            self.assertNotIn("conductor", out.getvalue())
            self.assertNotIn("--team", out.getvalue())

    def test_without_any_gpu_it_still_answers(self) -> None:
        # A PC with 64 GiB of RAM: what fits in RAM depends on it, and the CI's Windows runner has 16.
        with mock.patch.object(devices, "detect_nvidia", side_effect=RuntimeError("nvidia-smi was not found")), \
                mock.patch.object(devices, "other_cards", return_value=[]), \
                mock.patch.object(devices, "physical_ram_bytes", return_value=64 * devices.GIB), \
                mock.patch.object(cli, "installed", return_value=None):
            code, s, _ = state()
        self.assertEqual(code, 0)
        self.assertEqual(s["gpus"], [])
        self.assertEqual(len(s["notes"]), 1)
        self.assertIn("no GPU found on this PC", s["notes"][0])
        # Models that fit in RAM run on the CPU alone.
        cpu_only = [m for m in s["models"] if m["fits"]]
        self.assertTrue(cpu_only)
        for m in cpu_only:
            self.assertEqual(m["layout"]["gpus"], 0)
            self.assertEqual(m["placement"].split(",")[0], "CPU only")

    def test_workers_are_listed_and_their_gpus_named_after_their_pc(self) -> None:
        lends = Found("192.168.10.2", 50052, "pc4090", True, False, WORKER_GPUS, app="0.1.7", llama=DEFAULT_TAG)
        waits = Found("192.168.10.3", 50052, "i7", False, asking=True)
        with mock.patch.object(cli, "_find", return_value=[lends, waits]), \
                mock.patch.object(cli, "measure_rtt", return_value=0.0005), \
                mock.patch.object(cli, "is_this_pc", return_value=False):
            code, s, _ = state("--rig", RIG, "--remote", "auto")
        self.assertEqual(code, 0)
        self.assertEqual([(w["name"], w["allowed"]) for w in s["workers"]], [("pc4090", True), ("i7", False)])
        far = [g for g in s["gpus"] if not g["here"]]
        self.assertEqual(len(far), 1)
        self.assertEqual(far[0]["pc"], "pc4090")
        self.assertEqual(far[0]["endpoint"], "192.168.10.2:50052")
        names = {g["name"] for g in s["gpus"]}
        for m in s["models"]:
            for st in m["stages"]:
                self.assertIn(st["gpu"], names, m["id"])

    def test_models_the_own_engine_may_run_are_marked_when_this_pc_has_it(self) -> None:
        # (the app shows its engine choice for them; `up --engine auto` tries the own engine first)
        code, s, _ = state("--rig", RIG)
        self.assertEqual(code, 0)
        self.assertFalse(any(m["own_engine"] for m in s["models"]))  # no gpue-server on this PC
        with mock.patch.dict(os.environ, {"GPUENSEMBLE_ENGINE_EXE": "/opt/gpue/gpue-server"}):
            code, s, _ = state("--rig", RIG)
        self.assertEqual(code, 0)
        marked = {m["id"] for m in s["models"] if m["own_engine"]}
        self.assertTrue(marked)
        # (gpt-oss, and Qwen4-35B-A3B where the cards hold most of its experts and the rest stay in RAM)
        self.assertTrue(all("gpt-oss" in i or i == "qwen4-35b-a3b" for i in marked), marked)
        self.assertIn("qwen4-35b-a3b", marked)
        for m in s["models"]:
            if "gpt-oss" in m["id"]:
                self.assertEqual(m["own_engine"], m["fits"] and not m["there"], m["id"])

    def test_a_gpu_left_out_is_listed_but_not_planned_on(self) -> None:
        # (the app's manual choice of GPUs: up and state get --skip-gpu for each card not ticked)
        code, s, err = state("--rig", RIG, "--skip-gpu", "rtx 2080 super 8gb")
        self.assertEqual(code, 0)
        self.assertEqual([(g["name"], g["used"]) for g in s["gpus"]],
                         [("RTX 2080 Ti 11GB", True), ("RTX 2080 SUPER 8GB", False)])
        for m in s["models"]:
            self.assertEqual({st["gpu"] for st in m["stages"]} - {"RTX 2080 Ti 11GB"}, set(), m["id"])
        self.assertIn("left out by choice: RTX 2080 SUPER 8GB", s["notes"])
        code, s, _ = state("--rig", RIG)
        self.assertTrue(all(g["used"] for g in s["gpus"]))

    def test_plan_leaves_the_gpu_out_too(self) -> None:
        # (up, plan, args, run and recommend get the cards from the same place)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["plan", os.path.join(EXAMPLES, "qwen3-32b-q4_k_m.json"), "--rig", RIG,
                             "--skip-gpu", "RTX 2080 Ti 11GB"])
        self.assertEqual(code, 0)
        self.assertIn("RTX 2080 SUPER 8GB", out.getvalue())
        self.assertNotIn("RTX 2080 Ti", out.getvalue())
        self.assertIn("left out by choice: RTX 2080 Ti 11GB", err.getvalue())

    def test_a_gpu_name_that_is_gone_is_only_noted(self) -> None:
        code, s, _ = state("--rig", RIG, "--skip-gpu", "GPU5 RTX 3090")
        self.assertEqual(code, 0)
        self.assertTrue(all(g["used"] for g in s["gpus"]))
        self.assertTrue(any("GPU5 RTX 3090" in n for n in s["notes"]))

    def test_downloaded_model_is_marked(self) -> None:
        with mock.patch.object(cli, "find_local", side_effect=lambda e, base=None:
                               "C:/m/x.gguf" if e["id"] == "qwen3-32b" else None):
            _, s, _ = state("--rig", RIG)
        [m] = [m for m in s["models"] if m["id"] == "qwen3-32b"]
        self.assertTrue(m["downloaded"])
        self.assertEqual(m["path"], "C:/m/x.gguf")

    def test_models_folder_from_the_app(self) -> None:
        # The app passes the folder the user chose as GPUENSEMBLE_MODELS: every command uses it.
        with tempfile.TemporaryDirectory() as chosen:
            entry = {"id": "x", "hf_repo": "org/X-GGUF", "files": ["x.gguf"]}
            os.makedirs(os.path.join(chosen, "org__X-GGUF"))
            with open(os.path.join(chosen, "org__X-GGUF", "x.gguf"), "wb") as f:
                f.write(b"GGUF")
            with mock.patch.dict(os.environ, {"GPUENSEMBLE_MODELS": chosen}):
                _, s, _ = state("--rig", RIG)
                self.assertEqual(hub.models_dir(), chosen)
                self.assertEqual(hub.local_path(entry), os.path.join(chosen, "org__X-GGUF"))
            self.assertEqual(s["models_dir"], chosen)
        with mock.patch.dict(os.environ, {"GPUENSEMBLE_HOME": "/h"}):
            os.environ.pop("GPUENSEMBLE_MODELS", None)
            self.assertEqual(hub.models_dir(), os.path.join("/h", "models"))


if __name__ == "__main__":
    unittest.main()
