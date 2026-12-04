"""Concerto mode with the team chosen by hand (2026-12-04): each card's role and model."""

import os
import unittest
from unittest import mock

from gpuensemble_planner import conductor, imagegen, teamchoice
from gpuensemble_planner.devices import GIB, Device, Host
from gpuensemble_planner.model import ModelProfile
from gpuensemble_planner.plan import make_plan

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def _profiles():
    load = lambda name: ModelProfile.from_json_file(os.path.join(EXAMPLES, name))  # noqa: E731
    return {"llama-70b": load("llama-70b-q4_k_m.json"), "qwen3-32b": load("qwen3-32b-q4_k_m.json"),
            "qwen3-30b-a3b": load("qwen3-30b-a3b-q4_k_m.json"), "qwen3-coder-30b": load("qwen3-30b-a3b-q4_k_m.json"),
            "gpt-oss-20b": load("gpt-oss-20b.json"), "gpt-oss-120b": load("gpt-oss-120b.json")}


PROFILES = _profiles()
ENTRIES = [{"id": "gpt-oss-120b", "rank": 1, "params_b": 117, "file_gib": 61},
           {"id": "llama-70b", "rank": 2, "params_b": 70, "file_gib": 40},
           {"id": "qwen3-32b", "rank": 3, "params_b": 32.8, "file_gib": 19},
           {"id": "unread-9b", "rank": 4, "params_b": 9},
           {"id": "qwen3-30b-a3b", "rank": 5, "params_b": 30.5, "file_gib": 17},
           {"id": "qwen3-coder-30b", "rank": 6, "params_b": 30.5, "file_gib": 17},
           {"id": "gpt-oss-20b", "rank": 7, "params_b": 21, "file_gib": 12}]


def _profile(entry):
    found = PROFILES.get(entry["id"])
    if found is None:
        raise LookupError(f"{entry['id']}: its profile has not been read yet")
    return found


def _plan(m, d, h, context):
    return make_plan(m, d, h, context=context)


def _rig(serve=True):
    supers = [Device("GPU0 RTX 2080 SUPER", 7 * GIB, 362e9, llama_device="CUDA0"),
              Device("GPU1 RTX 2080 SUPER", 7 * GIB, 362e9, llama_device="CUDA1")]
    far = Device("GPU0 RTX 4090", 22 * GIB, 820e9, llama_device="CUDA0", rpc="100.64.0.20:50052", rpc_serve=serve)
    host = Host(ram_bytes=52 * GIB, cpu_bandwidth=36e9, expert_bandwidth=9e9, expert_path="cpu", threads=32)
    return [*supers, far], host


def _video(card, here, base=None):
    return "wan2.2-ti2v-5b", "test"


def check(data, devices=None, host=None, have=None):
    if devices is None:
        devices, host = _rig()
    team = conductor.parse_team(teamchoice.fill_defaults(data, ENTRIES))
    with mock.patch.object(imagegen, "find_files", return_value=None):
        return teamchoice.check_team(team, devices, host, 8192, ENTRIES, _profile, _plan, have=have,
                                     pcs={"100.64.0.20:50052": "DESKTOP-4090"}, auto_video=_video)


class FillDefaultsTest(unittest.TestCase):
    def test_like_the_picked_team(self):
        data = teamchoice.fill_defaults({"defaults": "auto",
                                         "conductor": {"model": "qwen3.6-35b-a3b", "gpu": "a"},
                                         "agents": [{"name": "reasoning", "role": "reasoning", "model": "gpt-oss-20b", "gpu": "b"},
                                                    {"name": "video", "role": "video", "model": "wan2.2-ti2v-5b", "gpu": "c"}]},
                                        ENTRIES)
        self.assertFalse(data["conductor"]["think"])
        self.assertTrue(data["conductor"]["see"])  # Qwen3.6 reads pictures
        self.assertTrue(data["agents"][0]["think"])  # gpt-oss, 21B, reasoning
        self.assertNotIn("think", data["agents"][1])

    def test_a_file_without_defaults_is_left_as_it_is(self):
        data = {"conductor": {"model": "x", "gpu": "a"}, "agents": []}
        self.assertIs(teamchoice.fill_defaults(data, ENTRIES), data)


class CheckTeamTest(unittest.TestCase):
    def test_e5_joined_conducts_and_the_4090_makes_videos(self):
        state = check({"defaults": "auto",
                       "conductor": {"model": "gpt-oss-20b", "gpu": "GPU0 RTX 2080 SUPER+GPU1 RTX 2080 SUPER"},
                       "agents": [{"name": "video", "role": "video", "model": "wan2.2-ti2v-5b", "gpu": "100.64.0.20"}]})
        self.assertTrue(state["ok"], state)
        head, video = state["members"]
        self.assertEqual(head["gpus"], ["GPU0 RTX 2080 SUPER", "GPU1 RTX 2080 SUPER"])
        self.assertGreater(head["speed"], conductor.CONDUCTOR_MIN_SPEED)
        self.assertEqual(video["pc"], "DESKTOP-4090")
        self.assertFalse(video["here"])
        # the cards alone, the other PC, and the joined seat each have their list
        self.assertEqual(set(state["choices"]), {"GPU0 RTX 2080 SUPER", "GPU1 RTX 2080 SUPER", "100.64.0.20",
                                                 "GPU0 RTX 2080 SUPER+GPU1 RTX 2080 SUPER"})
        joined = state["choices"]["GPU0 RTX 2080 SUPER+GPU1 RTX 2080 SUPER"]
        self.assertEqual(joined["video"], [])  # a video member runs on one card
        alone = [c["id"] for c in state["choices"]["GPU0 RTX 2080 SUPER"]["llm"]]
        self.assertIn("gpt-oss-20b", alone)
        self.assertNotIn("unread-9b", alone)  # its size is not known
        far = state["choices"]["100.64.0.20"]
        self.assertTrue(any(v["auto"] and v["id"] == "wan2.2-ti2v-5b" for v in far["video"]))

    def test_what_does_not_fit_or_is_wrong(self):
        state = check({"defaults": "auto",
                       "conductor": {"model": "gpt-oss-120b", "gpu": "GPU0 RTX 2080 SUPER"},
                       "agents": [{"name": "code", "role": "code", "model": "llama-70b", "gpu": "GPU1 RTX 2080 SUPER"},
                                  {"name": "image", "role": "image", "model": "z-image-turbo", "gpu": "100.64.0.20"}]})
        codes = {m["name"]: [p["code"] for p in m["problems"]] + [w["code"] for w in m["warnings"]] for m in state["members"]}
        # 120b on one 7 GiB card with 52 GiB of RAM does not fit at all: the team cannot start
        self.assertEqual(codes["conductor"], ["no_fit"])
        self.assertFalse(state["ok"])
        # a dense 70B on the other card runs, with most of it in RAM: slow, but it may start
        code = state["members"][1]
        self.assertEqual(codes["code"], ["slow"])
        self.assertGreater(code["ram_gib"], 20)
        self.assertEqual(codes["image"], [])

    def test_missing_card_other_pc_that_only_lends_and_joined_picture_member(self):
        devices, host = _rig(serve=False)
        state = check({"defaults": "auto",
                       "conductor": {"model": "gpt-oss-20b", "gpu": "GPU0 RTX 2080 SUPER"},
                       "agents": [{"name": "code", "role": "code", "model": "qwen3-coder-30b", "gpu": "100.64.0.20"},
                                  {"name": "image", "role": "image", "model": "z-image-turbo", "gpu": "GPU1 RTX 2080 SUPER"},
                                  {"name": "general", "role": "general", "model": "gpt-oss-20b", "gpu": "GPU9 nothing"}]},
                      devices, host)
        codes = {m["name"]: [p["code"] for p in m["problems"]] for m in state["members"]}
        self.assertEqual(codes["code"], ["not_serving"])
        self.assertEqual(codes["general"], ["missing_card"])
        self.assertEqual(codes["image"], [])
        self.assertEqual([w["code"] for w in state["members"][2]["warnings"]], ["media_big"])  # 10 GiB on 7
        self.assertFalse(state["ok"])

    def test_slow_and_a_conductor_that_cannot_ask(self):
        state = check({"defaults": "auto",
                       "conductor": {"model": "llama-70b", "gpu": "100.64.0.20"},
                       "agents": [{"name": "general", "role": "general", "model": "qwen3-32b", "gpu": "GPU0 RTX 2080 SUPER"}]})
        warn = {m["name"]: [w["code"] for w in m["warnings"]] for m in state["members"]}
        self.assertIn("cannot_conduct", warn["conductor"])
        self.assertIn("slow", warn["general"])  # a dense 32B with most layers on the CPU

    def test_downloads(self):
        state = check({"defaults": "auto",
                       "conductor": {"model": "gpt-oss-20b", "gpu": "GPU0 RTX 2080 SUPER"},
                       "agents": [{"name": "code", "role": "code", "model": "qwen3-coder-30b", "gpu": "GPU1 RTX 2080 SUPER"}]},
                      have=lambda e: e["id"] == "gpt-oss-20b")
        self.assertEqual([m["download_gib"] for m in state["members"]], [0.0, 17.0])
        self.assertTrue(any(c["downloaded"] for c in state["choices"]["GPU0 RTX 2080 SUPER"]["llm"]))

    def test_seat_lists_are_kept_between_checks(self):
        import tempfile
        devices, host = _rig()
        calls = []

        def plan(m, d, h, context):
            calls.append(1)
            return _plan(m, d, h, context)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "team-choices.json")
            first = teamchoice.ChoiceCache(path)
            a = teamchoice.llm_choices([devices[0]], ENTRIES, host, 8192, _profile, plan, lambda e: False, first)
            first.save()
            n = len(calls)
            self.assertGreater(n, 0)
            again = teamchoice.ChoiceCache(path)
            b = teamchoice.llm_choices([devices[0]], ENTRIES, host, 8192, _profile, plan, lambda e: True, again)
            self.assertEqual(len(calls), n)  # nothing planned again
            self.assertEqual([c["id"] for c in a], [c["id"] for c in b])
            self.assertTrue(all(c["downloaded"] for c in b))  # told afresh
            # another context is another list
            teamchoice.llm_choices([devices[0]], ENTRIES, host, 32768, _profile, plan, None, again)
            self.assertGreater(len(calls), n)

    def test_a_file_that_does_not_read(self):
        try:
            conductor.parse_team({"agents": []})
        except ValueError as e:
            out = teamchoice.team_error(e, {"x": {}})
        self.assertEqual(out["error_code"], "no_conductor")
        self.assertEqual(out["choices"], {"x": {}})
        self.assertFalse(out["ok"])


class ProjectorRoomTest(unittest.TestCase):
    """The projector's room is kept on the card llama.cpp loads it on: the plan's first (E5, 2026-12-04: kept on GPU0
    while the plan put GPU1 first, and the conductor ran out of memory on GPU1)."""

    def test_the_room_follows_the_first_card_of_the_plan(self):
        from types import SimpleNamespace

        cards = [Device("GPU0 RTX 2080 SUPER", 7 * GIB, 362e9), Device("GPU1 RTX 2080 SUPER", 8 * GIB, 362e9)]
        asked = []

        def plan_on(group):
            asked.append({d.name: d.reserve_bytes for d in group})
            first = max(group, key=lambda d: d.usable_bytes)  # the card with the most room goes first
            order = [first] + [d for d in group if d is not first]
            return SimpleNamespace(stages=[SimpleNamespace(device=d.name, n_layers=10) for d in order])

        plan, group = conductor.plan_with_projector(plan_on, cards, GIB)
        first = plan.stages[0].device
        self.assertEqual(first, "GPU1 RTX 2080 SUPER")
        self.assertEqual({d.name: d.reserve_bytes for d in group}[first], 2 * GIB)  # 1 GiB + the projector's
        self.assertEqual(len(asked), 2)

    def test_one_plan_when_the_first_card_has_it(self):
        from types import SimpleNamespace

        cards = [Device("a", 8 * GIB, 362e9), Device("b", 8 * GIB, 362e9)]
        calls = []

        def plan_on(group):
            calls.append(1)
            return SimpleNamespace(stages=[SimpleNamespace(device=d.name, n_layers=5) for d in group])

        _, group = conductor.plan_with_projector(plan_on, cards, GIB)
        self.assertEqual(len(calls), 1)
        self.assertEqual([d.reserve_bytes for d in group], [2 * GIB, GIB])


if __name__ == "__main__":
    unittest.main()
