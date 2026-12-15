"""`up --see`: an ensemble model started with its picture reader, and the chat page's picture button."""

import os
import types
import unittest
from unittest import mock

from gpuensemble_planner import cli, conductor, enginepage
from gpuensemble_planner.plan import PlanError

try:  # run by discover (-s tests) or by name (tests.test_see)
    from test_up import UpCase
except ImportError:
    from tests.test_up import UpCase


def card(name: str, remote: bool = False):
    return types.SimpleNamespace(name=name, is_remote=remote, reserve_bytes=100)


def plan(first: str | None, speed: float = 40.0):
    stages = [types.SimpleNamespace(device="head-only", n_layers=0)]
    if first:
        stages.append(types.SimpleNamespace(device=first, n_layers=10))
    return types.SimpleNamespace(stages=stages, tokens_per_second=speed)


class ReserveTest(unittest.TestCase):
    def setUp(self) -> None:
        self.patch = mock.patch.object(cli.dataclasses, "replace",
                                       lambda d, **kw: types.SimpleNamespace(**{**vars(d), **kw}))
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_room_goes_to_the_plans_first_card(self) -> None:
        devices, first, problem = cli.reserve_for_projector(lambda cards: plan("B"), [card("A"), card("B")], 50)
        self.assertEqual((first, problem), ("B", None))
        self.assertEqual([d.reserve_bytes for d in devices], [100, 150])

    def test_planned_again_when_the_first_card_changes(self) -> None:
        # with the room gone from A, the planner starts on B: both keep the room, B is where it is loaded
        def plan_on(cards):
            return plan("B" if cards[0].reserve_bytes > 100 else "A")
        devices, first, problem = cli.reserve_for_projector(plan_on, [card("A"), card("B")], 50)
        self.assertEqual((first, problem), ("B", None))
        self.assertEqual([d.reserve_bytes for d in devices], [150, 150])

    def test_first_card_on_another_pc_or_no_fit(self) -> None:
        cards = [card("A", remote=True), card("B")]
        self.assertEqual(cli.reserve_for_projector(lambda c: plan("A"), cards, 50), (cards, None, "remote"))

        def no_fit(c):
            if c[1].reserve_bytes > 100:
                raise PlanError("does not fit")
            return plan("B")
        self.assertEqual(cli.reserve_for_projector(no_fit, cards, 50), (cards, None, "fit"))

    def test_all_on_the_cpu(self) -> None:
        devices, first, problem = cli.reserve_for_projector(lambda c: plan(None), [card("A")], 50)
        self.assertEqual((first, problem, devices[0].reserve_bytes), (None, None, 100))


class PlaceTest(unittest.TestCase):
    """The reader goes on the card only where the model keeps its speed beside it; else on the CPU."""

    def setUp(self) -> None:
        self.patch = mock.patch.object(cli.dataclasses, "replace",
                                       lambda d, **kw: types.SimpleNamespace(**{**vars(d), **kw}))
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def beside(self, speed: float):
        # (the plan with the reader's room taken from the card runs at `speed`; without it at 51)
        return lambda cards: plan("A", speed if cards[0].reserve_bytes > 100 else 51.0)

    def test_on_the_card_when_the_model_keeps_its_speed(self) -> None:
        devices, where, why = cli.place_projector(self.beside(48.0), [card("A")], 50)
        self.assertEqual((where, why, devices[0].reserve_bytes), ("A", None, 150))

    def test_on_the_cpu_when_the_room_would_slow_every_answer(self) -> None:
        # the 4 GB laptop, 2026-12-14: 15 of 32 layers left the card for the reader's room, 51 -> 18 tokens/s
        cards = [card("A")]
        devices, where, why = cli.place_projector(self.beside(18.0), cards, 50)
        self.assertIs(devices, cards)  # nothing kept free: the plan stays as it was
        self.assertIsNone(where)
        self.assertIn("slow every answer to about 18 from 51 tokens/s", why)

    def test_on_the_cpu_when_it_cannot_be_on_this_pcs_card(self) -> None:
        cards = [card("A", remote=True), card("B")]
        self.assertEqual(cli.place_projector(lambda c: plan("A"), cards, 50)[1:],
                         (None, "the model's first layers are on another PC's card"))

        def no_fit(c):
            if c[1].reserve_bytes > 100:
                raise PlanError("does not fit")
            return plan("B")
        devices, where, why = cli.place_projector(no_fit, cards, 50 * 1024**2)
        self.assertEqual((devices, where), (cards, None))
        self.assertIn("do not fit on the cards together", why)
        self.assertEqual(cli.place_projector(lambda c: plan(None), cards, 50)[1:],
                         (None, "no layer of the model is on a card"))


class UpSeeTest(UpCase):
    def projector(self, entry, base=None, confirm=None, **kw):
        path = os.path.join(self.home, "mmproj-F16.gguf")
        with open(path, "wb") as f:
            f.write(b"\0" * 1024)
        return path

    def test_projector_is_loaded_and_the_page_takes_pictures(self) -> None:
        reserves = []
        real_plan = cli.make_plan

        def make_plan(model, devices, host, **kw):
            reserves.append({d.name: d.reserve_bytes for d in devices})
            return real_plan(model, devices, host, **kw)
        with mock.patch.object(cli.hub, "pull_mmproj", side_effect=self.projector), \
                mock.patch.object(cli, "make_plan", side_effect=make_plan):
            code, err = self.up("--model", "qwen3.8-27b", "--see", "--ctx", "4096")
        self.assertEqual(code, 0, err)
        extra = cli.run.call_args.args[3]
        self.assertEqual(extra[extra.index("--mmproj") + 1], os.path.join(self.home, "mmproj-F16.gguf"))
        self.assertIn("note: pictures: the model reads the pictures attached in the chat page", err)
        self.assertEqual(extra[extra.index("--image-min-tokens") + 1], "1024")  # (a Qwen reader)
        self.assertIn("const SEE = true;", self.fronts[0].page)
        # one card keeps the projector's room in the final plan
        grown = [n for n in reserves[-1] if reserves[-1][n] - reserves[0][n] == 1024 + conductor.PROJECTOR_WORK_BYTES]
        self.assertEqual(len(grown), 1, reserves)
        self.assertNotIn("--no-mmproj-offload", extra)

    def test_reader_on_the_cpu_where_the_card_has_no_room_to_spare(self) -> None:
        reserves = []
        real_plan = cli.make_plan

        def make_plan(model, devices, host, **kw):
            reserves.append({d.name: d.reserve_bytes for d in devices})
            return real_plan(model, devices, host, **kw)
        # (any loss of speed counts as too much here: the reader's room is not worth it)
        with mock.patch.object(cli.hub, "pull_mmproj", side_effect=self.projector), \
                mock.patch.object(cli, "make_plan", side_effect=make_plan), mock.patch.object(cli, "SEE_KEEPS", 1.01):
            code, err = self.up("--model", "qwen3.8-27b", "--see", "--ctx", "4096")
        self.assertEqual(code, 0, err)
        extra = cli.run.call_args.args[3]
        self.assertIn("--mmproj", extra)
        self.assertIn("--no-mmproj-offload", extra)
        self.assertIn("note: pictures: the picture reader runs on the CPU", err)
        self.assertIn("const SEE = true;", self.fronts[0].page)
        self.assertEqual(reserves[-1], reserves[0])  # the model is placed as without --see

    def test_a_model_that_does_not_see_starts_as_usual(self) -> None:
        with mock.patch.object(cli.hub, "pull_mmproj", side_effect=AssertionError("not asked for")):
            code, err = self.up("--model", "qwen3-32b", "--see", "--ctx", "4096")
        self.assertEqual(code, 0, err)
        self.assertNotIn("--mmproj", cli.run.call_args.args[3])
        self.assertIn("does not read pictures; it starts as usual", err)
        self.assertIn("const SEE = false;", self.fronts[0].page)

    def test_without_see_nothing_changes(self) -> None:
        code, err = self.up("--model", "qwen3.8-27b", "--ctx", "4096")
        self.assertEqual(code, 0, err)
        self.assertNotIn("--mmproj", cli.run.call_args.args[3])
        self.assertIn("const SEE = false;", self.fronts[0].page)

    def test_no_projector_in_the_repository(self) -> None:
        with mock.patch.object(cli.hub, "pull_mmproj", side_effect=LookupError("no projector (mmproj .gguf) in this repository")):
            code, err = self.up("--model", "qwen3.8-27b", "--see", "--ctx", "4096")
        self.assertEqual(code, 0, err)
        self.assertNotIn("--mmproj", cli.run.call_args.args[3])
        self.assertIn("the model starts without reading pictures", err)


class ReaderArgsTest(unittest.TestCase):
    def test_a_qwen_reader_is_told_its_fewest_tokens_per_picture(self) -> None:
        from gpuensemble_planner.llamacpp import reader_args
        self.assertEqual(reader_args("m.gguf", "qwen3.5-4b C:/x/Qwen3.5-4B-Q4_K_M.gguf"),
                         ["--mmproj", "m.gguf", "--image-min-tokens", "1024"])
        self.assertEqual(reader_args("m.gguf", "gemma-4-12b"), ["--mmproj", "m.gguf"])
        # the user's own choice stands
        self.assertEqual(reader_args("m.gguf", "qwen3.5-4b", ["--image-min-tokens", "2048"]), ["--mmproj", "m.gguf"])


class StateVisionTest(unittest.TestCase):
    def test_a_file_of_this_pc_reads_pictures_when_its_reader_is_beside_it(self) -> None:
        import tempfile
        from gpuensemble_planner import appstate
        with tempfile.TemporaryDirectory() as folder:
            model = os.path.join(folder, "Some-Model-Q4_K_M.gguf")
            open(model, "wb").close()
            self.assertFalse(appstate.reader_beside(model))
            open(os.path.join(folder, "mmproj-F16.gguf"), "wb").close()
            self.assertTrue(appstate.reader_beside(model))
        self.assertFalse(appstate.reader_beside(model))  # (the folder is gone)
        self.assertFalse(appstate.reader_beside(None))


class PageTest(unittest.TestCase):
    def test_own_engine_page_never_offers_pictures(self) -> None:
        self.assertIn("const SEE = false;", enginepage.page(True, see=True))
        self.assertIn("const SEE = true;", enginepage.page(False, see=True))
        self.assertNotIn("__MAX_SIDE__", enginepage.page(False, see=True))


if __name__ == "__main__":
    unittest.main()
