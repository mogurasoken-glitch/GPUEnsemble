"""Moving the product's llama.cpp to a newer release: an older install is replaced at the next start, and a PC
whose llama.cpp speaks another RPC version is left out with a note instead of failing at start."""

import contextlib
import io
import json
import os
import unittest
from unittest import mock

from gpuensemble_planner import appstate, cli, discovery, llamabin
from gpuensemble_planner.discovery import Found
from gpuensemble_planner.llamabin import DEFAULT_TAG, Install

GPUS = [{"name": "RTX 4090", "vram_gib": 24, "llama_device": "CUDA0"}]


class TagTest(unittest.TestCase):
    def test_numbers_and_what_is_outdated(self) -> None:
        self.assertEqual(llamabin.tag_number("b13263"), 13263)
        self.assertIsNone(llamabin.tag_number("latest"))
        self.assertIsNone(llamabin.tag_number(""))
        self.assertTrue(llamabin.outdated("b12375"))
        self.assertFalse(llamabin.outdated(DEFAULT_TAG))
        self.assertFalse(llamabin.outdated("b99999"))  # (a newer one the user chose)
        self.assertFalse(llamabin.outdated("my-build"))

    def test_the_pinned_release_has_a_known_rpc_version(self) -> None:
        self.assertIsNotNone(llamabin.rpc_protocol(DEFAULT_TAG))
        self.assertEqual(llamabin.rpc_protocol("b12375"), 10)
        self.assertEqual(llamabin.rpc_protocol("b13263"), 11)
        self.assertIsNone(llamabin.rpc_protocol("b13000"))

    def test_which_releases_link(self) -> None:
        self.assertIs(llamabin.links_with("b13263", "b13263"), True)
        self.assertIs(llamabin.links_with("b13000", "b13000"), True)  # the same release, whatever it speaks
        self.assertIs(llamabin.links_with("b13263", "b12375"), False)
        self.assertIs(llamabin.links_with("b12375", "b13263"), False)
        self.assertIsNone(llamabin.links_with("b13263", "b13300"))  # not known: tried as before

    def test_running_tag(self) -> None:
        self.assertEqual(llamabin.running_tag(None), DEFAULT_TAG)
        self.assertEqual(llamabin.running_tag(Install("b12375", "cuda", "/x")), DEFAULT_TAG)
        self.assertEqual(llamabin.running_tag(Install("b99999", "cuda", "/x")), "b99999")


class LatestReleaseTest(unittest.TestCase):
    """What GitHub calls llama.cpp's latest release is not a build (2026-12-15: v1.1.1, one file; the b releases
    are pre-releases), and a tag may have no release at all (b13259)."""

    class Listing(io.BytesIO):
        status = 200
        headers: dict = {}

    def opener(self, releases):
        def open_(req, timeout=None):
            self.urls.append(req.full_url)
            return self.Listing(json.dumps(releases).encode())
        self.urls: list[str] = []
        return open_

    def test_latest_is_the_newest_numbered_release_with_files(self) -> None:
        file = {"name": "llama-b13263-bin-win-cuda-12.4-x64.zip", "size": 5, "browser_download_url": "https://x/y"}
        releases = [{"tag_name": "v1.1.1", "assets": [{"name": "one.zip", "size": 1, "browser_download_url": "u"}]},
                    {"tag_name": "b13270", "assets": []},  # (its files are still being built)
                    {"tag_name": "b13171", "assets": [dict(file, name="old.zip")]},
                    {"tag_name": "b13263", "assets": [file], "prerelease": True}]
        tag, assets = llamabin.release_assets("latest", self.opener(releases))
        self.assertEqual(tag, "b13263")
        self.assertEqual([a.name for a in assets], ["llama-b13263-bin-win-cuda-12.4-x64.zip"])
        self.assertTrue(self.urls[0].endswith("/repos/ggml-org/llama.cpp/releases?per_page=30"), self.urls)

    def test_no_numbered_release_says_so(self) -> None:
        with self.assertRaises(LookupError):
            llamabin.release_assets("latest", self.opener([{"tag_name": "v1.1.1", "assets": [{"name": "a"}]}]))

    def test_a_tag_without_a_release_says_that_not_every_tag_has_one(self) -> None:
        import urllib.error

        def missing(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        with self.assertRaises(LookupError) as e:
            llamabin.release_assets("b13259", missing)
        self.assertIn("no release b13259", str(e.exception))
        self.assertIn("not every tag has one", str(e.exception))


class EngineBaseTest(unittest.TestCase):
    def test_the_engine_is_built_on_the_release_the_product_installs(self) -> None:
        # The engine talks to the RPC servers of other PCs with the ggml of its base: the two move together.
        path = os.path.join(os.path.dirname(__file__), "..", "..", "engine", "LLAMA_CPP_TAG")
        if not os.path.exists(path):
            self.skipTest("no engine folder beside the planner")
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read().strip(), DEFAULT_TAG)


class CurrentTest(unittest.TestCase):
    def test_nothing_installed_installs(self) -> None:
        new = Install(DEFAULT_TAG, "cuda", "/new")
        install = mock.Mock(return_value=new)
        self.assertIs(llamabin.current(lambda s: None, lambda: None, install), new)
        self.assertEqual(install.call_args.kwargs.keys(), {"log"})

    def test_the_pinned_release_is_used_as_it_is(self) -> None:
        have = Install(DEFAULT_TAG, "vulkan", "/have")
        install = mock.Mock(side_effect=AssertionError)
        self.assertIs(llamabin.current(lambda s: None, lambda: have, install), have)
        newer = Install("b99999", "cuda", "/newer")
        self.assertIs(llamabin.current(lambda s: None, lambda: newer, install), newer)

    def test_an_older_release_is_replaced_with_the_same_backend(self) -> None:
        old, new = Install("b12375", "vulkan", "/old"), Install(DEFAULT_TAG, "vulkan", "/new")
        install = mock.Mock(return_value=new)
        said: list[str] = []
        self.assertIs(llamabin.current(said.append, lambda: old, install), new)
        self.assertEqual(install.call_args.kwargs["backend"], "vulkan")
        self.assertIn(f"llama.cpp b12375 is installed; this version of GPUEnsemble runs on {DEFAULT_TAG}", said[0])
        self.assertIn("the first start with the new llama.cpp takes a few minutes longer", said[-1])

    def test_without_a_network_the_old_one_runs_and_says_so(self) -> None:
        old = Install("b12375", "cuda", "/old")
        for error in (OSError("no route to host"), LookupError("llama.cpp has no release")):
            said: list[str] = []
            self.assertIs(llamabin.current(said.append, lambda: old, mock.Mock(side_effect=error)), old)
            self.assertIn("could not be updated", said[-1])
            self.assertIn("b12375 is used for now", said[-1])


class WorkerReleaseTest(unittest.TestCase):
    def reply(self, **more) -> bytes:
        return json.dumps({discovery.MAGIC: "worker", "v": discovery.VERSION, "name": "pc", "port": 50052,
                           "allowed": True, **more}).encode()

    def test_reply_carries_the_release(self) -> None:
        self.assertEqual(discovery.parse_reply(self.reply(app="0.1.7", llama="b13263"), "10.0.0.2").llama, "b13263")
        self.assertEqual(discovery.parse_reply(self.reply(app="0.1.6"), "10.0.0.2").llama, "")

    def test_the_responder_says_it_to_a_pc_it_lets_in_only(self) -> None:
        for allowed in (True, False):
            r = discovery.Responder(("127.0.0.1", 0), "pc", 50052, GPUS, False, lambda a: allowed, llama="b13263")
            try:
                answer = json.loads(r.answer(json.dumps({discovery.MAGIC: "find", "v": discovery.VERSION}).encode(), "10.0.0.9"))
            finally:
                r.close()
            self.assertEqual(answer.get("llama"), "b13263" if allowed else None)

    def test_a_version_before_0_1_7_ran_b12375(self) -> None:
        self.assertEqual(discovery.worker_llama(Found("a", 1, "pc", True)), "b12375")
        self.assertEqual(discovery.worker_llama(Found("a", 1, "pc", True, app="0.1.6")), "b12375")
        self.assertEqual(discovery.worker_llama(Found("a", 1, "pc", True, app="0.1.7")), "")  # (started with --exe)
        self.assertEqual(discovery.worker_llama(Found("a", 1, "pc", True, app="0.1.6", llama="b13263")), "b13263")

    def test_cannot_link_names_the_pc_to_update(self) -> None:
        old = Found("a", 1, "attic", True, app="0.1.2")
        why = discovery.cannot_link(old, "b13263")
        self.assertIn("PC 'attic' runs GPUEnsemble 0.1.2 with llama.cpp b12375", why)
        self.assertIn("Update GPUEnsemble on that PC", why)
        # The other way round: this PC is the old one.
        new = Found("a", 1, "tower", True, app="9.9.9", llama="b13263")
        self.assertIn("Update GPUEnsemble on this PC", discovery.cannot_link(new, "b12375"))
        # The same GPUEnsemble whose worker still lends with the llama.cpp from before its update.
        from gpuensemble_planner import __version__
        stale = Found("a", 1, "tower", True, app=__version__, llama="b12375")
        self.assertIn("Close GPUEnsemble on that PC and start it again", discovery.cannot_link(stale, "b13263"))
        # The same release, or one that is not known: nothing to say.
        self.assertIsNone(discovery.cannot_link(new, "b13263"))
        self.assertIsNone(discovery.cannot_link(Found("a", 1, "pc", True, app="0.1.7", llama="b13300"), "b13263"))
        self.assertIsNone(discovery.cannot_link(Found("a", 1, "pc", True, app="0.1.7"), "b13263"))
        self.assertIsNone(discovery.cannot_link(old, ""))


class FoundRemoteTest(unittest.TestCase):
    def setUp(self) -> None:
        for name, value in (("measure_rtt", None), ("installed", None)):
            patch = mock.patch.object(cli, name, return_value=value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_a_pc_on_another_rpc_version_is_left_out(self) -> None:
        workers = [Found("192.168.10.2", 50052, "attic", True, True, GPUS, app="0.1.2"),
                   Found("192.168.10.3", 50052, "tower", True, True, GPUS, app="0.1.7", llama=DEFAULT_TAG)]
        err = io.StringIO()
        with mock.patch.object(cli, "find_workers", return_value=workers), contextlib.redirect_stderr(err):
            devices = cli.found_remote("auto:192.168.10.2,192.168.10.3")
        self.assertEqual([d.rpc for d in devices], ["192.168.10.3:50052"])
        self.assertIn("remote: PC 'attic' runs GPUEnsemble 0.1.2 with llama.cpp b12375", err.getvalue())
        self.assertIn("its cards are left out until then", err.getvalue())

    def test_an_old_install_that_cannot_be_asked_counts_as_the_new_one(self) -> None:
        # `up` replaces an older install before it starts, so the cards are judged against the pinned release.
        workers = [Found("192.168.10.2", 50052, "attic", True, True, GPUS, app="0.1.6")]
        with mock.patch.object(cli, "find_workers", return_value=workers), \
                mock.patch.object(cli, "installed", return_value=Install("b12375", "cuda", "/old")), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.found_remote("auto:192.168.10.2"), [])
            # A release given by hand is taken as said.
            self.assertEqual(len(cli.found_remote("auto:192.168.10.2", llama="b12375")), 1)


class AppStateTest(unittest.TestCase):
    def test_worker_entry_carries_the_release(self) -> None:
        w = Found("192.168.10.3", 50052, "tower", True, True, GPUS, app="0.1.7", llama="b13263")
        entry = appstate.worker_entry(w, False)
        self.assertEqual((entry["version"], entry["llama"]), ("0.1.7", "b13263"))
        self.assertEqual(appstate.worker_entry(Found("a", 1, "pc", True), False)["llama"], "")


if __name__ == "__main__":
    unittest.main()
