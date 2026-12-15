"""Small fixes of 2026-12-14: a .gguf file of this PC on the list, the new-version notice, the other PC's
version, addresses typed by hand."""

import contextlib
import datetime
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from gpuensemble_planner import catalogs, cli, discovery, hub, updates
from gpuensemble_planner.recommend import evaluate
from gpuensemble_planner.devices import Host

try:  # run by discover (-s tests) or by name (tests.test_fix_hunt)
    from test_gguf import DENSE_META, write_gguf
except ImportError:
    from tests.test_gguf import DENSE_META, write_gguf

TENSORS = [("token_embd.weight", 1000), ("blk.0.attn_q.weight", 640), ("blk.0.ffn_up.weight", 2000),
           ("blk.1.attn_q.weight", 640), ("blk.1.ffn_up.weight", 2000), ("output.weight", 1000)]


class LocalFileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = os.path.join(self.tmp.name, "home")
        self.file = os.path.join(self.tmp.name, "lmstudio", "Tiny-Model-Q4_K_M.gguf")
        os.makedirs(os.path.dirname(self.file))
        write_gguf(self.file, DENSE_META, TENSORS)

    def test_added_planned_and_found_where_it_is(self) -> None:
        self.assertTrue(catalogs.is_local_file(self.file))
        self.assertFalse(catalogs.is_local_file("owner/name"))
        self.assertFalse(catalogs.is_local_file("https://huggingface.co/o/n/blob/main/x.gguf"))
        entry, _ = catalogs.add_local(self.file, home=self.home)
        self.assertEqual(entry["id"], "tiny-model-q4-k-m")
        self.assertEqual(entry["path"], os.path.abspath(self.file))
        listed = [e for e in catalogs.load_all(self.home) if e.get("mine")]
        self.assertEqual([e["id"] for e in listed], [entry["id"]])
        self.assertEqual(hub.find_local(listed[0]), os.path.abspath(self.file))
        # planned without the network, from the profile kept in the entry
        (c,) = evaluate(listed, [], Host(ram_bytes=8 * 1024**3, cpu_bandwidth=20e9, expert_bandwidth=20e9), 2048)
        self.assertIsNotNone(c.plan)
        # adding it again replaces it; it is never deleted by `models --delete`
        again, _ = catalogs.add_local(self.file, home=self.home)
        self.assertEqual(again["id"], entry["id"])
        self.assertEqual(len(catalogs.mine(self.home)), 1)
        with self.assertRaises(LookupError):
            hub.delete_local(listed[0])
        self.assertTrue(os.path.isfile(self.file))

    def test_file_gone(self) -> None:
        entry, _ = catalogs.add_local(self.file, home=self.home)
        os.remove(self.file)
        self.assertIsNone(hub.find_local(entry))
        with self.assertRaisesRegex(LookupError, "no longer there"):
            hub.pull(entry)

    def test_not_a_model(self) -> None:
        bad = os.path.join(self.tmp.name, "x.gguf")
        with open(bad, "wb") as f:
            f.write(b"not a gguf file")
        with self.assertRaisesRegex(ValueError, "cannot be read as a GGUF model"):
            catalogs.add_local(bad, home=self.home)

    def test_command(self) -> None:
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GPUENSEMBLE_HOME": self.home}), contextlib.redirect_stdout(out):
            code = cli.main(["catalog", "--add", self.file])
        self.assertEqual(code, 0)
        self.assertIn("added tiny-model-q4-k-m", out.getvalue())
        self.assertIn("starts it", out.getvalue())
        self.assertNotIn("downloads", out.getvalue())

    def test_the_same_file_again_says_so(self) -> None:
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GPUENSEMBLE_HOME": self.home}), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["catalog", "--add", self.file]), 0)
            self.assertEqual(cli.main(["catalog", "--add", self.file]), 0)
        first, second = [line for line in out.getvalue().splitlines() if "tiny-model-q4-k-m:" in line]
        self.assertTrue(first.startswith("added "))
        self.assertTrue(second.startswith("already on this PC's list"))
        self.assertEqual(len(catalogs.mine(self.home)), 1)

    def test_a_path_that_is_wrong_hears_about_the_file(self) -> None:
        # (the laptop, 2026-12-14: a missing file was "not a Hugging Face repository")
        other = os.path.join(self.tmp.name, "notes.txt")
        with open(other, "w") as f:
            f.write("x")
        cases = [(os.path.join(self.tmp.name, "gone.gguf"), "there is no file"),
                 ("C:\\models\\gone-model", "there is no file"),
                 (other, "is not a .gguf file")]
        for source, said in cases:
            err = io.StringIO()
            with mock.patch.dict(os.environ, {"GPUENSEMBLE_HOME": self.home}), contextlib.redirect_stderr(err):
                self.assertEqual(cli.main(["catalog", "--add", source]), 1)
            self.assertIn(said, err.getvalue(), source)
            self.assertNotIn("Hugging Face", err.getvalue(), source)
        self.assertFalse(catalogs.is_local_path("unsloth/Qwen3.5-4B-GGUF"))
        self.assertFalse(catalogs.is_local_path("https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/x.gguf"))


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class UpdatesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = self.tmp.name
        self.calls = 0

    def opener(self, tag: str):
        def open_(req, timeout=None):
            self.calls += 1
            self.assertEqual(req.full_url, updates.RELEASES_URL)
            return FakeResponse(json.dumps({"tag_name": tag, "html_url": "https://github.com/o/r/releases/tag/" + tag}).encode())
        return open_

    def test_newer_release_is_told_once_a_day(self) -> None:
        now = datetime.datetime(2026, 12, 14, tzinfo=datetime.timezone.utc)
        self.assertIsNone(updates.notice(self.home, "0.1.6"))
        updates.check(self.home, self.opener("v0.1.7"), now)
        self.assertEqual(updates.notice(self.home, "0.1.6"),
                         {"version": "0.1.7", "url": "https://github.com/o/r/releases/tag/v0.1.7", "current": "0.1.6"})
        self.assertIsNone(updates.notice(self.home, "0.1.7"))
        self.assertIsNone(updates.notice(self.home, "0.2.0"))
        updates.check(self.home, self.opener("v0.1.8"), now + datetime.timedelta(hours=1))
        self.assertEqual(self.calls, 1)  # asked again only after EVERY
        updates.check(self.home, self.opener("v0.1.8"), now + datetime.timedelta(hours=21))
        self.assertEqual(updates.notice(self.home, "0.1.6")["version"], "0.1.8")

    def test_offline_and_switched_off(self) -> None:
        def down(req, timeout=None):
            raise OSError("no network")
        self.assertIsNone(updates.check(self.home, down))
        self.assertIsNone(updates.notice(self.home))
        with mock.patch.dict(os.environ, {"GPUENSEMBLE_NO_UPDATE_CHECK": "1"}):
            self.assertIsNone(updates.check(self.home, self.opener("v9.9.9")))
        self.assertEqual(self.calls, 0)

    def test_versions(self) -> None:
        self.assertEqual(updates.version_tuple("v0.1.10"), (0, 1, 10))
        self.assertLess(updates.version_tuple("0.1.9"), updates.version_tuple("0.1.10"))
        self.assertEqual(updates.version_tuple("latest"), ())


class OtherPcVersionTest(unittest.TestCase):
    def test_reply_carries_the_version(self) -> None:
        reply = json.dumps({discovery.MAGIC: "worker", "v": discovery.VERSION, "name": "pc", "port": 50052,
                            "allowed": True, "app": "0.1.6"}).encode()
        self.assertEqual(discovery.parse_reply(reply, "10.0.0.2").app, "0.1.6")
        old = json.dumps({discovery.MAGIC: "worker", "v": discovery.VERSION, "name": "pc", "port": 50052,
                          "allowed": True}).encode()
        self.assertEqual(discovery.parse_reply(old, "10.0.0.2").app, "")

    def test_note_for_an_older_pc_only(self) -> None:
        f = discovery.Found
        notes = discovery.older_version_note([f("a", 1, "same", True, app="0.1.6"), f("b", 1, "old", True, app="0.1.4"),
                                              f("c", 1, "silent", True), f("d", 1, "newer", True, app="0.2.0")], "0.1.6")
        self.assertEqual(len(notes), 2)
        self.assertIn("'old' runs GPUEnsemble 0.1.4", notes[0])
        self.assertIn("'silent' runs a GPUEnsemble older than 0.1.6", notes[1])


class MovedInstallTest(unittest.TestCase):
    """A GPUEnsemble folder that was moved or copied runs its own llama.cpp (the record keeps a full path)."""

    def setUp(self) -> None:
        from gpuensemble_planner import llamabin
        self.llamabin = llamabin
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old = os.path.join(self.tmp.name, "old", "data", "bin", "llama.cpp")
        self.new = os.path.join(self.tmp.name, "new", "data", "bin", "llama.cpp")
        for root in (self.old, self.new):
            os.makedirs(os.path.join(root, "b1-cuda", "build", "bin"))
            with open(os.path.join(root, "b1-cuda", "build", "bin", "llama-server"), "w") as f:
                f.write("")
            with open(os.path.join(root, "installed.json"), "w", encoding="utf-8") as f:
                json.dump({"tag": "b1", "backend": "cuda", "devices": ["CUDA0"],
                           "folder": os.path.join(self.old, "b1-cuda", "build", "bin")}, f)

    def test_the_copy_uses_its_own_programs(self) -> None:
        self.assertEqual(self.llamabin.installed(self.old).folder, os.path.join(self.old, "b1-cuda", "build", "bin"))
        self.assertEqual(self.llamabin.installed(self.new).folder, os.path.join(self.new, "b1-cuda", "build", "bin"))

    def test_the_old_place_deleted(self) -> None:
        import shutil
        shutil.rmtree(os.path.join(self.tmp.name, "old"))
        inst = self.llamabin.installed(self.new)  # (was None: llama.cpp was downloaded again)
        self.assertEqual(inst.folder, os.path.join(self.new, "b1-cuda", "build", "bin"))
        self.assertEqual(inst.devices, ["CUDA0"])

    def test_nothing_of_its_own_keeps_the_record(self) -> None:
        import shutil
        shutil.rmtree(os.path.join(self.new, "b1-cuda"))
        self.assertEqual(self.llamabin.installed(self.new).folder, os.path.join(self.old, "b1-cuda", "build", "bin"))


class SavedAddressesTest(unittest.TestCase):
    def test_addresses_typed_in_the_app_are_asked_too(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            self.assertEqual(cli.saved_addresses(home), [])
            with open(os.path.join(home, cli.PCS_FILE), "w", encoding="utf-8") as f:
                json.dump({"addresses": ["192.168.2.20", " pc-b ", 5, ""]}, f)
            self.assertEqual(cli.saved_addresses(home), ["192.168.2.20", "pc-b"])
            asked = {}

            def find_workers(port=0, also=None, at=None):
                asked["also"] = also
                return []
            with mock.patch.object(cli, "find_workers", find_workers), mock.patch.object(cli, "home_dir", lambda: home), \
                    mock.patch.object(cli.tailscale, "read_status", lambda: None), \
                    mock.patch.object(cli.tailscale, "peers", lambda status: []):
                cli._find("auto")
            self.assertEqual(asked["also"], ["192.168.2.20", "pc-b"])

    def test_find_names_the_saved_addresses_it_asked(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            with open(os.path.join(home, cli.PCS_FILE), "w", encoding="utf-8") as f:
                json.dump({"addresses": ["192.0.2.10"]}, f)
            err = io.StringIO()
            with mock.patch.object(cli, "find_workers", lambda port=0, also=None, at=None: []), \
                    mock.patch.object(cli, "home_dir", lambda: home), \
                    mock.patch.object(cli.tailscale, "read_status", lambda: None), \
                    mock.patch.object(cli.tailscale, "peers", lambda status: []), contextlib.redirect_stderr(err):
                self.assertEqual(cli.main(["find"]), 1)
            self.assertIn("nor at the saved address 192.0.2.10", err.getvalue())


if __name__ == "__main__":
    unittest.main()
