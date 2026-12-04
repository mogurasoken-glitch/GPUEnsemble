import json
import os
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from gpuensemble_planner import chatpage, chatstore, conductor, enginepage
from gpuensemble_planner.handoff import Front

ID = "20261204-101500-0a1b2c3d"
ID2 = "20261204-111500-ffffffff"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(url: str, method: str = "GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


CHAT = {"title": "猫の名前", "model": "qwen3.8-27b", "mode": "ensemble",
        "messages": [{"role": "user", "content": "猫の名前を考えて"},
                     {"role": "assistant", "content": "タマはどうでしょう", "model": "qwen3.8-27b", "reasoning": "…"}]}


class StoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = os.path.join(tmp.name, "chats")
        self.store = chatstore.Store(self.dir)

    def test_a_chat_is_kept_as_it_was_sent_and_listed(self):
        self.assertEqual(self.store.list(), [])  # (no folder yet)
        summary = self.store.put(ID, CHAT)
        self.assertEqual((summary["id"], summary["title"], summary["turns"], summary["model"]), (ID, "猫の名前", 1, "qwen3.8-27b"))
        got = self.store.get(ID)
        self.assertEqual(got["messages"], CHAT["messages"])  # the thinking and who answered too
        self.assertEqual(got["mode"], "ensemble")
        self.assertTrue(os.path.isfile(os.path.join(self.dir, ID + ".json")))
        self.assertEqual([c["id"] for c in self.store.list()], [ID])

    def backdate(self, chat_id, when):
        record = dict(self.store.get(chat_id), updated=when)
        with open(os.path.join(self.dir, chat_id + ".json"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)  # (another size: the list reads it again)

    def test_saving_again_keeps_the_start_and_moves_the_chat_up(self):
        self.store.put(ID, CHAT)
        self.backdate(ID, "2001-01-01T00:00:00.000")
        first = self.store.get(ID)
        self.store.put(ID2, CHAT)
        self.backdate(ID2, "2000-01-01T00:00:00.000")  # an older one
        self.assertEqual([c["id"] for c in self.store.list()], [ID, ID2])
        longer = dict(CHAT, model="gpt-oss-120b", messages=CHAT["messages"] + [{"role": "user", "content": "もう一つ"}])
        self.store.put(ID2, longer)  # continued with another model
        self.assertEqual([c["id"] for c in self.store.list()], [ID2, ID])
        self.assertEqual(self.store.list()[0]["model"], "gpt-oss-120b")
        self.assertEqual(self.store.list()[0]["turns"], 2)
        self.store.put(ID, dict(CHAT, title="別の名前"))
        again = self.store.get(ID)
        self.assertEqual(again["created"], first["created"])
        self.assertEqual(again["title"], "別の名前")

    def test_rename_and_delete(self):
        self.store.put(ID, CHAT)
        updated = self.store.get(ID)["updated"]
        self.assertEqual(self.store.rename(ID, "  名前  ")["title"], "名前")
        self.assertEqual(self.store.get(ID)["updated"], updated)  # a new name is no new turn
        self.assertEqual(self.store.list()[0]["title"], "名前")
        self.assertIsNone(self.store.rename(ID2, "x"))
        self.assertTrue(self.store.delete(ID))
        self.assertFalse(self.store.delete(ID))
        self.assertEqual(self.store.list(), [])

    def test_only_its_own_names_and_sizes(self):
        for bad in ("../x", "x", "20261204-101500-0A1B2C3D", ""):
            with self.assertRaises(ValueError):
                self.store.put(bad, CHAT)
            self.assertIsNone(self.store.get(bad))
        with self.assertRaises(ValueError):
            self.store.put(ID, {"messages": "no"})
        with self.assertRaises(ValueError):
            self.store.put(ID, {"messages": [1, 2]})
        old, chatstore.MAX_BYTES = chatstore.MAX_BYTES, 100
        try:
            with self.assertRaisesRegex(ValueError, "larger than"):
                self.store.put(ID, CHAT)
        finally:
            chatstore.MAX_BYTES = old
        # other files in the folder are not chats
        os.makedirs(self.dir, exist_ok=True)
        for name in ("notes.json", ID + ".tmp"):
            with open(os.path.join(self.dir, name), "w") as f:
                f.write("{}")
        with open(os.path.join(self.dir, ID2 + ".json"), "w") as f:
            f.write("{half")
        self.assertEqual(self.store.list(), [])


class HandleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = chatstore.Store(tmp.name)

    def h(self, method, path, body=None, client="127.0.0.1"):
        raw = json.dumps(body).encode() if body is not None else None
        return chatstore.handle(self.store, method, path, raw, client)

    def test_other_paths_are_not_its_own(self):
        self.assertIsNone(self.h("GET", "/v1/models"))
        self.assertIsNone(self.h("GET", "/gpuensemble/chatsx"))

    def test_only_from_this_pc(self):
        self.assertEqual(self.h("GET", "/gpuensemble/chats", client="192.168.1.20")[0], 403)
        self.assertEqual(self.h("PUT", f"/gpuensemble/chats/{ID}", CHAT, client="100.64.0.2")[0], 403)
        self.assertEqual(self.h("GET", "/gpuensemble/chats", client="::1")[0], 200)
        self.assertEqual(chatstore.handle(None, "GET", "/gpuensemble/chats", None, "127.0.0.1")[0], 404)

    def test_the_calls(self):
        self.assertEqual(self.h("PUT", f"/gpuensemble/chats/{ID}", CHAT)[0], 200)
        code, body = self.h("GET", "/gpuensemble/chats")
        self.assertEqual([c["id"] for c in body["chats"]], [ID])
        self.assertEqual(self.h("GET", f"/gpuensemble/chats/{ID}")[1]["messages"], CHAT["messages"])
        self.assertEqual(self.h("PATCH", f"/gpuensemble/chats/{ID}", {"title": "新"})[1]["title"], "新")
        self.assertEqual(self.h("DELETE", f"/gpuensemble/chats/{ID}")[0], 200)
        self.assertEqual(self.h("GET", f"/gpuensemble/chats/{ID}")[0], 404)
        self.assertEqual(self.h("DELETE", f"/gpuensemble/chats/{ID}")[0], 404)
        self.assertEqual(self.h("GET", "/gpuensemble/chats/../../etc")[0], 404)
        self.assertEqual(self.h("PUT", f"/gpuensemble/chats/{ID}", {"messages": 3})[0], 400)
        self.assertEqual(chatstore.handle(self.store, "PUT", f"/gpuensemble/chats/{ID}", b"{no", "127.0.0.1")[0], 400)
        self.assertEqual(self.h("POST", "/gpuensemble/chats")[0], 405)


class PagesTest(unittest.TestCase):
    def test_both_pages_list_and_save_the_chats(self):
        for page, mode in ((enginepage.page(False), '"ensemble"'), (enginepage.page(True), '"own"'),
                           (chatpage.PAGE, '"concerto"')):
            self.assertEqual(page.count("const Chats = "), 1)
            self.assertEqual(page.count('id="chats"'), 1)
            self.assertIn("Chats.init(", page)
            self.assertIn("Chats.save(history, ", page)
            self.assertIn(mode, page)
            self.assertIn('id="chatsToggle"', page)
            self.assertEqual(page.count(chatstore.STYLE), 1)
            self.assertNotIn("__", page.split("<script>")[1].split("const Chats")[0])
        self.assertIn("const OWN = false;", enginepage.page(False))
        self.assertIn("const OWN = true;", enginepage.PAGE)
        self.assertIn("アンサンブル", enginepage.page(False))


class FrontTest(unittest.TestCase):
    """The proxy in front of llama-server: GPUEnsemble's page at /chat, llama-server's at /, the chats."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                data = b"<html>llama-server's own page</html>"
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.llama = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.llama.serve_forever, daemon=True).start()
        self.addCleanup(self.llama.server_close)
        self.addCleanup(self.llama.shutdown)
        self.front = Front(("127.0.0.1", 0), ("127.0.0.1", self.llama.server_address[1]), None,
                           page=enginepage.page(False), root=False,
                           chats=chatstore.Store(chatstore.folder_of(tmp.name))).start()
        self.addCleanup(self.front.close)
        self.url = f"http://127.0.0.1:{self.front.server_address[1]}"
        self.home = tmp.name

    def test_pages(self):
        with urllib.request.urlopen(self.url + "/", timeout=5) as r:
            self.assertIn("llama-server's own page", r.read().decode())
        for path in ("/chat", "/chat/", "/chat?x=1"):
            with urllib.request.urlopen(self.url + path, timeout=5) as r:
                self.assertIn("const Chats = ", r.read().decode())

    def test_chats_are_saved_in_the_home(self):
        self.assertEqual(call(f"{self.url}/gpuensemble/chats/{ID}", "PUT", CHAT)[0], 200)
        self.assertTrue(os.path.isfile(os.path.join(self.home, "chats", ID + ".json")))
        code, body = call(f"{self.url}/gpuensemble/chats")
        self.assertEqual((code, [c["title"] for c in body["chats"]]), (200, ["猫の名前"]))
        self.assertEqual(call(f"{self.url}/gpuensemble/chats/{ID}")[1]["messages"], CHAT["messages"])
        self.assertEqual(call(f"{self.url}/gpuensemble/chats/{ID}", "DELETE")[0], 200)


class GatewayTest(unittest.TestCase):
    """The concerto mode's gateway serves the same chats, and the pictures of a saved chat from the disk."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = tmp.name
        t = conductor.parse_team({"conductor": {"model": "m", "gpu": "CUDA0", "port": free_port()},
                                  "agents": [{"name": "math", "role": "reasoning", "model": "m", "gpu": "CUDA1",
                                              "port": free_port()}]})
        self.media = conductor.Media(os.path.join(tmp.name, "pictures"))
        o = conductor.Orchestra(t, media=self.media)
        self.port = free_port()
        self.gw = conductor.make_gateway(o, "127.0.0.1", self.port,
                                         chats=chatstore.Store(chatstore.folder_of(tmp.name)))
        threading.Thread(target=self.gw.serve_forever, daemon=True).start()
        self.addCleanup(self.gw.server_close)
        self.addCleanup(self.gw.shutdown)
        self.url = f"http://127.0.0.1:{self.port}"

    def test_chats(self):
        chat = dict(CHAT, mode="concerto")
        self.assertEqual(call(f"{self.url}/gpuensemble/chats/{ID}", "PUT", chat)[0], 200)
        self.assertEqual(call(f"{self.url}/gpuensemble/chats")[1]["chats"][0]["mode"], "concerto")
        self.assertEqual(call(f"{self.url}/gpuensemble/chats/{ID}", "PATCH", {"title": "x"})[1]["title"], "x")
        self.assertEqual(call(f"{self.url}/gpuensemble/chats/{ID}", "DELETE")[0], 200)
        self.assertEqual(call(f"{self.url}/gpuensemble/chats/{ID}")[0], 404)
        with urllib.request.urlopen(self.url + "/chat", timeout=5) as r:
            self.assertIn("const Chats = ", r.read().decode())

    def test_a_picture_made_before_the_team_started_again(self):
        key = self.media.add(b"\x89PNG data", "png")
        later = conductor.Media(self.media.folder)  # the team started again: nothing in memory
        self.assertEqual(later.get_file(key), (b"\x89PNG data", "png"))
        self.assertIsNone(later.get_file("20261204-101500-00000000"))
        self.assertIsNone(later.get_file("../x"))
        self.assertIsNone(conductor.Media().get_file(key))  # (no folder: memory only)


if __name__ == "__main__":
    unittest.main()
