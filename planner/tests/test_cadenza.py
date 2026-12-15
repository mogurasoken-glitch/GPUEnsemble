import datetime
import json
import queue
import tempfile
import threading
import unittest

from gpuensemble_planner import cadenza, chatstore

BASE = datetime.datetime(2026, 12, 11, 14, 0, 0)  # a Friday afternoon, outside quiet hours


class Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t

    def local(self, t: float) -> datetime.datetime:
        return BASE + datetime.timedelta(seconds=t - 1_000_000.0)


class Model:
    """Answers the judging request with ``verdict`` and the speaking request with ``text``."""

    def __init__(self, verdict: dict | str, text: str = "さっきの話の続きですが、試してみましたか？") -> None:
        self.verdict = verdict
        self.text = text
        self.calls: list[tuple[list[dict], int]] = []

    def __call__(self, messages: list[dict], max_tokens: int) -> str:
        self.calls.append((messages, max_tokens))
        if max_tokens == cadenza.JUDGE_TOKENS:
            return self.verdict if isinstance(self.verdict, str) else json.dumps(self.verdict, ensure_ascii=False)
        return self.text


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.home = self.tmp.name
        self.clock = Clock()
        self.notes: list[tuple[str, str, str]] = []
        self.chats = chatstore.Store(chatstore.folder_of(self.home))
        self.busy: str | None = None
        self.gpu: list[str] = []
        self.model = Model({"speak": True, "topic": "前の話の続き", "remember": ""})

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def make(self, level: str = "normal", **settings) -> cadenza.Cadenza:
        cadenza.save_settings(self.home, cadenza.update_settings(cadenza.Settings(), dict(level=level, **settings)))
        return cadenza.Cadenza(self.home, self.model, busy=lambda: self.busy, chats=self.chats,
                               notify=lambda *a: self.notes.append(a), page_url="http://127.0.0.1:8080/chat",
                               model="Qwen3.5-9B", mode="concerto", clock=self.clock,
                               gpu_users=lambda: self.gpu, local_time=self.clock.local)

    def talked(self, c: cadenza.Cadenza, chat: str | None = "20261211-130000-0000abcd") -> None:
        if chat:
            self.chats.put(chat, {"title": "t", "messages": [{"role": "user", "content": "GPU を足したら速くなる？"},
                                                             {"role": "assistant", "content": "なります。"}]})
        c.report({"chat": chat, "messages": [{"role": "user", "content": "GPU を足したら速くなる？"},
                                             {"role": "assistant", "content": "なります。"}]})

    def later(self, minutes: float) -> None:
        self.clock.t += minutes * 60


class Triggers(Base):
    def test_off_does_nothing(self):
        c = self.make("off")
        self.talked(c)
        self.later(60)
        self.assertIsNone(c.step())
        self.assertEqual(self.model.calls, [])

    def test_no_conversation_no_quiet_trigger(self):
        c = self.make()
        self.later(60)
        self.assertIsNone(c.step())

    def test_quiet_for_the_level_minutes(self):
        c = self.make("normal")
        self.talked(c)
        self.later(9)
        self.assertIsNone(c.step())
        self.later(1.5)
        e = c.step()
        self.assertTrue(e["spoke"], e)
        self.assertEqual(e["trigger"], "quiet")

    def test_low_waits_longer(self):
        c = self.make("low")
        self.talked(c)
        self.later(11)
        self.assertIsNone(c.step())
        self.later(20)
        self.assertTrue(c.step()["spoke"])

    def test_time_of_day_once(self):
        c = self.make("normal", times="14:05")
        self.later(4)
        self.assertIsNone(c.step())
        self.later(2)
        e = c.step()
        self.assertEqual(e["trigger"], "time")
        self.assertTrue(e["spoke"])
        self.later(1)
        self.assertIsNone(c.step())  # done for today

    def test_time_too_late_is_skipped(self):
        c = self.make("normal", times="13:00")  # an hour ago: past the window
        self.assertIsNone(c.step())


class Quiet(Base):
    def test_judged_no_does_not_ask_again_each_tick(self):
        self.model.verdict = {"speak": False, "topic": "", "remember": ""}
        c = self.make()
        self.talked(c)
        self.later(11)
        e = c.step()
        self.assertFalse(e["spoke"])
        self.assertEqual(len(self.model.calls), 1)
        self.later(1)
        self.assertIsNone(c.step())
        self.later(10)
        c.step()
        self.assertEqual(len(self.model.calls), 2)

    def test_not_json_means_quiet(self):
        self.model.verdict = "そうですね、話したほうがいいかもしれません"
        c = self.make()
        self.talked(c)
        self.later(11)
        self.assertFalse(c.step()["spoke"])

    def test_hourly_cap(self):
        c = self.make("low")  # 2 an hour
        for i in range(2):
            c.spoken.append((self.clock() - 60 * (i + 1), f"topic {i} {'x' * i}"))
        self.talked(c)
        self.later(31)
        e = c.step()
        self.assertEqual(e["why"], "hourly cap")

    def test_quiet_hours(self):
        c = self.make("normal", quiet_from="13:00", quiet_to="15:00")
        self.talked(c)
        self.later(11)
        self.assertEqual(c.step()["why"], "quiet hours")

    def test_quiet_hours_across_midnight(self):
        s = cadenza.update_settings(cadenza.Settings(), {"quiet_from": "23:00", "quiet_to": "07:00"})
        self.assertTrue(cadenza.in_quiet(s, datetime.datetime(2026, 1, 1, 2, 0)))
        self.assertTrue(cadenza.in_quiet(s, datetime.datetime(2026, 1, 1, 23, 30)))
        self.assertFalse(cadenza.in_quiet(s, datetime.datetime(2026, 1, 1, 12, 0)))

    def test_busy_cards_typing_generating(self):
        c = self.make()
        self.talked(c)
        self.later(11)
        self.busy = "the team is at work"
        self.assertEqual(c.step()["why"], "the team is at work")
        self.busy = None
        self.later(11)
        self.gpu = ["game.exe"]
        self.assertIn("game.exe", c.step()["why"])
        self.gpu = []
        self.later(11)
        c.report({"chat": c.context.chat, "messages": c.context.messages, "typing": True})
        self.assertEqual(c.step()["why"], "the user is typing")
        c.report({"chat": c.context.chat, "messages": c.context.messages, "typing": False})
        self.later(11)
        with c.working():
            self.assertEqual(c.step()["why"], "an answer is being generated")
        self.assertEqual(self.model.calls, [])

    def test_unanswered_slows_then_stops(self):
        c = self.make("normal")
        self.talked(c)
        msgs = list(c.context.messages)
        for n in (1, 2, 3):
            msgs = msgs + [{"role": "assistant", "content": f"話題 {n}", "cadenza": {"trigger": "quiet"}}]
            c.report({"chat": c.context.chat, "messages": msgs})
            self.assertEqual(c.context.unanswered, n)
        self.later(25)
        self.assertIsNone(c.step())  # three unanswered: stops in this chat
        msgs = msgs + [{"role": "user", "content": "ごめん、見てなかった"}]
        c.report({"chat": c.context.chat, "messages": msgs})
        self.assertEqual(c.context.unanswered, 0)

    def test_two_unanswered_doubles_the_wait(self):
        c = self.make("normal")
        self.talked(c)
        msgs = list(c.context.messages) + [{"role": "assistant", "content": f"話題 {n}", "cadenza": True}
                                           for n in (1, 2)]
        c.report({"chat": c.context.chat, "messages": msgs})
        self.later(11)
        self.assertIsNone(c.step())
        self.later(10)
        self.assertIsNotNone(c.step())

    def test_same_topic_is_dropped(self):
        c = self.make("high")
        c.spoken.append((self.clock() - 7200, "前の話の続き"))
        self.talked(c)
        self.later(6)
        e = c.step()
        self.assertEqual(e["why"], "said already")


class Delivery(Base):
    def test_page_closed_saves_and_notifies(self):
        c = self.make()
        self.talked(c)
        self.later(11)
        e = c.step()
        self.assertFalse(e["shown"])
        rec = self.chats.get("20261211-130000-0000abcd")
        last = rec["messages"][-1]
        self.assertEqual(last["role"], "assistant")
        self.assertEqual(last["cadenza"]["agent"], "アリア")
        self.assertEqual(len(self.notes), 1)
        title, text, url = self.notes[0]
        self.assertEqual(title, "アリア")
        self.assertTrue(url.endswith("/chat#c=20261211-130000-0000abcd"))

    def test_no_chat_yet_makes_one(self):
        c = self.make("normal", times="14:00")
        e = c.step()
        self.assertTrue(e["spoke"])
        rec = self.chats.get(e["chat"])
        self.assertIn(rec["title"], cadenza.AGENT.values())  # the PC's language: no conversation yet
        self.assertEqual(len(rec["messages"]), 1)

    def test_open_page_on_that_chat_gets_it(self):
        c = self.make()
        self.talked(c)
        q = c.subscribe({"chat": "20261211-130000-0000abcd"})
        other = c.subscribe({"chat": "20261211-120000-0000ffff"})
        self.later(11)
        c.context.seen = self.clock()
        e = c.step()
        self.assertTrue(e["shown"])
        got = q.get_nowait()
        self.assertEqual(got["chat"], "20261211-130000-0000abcd")
        self.assertEqual(got["message"]["content"], self.model.text)
        self.assertTrue(other.empty())
        self.assertEqual(self.notes, [])
        saved = self.chats.get("20261211-130000-0000abcd")["messages"]
        self.assertEqual(len(saved), 3)  # saved here too: a page closed right after would lose it
        self.assertEqual(saved[-1]["content"], self.model.text)

    def test_open_page_on_a_new_chat_is_not_saved_twice(self):
        c = self.make()
        c.report({"chat": None, "messages": [{"role": "user", "content": "こんにちは"}]})
        q = c.subscribe({"chat": None})
        self.later(11)
        c.context.seen = self.clock()
        e = c.step()
        self.assertTrue(e["shown"])
        self.assertFalse(q.empty())
        self.assertEqual(self.chats.list(), [])  # the page makes the chat when it saves
        self.assertEqual(self.notes, [])

    def test_set_time_always_speaks(self):
        self.model.verdict = {"speak": False, "topic": "", "remember": ""}
        c = self.make("normal", times="14:00")
        self.talked(c)
        e = c.step()
        self.assertTrue(e["spoke"], e)
        self.assertTrue(e["forced"])
        self.assertIn("14:00", e["topic"])

    def test_set_time_is_not_dropped_as_said_already(self):
        c = self.make("normal", times="14:00")
        c.spoken.append((self.clock() - 7200, "前の話の続き"))
        self.talked(c)
        self.assertTrue(c.step()["spoke"])

    def test_prompts_carry_name_memory_and_conversation(self):
        c = self.make()
        c.set_memory("- 4090 PC で動画を作っている\n")
        self.talked(c)
        self.later(11)
        c.step()
        judging = self.model.calls[0][0][0]["content"]
        self.assertIn("アリア", judging)
        self.assertIn("4090 PC で動画", judging)
        self.assertIn("GPU を足したら", judging)
        speaking = self.model.calls[1][0]
        self.assertIn("前の話の続き", speaking[0]["content"])
        self.assertEqual(speaking[-1]["role"], "user")

    def test_english_conversation(self):
        c = self.make()
        c.report({"chat": None, "messages": [{"role": "user", "content": "Is a second card faster?"}]})
        self.later(11)
        c.step()
        self.assertIn("Aria", self.model.calls[0][0][0]["content"])

    def test_remember_adds_a_line_once(self):
        self.model.verdict = {"speak": False, "topic": "", "remember": "GPU を買い足すか考えている"}
        c = self.make()
        self.talked(c)
        self.later(11)
        c.step()
        self.later(11)
        c.step()
        mem = c.memory()
        self.assertEqual(mem.count("GPU を買い足すか考えている"), 1)
        self.assertTrue(mem.startswith("- 2026-12-11: "))

    def test_remember_skips_template_words_and_near_repeats(self):
        c = self.make()
        c.remember("ユーザーについて新しく分かったこと (なければ空)", self.clock())
        c.remember("なし", self.clock())
        self.assertEqual(c.memory(), "")
        c.remember("2080 SUPER を 2 枚持っている", self.clock())
        c.remember("2080 SUPER を 2 枚持っている。", self.clock())
        self.assertEqual(c.memory().count("2080 SUPER"), 1)

    def test_judge_asks_for_memory_first(self):
        c = self.make()
        self.talked(c)
        self.later(11)
        c.step()
        judging = self.model.calls[0][0][-1]["content"]
        self.assertLess(judging.index('"remember"'), judging.index('"speak"'))

    def test_model_error_is_logged(self):
        def broken(messages, max_tokens):
            raise OSError("connection refused")
        c = self.make()
        c.ask = broken
        self.talked(c)
        self.later(11)
        e = c.step()
        self.assertIn("connection refused", e["why"])
        with open(f"{self.home}/cadenza/log.jsonl", encoding="utf-8") as f:
            self.assertIn("connection refused", f.read())


class Parsing(unittest.TestCase):
    def test_judgment(self):
        self.assertTrue(cadenza.parse_judgment('{"speak": true, "topic": "a"}')["speak"])
        self.assertTrue(cadenza.parse_judgment('<think>hm</think>\n```json\n{"speak": "true"}\n```')["speak"])
        self.assertFalse(cadenza.parse_judgment('{"speak": false}')["speak"])
        self.assertFalse(cadenza.parse_judgment("no")["speak"])
        self.assertFalse(cadenza.parse_judgment("{broken")["speak"])

    def test_settings(self):
        s = cadenza.update_settings(cadenza.Settings(), {"level": "high", "times": "8:00, 21:30、08:00"})
        self.assertEqual(s.times, ["08:00", "21:30"])
        with self.assertRaises(ValueError):
            cadenza.update_settings(s, {"level": "loud"})
        with self.assertRaises(ValueError):
            cadenza.update_settings(s, {"times": ["25:00"]})

    def test_similar(self):
        self.assertGreater(cadenza.similar("GPU の追加", "GPU の追加について"), cadenza.SAME_TOPIC)
        self.assertLess(cadenza.similar("朝のあいさつ", "動画の続き"), 0.2)


class Http(Base):
    def test_settings_context_memory(self):
        c = self.make("off")
        code, body = cadenza.handle(c, "PUT", cadenza.PREFIX, json.dumps({"level": "low"}).encode(), "127.0.0.1")
        self.assertEqual(code, 200)
        self.assertEqual(body["settings"]["level"], "low")
        self.assertEqual(cadenza.load_settings(self.home).level, "low")
        code, _ = cadenza.handle(c, "PUT", cadenza.PREFIX, b'{"level": "loud"}', "127.0.0.1")
        self.assertEqual(code, 400)
        code, _ = cadenza.handle(c, "POST", cadenza.PREFIX + "/context",
                                 json.dumps({"chat": None, "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                 "127.0.0.1")
        self.assertEqual(code, 200)
        self.assertEqual(c.context.messages[0]["content"], "hi")
        code, _ = cadenza.handle(c, "PUT", cadenza.PREFIX + "/memory", b'{"text": "- likes cats"}', "127.0.0.1")
        self.assertEqual(code, 200)
        self.assertEqual(cadenza.handle(c, "GET", cadenza.PREFIX + "/memory", None, "::1")[1]["text"], "- likes cats")

    def test_only_this_pc(self):
        c = self.make()
        self.assertEqual(cadenza.handle(c, "GET", cadenza.PREFIX, None, "192.168.1.5")[0], 403)
        self.assertIsNone(cadenza.handle(c, "GET", "/gpuensemble/chats", None, "127.0.0.1"))
        self.assertEqual(cadenza.handle(None, "GET", cadenza.PREFIX, None, "127.0.0.1")[0], 404)

    def test_stream_sends_events_until_the_page_goes(self):
        c = self.make()
        out: list[bytes] = []
        writes = threading.Event()

        def write(data: bytes) -> None:
            out.append(data)
            if len(out) >= 2:
                writes.set()
                raise OSError("gone")
        t = threading.Thread(target=cadenza.stream, args=(c, "chat=20261211-130000-0000abcd", write, "127.0.0.1"),
                             kwargs={"keepalive": 5})
        t.start()
        for _ in range(100):
            if c.pages:
                break
            threading.Event().wait(0.01)
        c.pages[0][0].put({"chat": "20261211-130000-0000abcd", "message": {"content": "やあ"}})
        t.join(5)
        self.assertFalse(t.is_alive())
        self.assertIn("やあ", out[1].decode("utf-8"))
        self.assertEqual(c.pages, [])


class Pages(unittest.TestCase):
    def test_both_pages_have_it(self):
        from gpuensemble_planner import chatpage, enginepage
        for page in (chatpage.PAGE, enginepage.page(False), enginepage.page(True)):
            self.assertIn("const Cadenza", page)
            self.assertIn("Cadenza.init(", page)
            self.assertIn("Cadenza.mark(bot, m)", page)


PIDS = """GPU 00000000:02:00.0
    Processes
        Process ID                        : 8036
            Type                          : C+G
            Name                          : C:\\Windows\\explorer.exe
            Used GPU Memory               : Not available in WDDM driver model
        Process ID                        : 7000
            Type                          : C
            Name                          : C:\\Program Files\\Ollama\\ollama.exe
            Used GPU Memory               : Not available in WDDM driver model
        Process ID                        : 10312
            Type                          : C
            Name                          : C:\\llm\\bin\\llama-server.exe
            Used GPU Memory               : Not available in WDDM driver model
        Process ID                        : 9000
            Type                          : G
            Name                          : C:\\Games\\game.exe
            Used GPU Memory               : Not available in WDDM driver model
"""


class GpuUsers(unittest.TestCase):
    def test_desktop_programs_do_not_count(self):
        # Windows lists every program that draws as C+G (E5, 2026-12-11): only compute-only ones are work
        self.assertEqual(cadenza.compute_only(PIDS), ["ollama.exe"])

    def test_a_busy_card_counts(self):
        self.assertEqual(cadenza.busy_cards("0, 3\n1, 87\n"), ["GPU 1 at 87%"])
        self.assertEqual(cadenza.busy_cards("0, [N/A]\n"), [])


class LogOnce(Base):
    def test_a_time_trigger_kept_quiet_is_logged_once(self):
        c = self.make("normal", times="14:00")
        self.gpu = ["GPU 0 at 90%"]
        for _ in range(5):
            self.assertFalse(c.step()["spoke"])
            self.clock.t += cadenza.TICK
        with open(f"{self.home}/cadenza/log.jsonl", encoding="utf-8") as f:
            self.assertEqual(len(f.read().splitlines()), 1)
        self.gpu = []
        self.assertTrue(c.step()["spoke"])

if __name__ == "__main__":
    unittest.main()


class PreviewOff(unittest.TestCase):
    """preview.CADENZA False (the public release before Cadenza ships): no Cadenza behind the chat page, so
    /gpuensemble/cadenza answers 404 and the page hides Aria's button."""

    def test_front_without_cadenza(self) -> None:
        from unittest import mock
        from gpuensemble_planner import handoff, preview
        made = []
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(preview, "CADENZA", False), \
                mock.patch.object(handoff.cadenza_mod, "Cadenza", side_effect=lambda *a, **k: made.append(1)), \
                mock.patch.object(handoff, "Front") as front:
            handoff.start_front(("127.0.0.1", 0), 1, 4096, home, page="<html></html>", carry=False)
        self.assertEqual(made, [])
        self.assertIsNone(front.call_args.kwargs["cadenza"])
        self.assertEqual(cadenza.handle(None, "GET", cadenza.PREFIX, None, "127.0.0.1")[0], 404)
