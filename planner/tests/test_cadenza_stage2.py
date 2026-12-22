"""Cadenza stage 2: news from registered search words, goals, the activity log."""
import json
import os
import unittest

from gpuensemble_planner import cadenza

from test_cadenza import Base


class Search:
    def __init__(self) -> None:
        self.results: list[dict] = []
        self.calls: list[str] = []
        self.fail = False

    def __call__(self, words: str) -> list[dict]:
        self.calls.append(words)
        if self.fail:
            raise OSError("GDELT: timeout")
        return list(self.results)


class Stage2(Base):
    def setUp(self) -> None:
        super().setUp()
        self.search = Search()
        self.pages: list[str] = []

    def make2(self, level="normal", **settings) -> cadenza.Cadenza:
        c = self.make(level, **settings)
        c.search = self.search
        c.read_page = lambda url: (self.pages.append(url), "Qwen5 が出ました。35B と 120B の 2 種類です。")[1]
        return c


class News(Stage2):
    def test_settings(self):
        s = cadenza.update_settings(cadenza.Settings(), {"news": "Qwen 新モデル\nRTX 5090\n\nQwen 新モデル",
                                                         "news_every": 30})
        self.assertEqual(s.news, ["Qwen 新モデル", "RTX 5090"])
        self.assertEqual(s.news_every, 30)
        with self.assertRaises(ValueError):
            cadenza.update_settings(cadenza.Settings(), {"news_every": 5})
        with self.assertRaises(ValueError):
            cadenza.update_settings(cadenza.Settings(), {"news": [str(i) for i in range(9)]})

    def test_first_search_only_notes_then_new_results_are_news(self):
        c = self.make2(news=["Qwen"], news_every=60)
        self.search.results = [{"title": "old", "url": "https://a/1"}]
        self.assertEqual(c.check_news(self.clock()), {"word": "Qwen", "new": 0})
        self.assertIsNone(c.due(self.clock()))
        self.later(30)
        self.assertIsNone(c.check_news(self.clock()))  # not yet: every 60 minutes
        self.later(31)
        self.search.results = [{"title": "old", "url": "https://a/1"},
                               {"title": "Qwen5 公開", "url": "https://a/2", "snippet": "20261214 example.com"}]
        self.assertEqual(c.check_news(self.clock())["new"], 1)
        t = c.due(self.clock())
        self.assertEqual(t["kind"], "news")
        self.assertEqual([i["title"] for i in t["items"]], ["Qwen5 公開"])
        self.assertEqual(len(self.search.calls), 2)

    def test_off_or_quiet_hours_do_not_search(self):
        c = self.make2("off", news=["Qwen"])
        self.assertIsNone(c.check_news(self.clock()))
        c = self.make2(news=["Qwen"], quiet_from="13:00", quiet_to="15:00")
        self.assertIsNone(c.check_news(self.clock()))
        self.assertEqual(self.search.calls, [])

    def found(self, c):
        self.search.results = []
        c.check_news(self.clock())
        self.later(61)
        self.search.results = [{"title": "Qwen5 公開", "url": "https://a/2", "snippet": "example.com"}]
        c.check_news(self.clock())

    def test_news_spoken_about_with_the_page_read(self):
        c = self.make2(news=["Qwen"])
        self.found(c)
        self.model.verdict = {"speak": True, "topic": "Qwen5 が出た", "remember": "", "item": 1}
        self.model.text = "Qwen5 が出ましたよ。https://a/2"
        e = c.step()
        self.assertTrue(e["spoke"], e)
        self.assertEqual(e["trigger"], "news")
        self.assertEqual(e["url"], "https://a/2")
        self.assertEqual(self.pages, ["https://a/2"])
        judging = "\n".join(m["content"] for m in self.model.calls[0][0])
        self.assertIn("Qwen5 公開", judging)
        self.assertIn('"item"', judging)
        speaking = self.model.calls[1][0][0]["content"]
        self.assertIn("35B と 120B", speaking)
        self.assertIn(self.notes[0][0], cadenza.AGENT.values())  # no page open: a notification
        self.assertIsNone(c.due(self.clock()))  # judged once: gone

    def test_news_judged_no_is_dropped(self):
        c = self.make2(news=["Qwen"])
        self.found(c)
        self.model.verdict = {"speak": False, "topic": "", "remember": ""}
        self.assertFalse(c.step()["spoke"])
        self.assertEqual(self.pages, [])
        self.assertIsNone(c.due(self.clock()))

    def test_news_waits_while_kept_quiet_and_expires(self):
        c = self.make2(news=["Qwen"])
        self.found(c)
        self.busy = "the team is at work"
        e = c.step()
        self.assertEqual(e["why"], "the team is at work")
        self.assertIsNotNone(c.due(self.clock()))
        self.later(25 * 60)
        self.assertIsNone(c.due(self.clock()))

    def test_search_failure_is_logged(self):
        c = self.make2(news=["Qwen"])
        self.search.fail = True
        self.assertIsNone(c.check_news(self.clock()))
        self.assertIn("search failed", cadenza.read_log(self.home)[0]["why"])


class Goals(Stage2):
    def test_goal_from_a_judgment_once(self):
        c = self.make2()
        self.talked(c)
        self.later(11)
        self.model.verdict = {"speak": False, "topic": "", "remember": "", "goal": "3 枚目のカードを買うか決める"}
        e = c.step()
        self.assertEqual(e["goal"], "3 枚目のカードを買うか決める")
        self.assertEqual([g["by"] for g in c.goals()], ["aria"])
        self.later(11)
        self.model.verdict["goal"] = "3 枚目のカードを買うか決める。"
        self.assertNotIn("goal", c.step())
        self.assertEqual(len(c.goals()), 1)

    def test_template_words_are_not_goals(self):
        c = self.make2()
        self.assertFalse(c.add_goal("新しい用事 (なければ空)", self.clock()))
        self.assertEqual(c.goals(), [])

    def test_open_goals_are_shown_to_the_model(self):
        c = self.make2()
        c.set_goals([{"text": "電源を 1000W にするか決める"}, {"text": "済んだ用事", "done": True}])
        self.talked(c)
        judging, speaking = c.prompts({"kind": "quiet", "minutes": 10}, "ja", self.clock())
        self.assertIn("電源を 1000W にするか決める", judging[0]["content"])
        self.assertNotIn("済んだ用事", judging[0]["content"])
        self.assertIn("電源を 1000W", speaking[0]["content"])

    def test_http(self):
        c = self.make2()
        code, body = cadenza.handle(c, "PUT", cadenza.PREFIX + "/goals",
                                    json.dumps({"goals": [{"text": " 動画を撮る "}, {"text": ""}]}).encode(),
                                    "127.0.0.1")
        self.assertEqual(code, 200)
        self.assertEqual([g["text"] for g in body["goals"]], ["動画を撮る"])
        self.assertEqual(body["goals"][0]["by"], "user")
        code, body = cadenza.handle(c, "GET", cadenza.PREFIX + "/goals", None, "127.0.0.1")
        self.assertEqual(len(body["goals"]), 1)
        self.assertTrue(os.path.exists(os.path.join(self.home, "cadenza", "goals.json")))
        code, _ = cadenza.handle(c, "PUT", cadenza.PREFIX + "/goals", b'{"goals": "x"}', "127.0.0.1")
        self.assertEqual(code, 400)


class Today(Stage2):
    def test_the_speaking_request_knows_the_date(self):
        c = self.make2()
        self.talked(c)
        _, speaking = c.prompts({"kind": "quiet", "minutes": 10}, "ja", self.clock())
        self.assertIn("2026-12-11 (金) 14:00", speaking[0]["content"])

    def test_both_requests_begin_alike(self):
        c = self.make2()
        self.talked(c)
        judging, speaking = c.prompts({"kind": "quiet", "minutes": 10}, "ja", self.clock())
        self.assertEqual(judging[0], speaking[0])  # the same prefix: the server's slot keeps it
        self.assertIn('"speak"', judging[-1]["content"])


class Memory(Stage2):
    def test_long_messages_are_marked_as_cut(self):
        c = self.make2()
        c.report({"chat": "x", "messages": [{"role": "assistant", "content": "あ" * 1600}]})
        text = c.context.messages[0]["content"]
        self.assertTrue(text.endswith(cadenza.CUT))
        self.assertEqual(len(text), cadenza.CONTEXT_CHARS + len(cadenza.CUT))

    def test_one_memory_line_per_thing_the_user_said(self):
        c = self.make2()
        self.talked(c)
        self.model.verdict = {"speak": False, "topic": "", "remember": "3 枚目も 2080 SUPER にするか考えている"}
        self.later(11)
        c.step()
        self.model.verdict["remember"] = "3枚目のカードも同じ 2080 SUPER で 1000W 電源で足りるか気にしている"
        self.later(11)
        c.step()
        self.assertEqual(len([ln for ln in c.memory().splitlines() if ln.strip()]), 1)
        c.report({"chat": "20261211-130000-0000abcd", "messages": [
            {"role": "user", "content": "GPU を足したら速くなる？"}, {"role": "assistant", "content": "なります。"},
            {"role": "user", "content": "動画は 4090 PC で作ってるよ"}]})
        self.model.verdict["remember"] = "動画は 4090 PC で作っている"
        self.later(11)
        c.step()
        self.assertIn("4090 PC", c.memory())


class Log(Stage2):
    def test_newest_first(self):
        c = self.make2()
        self.talked(c)
        self.later(11)
        c.step()
        self.model.verdict = {"speak": False, "topic": "", "remember": ""}
        self.later(11)
        c.step()
        code, body = cadenza.handle(c, "GET", cadenza.PREFIX + "/log", None, "127.0.0.1")
        self.assertEqual(code, 200)
        self.assertEqual([e["spoke"] for e in body["entries"]], [False, True])

    def test_page_has_the_tabs(self):
        page = cadenza.into("<html><style></style><script>\nlet x;</script></html>")
        for word in ("/goals", "/log", "news_every", "（新着）"):
            self.assertIn(word, page)


if __name__ == "__main__":
    unittest.main()
