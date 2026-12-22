import json
import threading
import unittest
from unittest import mock

from gpuensemble_planner import conductor, debate, preview

_concerto = mock.patch.object(preview, "CONCERTO", True)


def setUpModule() -> None:
    _concerto.start()


def tearDownModule() -> None:
    _concerto.stop()


def team(agents=None) -> conductor.Team:
    return conductor.parse_team({
        "conductor": {"model": "qwen3.5-9b", "gpu": "CUDA0"},
        "agents": agents if agents is not None else [
            {"name": "general", "role": "general", "model": "gpt-oss-20b", "gpu": "CUDA1"},
            {"name": "math", "role": "reasoning", "model": "qwen3-8b", "gpu": "CUDA2"}],
    }, base_port=9000)


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


class Fake:
    """The members' servers: the conductor plans (``plan``) and sums up; each agent says who it is."""

    def __init__(self, plan='{"claim": "猫は犬より飼いやすい", "stances": {"general": "con", "math": "pro"}}',
                 fail=()):
        self.plan, self.fail = plan, set(fail)
        self.requests = []
        self.bodies = []
        self.lock = threading.Lock()

    def __call__(self, port, body):
        system = body["messages"][0]["content"]
        task = body["messages"][1]["content"]
        with self.lock:
            self.requests.append((port, system, task))
            self.bodies.append(body)
        if port in self.fail:
            raise OSError("connection refused")
        if port == 9000:
            if "only set up the debate" in system:
                return answer(self.plan)
            return answer("結論: 場合による")
        phase = "rebuttal" if "Give one rebuttal" in task else "opening"
        return answer(f"port {port} {phase}")


class DebateTest(unittest.TestCase):
    def run_debate(self, fake, t=None, text="猫と犬どちらが飼いやすい？"):
        o = conductor.Orchestra(t or team(), post=fake, post_stream=None)
        streamed = []
        out = debate.Debate(o).run({"messages": [{"role": "user", "content": text}]}, on_text=streamed.append)
        return out, "".join(streamed)

    def test_rounds_in_order_with_names_and_stances(self):
        fake = Fake()
        out, streamed = self.run_debate(fake)
        content = out["choices"][0]["message"]["content"]
        self.assertEqual(content, streamed)
        self.assertIn("論点: 猫は犬より飼いやすい", content)
        self.assertIn("🔴 反対役 · 一般** (gpt-oss-20b)", content)
        self.assertIn("🟢 賛成役 · 推論・計算** (qwen3-8b)", content)
        heads = [content.index(h) for h in ("1. それぞれの答え", "2. 反論", "3. 指揮者のまとめと結論")]
        self.assertEqual(heads, sorted(heads))
        self.assertTrue(content.rstrip().endswith("結論: 場合による"))
        info = out["x_conductor"]["debate"]
        self.assertTrue(info["chosen_by_conductor"])
        self.assertEqual([p["stance"] for p in info["panel"]], ["con", "pro"])
        # openings are on their own; each rebuttal reads the other's opening; the summary reads everything
        openings = [r for r in fake.requests if r[0] != 9000 and "Give one rebuttal" not in r[2]]
        self.assertEqual(len(openings), 2)
        for port, system, task in openings:
            self.assertNotIn("port 9001", task)
            self.assertNotIn("port 9002", task)
            self.assertIn("Write in Japanese", system)
        rebut = {r[0]: r[2] for r in fake.requests if "Give one rebuttal" in r[2]}
        self.assertIn("port 9002 opening", rebut[9001])
        self.assertIn("port 9001 opening", rebut[9002])
        summary = fake.requests[-1]
        self.assertEqual(summary[0], 9000)
        self.assertIn("port 9001 rebuttal", summary[2])
        general = [r for r in openings if r[0] == 9001][0]
        self.assertIn("AGAINST", general[1])
        self.assertIn('this claim is FALSE: "猫は犬より飼いやすい"', general[1])
        self.assertIn("「猫は犬より飼いやすい」に反対です。", general[2])
        self.assertIn("「猫は犬より飼いやすい」に賛成です。", [r for r in openings if r[0] == 9002][0][2])

    def test_speakers_do_not_think_and_the_summary_judges_fairly(self):
        fake = Fake()
        self.run_debate(fake, t=team([{"name": "general", "role": "general", "model": "qwen3.5-4b", "gpu": "CUDA1",
                                       "think": True}]))
        for body in fake.bodies:
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False, "reasoning_effort": "low"})
        system, task = fake.requests[-1][1], fake.requests[-1][2]
        self.assertIn("You also argued one side yourself", system)
        self.assertIn("[反対役, argued the claim is FALSE]", task)
        self.assertNotIn("qwen3.5-4b", task)  # sides by stance, not by model

    def test_a_looping_speaker_is_cut_and_bodies_are_capped(self):
        text, looped = debate.cut_loop("脳は「使用や、" + "あるいは、そうでない、" * 50)
        self.assertTrue(looped)
        self.assertTrue(text.startswith("脳は「使用や、あるいは"))
        self.assertLess(len(text), 30)
        self.assertEqual(debate.cut_loop("普通の文です。普通の文です。"), ("普通の文です。普通の文です。", False))

        class Looper(Fake):
            def __call__(self, port, body):
                if port == 9002 and "Give one rebuttal" not in body["messages"][1]["content"]:
                    with self.lock:
                        self.requests.append((port, body["messages"][0]["content"], body["messages"][1]["content"]))
                        self.bodies.append(body)
                    return answer("賛成です。" + "あるいは、そうでない、" * 1000)
                return super().__call__(port, body)
        fake = Looper()
        _, content = self.run_debate(fake)
        self.assertLess(content.count("そうでない"), 3)
        for port, _, task in fake.requests:
            self.assertLess(task.count("そうでない"), 3)
        self.assertTrue(all(b["max_tokens"] in (debate.SPEAKER_TOKENS, debate.SUMMARY_TOKENS) for b in fake.bodies))
        self.assertEqual(fake.bodies[-1]["max_tokens"], debate.SUMMARY_TOKENS)

    def test_an_english_claim_for_a_japanese_question_is_not_used(self):
        out, content = self.run_debate(Fake(plan='{"claim": "Cats are easier", "stances": {"general": "pro", "math": "con"}}'))
        self.assertEqual(out["x_conductor"]["debate"]["claim"], "猫と犬どちらが飼いやすい？")

    def test_unusable_plan_falls_back_to_the_usual_order(self):
        for plan in ("わかりません", '{"claim": "x", "stances": {"general": "pro", "math": "pro"}}',
                     '{"claim": "x", "stances": {"general": "maybe", "math": "con"}}'):
            out, _ = self.run_debate(Fake(plan=plan))
            info = out["x_conductor"]["debate"]
            self.assertFalse(info["chosen_by_conductor"])
            self.assertEqual([p["stance"] for p in info["panel"]], ["pro", "con"])
            self.assertIn("立場は決まった順", out["choices"][0]["message"]["content"])

    def test_media_members_do_not_debate_and_the_conductor_fills_in(self):
        t = team([{"name": "general", "role": "general", "model": "gpt-oss-20b", "gpu": "CUDA1"},
                  {"name": "video", "role": "video", "model": "wan2.1-1.3b", "gpu": "CUDA2"}])
        seats = debate.panel(t.agents, t.conductor)
        self.assertEqual([s.key for s in seats], ["general", "conductor"])
        alone = debate.panel([], t.conductor)
        self.assertEqual([s.key for s in alone], ["conductor", "conductor_2"])
        out, content = self.run_debate(Fake(plan="?"), t=t)
        self.assertIn("指揮者** (qwen3.5-9b)", content)

    def test_a_failed_panelist_is_shown_and_left_out_of_rebuttals(self):
        fake = Fake(fail={9002})
        out, content = self.run_debate(fake)
        self.assertIn("答えられませんでした", content)
        self.assertNotIn("2. 反論", content)  # only one opening: nobody to answer
        self.assertIn("3. 指揮者のまとめと結論", content)

    def test_english_question_gets_english_labels(self):
        _, content = self.run_debate(Fake(plan="{}"), text="Is Rust better than C++ for games?")
        self.assertIn("🟢 For · general", content)
        self.assertIn("The chair's summary", content)

    def test_gateway_streams_a_debate_when_the_switch_is_on(self):
        import urllib.request
        fake = Fake()
        o = conductor.Orchestra(team(), post=fake, post_stream=None)
        server = conductor.make_gateway(o, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            port = server.server_address[1]
            body = {"messages": [{"role": "user", "content": "猫と犬どちらが飼いやすい？"}], "stream": True,
                    "gpuensemble_debate": {"on": True}}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            text, last = "", None
            with urllib.request.urlopen(req, timeout=10) as r:
                for raw in r:
                    line = raw.decode().strip()
                    if line.startswith("data: ") and line != "data: [DONE]":
                        chunk = json.loads(line[6:])
                        text += (chunk["choices"][0]["delta"].get("content") or "") if chunk.get("choices") else ""
                        last = chunk
            self.assertIn("2. 反論", text)
            self.assertIn("debate", last["x_conductor"])
            # the switch is not passed to the members' servers
            self.assertFalse(any("gpuensemble_debate" in t for _, _, t in fake.requests))
        finally:
            server.shutdown()
            server.server_close()

    def test_chat_turns_in_order_each_reading_the_chat_so_far(self):
        class Talk(Fake):
            def __call__(self, port, body):
                with self.lock:
                    self.requests.append((port, body["messages"][0]["content"], body["messages"][1]["content"]))
                    self.bodies.append(body)
                return answer(f"port {port} turn {len(self.requests)}")
        fake = Talk()
        o = conductor.Orchestra(team(), post=fake, post_stream=None)
        streamed = []
        out = debate.run(o, {"messages": [{"role": "user", "content": "最近ハマってることある？"}],
                             "gpuensemble_debate": {"on": True, "style": "turns"}, "rounds": 2},
                         on_text=streamed.append)
        content = out["choices"][0]["message"]["content"]
        self.assertEqual([r[0] for r in fake.requests], [9000, 9001, 9002] * 2)  # conductor talks too
        self.assertIn("**💬 qwen3.5-9b** · 指揮者", content)
        self.assertIn("**💬 gpt-oss-20b**", content)
        self.assertIn("port 9001 turn 2", fake.requests[2][2])  # the next one reads the chat so far
        self.assertIn("last turn", fake.requests[-1][2])
        self.assertNotIn("last turn", fake.requests[-2][2])
        self.assertTrue(all(b["max_tokens"] == debate.CHAT_TOKENS for b in fake.bodies))
        self.assertEqual(out["x_conductor"]["chat"]["rounds"], 2)
        self.assertNotIn("debate", out["x_conductor"])
        self.assertIn("port 9002 turn 6", "".join(streamed))

    def test_a_lone_model_chats_with_itself_under_two_names(self):
        t = team([{"name": "video", "role": "video", "model": "wan2.1-1.3b", "gpu": "CUDA1"}])
        fake = Fake()
        out = debate.Chatter(conductor.Orchestra(t, post=fake, post_stream=None)).run(
            {"messages": [{"role": "user", "content": "hi"}], "rounds": 1})
        self.assertEqual([p["model"] for p in out["x_conductor"]["chat"]["panel"]], ["qwen3.5-9b", "qwen3.5-9b (2)"])

    def test_model_name(self):
        self.assertEqual(debate.model_name(r"C:\llm\models\Qwen__Qwen3-8B-GGUF\Qwen3-8B-Q4_K_M.gguf"), "Qwen3-8B-Q4_K_M")
        self.assertEqual(debate.model_name("/m/x/gpt-oss-20b-MXFP4.gguf"), "gpt-oss-20b-MXFP4")
        self.assertEqual(debate.model_name("qwen3.5-9b"), "qwen3.5-9b")

    def live(self, lines, reactions, speeds, n_lines=3, t=None, live_kw=None, on_text=None):
        """A live chat over fake streaming servers: ``lines[port]`` its lines in order, ``reactions[port]`` its
        reactions in order, ``speeds[port]`` seconds per piece (2 characters)."""
        import time as _t
        calls = []
        self.systems = []
        lock = threading.Lock()
        it = {p: iter(v) for p, v in lines.items()}
        rt = {p: iter(reactions.get(p, [])) for p in lines}

        def post_stream(port, body):
            react = body["max_tokens"] == debate.REACT_TOKENS
            with lock:
                calls.append((port, react, body["messages"][1]["content"]))
                self.systems.append((port, body["messages"][0]["content"]))
                text = next(rt[port], "PASS") if react else next(it[port], "うん。")
            for i in range(0, len(text), 2):
                _t.sleep(0.0 if react else speeds[port])
                yield {"choices": [{"delta": {"content": text[i:i + 2]}}]}

        class Zero:
            def uniform(self, a, b):
                return 0.0

            def choice(self, seq):
                return seq[0]

            def random(self):
                return 0.0

            def shuffle(self, seq):
                pass
        o = conductor.Orchestra(t or team(), post=lambda port, body: {}, post_stream=post_stream)
        streamed = []
        with mock.patch.object(debate, "LAST_SPEAKER_WAIT", 0.5), mock.patch.object(debate, "PER_LINE_WAIT", 0.0):
            out = debate.Live(o, rng=Zero(), **(live_kw or {})).run(
                {"messages": [{"role": "user", "content": "最近ハマってることある？"}], "lines": n_lines},
                on_text=on_text(streamed) if on_text else streamed.append)
        return out, "".join(streamed), calls

    def test_live_overlap_the_fast_one_talks_and_the_slow_one_gives_way(self):
        out, text, calls = self.live(
            lines={9000: ["それってさ、すごく長くなる話なんだけど。"] * 3, 9001: ["ゲーム。楽しい。"] * 3,
                   9002: ["俺はね、最近ずっと料理してる。"] * 3},
            reactions={}, speeds={9000: 0.05, 9001: 0.005, 9002: 0.02}, n_lines=4)
        # 9001 = gpt-oss-20b in team(), the fastest: it talks first
        self.assertTrue(text.startswith("\n**💬 gpt-oss-20b**\nゲーム。楽しい。"))
        # next line: it just spoke and waits; the 8B wins, the conductor had started and gives way
        self.assertIn("（**qwen3.5-9b**「それってさ、—」「あっ、どうぞ」）", text)
        self.assertIn("**💬 qwen3-8b**\n俺はね、最近ずっと料理してる。", text)
        self.assertEqual(out["x_conductor"]["chat"]["overlaps"], 1)
        self.assertEqual(out["choices"][0]["message"]["content"], text.strip())
        # the conductor sits out the line before the last one and closes the chat
        self.assertEqual(text.count("· 指揮者"), 1)
        self.assertTrue(text.rstrip().endswith("**💬 qwen3.5-9b** · 指揮者\nそれってさ、すごく長くなる話なんだけど。"))

    def test_live_overlap_mostly_just_stops_and_is_rare(self):
        with mock.patch.object(debate, "YIELD_SHARE", 0.0):
            out, text, calls = self.live(
                lines={9000: ["それってさ、すごく長くなる話なんだけど。"] * 3, 9001: ["ゲーム。楽しい。"] * 3,
                       9002: ["俺はね、最近ずっと料理してる。"] * 3},
                reactions={}, speeds={9000: 0.05, 9001: 0.005, 9002: 0.02}, n_lines=4)
        self.assertIn("（**qwen3.5-9b**「それってさ、—」）", text)
        self.assertNotIn("どうぞ", text)
        with mock.patch.object(debate, "OVERLAP_SHOW", 0.0):
            out, text, calls = self.live(
                lines={9000: ["それってさ、すごく長くなる話なんだけど。"] * 3, 9001: ["ゲーム。楽しい。"] * 3,
                       9002: ["俺はね、最近ずっと料理してる。"] * 3},
                reactions={}, speeds={9000: 0.05, 9001: 0.005, 9002: 0.02}, n_lines=4)
        self.assertNotIn("それってさ、—", text)
        self.assertEqual(out["x_conductor"]["chat"]["overlaps"], 0)

    def test_live_line_stops_where_it_speaks_as_another_model(self):
        out, text, calls = self.live(
            lines={9000: ["俺は鍋派だな。寒い日は最高。\ngpt-oss-20b: 俺は味噌鍋に一票。"] * 3, 9001: ["いいね。"] * 3,
                   9002: ["へえ。"] * 3},
            reactions={}, speeds={9000: 0.005, 9001: 1.0, 9002: 1.0}, n_lines=3)
        self.assertIn("俺は鍋派だな。寒い日は最高。", text)
        self.assertNotIn("味噌鍋", text)

    def test_live_user_joins_in_while_a_model_talks(self):
        timer = threading.Timer(0.4, lambda: debate.INBOX.put("ちょっと待って、俺は寿司派だよ"))
        timer.start()
        try:
            out, text, calls = self.live(
                lines={9000: ["私は鍋が好きなんだ。冬はやっぱり鍋で、毎週末みんなで囲んでいるよ、本当に長い話になるけどね。"] * 9,
                       9001: ["いいね。"] * 9, 9002: ["へえ。"] * 9},
                reactions={}, speeds={9000: 0.03, 9001: 1.0, 9002: 1.0}, n_lines=3)
        finally:
            timer.cancel()
        # the line stopped where the user came in
        first = text.index("**🙋 あなた**")
        self.assertEqual(text[first - 3:first], "—\n\n")
        self.assertNotIn("本当に長い話", text[:first])
        self.assertIn("**🙋 あなた**\nちょっと待って、俺は寿司派だよ\n", text)
        after = [c for p, react, c in calls if not react and "The user just joined in" in c]
        self.assertTrue(after and "寿司派" in after[0])
        info = out["x_conductor"]["chat"]
        self.assertEqual(info["user_joined"], 1)
        self.assertEqual(info["lines"], 3 + debate.USER_EXTRA_LINES)  # the chat goes on after the user
        self.assertFalse(debate.INBOX.put("もう終わった"))  # closed when the chat ends

    def test_endless_chat_turns_to_the_user_and_closes_when_nobody_joins(self):
        lines = {9000: ["俺は鍋派だ。"] * 30, 9001: ["いいね。"] * 30, 9002: ["へえ。"] * 30}
        with mock.patch.object(debate, "USER_TURN_EVERY", 2), mock.patch.object(debate, "USER_TURN_WAIT", 0.2), \
                mock.patch.object(debate, "ENDLESS_QUIET_LINES", 6), mock.patch.object(debate, "PACE_GAP", 0.0), \
                mock.patch.object(debate, "READ_CHARS_PER_SECOND", 1000.0):
            out, text, calls = self.live(lines=lines, reactions={}, speeds={9000: 0.005, 9001: 0.01, 9002: 0.02},
                                         n_lines=3, live_kw={"endless": True, "pace": True})
        info = out["x_conductor"]["chat"]
        self.assertTrue(info["endless"])
        self.assertEqual(info["lines"], 7)  # 6 quiet lines, then the conductor closes
        self.assertGreaterEqual(info["turns_to_user"], 2)
        self.assertIn("（あなたの番です。だまっていると続きます）", text)
        self.assertTrue(any("short question to the user" in c for p, react, c in calls if not react))
        self.assertTrue(text.rstrip().endswith("俺は鍋派だ。"))

    def test_a_model_asks_another_by_name_and_that_one_answers_next(self):
        # by its nickname (クー for the conductor qwen3.5-9b), not its model name
        lines = {9000: ["寒いね。"] * 9, 9001: ["鍋がいいな。クーはどう？"] * 9, 9002: ["俺は寄せ鍋。"] * 9}
        with mock.patch.object(debate, "NAME_PASS_SHARE", 1.0):
            out, text, calls = self.live(lines=lines, reactions={}, speeds={9000: 0.05, 9001: 0.005, 9002: 0.03},
                                         n_lines=5)
        asks = [c for p, react, c in calls if not react and "short question to クー" in c]
        self.assertTrue(asks)
        # gpt-oss-20b (fastest) asked the conductor (slowest) by name: the next line is the conductor's
        self.assertIn("クーはどう？\n\n**💬 qwen3.5-9b**", text)
        self.assertTrue(any("just asked you by name" in c for p, react, c in calls if p == 9000 and not react))

    def test_nicknames_instead_of_model_names(self):
        # 2026-12-21: 「毎回モデル名を読み上げるのが気になるのであだ名を勝手につける」
        names = ["qwen4-35b-a3b", "muse-glimmer-1.5-30b-chips-abliterated-ud-q4-k-xl", "qwen3.5-9b",
                 "gpt-oss-20b", "qwen3.8-27b", "some-model"]
        nick = debate.nicknames(names)
        self.assertEqual([nick[n] for n in names[:4]], ["クーヨン", "ミュー", "クー", "ジピ"])
        self.assertEqual(len(set(nick.values())), len(names))  # the second Qwen and the unknown one: from the pool
        self.assertEqual(nick, debate.nicknames(names))  # the same team, the same names
        self.assertEqual(debate.nicknames(["gpt-oss-20b"], ja=False), {"gpt-oss-20b": "Gippy"})
        lines = {9000: ["寒いね。"] * 4, 9001: ["鍋がいいな。"] * 4, 9002: ["俺は寄せ鍋。"] * 4}
        out, text, calls = self.live(lines=lines, reactions={}, speeds={9000: 0.05, 9001: 0.005, 9002: 0.03},
                                     n_lines=3)
        prompts = [c for p, react, c in calls if not react]
        self.assertTrue(prompts)
        for c in prompts:  # the others see each speaker by nickname only
            self.assertNotIn("gpt-oss-20b:", c)
        self.assertTrue(any("ジピ: " in c for c in prompts))

    def test_the_user_turn_note_changes(self):
        self.assertGreater(len(set(debate.USER_TURN_NOTES)), 3)
        self.assertGreater(len(set(debate.USER_ASKS)), 3)

    def test_each_model_calls_itself_as_its_voicevox_character(self):
        voices = {"qwen3-8b": "ずんだもん（ノーマル）", "gpt-oss-20b": "四国めたん（あまあま）"}
        out, text, calls = self.live(lines={9000: ["寒いね。"] * 3, 9001: ["鍋。"] * 3, 9002: ["へえ。"] * 3},
                                     reactions={}, speeds={9000: 0.005, 9001: 0.01, 9002: 0.02}, n_lines=2,
                                     live_kw={"voices": voices})
        system = dict(self.systems)
        self.assertIn("「ボク」", system[9002])
        self.assertIn("のだ", system[9002])
        self.assertNotIn("ずんだもん", system[9002])  # the character's name is not given: models said it aloud
        self.assertIn("「わたくし」", system[9001])
        self.assertIn("俺 or 私", system[9000])  # no voice given: as before
        self.assertEqual(debate.character_of("ずんだもん（ノーマル）"), "ずんだもん")
        self.assertEqual(debate.voices_of({"a": "x", "b": 3}), {"a": "x"})
        self.assertEqual(debate.voices_of("x"), {})

    def test_leaked_english_reasoning_is_cut_in_a_japanese_chat(self):
        self.assertEqual(debate.drop_notes("いいね、鍋だ。We are ChatGPT, etc.. The conversation: x", True), "いいね、鍋だ。")
        self.assertEqual(debate.drop_notes("Need reply to user asking if fun. Provide opinion.", True), "")
        self.assertEqual(debate.drop_notes("それな。The user wants more.", True), "それな。")
        self.assertEqual(debate.drop_notes("GPU の話なら RTX がいいよ。", True), "GPU の話なら RTX がいいよ。")
        self.assertEqual(debate.drop_notes("The user is right.", False), "The user is right.")  # English chats keep it

    def test_voices_can_change_while_the_chat_runs(self):
        box = debate.Inbox()
        self.assertEqual(debate.handle_say(b'{"voices": {"a": "x"}}', "127.0.0.1", box)[0], 409)
        box.open()
        self.assertEqual(debate.handle_say(b'{"voices": {"a": "x"}}', "127.0.0.1", box), (200, {"ok": True}))
        self.assertEqual(box.voices, {"a": "x"})
        self.assertEqual(box.take(), [])

    def test_endless_chat_stops_when_the_page_goes(self):
        def failing(streamed):
            def write(t):
                if len(streamed) > 20:
                    raise BrokenPipeError("the page closed")
                streamed.append(t)
            return write
        lines = {9000: ["俺は鍋派だ。"] * 50, 9001: ["いいね。"] * 50, 9002: ["へえ。"] * 50}
        out, text, calls = self.live(lines=lines, reactions={}, speeds={9000: 0.005, 9001: 0.01, 9002: 0.02},
                                     live_kw={"endless": True}, on_text=failing)
        info = out["x_conductor"]["chat"]
        self.assertTrue(info["stopped_by_page"])
        self.assertLess(info["lines"], 20)

    def test_a_wait_notices_soon_that_the_page_has_gone(self):
        """The page closes while the chat waits for the user's answer: the keepalive finds out within seconds,
        not at the next line (E5 check 2026-12-15: up to 30 s late)."""
        import time as _t
        closed = threading.Event()

        def keepalive():
            if closed.is_set():
                raise BrokenPipeError("the page closed")

        def closing(streamed):
            def write(t):
                streamed.append(t)
                if any(n in t for n in debate.USER_TURN_NOTES):
                    closed.set()
            return write
        lines = {9000: ["俺は鍋派だ。"] * 30, 9001: ["いいね。"] * 30, 9002: ["へえ。"] * 30}
        started = _t.monotonic()
        with mock.patch.object(debate, "USER_TURN_EVERY", 2), mock.patch.object(debate, "USER_TURN_WAIT", 20.0), \
                mock.patch.object(debate, "PROBE_EVERY", 0.2):
            out, text, calls = self.live(lines=lines, reactions={}, speeds={9000: 0.005, 9001: 0.01, 9002: 0.02},
                                         live_kw={"endless": True, "keepalive": keepalive}, on_text=closing)
        self.assertLess(_t.monotonic() - started, 10.0)
        self.assertTrue(out["x_conductor"]["chat"]["stopped_by_page"])
        self.assertEqual(out["x_conductor"]["chat"]["turns_to_user"], 1)

    def test_say_endpoint(self):
        box = debate.Inbox()
        self.assertEqual(debate.handle_say(b'{"text": "hi"}', "127.0.0.1", box)[0], 409)  # no chat running
        box.open()
        self.assertEqual(debate.handle_say(b'{"text": "hi"}', "192.168.1.9", box)[0], 403)
        self.assertEqual(debate.handle_say(b'{"text": ""}', "127.0.0.1", box)[0], 400)
        self.assertEqual(debate.handle_say(b'{"text": " hi "}', "::1", box), (200, {"ok": True}))
        self.assertEqual(box.take(), ["hi"])
        # the reading speed, alone or with words
        self.assertEqual(debate.handle_say(b'{"cps": 4}', "127.0.0.1", box), (200, {"ok": True}))
        self.assertEqual(box.cps, 4.0)
        self.assertEqual(box.take(), [])
        self.assertEqual(debate.handle_say(b'{"cps": 100}', "127.0.0.1", box)[0], 200)
        self.assertEqual(box.cps, 40.0)
        self.assertEqual(debate.handle_say(b'{"cps": -1}', "127.0.0.1", box)[0], 400)
        self.assertEqual(debate.handle_say(b'{"cps": 0}', "127.0.0.1", box)[0], 200)
        self.assertEqual(box.cps, 0.0)
        box.close()
        self.assertEqual(debate.handle_say(b'{"cps": 8}', "127.0.0.1", box)[0], 409)

    def test_reading_pause_follows_the_speed(self):
        long = "冬はやっぱり鍋がいちばんだと思うけど、寿司も捨てがたいし、ラーメンもいいよね。"  # 41 characters
        lines = {9000: [long] * 9, 9001: [long] * 9, 9002: [long] * 9}
        import time as _t
        with mock.patch.object(debate, "PACE_GAP", 0.0):
            t0 = _t.monotonic()
            self.live(lines=lines, reactions={}, speeds={9000: 0.0, 9001: 0.0, 9002: 0.0}, n_lines=2,
                      live_kw={"pace": True, "cps": 40.0})
            paced = _t.monotonic() - t0
            t0 = _t.monotonic()
            self.live(lines=lines, reactions={}, speeds={9000: 0.0, 9001: 0.0, 9002: 0.0}, n_lines=2,
                      live_kw={"pace": True, "cps": 0.0})
            unpaced = _t.monotonic() - t0
        self.assertGreater(paced - unpaced, 0.8)  # one pause of 41 characters at 40 a second (none after the last)
        self.assertLess(paced - unpaced, 1.8)

    def test_live_backchannel_and_cut_in(self):
        out, text, calls = self.live(
            lines={9000: ["私は最近ずっと詩を書いているんだ。韻を踏むのが楽しくて、毎晩やってるよ、ほんとに長い時間ね。"],
                   9001: ["いいね。"] * 3, 9002: ["へえ。"] * 3},
            reactions={9001: ["へー"], 9002: ["CUT: いや待って、それ本当？"]},
            speeds={9000: 0.02, 9001: 1.0, 9002: 1.0}, n_lines=4)
        # the backchannel waits for a break in the line, not mid-word (here the line was cut before the next one)
        self.assertNotRegex(text, r"[^、。]（gpt-oss-20b: へー）")
        self.assertIn("—\n\n**⚡ qwen3-8b**\nいや待って、それ本当？", text)
        self.assertIn("—", text)
        info = out["x_conductor"]["chat"]
        self.assertEqual((info["cut_ins"], info["lines"]), (1, 4))
        # the one who cut in is in the chat log the next ones read; the backchannel is not
        self.assertNotIn("ほんとに長い時間", text)  # the conductor's line stopped there

    def test_live_cut_in_cut_by_the_token_cap_is_not_said_and_the_quiet_one_gets_a_turn(self):
        out, text, calls = self.live(
            lines={9000: ["私は最近ずっと詩を書いているんだ。毎晩ね。"] * 6, 9001: ["遅いけど、僕も話すよ。"] * 6,
                   9002: ["いいね。"] * 6},
            reactions={9002: ["CUT: 27Bは別PCだからそもそも別物だし、Qwen3-8B-Q4"]},
            speeds={9000: 0.005, 9001: 0.08, 9002: 0.01}, n_lines=6)
        self.assertNotIn("⚡", text)
        self.assertIn("**💬 gpt-oss-20b**\n遅いけど、僕も話すよ。", text)  # the slow one (9001) gets the floor

    def test_live_backchannel_lands_at_a_break(self):
        out, text, calls = self.live(
            lines={9000: ["私は最近ずっと詩を書いているんだ。韻を踏むのが楽しくて、毎晩やってるよ。"] * 3,
                   9001: ["いいね。"] * 3, 9002: ["へえ。"] * 3},
            reactions={9001: ["へー"], 9002: ["へー"]}, speeds={9000: 0.03, 9001: 1.0, 9002: 1.0}, n_lines=3)
        self.assertRegex(text, r"[、。]（gpt-oss-20b: へー）")
        self.assertEqual(text.count("へー）"), 1)  # the same word once per line
        self.assertEqual(out["x_conductor"]["chat"]["backchannels"], 1)

    def test_backchannel_shape(self):
        for w in ["へー", "それな", "えっ、海？", "うんうん"]:
            self.assertTrue(debate.BACKCHANNEL.match(w), w)
        for w in ["わかった", "流すのが最高だったな", "了解"]:
            self.assertFalse(debate.BACKCHANNEL.match(w), w)

    def test_live_no_cut_in_into_the_closing_line_and_no_same_backchannel_twice(self):
        out, text, calls = self.live(
            lines={9000: ["私は最近ずっと詩を書いているんだ。韻を踏むのが楽しくて、毎晩やってるよ。"] * 3,
                   9001: ["いいね。"] * 3, 9002: ["へえ。"] * 3},
            reactions={9001: ["へー", "へー"], 9002: ["CUT: いや待って。"] * 3},
            speeds={9000: 0.005, 9001: 1.0, 9002: 1.0}, n_lines=2)
        self.assertNotIn("⚡", text)  # a cut-in would have taken the conductor's closing line
        prompts = [c for p, react, c in calls if react]
        self.assertTrue(prompts and all("CUT" not in c for c in prompts))

    def test_chat_style_runs_live_and_turns_runs_the_old_way(self):
        self.assertEqual(debate.style_of({"gpuensemble_debate": {"on": True, "style": "chat"}}), "chat")
        self.assertEqual(debate.style_of({"gpuensemble_debate": {"on": True, "style": "turns"}}), "turns")
        self.assertEqual(debate.style_of({"gpuensemble_debate": {"on": True}}), "debate")

    def test_planning_meeting(self):
        lock = threading.Lock()
        reqs = []

        def post(port, body):
            system, task = body["messages"][0]["content"], body["messages"][1]["content"]
            with lock:
                reqs.append((port, system, task))
            if "producer" in system:
                return answer("## 採用案\nC1\n## 次点\n- B2: 別案")
            if "reviews the ideas" in system:
                return answer("C2: 自分の案" if port == 9002 else f"C1: port {port} が選んだ案")
            return answer(f"1. port {port} の案\n2. port {port} の別案")
        o = conductor.Orchestra(team(), post=post, post_stream=None)
        streamed = []
        out = debate.run(o, {"messages": [{"role": "user", "content": "料理チャンネルの次の動画の企画"}],
                             "gpuensemble_debate": {"on": True, "style": "plan"}}, on_text=streamed.append)
        text = "".join(streamed)
        self.assertEqual(out["choices"][0]["message"]["content"].count("の案"), text.count("の案"))
        heads = [text.index(h) for h in ("1. 企画案", "2. 推し案と改善", "3. 指揮者の決定と企画書")]
        self.assertEqual(heads, sorted(heads))
        for port in (9000, 9001, 9002):
            self.assertIn(f"port {port} の案", text)  # the conductor pitches too
        # ids and who pitched them come from the code
        self.assertIn("**💡 B · gpt-oss-20b**\n\nB1. port 9001 の案\nB2. port 9001 の別案", text)
        self.assertIn("## 採用案\nC1 (qwen3-8b)\n## 次点\n- B2 (gpt-oss-20b): 別案", text)
        # a pick of one's own idea is shown but not counted
        self.assertIn("C2 (qwen3-8b): 自分の案\n（自分の案を選んだので、推しには数えません）", text)
        reviewers = sorted(p for p, sy, _ in reqs if "reviews the ideas" in sy)
        self.assertEqual(reviewers, [9001, 9002])  # not the conductor
        review_task = next(t for p, sy, t in reqs if "reviews the ideas" in sy)
        self.assertIn("port 9000 の案", review_task)
        final = next(t for p, sy, t in reqs if "producer" in sy)
        self.assertIn("C1 (qwen3-8b): port 9001 が選んだ案", final)
        self.assertNotIn("自分の案", final)
        self.assertIn("Picks counted: C1: 1.", final)
        self.assertIn("[ideas A1, A2 by qwen3.5-9b]", review_task)
        info = out["x_conductor"]["plan"]
        self.assertEqual((info["pitches"], info["reviews"]), (3, 1))
        self.assertEqual(debate.style_of({"gpuensemble_debate": {"on": True, "style": "plan"}}), "plan")

    def test_switch(self):
        self.assertTrue(debate.wanted({"gpuensemble_debate": {"on": True}}))
        self.assertFalse(debate.wanted({"gpuensemble_debate": {"on": False}}))
        self.assertFalse(debate.wanted({}))
        self.assertEqual(debate.without_field({"a": 1, "gpuensemble_debate": {"on": True}}), {"a": 1})

    def test_chat_page_has_the_switch(self):
        from gpuensemble_planner.chatpage import PAGE
        self.assertIn('id="debate"', PAGE)
        self.assertIn("gpuensemble_debate", PAGE)
        self.assertIn("討論", PAGE)
        self.assertIn("雑談", PAGE)
        self.assertIn("企画会議", PAGE)
        self.assertIn(debate.SAY_PATH, PAGE)



class RepeatTest(unittest.TestCase):
    def test_repeats_own_sentences(self) -> None:
        own = ["俺もさっきまでただ待ってたんだよね。なんか話題ない？\nでも gpt-oss-20b のその声、実は結構落ち着いてる感じあるな。"]
        self.assertTrue(debate.repeats("おっす、俺もさっきまでただ待ってて退屈だったんだ。", own))
        self.assertTrue(debate.repeats("でも gpt のその声、実は結構落ち着いてる感じあるな。", own))
        self.assertFalse(debate.repeats("仕事ってどんなことやってたの？", own))
        self.assertFalse(debate.repeats("うん。", own))

    def test_leaked_note_is_dropped(self) -> None:
        self.assertEqual(debate.drop_notes("おっす！君はどう？\n\n(Note: No greeting repetition, short, ask question.)"),
                         "おっす！君はどう？")
        self.assertEqual(debate.drop_notes("ふつうの行。"), "ふつうの行。")

if __name__ == "__main__":
    unittest.main()
