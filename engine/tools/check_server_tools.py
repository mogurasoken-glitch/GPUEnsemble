#!/usr/bin/env python3
"""Checks tool calls and answer formats of an OpenAI-compatible chat server (gpue-server, llama-server).

Two ways to run it:

  check_server_tools.py --url http://127.0.0.1:8080
      A real model. The cases ask for a tool call, an answer after the tool's result, an answer as JSON
      and so on, and check the shape of what comes back. Works against gpue-server and llama-server, so
      the two can be compared.

  check_server_tools.py --url http://127.0.0.1:18082 --scripted qwen      (or: --scripted gpt-oss)
      No real model: gpue-server on the tiny model, started with GPUE_SERVER_TEST=1, a vocabulary
      (--vocab ggml-vocab-gpt-2.gguf) and the chat template named (Qwen-Qwen3-0.6B.jinja or
      openai-gpt-oss-120b.jinja of llama.cpp's models/templates). Each case tells the server what the
      model is to prefer ("gpue_test_say"); the grammar, the parser and the stream are the real ones.

Prints one line for each case and ends with 1 when a case failed.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather of a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "maxLength": 20},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city", "unit"],
            "additionalProperties": False,
        },
    },
}]
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "maxLength": 20}, "n": {"type": "integer"}},
    "required": ["city", "n"],
    "additionalProperties": False,
}
WEATHER = [{"role": "user", "content": "What is the weather in Tokyo right now, in Celsius? Use the tool."}]


class Server:
    def __init__(self, url, timeout):
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.timeout = timeout

    def post(self, body):
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode()
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode()
        if not body.get("stream"):
            return 200, json.loads(raw)
        return 200, [json.loads(line[6:]) for line in raw.split("\n")
                     if line.startswith("data: ") and line != "data: [DONE]"]


def arguments_of(call):
    return json.loads(call["function"]["arguments"])


def joined_stream(events):
    """The message a stream adds up to: (content, reasoning, calls by index, finish reason)."""
    content, reasoning, calls, finish = "", "", {}, None
    for event in events:
        if "error" in event:
            raise AssertionError("the stream carried an error: %s" % json.dumps(event)[:200])
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            content += delta.get("content") or ""
            reasoning += delta.get("reasoning_content") or ""
            for call in delta.get("tool_calls", []):
                slot = calls.setdefault(call["index"], {"ids": [], "names": [], "arguments": ""})
                if call.get("id"):
                    slot["ids"].append(call["id"])
                function = call.get("function", {})
                if function.get("name"):
                    slot["names"].append(function["name"])
                slot["arguments"] += function.get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    return content, reasoning, calls, finish


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--no-hold", action="store_true",
                        help="with --scripted qwen: the server runs with GPUE_THINK_NO_EOS=0")
    parser.add_argument("--scripted", choices=["qwen", "gpt-oss"])
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--effort", default="low", help="reasoning effort asked of a real model")
    parser.add_argument("--show", action="store_true", help="print each answer")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        # an answer can hold characters the console's code page lacks (a narrow space before "°C")
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    server = Server(args.url, args.timeout)
    failed = []

    def ask(body, say=None):
        body = dict(body)
        body.setdefault("max_tokens", args.max_tokens or (160 if args.scripted else 600))
        if args.scripted:
            body.setdefault("temperature", 0.8)
            body.setdefault("seed", 1)
            if say is not None:
                body["gpue_test_say"] = say
        else:
            body.setdefault("temperature", 0)
            body.setdefault("chat_template_kwargs", {"reasoning_effort": args.effort})
        return server.post(body)

    def case(name, run):
        began = time.strftime("%H:%M:%S")
        try:
            note = run()
            line = "PASS  %s%s" % (name, "  (%s)" % note if note else "")
        except Exception as err:  # a failed check, an answer of another shape, a refused connection
            failed.append(name)
            line = "FAIL  %s: %s: %s" % (name, type(err).__name__, err)
        print("%s  [%s-%s]" % (line, began, time.strftime("%H:%M:%S")))
        sys.stdout.flush()

    def message(body, say=None):
        status, answer = ask(body, say)
        assert status == 200, "status %s: %s" % (status, str(answer)[:300])
        choice = answer["choices"][0]
        if args.show:
            print("      " + json.dumps(choice, ensure_ascii=False)[:1500])
        speed = answer.get("timings", {}).get("predicted_per_second")
        usage = answer.get("usage", {})
        note = "prompt %s, %s tokens" % (usage.get("prompt_tokens"), usage.get("completion_tokens"))
        note += ", %.1f tok/s" % speed if speed else ""
        return choice["message"], choice["finish_reason"], note

    if args.scripted:
        qwen = args.scripted == "qwen"
        if qwen:
            call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "c"}}\n</tool_call>'
            thought_call = "<think>\nLet me call.\n</think>\n\n" + call
            text = "The weather is fine."
            as_json = '{"city": "Tokyo", "n": 3}'
        else:
            call = ('<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>'
                    '{"city":"Tokyo","unit":"c"}<|call|>')
            thought_call = "<|channel|>analysis<|message|>Let me call.<|end|><|start|>assistant" + call
            text = "<|channel|>analysis<|message|>Easy.<|end|><|start|>assistant<|channel|>final<|message|>The weather is fine."
            as_json = '<|channel|>final<|message|>{"city": "Tokyo", "n": 3}'

        def tool_call():
            msg, finish, note = message({"messages": WEATHER, "tools": TOOLS}, thought_call)
            assert finish == "tool_calls", finish
            assert len(msg["tool_calls"]) == 1, msg
            one = msg["tool_calls"][0]
            assert one["type"] == "function" and one["id"] and one["function"]["name"] == "get_weather", one
            assert arguments_of(one) == {"city": "Tokyo", "unit": "c"}, one
            assert msg.get("reasoning_content", "").strip() == "Let me call.", msg
            assert not msg.get("content"), msg
            return note
        case("a tool call, after thinking", tool_call)

        def no_call():
            msg, finish, note = message({"messages": WEATHER, "tools": TOOLS}, text)
            assert finish == "stop", finish
            assert not msg.get("tool_calls"), msg
            assert msg["content"].startswith("The weather is fine."), msg
            return note
        case("tools offered, a plain answer", no_call)

        if qwen:
            def no_end_after_thinking():
                # the model wants to stop right behind its thinking: the server holds the end until
                # something of an answer is there (GPUE_THINK_NO_EOS=0 on the server turns this off)
                status, answer = ask({"messages": WEATHER, "max_tokens": 24}, "<think>\nLet me think.\n</think>\n\n")
                assert status == 200, "status %s: %s" % (status, str(answer)[:300])
                msg = answer["choices"][0]["message"]
                held = answer.get("timings", {}).get("gpue_end_held_n")
                if args.no_hold:
                    assert not (msg.get("content") or "").strip(), msg
                    return "the end was not held, as asked"
                assert held and held >= 1, "gpue_end_held_n is %s" % held
                assert (msg.get("content") or "").strip(), msg
                assert msg.get("reasoning_content", "").strip() == "Let me think.", msg
                return "the end was held %d times" % held
            case("no end of the answer right after the thinking", no_end_after_thinking)

        def banned_token():
            # logit_bias (GPUEnsemble's chat proxy bans other languages' tokens so): a banned token never
            # comes, even where the model is made to prefer it; both of llama-server's forms
            req = urllib.request.Request(args.url.rstrip("/") + "/tokenize",
                                         data=json.dumps({"content": " fine"}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=args.timeout) as r:
                ids = json.loads(r.read())["tokens"]
            assert len(ids) == 1, ids
            note = None
            # (-10000: the test makes the model prefer a token by +1000 over the rest)
            for bias in ([[ids[0], -10000.0]], {str(ids[0]): False}):
                msg, _, note = message({"messages": WEATHER, "logit_bias": bias}, text)
                content = msg.get("content") or ""
                assert content and " fine" not in content, msg
            msg, _, _ = message({"messages": WEATHER, "logit_bias": [[ids[0], 0.0]]}, text)
            assert " fine" in (msg.get("content") or ""), msg
            return note
        case("a token banned with logit_bias does not come", banned_token)

        def held_to_schema():
            # the model wants "kelvin"; the tool's schema allows "c" and "f"
            msg, _, note = message({"messages": WEATHER, "tools": TOOLS}, call.replace('"c"', '"kelvin"'))
            first = arguments_of(msg["tool_calls"][0])
            assert first["city"] == "Tokyo" and first["unit"] in ("c", "f"), first
            return note
        case("a tool call held to the tool's schema", held_to_schema)

        if qwen:
            def wrong_name():
                msg, _, note = message({"messages": WEATHER, "tools": TOOLS, "tool_choice": "required"},
                                       call.replace("get_weather", "other"))
                assert msg["tool_calls"][0]["function"]["name"] == "get_weather", msg
                return note
            case("tool_choice required: only a tool that exists", wrong_name)

            def two_calls():
                msg, finish, note = message({"messages": WEATHER, "tools": TOOLS},
                                            call + "\n" + call.replace("Tokyo", "Osaka"))
                assert finish == "tool_calls", finish
                cities = [arguments_of(c)["city"] for c in msg["tool_calls"]]
                assert cities == ["Tokyo", "Osaka"], cities
                assert msg["tool_calls"][0]["id"] != msg["tool_calls"][1]["id"], msg
                return note
            case("two tool calls in one answer", two_calls)

        def json_answer():
            msg, finish, note = message({"messages": WEATHER, "response_format":
                                         {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}}, as_json)
            assert finish == "stop", finish
            assert json.loads(msg["content"]) == {"city": "Tokyo", "n": 3}, msg
            return note
        case("an answer as JSON", json_answer)

        if qwen:
            def json_forced():
                msg, finish, note = message({"messages": WEATHER, "response_format":
                                             {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}},
                                            "Sure! Here it is")
                assert finish == "stop", finish
                got = json.loads(msg["content"])
                assert set(got) == {"city", "n"} and isinstance(got["n"], int), got
                return note
            case("an answer held to a JSON schema", json_forced)

        def own_grammar():
            msg, finish, note = message({"messages": WEATHER, "grammar": 'root ::= "yes" | "no"'}, "maybe")
            assert finish == "stop" and msg["content"] in ("yes", "no"), msg
            return note
        case("a grammar of the request", own_grammar)

        def stream():
            status, events = ask({"messages": WEATHER, "tools": TOOLS, "stream": True}, thought_call)
            assert status == 200, status
            content, reasoning, calls, finish = joined_stream(events)
            assert finish == "tool_calls", finish
            assert list(calls) == [0], calls
            assert len(calls[0]["ids"]) == 1 and calls[0]["names"] == ["get_weather"], calls
            assert json.loads(calls[0]["arguments"]) == {"city": "Tokyo", "unit": "c"}, calls
            assert reasoning.strip() == "Let me call." and content == "", (reasoning, content)
            return "%d events" % len(events)
        case("a tool call as a stream", stream)

        def stops():
            ask_plain = {"messages": WEATHER, "stop": ["END", "never"]}
            msg, finish, note = message(ask_plain, text + " END of story")
            assert finish == "stop" and msg["content"].rstrip() == "The weather is fine.", (finish, msg)
            # a text that only begins like a stop text is passed on once that is known
            msg, finish, _ = message(ask_plain, text + " ENormous, nev")
            assert finish == "stop" and msg["content"].endswith("The weather is fine. ENormous, nev"), (finish, msg)
            status, events = ask(dict(ask_plain, stream=True), text + " ENormous. END of story")
            content, _, _, finish = joined_stream(events)
            assert finish == "stop" and content.rstrip().endswith("The weather is fine. ENormous."), (finish, content)
            return note
        case("stop texts", stops)

        def stays_text():
            # a special token spelled in a message is not one: it costs the tokens of its letters
            def prompt_tokens(content):
                status, answer = ask({"messages": [{"role": "user", "content": content}], "max_tokens": 1})
                assert status == 200, status
                return answer["usage"]["prompt_tokens"]
            plain, spelled = prompt_tokens("say  now"), prompt_tokens("say <|endoftext|> now")
            assert spelled - plain >= 4, (plain, spelled)
            return "%d tokens more" % (spelled - plain)
        case("a special token spelled in a message stays text", stays_text)

        def history():
            past = WEATHER + [
                {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function":
                    {"name": "get_weather", "arguments": '{"city":"Tokyo","unit":"c"}'}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": '{"temp":12}'},
            ]
            msg, finish, note = message({"messages": past, "tools": TOOLS}, text)
            assert finish == "stop" and msg["content"].startswith("The weather is fine."), msg
            return note
        case("an answer after a tool's result", history)

        def refused():
            for body, part in (
                ({"messages": WEATHER, "tools": [{"type": "function"}]}, "tool"),
                ({"messages": WEATHER, "tools": [{"type": "function"}], "stream": True}, "tool"),
                ({"messages": WEATHER, "tool_choice": "sometimes"}, "tool_choice"),
                ({"messages": WEATHER, "response_format": {"type": "xml"}}, "response_format"),
                ({"messages": WEATHER, "grammar": "root ::= (", }, "grammar"),
                ({"messages": WEATHER, "stop": 5}, "stop"),
                ({"messages": WEATHER, "stop": ["a", 5], "stream": True}, "stop"),
                ({"messages": WEATHER, "grammar": 'root ::= "a"', "json_schema": {"type": "object"}}, "grammar"),
            ):
                status, answer = ask(body)
                assert status == 400 and part in str(answer), (status, str(answer)[:200])
        case("requests that cannot be read are refused with 400", refused)
    else:
        def plain():
            msg, finish, note = message({"messages": [{"role": "user", "content": "Say hello in five words."}]})
            assert finish == "stop" and msg["content"].strip() and not msg.get("tool_calls"), (finish, msg)
            return note
        case("a plain answer", plain)

        first_call = {}

        def tool_call():
            msg, finish, note = message({"messages": WEATHER, "tools": TOOLS})
            assert finish == "tool_calls", (finish, msg)
            one = msg["tool_calls"][0]
            got = arguments_of(one)
            assert one["function"]["name"] == "get_weather" and one["id"], one
            assert "tokyo" in got["city"].lower() and got["unit"] == "c", got
            first_call.update(one)
            return note + ", arguments %s" % json.dumps(got, ensure_ascii=False)
        case("a tool call", tool_call)

        def after_result():
            one = first_call or {"id": "call_1", "type": "function", "function":
                                 {"name": "get_weather", "arguments": '{"city":"Tokyo","unit":"c"}'}}
            past = WEATHER + [
                {"role": "assistant", "content": None, "tool_calls": [one]},
                {"role": "tool", "tool_call_id": one["id"], "content": '{"temp_c": 12, "sky": "clear"}'},
            ]
            msg, finish, note = message({"messages": past, "tools": TOOLS})
            assert finish == "stop" and not msg.get("tool_calls"), (finish, msg)
            assert "12" in msg["content"], msg["content"]
            return note + ", answer %s" % json.dumps(msg["content"][:80], ensure_ascii=False)
        case("an answer after the tool's result", after_result)

        def no_call():
            msg, finish, note = message({"messages": [{"role": "user", "content":
                                         "What is 2 + 3? Answer with the number only."}], "tools": TOOLS})
            assert finish == "stop" and not msg.get("tool_calls") and "5" in msg["content"], (finish, msg)
            return note
        case("tools offered, a plain answer", no_call)

        def required():
            msg, finish, note = message({"messages": [{"role": "user", "content": "Say hello."}],
                                         "tools": TOOLS, "tool_choice": "required"})
            assert msg.get("tool_calls"), (finish, msg)
            got = arguments_of(msg["tool_calls"][0])
            assert set(got) == {"city", "unit"} and got["unit"] in ("c", "f"), got
            return note + ", finish %s, arguments %s" % (finish, json.dumps(got, ensure_ascii=False))
        case("tool_choice required", required)

        def two_cities():
            msg, finish, note = message({"messages": [{"role": "user", "content":
                "What is the weather in Tokyo and in Osaka, in Celsius? Use the tool for each city."}], "tools": TOOLS})
            assert finish == "tool_calls" and msg["tool_calls"], (finish, msg)
            cities = [arguments_of(c)["city"] for c in msg["tool_calls"]]
            return note + ", %d call(s): %s" % (len(cities), ", ".join(cities))
        case("a question for two tool calls", two_cities)

        def json_answer():
            msg, finish, note = message({"messages": [{"role": "user", "content":
                "Name the capital of Japan and give its number of letters as n."}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "capital", "schema": SCHEMA}}})
            got = json.loads(msg["content"])
            assert finish == "stop" and set(got) == {"city", "n"} and isinstance(got["n"], int), (finish, msg)
            return note + ", answer %s" % json.dumps(got, ensure_ascii=False)
        case("an answer held to a JSON schema", json_answer)

        def json_object():
            msg, finish, note = message({"messages": [{"role": "user", "content":
                "Give a JSON object with the keys a and b, both 1."}], "response_format": {"type": "json_object"}})
            got = json.loads(msg["content"])
            assert finish == "stop" and isinstance(got, dict), (finish, msg)
            return note + ", answer %s" % json.dumps(got, ensure_ascii=False)
        case("an answer as a JSON object", json_object)

        def stream():
            status, events = ask({"messages": WEATHER, "tools": TOOLS, "stream": True})
            assert status == 200, status
            content, reasoning, calls, finish = joined_stream(events)
            assert finish == "tool_calls", (finish, content[:200])
            assert len(calls[0]["ids"]) == 1 and calls[0]["names"] == ["get_weather"], calls
            got = json.loads(calls[0]["arguments"])
            assert "tokyo" in got["city"].lower(), got
            return "%d events, %d characters of thinking" % (len(events), len(reasoning))
        case("a tool call as a stream", stream)

        def stops():
            words = "alpha, beta, gamma, delta, epsilon"
            msg, finish, note = message({"messages": [{"role": "user", "content":
                "Write these five words in this order and nothing else: %s." % words}], "stop": ["delta"]})
            said = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
            # (a server looks for the stop text in the thinking too)
            assert finish == "stop" and "delta" not in said and "epsilon" not in (msg.get("content") or ""), (finish, msg)
            return note + ", answer %s" % json.dumps(msg.get("content"), ensure_ascii=False)
        case("a stop text", stops)

        def speed():
            # the same long answer without and with tools offered: what watching for a tool call costs
            question = [{"role": "user", "content": "Write about 250 words on the history of tea."}]
            notes = []
            for label, extra in (("without tools", {}), ("with tools", {"tools": TOOLS})):
                status, answer = ask(dict({"messages": question, "max_tokens": 300}, **extra))
                assert status == 200, "status %s: %s" % (status, str(answer)[:300])
                timings = answer.get("timings", {})
                sample = timings.get("sample_ms")
                notes.append("%s %.2f tok/s over %s tokens%s" % (
                    label, timings.get("predicted_per_second", 0.0), timings.get("predicted_n", "?"),
                    ", choosing tokens %.0f ms" % sample if sample is not None else ""))
            return "; ".join(notes)
        case("speed of a long answer", speed)

    print("%d case(s) failed" % len(failed) if failed else "all cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
