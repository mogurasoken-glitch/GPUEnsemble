"""Long context and tool-using (agent) turns through the router.

    python agent.py doc   --server http://127.0.0.1:8090 --label routed     (a ~35,000-character document, 10 turns)
    python agent.py tools --server http://127.0.0.1:8090 --label routed     (8 tasks answered with tools)
    python agent.py report routed small large

`doc`: the first turn pastes a company report of 30 branch offices (longdoc.json, made by a fixed generator; each
chapter also gives last year's staff count as a distractor), then 9 more questions about it, some needing all 30
chapters, one recalling an earlier question. The whole conversation is sent every turn, so the context is tens of
thousands of tokens; run the servers with -c 65536.

`tools`: the model gets no document, only three tools (list_branches, get_branch, calc) over the same data, and
must call them to answer. Every step after a tool result is a "follow-up" turn for the router: it should stay on
the side that the task's first turn went to. The step count and which side answered each step are recorded.
"""

from __future__ import annotations

import argparse
import ast
import json
import operator
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval import correct, final_answer, think_kwargs  # noqa: E402

RESULTS = HERE / "results"
MAX_STEPS = 14

TOOLS = [
    {"type": "function", "function": {"name": "list_branches", "description": "全支店の支店名の一覧を返す",
                                      "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "get_branch",
                                      "description": "支店1つの情報 (開設年、社員数、月間売上(万円)、支店長、主力商品) を返す",
                                      "parameters": {"type": "object", "properties": {
                                          "name": {"type": "string", "description": "支店名 (例: 大阪支店) または都市名"}},
                                          "required": ["name"]}}},
    {"type": "function", "function": {"name": "calc", "description": "四則演算の式を計算する (例: 120*3+45)",
                                      "parameters": {"type": "object", "properties": {
                                          "expression": {"type": "string"}}, "required": ["expression"]}}},
]

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Pow: operator.pow, ast.Mod: operator.mod,
       ast.FloorDiv: operator.floordiv}


def calc(expr: str):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 64:
                raise ValueError("exponent too large")
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        raise ValueError("only numbers and + - * / ** % //")
    expr = expr.replace("×", "*").replace("÷", "/").replace(",", "")
    return ev(ast.parse(expr, mode="eval"))


def run_tool(data: dict, name: str, args: dict) -> str:
    branches = data["branches"]
    if name == "list_branches":
        return json.dumps([b["name"] for b in branches], ensure_ascii=False)
    if name == "get_branch":
        q = str(args.get("name") or "").replace("支店", "").strip()
        for b in branches:
            if b["city"] == q:
                return json.dumps({k: b[k] for k in ("name", "opened", "staff", "sales", "manager", "product")},
                                  ensure_ascii=False)
        return json.dumps({"error": f"no branch named {args.get('name')!r}"}, ensure_ascii=False)
    if name == "calc":
        try:
            return json.dumps({"result": calc(str(args.get("expression") or ""))})
        except Exception as e:  # noqa: BLE001
            return json.dumps({"error": str(e)})
    return json.dumps({"error": f"unknown tool {name}"})


def load() -> dict:
    return json.loads((HERE / "longdoc.json").read_text(encoding="utf-8"))


def post(server: str, body: dict, timeout: float = 3600):
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), r.headers.get("X-GPUEnsemble-Route")


def side(route: str | None) -> str:
    return (route or "").split(";")[0]


def write(out: Path, rec: dict) -> None:
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def cmd_doc(a) -> int:
    data = load()
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"doc-{a.label}.jsonl"
    out.write_text("", encoding="utf-8")
    messages = [{"role": "system", "content": data["system"]}]
    for i, t in enumerate(data["conversation"]):
        messages.append({"role": "user", "content": t["user"]})
        t0 = time.monotonic()
        try:
            r, route = post(a.server, {"messages": messages, "max_tokens": a.max_tokens, "temperature": 0,
                                       **think_kwargs(a.think)})
            text, usage, err = str(r["choices"][0]["message"].get("content") or ""), r.get("usage") or {}, None
        except Exception as e:  # noqa: BLE001
            text, usage, route, err = "", {}, None, str(e)
        clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        messages.append({"role": "assistant", "content": clean or "(no answer)"})
        ok = correct({"kind": t["kind"], "answer": t["answer"]}, text)
        rec = {"turn": i + 1, "ok": ok, "route": route, "error": err, "seconds": round(time.monotonic() - t0, 2),
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
               "answer": final_answer(text)[:80], "expected": t["answer"]}
        write(out, rec)
        print(f"doc {i + 1:2d} {'OK ' if ok else 'NG '} {side(route):6s} {rec['seconds']:7.1f}s "
              f"prompt {rec['prompt_tokens']}  {rec['answer'][:40]!r}", flush=True)
    return 0


def cmd_tools(a) -> int:
    data = load()
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"tools-{a.label}.jsonl"
    out.write_text("", encoding="utf-8")
    for ti, t in enumerate(data["tasks"]):
        messages = [{"role": "system", "content": data["system"] + " 支店の情報は道具で調べてください。"},
                    {"role": "user", "content": t["user"]}]
        steps, sides, calls, text, err = 0, [], 0, "", None
        t0 = time.monotonic()
        while steps < MAX_STEPS:
            steps += 1
            try:
                r, route = post(a.server, {"messages": messages, "tools": TOOLS, "max_tokens": a.max_tokens,
                                           "temperature": 0, **think_kwargs(a.think)})
            except Exception as e:  # noqa: BLE001
                err = str(e)
                break
            sides.append(side(route))
            msg = r["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            entry = {"role": "assistant", "content": msg.get("content") or ""}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            messages.append(entry)
            if not tool_calls:
                text = str(msg.get("content") or "")
                break
            for c in tool_calls:
                calls += 1
                fn = c.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                messages.append({"role": "tool", "tool_call_id": c.get("id", ""),
                                 "content": run_tool(data, fn.get("name", ""), args)})
        ok = None if t["kind"] == "free" else correct({"kind": t["kind"], "answer": t["answer"]}, text)
        rec = {"task": ti + 1, "ok": ok, "steps": steps, "tool_calls": calls, "sides": sides, "error": err,
               "seconds": round(time.monotonic() - t0, 2), "answer": final_answer(text)[:80], "expected": t["answer"]}
        write(out, rec)
        print(f"task {ti + 1} {'-- ' if ok is None else ('OK ' if ok else 'NG ')} steps {steps:2d} calls {calls:2d} "
              f"{rec['seconds']:6.1f}s sides {','.join(s or '-' for s in sides)}  {rec['answer'][:40]!r}", flush=True)
    return 0


def lines_of(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()] if path.exists() else []


def cmd_report(a) -> int:
    out = ["# 長い資料とツール呼び出しの測定", "", "## 長い資料 (10 ターン)", "",
           "| 実行 | 正解 | 小さい側 | 大きい側 | 秒 | 最大のプロンプト(トークン) | 間違えたターン |", "|---|---|---|---|---|---|---|"]
    for label in a.labels:
        rs = lines_of(RESULTS / f"doc-{label}.jsonl")
        if not rs:
            continue
        sides = [side(r["route"]) for r in rs]
        wrong = ", ".join(f"{r['turn']}({side(r['route']) or '-'})" for r in rs if not r["ok"]) or "なし"
        out.append(f"| {label} | {sum(r['ok'] for r in rs)}/{len(rs)} | {sides.count('small')} | {sides.count('large')} | "
                   f"{sum(r['seconds'] for r in rs):.0f} | {max((r['prompt_tokens'] or 0) for r in rs)} | {wrong} |")
    out += ["", "## ツール呼び出し (8 課題、うち雑談 1)", "",
            "| 実行 | 正解 | ステップ | ツール呼び出し | 途中で側が変わった課題 | 秒 | 間違えた課題 |", "|---|---|---|---|---|---|---|"]
    for label in a.labels:
        rs = lines_of(RESULTS / f"tools-{label}.jsonl")
        if not rs:
            continue
        scored = [r for r in rs if r["ok"] is not None]
        mixed = sum(1 for r in rs if len({s for s in r["sides"] if s}) > 1)
        wrong = ", ".join(f"{r['task']}" for r in scored if not r["ok"]) or "なし"
        out.append(f"| {label} | {sum(r['ok'] for r in scored)}/{len(scored)} | {sum(r['steps'] for r in rs)} | "
                   f"{sum(r['tool_calls'] for r in rs)} | {mixed} | {sum(r['seconds'] for r in rs):.0f} | {wrong} |")
    text = "\n".join(out) + "\n"
    (RESULTS / "agent-report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("doc", "tools"):
        s = sub.add_parser(name)
        s.add_argument("--server", required=True)
        s.add_argument("--label", required=True)
        s.add_argument("--think", default="default", choices=("default", "off", "low", "medium", "high"))
        s.add_argument("--max-tokens", type=int, default=4096)
    r = sub.add_parser("report")
    r.add_argument("labels", nargs="+")
    a = p.parse_args(argv)
    return {"doc": cmd_doc, "tools": cmd_tools, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
